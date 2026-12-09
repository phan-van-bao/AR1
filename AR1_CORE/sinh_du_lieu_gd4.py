"""AR1 GD4: 1200 simulation samples; no training or controller. Python 3.11+."""
import argparse, csv, hashlib, itertools, json, math, sys, time, traceback
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from phoi_gd3 import SHAPES, JOINTS, PLANE, make_seam
from anh_sang_gd3 import LIGHTS
from nhieu_gd3 import CASES, apply_effect
from hieu_chuan import CameraGeometry
from mo_phong_gd3 import build_scene, W, H
from kiem_tra_600_gd3 import fingerprint

SPLITS=('train','val','test')
N=1200
DIST=4
MODULES=('cartesian.xml','hieu_chuan.py','phoi_gd3.py','anh_sang_gd3.py','nhieu_gd3.py','mo_phong_gd3.py','kiem_tra_600_gd3.py','sinh_du_lieu_gd4.py')
FIELDS=['sample_id','group_id','planned_split','split','source_type','source','shape','joint_type','light','variable_gap','gap_mode','warp_mm','geometry_seed','geometry_sha256','frame','lateral_offset_mm','effect','active_effect','effect_frame','arc_effect','frame_missing','visibility','hidden_fraction','u_gt_px','v_gt_px','geometry_offset_y_mm','offset_y_mm','plane_error_mm','lookahead_mm','calibration_id','image_path','clean_path','mask_path','ignore_path','geometry_support_path','label_path','label_sha256','sha256_file','pixel_sha256','phash','clean_sha256_file','clean_pixel_sha256','clean_phash','mask_sha256','ignore_sha256','geometry_support_sha256','render_ms','effect_ms','render_effect_ms','candidate_for_center','candidate_for_mm','use_for_training','reason']
class Blocked(Exception): pass

def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj): Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def load(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def read_csv(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def write_csv(p,rows,fields=FIELDS):
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
def hash_geometry(s):
    a=np.column_stack((s.x,s.y,s.z,s.gap)).astype('<f8')
    return hashlib.sha256(s.joint.encode()+a.tobytes()).hexdigest()
def group_seam(g): return make_seam(g['shape'],g['joint_type'],g['geometry_seed'],g['variable_gap'],g['warp_mm'])

def make_plan(seed):
    rng=np.random.default_rng(seed)
    combos=list(itertools.product(JOINTS,SHAPES))
    for _ in range(1000):
        rng.shuffle(combos)
        pools=(combos[:9],combos[:3]+combos[9:])
        if all({a for a,b in pool}==set(JOINTS) and {b for a,b in pool}==set(SHAPES) for pool in pools): break
    else: raise ValueError('Cannot allocate shape/joint holdout coverage')
    # Search deterministic stratified split allocation before creating geometry.
    # Keep 9 val and 9 test groups broad in shape, joint, light and warp.
    best=None; best_score=float('inf')
    for attempt in range(1500):
        choices=[]
        for k in range(15):
            sp=['train','train','val','test'] if k<3 else ['train','train','train','val' if k<9 else 'test']
            rng.shuffle(sp); choices.extend(sp)
        score=0
        for split,n in [('train',42),('val',9),('test',9)]:
            ix=[i for i,s in enumerate(choices) if s==split]
            for vals,target in [(Counter(combos[i//4][0] for i in ix),n/3),(Counter(combos[i//4][1] for i in ix),n/5),(Counter(i%3 for i in ix),n/3)]:
                score+=sum((v-target)**2 for v in vals.values())+100*((3 if target==n/3 else 5)-len(vals))
            flat=sum(i%4<2 for i in ix); w05=sum(i%4==2 for i in ix); w1=n-flat-w05
            score+=2*((flat-n/2)**2+(w05-n/4)**2+(w1-n/4)**2)
        if score<best_score: best_score=score; best=choices
    groups=[]
    for k,(joint,shape) in enumerate(combos):
        # 3 combos have both holdouts; 6 val-only; 6 test-only.
        splits=best[k*4:k*4+4]
        for j,split in enumerate(splits):
            i=len(groups); geom_seed=1000000+seed*100+i
            variable=joint!='han-chong' and j%2==1
            g=dict(group_id=f'GD4_{seed}_G{i+1:03d}',planned_split=split,shape=shape,joint_type=joint,
                   light=LIGHTS[i%3],variable_gap=variable,gap_mode='not_applicable' if joint=='han-chong' else 'variable' if variable else 'fixed',
                   warp_mm=0.0 if j<2 else (0.5 if j==2 else 1.0),geometry_seed=geom_seed,
                   effect_seed=geom_seed+90000000, lateral_bias_mm=float(rng.uniform(-12,12)),frames=[])
            g['geometry_sha256']=hash_geometry(group_seam(g)); groups.append(g)
    # 4 complete 20-frame groups for sequence mode (sample indices across GD3's 45-frame sequence).
    seq=[]
    for split,n in [('train',2),('val',1),('test',1)]:
        pool=[g for g in groups if g['planned_split']==split]; rng.shuffle(pool)
        seq.extend(g['group_id'] for g in pool[:n])
    # cycle each profile across groups; shuffled group order, stable and exact count.
    base=list(c for c in CASES if c!='chuoi'); rng.shuffle(base); regular=base*80
    offset=0
    order=list(groups); rng.shuffle(order)
    for g in order:
        if g['group_id'] in seq:
            items=[('chuoi',int(i)) for i in np.rint(np.linspace(0,44,20)).astype(int)]
        else:
            items=[(c,i) for i,c in enumerate(regular[offset:offset+20])]; offset+=20
        for i,(case,ef) in enumerate(items):
            g['frames'].append(dict(sample_id=f"{g['group_id']}_F{i:02d}",frame=i,effect=case,effect_frame=ef,
                                    lateral_offset_mm=float(g['lateral_bias_mm']+12*np.sin(2*np.pi*i/19+g['geometry_seed']%7)),
                                    target_x_m=float(-.09+.18*i/19)))
    validate_plan(groups)
    return groups

def validate_plan(gs):
    require(len(gs)==60 and len({g['group_id'] for g in gs})==60,'Need 60 unique groups')
    require(len({g['geometry_sha256'] for g in gs})==60,'Repeated exact geometry')
    require(Counter(g['planned_split'] for g in gs)=={'train':42,'val':9,'test':9},'Wrong group split')
    require(Counter((g['joint_type'],g['shape']) for g in gs)=={k:4 for k in itertools.product(JOINTS,SHAPES)},'Wrong combination balance')
    require(Counter(g['light'] for g in gs)=={k:20 for k in LIGHTS},'Wrong light balance')
    require(Counter(g['gap_mode'] for g in gs)=={'fixed':20,'variable':20,'not_applicable':20},'Wrong gap balance')
    require(Counter(g['warp_mm'] for g in gs)=={0.:30,.5:15,1.:15},'Wrong warp balance')
    require(all({g['joint_type'] for g in gs if g['planned_split']==s}==set(JOINTS) and {g['shape'] for g in gs if g['planned_split']==s}==set(SHAPES) for s in SPLITS),'Split missing shape/joint coverage')
    require(all(len(g['frames'])==20 and hash_geometry(group_seam(g))==g['geometry_sha256'] for g in gs),'Wrong geometry/frames')
    fs=[f for g in gs for f in g['frames']]; require(len(fs)==N and len({f['sample_id'] for f in fs})==N,'Wrong sample count')
    require(Counter(f['effect'] for f in fs)=={c:80 for c in CASES},'Wrong mode distribution')

def local_evidence(name):
    original = Path(name)
    tail = original.as_posix().partition('/AR1_CORE/')[2]
    local = Path(__file__).resolve().parent / tail
    return local if tail and local.is_file() else original

def old_inputs(manifest,render_report,simulation_only=False,visual_review=False):
    if not manifest or not render_report: raise Blocked('Need actual --gd3-manifest and --render-report')
    manifest=Path(manifest).resolve(); render_report=Path(render_report).resolve()
    if not manifest.is_file() or not render_report.is_file() or not (manifest.parent/'summary.json').is_file(): raise Blocked('Missing GD3 evidence')
    s=load(manifest.parent/'summary.json'); r=load(render_report)
    if not (r.get('status')=='PASS' and all(r.get('checks',{}).get(k,{}).get('status')=='PASS' for k in ('geometry','effects','demo'))): raise Blocked('GD3.1 actual render PASS required')
    if simulation_only:
        # This is permission to generate new synthetic data, NOT approval of old labels.
        if not visual_review: raise Blocked('Review GD3.1 render artifacts first; pass --visual-review-pass only after actual review')
        if not (s.get('status')=='PASS' and s.get('gd2_gate') is True):
            raise Blocked('Simulation-only requires technical GD3.3 PASS and actual GD2 PASS')
        from tich_hop_du_lieu_gd3_3 import legacy_gate
        recorded=s.get('evidence_sha256',{})
        paths={Path(k).name:(local_evidence(k),v) for k,v in recorded.items()}
        names=('kiem_tra_mujoco.json','kiem_tra_render.json','legacy_quarantine_view.csv','legacy_frame_checks.csv')
        require(all(n in paths and paths[n][0].is_file() and sha(paths[n][0])==paths[n][1] for n in names),'GD2 evidence missing or changed')
        parents={paths[n][0].resolve().parent for n in names}
        require(len(parents)==1 and legacy_gate(next(iter(parents))),'Actual GD2 evidence not PASS')
    elif not (s.get('status')=='PASS' and s.get('gd31_gate') is True and s.get('gd2_gate') is True and s.get('training_gate')=='READY_FOR_OFFLINE_DATA_ONLY'):
        raise Blocked('GD3.3 must be approved, not HOLD; finish reviews first or explicitly select simulation-only')
    if s.get('reference_mode')=='BUNDLED_V5_ONLY':
        require(simulation_only and s.get('v5_rows')==600 and s.get('v3_rows')==0 and s.get('v3_matching_v5')==0 and s.get('public_unique')==600 and s.get('training_gate')=='HOLD','Bundled reference requires simulation-only scope and no old-data approval')
        require(all(s.get(k)==0 for k in ('public_active','training_approved','evaluation_approved','mm_approved')),'Bundled reference must not approve old data')
    else:
        require(s.get('v3_matching_v5')==600 and s.get('v3_rows')==600 and s.get('v5_rows')==600,'GD3.3 source counts')
    require(all(s.get(k)==0 for k in ('active_exact_duplicates','active_cross_split_near_pairs','active_group_leaks')),'GD3.3 leakage flags')
    require(s.get('manifest_sha256')==sha(manifest),'GD3.3 manifest hash mismatch')
    if not simulation_only: require(sha(render_report) in s.get('evidence_sha256',{}).values(),'Render evidence differs from GD3.3')
    rows=read_csv(manifest); require(len(rows)==s.get('manifest_rows') and len({x['sample_id'] for x in rows})==len(rows),'Old manifest count/ID')
    require(Counter(x['source_type'] for x in rows)=={'PUBLIC_IMAGE':s.get('public_unique'),'SIMULATION_LEGACY':144},'Old source count')
    old=[]
    for x in rows:
        p=local_evidence(x['image_path']); im,raw,pix,ph,_=fingerprint(p)
        require(raw==x['sha256_file'] and pix==x['pixel_sha256'] and ph==int(x['phash'],16),'Old image changed: '+str(p))
        old.append(dict(sample_id=x['sample_id'],pixel_sha256=pix,phash=f'{ph:016x}',split=x['split'],group_id=x['group_id']))
    evidence=dict(manifest=str(manifest),manifest_sha256=sha(manifest),summary_sha256=sha(manifest.parent/'summary.json'),render_report=str(render_report),render_sha256=sha(render_report))
    if simulation_only: evidence.update(scope='GD4_SIMULATION_ONLY',gd3_training_gate=s.get('training_gate'),old_data_training_approved=False,gd31_visual_review_declared=True,legacy_gate_code_sha256=sha(Path(__file__).resolve().parent/'tich_hop_du_lieu_gd3_3.py'))
    if s.get('reference_mode')=='BUNDLED_V5_ONLY':
        require(all(x.get('use_for_training')=='0' and x.get('use_for_evaluation')=='0' and x.get('use_for_mm')=='0' for x in rows),'Old data must remain reference only')
        evidence['reference_mode']='BUNDLED_V5_ONLY'
    return old,evidence

def path_in(out,rel):
    p=(out/rel).resolve(); require(p.is_relative_to(out.resolve()),'Invalid output path'); return p

def image_save(p,arr): Image.fromarray(arr).save(p)
def band_mask(cam,seam,support,hidden):
    # Target band, NOT a physical gap segmentation mask. No labels where hidden.
    uv=cam.world_to_pixel(np.column_stack((seam.x,seam.y,seam.z)))
    im=Image.new('L',(W,H)); ImageDraw.Draw(im).line([tuple(map(float,p)) for p in uv],fill=255,width=5)
    band=np.asarray(im)>0
    ignore=hidden | (band & ~support)
    return (band & ~ignore).astype(np.uint8)*255,ignore.astype(np.uint8)*255

def target_label(cam,seam,tcp,support,hidden):
    look=(cam.optical_target(PLANE)[0]-tcp[0])*1000
    require(abs(look-70)<.01,'Optical lookahead mismatch')
    require(np.allclose((cam.origin-tcp)*1000,[70,0,90],atol=.01,rtol=0),'Camera offset mismatch')
    p=seam.point(cam.optical_target(PLANE)[0]); require(p is not None,'Target outside seam')
    uv=cam.world_to_pixel(p,require_inside=True); u,v=map(int,np.rint(uv)); off=float((p[1]-tcp[1])*1000)
    err=float(cam.offset_y_mm(uv,tcp,PLANE)-off)
    if not seam.warp_mm: require(abs(err)<1e-6,'Flat projection error')
    status='MISSING' if hidden.all() else 'EFFECT_OCCLUDED' if hidden[v,u] else 'GEOMETRY_OCCLUDED' if not support[v,u] else 'GEOMETRICALLY_VISIBLE'
    visible=status=='GEOMETRICALLY_VISIBLE'
    return dict(geometry_target_xyz_m=p.tolist(),geometry_target_uv_px=uv.tolist(),geometry_offset_y_mm=off,
                u_gt_px=float(uv[0]) if visible else None,v_gt_px=float(uv[1]) if visible else None,
                offset_y_mm=off if visible and not seam.warp_mm else None,plane_error_mm=err,lookahead_mm=float(look),visibility=status)

def render_group(root,out,g):
    import mujoco
    model,seam=build_scene(g['shape'],g['joint_type'],g['geometry_seed'],g['light'],g['variable_gap'],g['warp_mm'],root)
    require(hash_geometry(seam)==g['geometry_sha256'],'Compiled scene geometry mismatch')
    for name,maxq in [('x_slide',.4),('y_slide',.3),('z_slide',.25)]:
        require(np.allclose(model.jnt_range[model.joint(name).id],[0,maxq],atol=1e-10,rtol=0),'Joint limits changed')
    require(model.nq==3 and model.nv==3 and model.nu==3,'Expected 3 axes')
    d=mujoco.MjData(model); ids=[model.geom(k).id for k in ('plate_left','plate_right','backing')]
    rows=[]
    with mujoco.Renderer(model,H,W) as renderer:
        for f in g['frames']:
            sid=f['sample_id']; x=f['target_x_m']; p=seam.point(x)
            q=np.array([x+.13,.15+p[1]+f['lateral_offset_mm']/1000,.225])
            require(np.all(q>=0) and np.all(q<= [.4,.3,.25]),'Pose outside travel')
            d.qpos[:]=q; d.qvel[:]=0; d.ctrl[:]=q; mujoco.mj_forward(model,d)
            tcp=d.site('torch_tcp').xpos.copy(); cam=CameraGeometry.from_mujoco(model,d,W,H)
            require(np.allclose(tcp,[q[0]-.2,q[1]-.15,.4-q[2]],atol=1e-8,rtol=0),'TCP FK mismatch')
            t=time.perf_counter(); renderer.update_scene(d,camera='seam_camera'); clean=renderer.render().copy(); mid=time.perf_counter()
            noisy,hidden,meta=apply_effect(clean,f['effect'],f['effect_frame'],g['effect_seed'],.1); end=time.perf_counter()
            require(clean.shape==(H,W,3) and clean.dtype==np.uint8 and np.ptp(clean)>12,'Invalid raw render')
            require(noisy.shape==clean.shape and noisy.dtype==np.uint8 and hidden.shape==(H,W) and hidden.dtype==bool,'Invalid effect')
            renderer.enable_segmentation_rendering()
            try: renderer.update_scene(d,camera='seam_camera'); seg=renderer.render().copy()
            finally: renderer.disable_segmentation_rendering()
            gs=np.where(seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM),seg[:,:,0],-1)
            require(all(np.any(gs==k) for k in ids[:2]),'Missing rendered plate')
            support=np.isin(gs,ids)
            ref=target_label(cam,seam,tcp,support,hidden); mask,ignore=band_mask(cam,seam,support,hidden)
            require(not meta['frame_missing'] or (not noisy.any() and hidden.all() and not mask.any()),'Bad missing frame')
            row=dict.fromkeys(FIELDS,''); row.update({k:g[k] for k in ('group_id','planned_split','shape','joint_type','light','variable_gap','gap_mode','warp_mm','geometry_seed','geometry_sha256')})
            row.update({k:f[k] for k in ('sample_id','frame','effect','effect_frame','lateral_offset_mm')}); row.update(source_type='SIMULATION_GD4',source='MUJOCO',split='excluded',active_effect=meta['case'],arc_effect=int(meta['arc_effect']),frame_missing=int(meta['frame_missing']),hidden_fraction=meta['hidden_fraction'],calibration_id='GD2_GD3_70MM_PLANAR' if not seam.warp_mm else 'GD3_NONPLANAR_RESEARCH_ONLY',render_ms=(mid-t)*1000,effect_ms=(end-mid)*1000,render_effect_ms=(end-t)*1000,use_for_training=0,candidate_for_center=0,candidate_for_mm=0)
            row.update({k:ref[k] for k in ('visibility','u_gt_px','v_gt_px','geometry_offset_y_mm','offset_y_mm','plane_error_mm','lookahead_mm')})
            for field,folder,arr in [('image_path','images',noisy),('clean_path','clean',clean),('mask_path','centerline_masks',mask),('ignore_path','ignore_masks',ignore),('geometry_support_path','geometry_support',support.astype(np.uint8)*255)]:
                rel=f'{folder}/{sid}.png'; image_save(out/rel,arr); row[field]=rel
            label=dict(schema='AR1_GD4_V1',sample_id=sid,group_id=g['group_id'],geometry_sha256=g['geometry_sha256'],mask_semantics='CENTERLINE_BAND_5PX_NOT_GAP_MASK',width=W,height=H,pose_q_m=q.tolist(),tcp_xyz_m=tcp.tolist(),camera=dict(origin_m=cam.origin.tolist(),rotation=cam.rotation.tolist(),fx=cam.fx,fy=cam.fy),geometry=ref,effect=meta,planned_split=g['planned_split'],command_allowed=False)
            row['label_path']=f'labels/{sid}.json'; save(out/row['label_path'],label)
            rows.append(row)
    return rows

def inspect_sample(out,g,f,row,check_hashes):
    require(all(str(row[k])==str(g[k]) for k in ('group_id','planned_split','shape','joint_type','light','variable_gap','gap_mode','warp_mm','geometry_seed','geometry_sha256')),'Group metadata mismatch')
    require(all(str(row[k])==str(f[k]) for k in ('sample_id','frame','effect','effect_frame','lateral_offset_mm')),'Frame metadata mismatch')
    def verify_hash(k,p,v):
        if check_hashes: require(row[k]==v,'Changed '+k+': '+str(p))
        row[k]=v
    for key,prefix in [('image_path',''),('clean_path','clean_')]:
        p=path_in(out,row[key]);
        with Image.open(p) as original: require(original.mode=='RGB','Expected RGB PNG')
        im,raw,pixel,ph,std=fingerprint(p)
        require(im.size==(W,H),'Wrong RGB dimensions'); verify_hash(prefix+'sha256_file',p,raw); verify_hash(prefix+'pixel_sha256',p,pixel); verify_hash(prefix+'phash',p,f'{ph:016x}')
        if prefix: clean=np.asarray(im); require(np.ptp(clean)>12,'Empty clean')
        else: noisy=np.asarray(im)
    for field,key in [('mask_path','mask_sha256'),('ignore_path','ignore_sha256'),('geometry_support_path','geometry_support_sha256')]:
        p=path_in(out,row[field]); verify_hash(key,p,sha(p))
        with Image.open(p) as im: a=np.asarray(im.copy())
        require(a.shape==(H,W) and np.isin(a,[0,255]).all(),'Invalid binary mask')
        if field=='mask_path': mask=a
        elif field=='ignore_path': ignore=a
        else: support=a>0
    p=path_in(out,row['label_path']); verify_hash('label_sha256',p,sha(p)); d=load(p)
    require(d['sample_id']==f['sample_id'] and d['group_id']==g['group_id'] and d['planned_split']==g['planned_split'] and d['geometry_sha256']==g['geometry_sha256'] and d['command_allowed'] is False,'Invalid label identity')
    require(d['schema']=='AR1_GD4_V1' and (d['width'],d['height'])==(W,H) and d['mask_semantics']=='CENTERLINE_BAND_5PX_NOT_GAP_MASK','Mask semantics/dimensions changed')
    c=d['camera']; cam=CameraGeometry(W,H,c['fx'],c['fy'],c['origin_m'],c['rotation']); tcp=np.asarray(d['tcp_xyz_m']); q=np.asarray(d['pose_q_m'])
    seam=group_seam(g); expected=np.array([f['target_x_m']+.13,.15+seam.point(f['target_x_m'])[1]+f['lateral_offset_mm']/1000,.225])
    require(np.allclose(q,expected,atol=1e-10,rtol=0) and np.all(q>=0) and np.all(q<=[.4,.3,.25]),'Wrong pose')
    require(np.allclose(tcp,[q[0]-.2,q[1]-.15,.4-q[2]],atol=1e-8,rtol=0),'TCP mismatch')
    # Match accepted GD2 camera intrinsics and orientation.
    nominal=CameraGeometry.from_fovy(W,H,50,tcp+[.07,0,.09],np.array([[0,1,0],[-1,0,0],[0,0,1]]))
    require(np.allclose(cam.rotation,nominal.rotation,atol=1e-8,rtol=0) and np.allclose([cam.fx,cam.fy],[nominal.fx,nominal.fy],atol=1e-8,rtol=0),'Camera orientation/intrinsics changed')
    rgb,hidden,meta=apply_effect(clean,f['effect'],f['effect_frame'],g['effect_seed'],.1)
    require(np.array_equal(rgb,noisy) and meta==d['effect'],'Effect replay mismatch')
    m,ig=band_mask(cam,seam,support,hidden); require(np.array_equal(m,mask) and np.array_equal(ig,ignore),'Mask replay mismatch')
    ref=target_label(cam,seam,tcp,support,hidden)
    for k,v in ref.items():
        w=d['geometry'][k]
        require((v==w) if isinstance(v,str) or v is None else np.allclose(v,w,atol=1e-8,rtol=0),'Label mismatch '+k)
        if k in row:
            actual=row[k]
            require((actual in ('',None)) if v is None else actual==v if isinstance(v,str) else math.isclose(float(actual),float(v),abs_tol=1e-8,rel_tol=0),'Manifest mismatch '+k)
    require(row['active_effect']==meta['case'] and int(row['frame_missing'])==int(meta['frame_missing']) and int(row['arc_effect'])==int(meta['arc_effect']),'Effect metadata mismatch')
    require(math.isclose(float(row['hidden_fraction']),meta['hidden_fraction'],abs_tol=1e-10),'Hidden fraction mismatch')
    require(row['calibration_id']==('GD2_GD3_70MM_PLANAR' if not seam.warp_mm else 'GD3_NONPLANAR_RESEARCH_ONLY'),'Calibration ID mismatch')
    ts=[float(row[k]) for k in ('render_ms','effect_ms','render_effect_ms')]; require(all(math.isfinite(t) and t>=0 for t in ts) and ts[-1]>0 and abs(ts[0]+ts[1]-ts[2])<1e-5,'Invalid time measurement')
    if meta['frame_missing']: require(hidden.all() and not noisy.any() and not mask.any(),'Missing frame malformed')
    eligible=ref['visibility']=='GEOMETRICALLY_VISIBLE' and bool(mask.any()) and np.ptp(noisy)>12
    return eligible, eligible and not seam.warp_mm

def hashes(row): return [(row['pixel_sha256'],int(row['phash'],16)),(row.get('clean_pixel_sha256',row['pixel_sha256']),int(row.get('clean_phash',row['phash']),16))]
def relation(a,b,near):
    for ap,ah in a:
        for bp,bh in b:
            if ap==bp: return 'EXACT_PIXELS'
            if near and (ah^bh).bit_count()<=DIST: return 'NEAR_PHASH'
    return ''

def filter_rows(rows,old,eligibility):
    pairs=[]; accepted=[]; oldh=[(r['sample_id'],hashes(r)) for r in old]
    for r in sorted(rows,key=lambda r:({'test':0,'val':1,'train':2}[r['planned_split']],r['sample_id'])):
        sid=r['sample_id']; eligible,mm=eligibility[sid]; r.update(split='excluded',candidate_for_center=0,candidate_for_mm=0,use_for_training=0,reason='')
        if not eligible:
            r['reason']='UNOBSERVABLE_OR_UNINFORMATIVE'; continue
        h=hashes(r); hit=None
        for oid,oh in oldh:
            rel=relation(h,oh,True)
            if rel: hit=(oid,rel,'OLD_DATA_MATCH'); break
        if not hit:
            for a,ah in accepted:
                rel=relation(h,ah,a['split']!=r['planned_split'])
                if rel: hit=(a['sample_id'],rel,'NEW_EXACT_OR_CROSS_SPLIT_MATCH'); break
        if hit:
            r['reason']=hit[2]; pairs.append(dict(sample_id=sid,other_id=hit[0],type=hit[1],reason=hit[2])); continue
        r.update(split=r['planned_split'],candidate_for_center=1,candidate_for_mm=int(mm),reason='CANDIDATE_PENDING_VISUAL_REVIEW_AND_TRAINING_ADAPTER')
        accepted.append((r,h))
    # Independently check final admitted candidate set.
    gm=defaultdict(set)
    for r,h in accepted: gm[r['group_id']].add(r['split'])
    require(all(len(s)==1 for s in gm.values()),'Group leakage')
    for (a,ah),(b,bh) in itertools.combinations(accepted,2): require(not relation(ah,bh,a['split']!=b['split']),'Active duplicate leakage')
    return pairs

def contact_sheet(out,rows):
    canvas=Image.new('RGB',(W*3,(H+26)*5),'white'); draw=ImageDraw.Draw(canvas)
    for i,case in enumerate(CASES):
        r=next(x for x in rows if x['effect']==case); x=i%3*W; y=i//3*(H+26)
        with Image.open(out/r['image_path']) as im: canvas.paste(im,(x,y+26))
        draw.text((x+3,y+3),case+' / '+r['active_effect'],fill='black')
    canvas.save(out/'all_profiles.png')

def audit(out,groups,rows,old,verify):
    validate_plan(groups); require(len(rows)==N and len({r['sample_id'] for r in rows})==N,'Manifest rows/IDs')
    for key,folder in [('image_path','images'),('clean_path','clean'),('mask_path','centerline_masks'),('ignore_path','ignore_masks'),('geometry_support_path','geometry_support'),('label_path','labels')]:
        expected={f"{folder}/{r['sample_id']}.{'json' if key=='label_path' else 'png'}" for r in rows}
        require({r[key] for r in rows}==expected and {p.relative_to(out).as_posix() for p in (out/folder).iterdir() if p.is_file()}==expected,'File count/path mismatch '+folder)
    lookup={r['sample_id']:r for r in rows}; elig={}; previous={r['sample_id']:(r['split'],str(r['candidate_for_center']),str(r['candidate_for_mm']),str(r['use_for_training']),r['reason']) for r in rows}
    for g in groups:
        for f in g['frames']:
            r=lookup[f['sample_id']]; elig[f['sample_id']]=inspect_sample(out,g,f,r,verify)
    pairs=filter_rows(rows,old,elig)
    if verify:
        require(all(previous[r['sample_id']]==(r['split'],str(r['candidate_for_center']),str(r['candidate_for_mm']),str(r['use_for_training']),r['reason']) for r in rows),'Manifest split/approval edited')
    active=[r for r in rows if r['split'] in SPLITS]; counts=Counter(r['split'] for r in active); mm=Counter(r['split'] for r in active if r['candidate_for_mm']); group_counts={s:len({r['group_id'] for r in active if r['split']==s}) for s in SPLITS}
    mm_groups={s:len({r['group_id'] for r in active if r['split']==s and r['candidate_for_mm']}) for s in SPLITS}
    candidate_coverage={s:dict(Counter(r['active_effect'] for r in active if r['split']==s)) for s in SPLITS}
    times=np.asarray([float(r['render_effect_ms']) for r in rows]); render=np.asarray([float(r['render_ms']) for r in rows]); eff=np.asarray([float(r['effect_ms']) for r in rows]); usable=all(counts[s]>0 and mm[s]>0 for s in SPLITS)
    return dict(status='PASS' if usable else 'FAIL',scope='GD4 synthetic dataset audit; not physical experiment or AI/control validation',frames=len(rows),planned_split_counts=dict(Counter(r['planned_split'] for r in rows)),planned_mode_counts=dict(Counter(r['effect'] for r in rows)),active_effect_counts=dict(Counter(r['active_effect'] for r in rows)),joint_counts=dict(Counter(r['joint_type'] for r in rows)),shape_counts=dict(Counter(r['shape'] for r in rows)),gap_counts=dict(Counter(r['gap_mode'] for r in rows)),warp_counts=dict(Counter(str(r['warp_mm']) for r in rows)),light_counts=dict(Counter(r['light'] for r in rows)),missing_frames=sum(int(r['frame_missing']) for r in rows),visibility_counts=dict(Counter(r['visibility'] for r in rows)),unique_noisy_pixels=len({r['pixel_sha256'] for r in rows}),candidate_split_counts=dict(counts),candidate_mm_counts=dict(mm),candidate_group_counts=group_counts,candidate_mm_group_counts=mm_groups,candidate_effect_counts_by_split=candidate_coverage,pretrain_mm_coverage_ok=all(mm[s]>=10 and mm_groups[s]>=3 for s in SPLITS),excluded_reasons=dict(Counter(r['reason'] for r in rows if r['split']=='excluded')),duplicate_rejections=len(pairs),active_exact_duplicates=0,active_cross_split_near_pairs=0,active_group_leaks=0,mean_render_ms=float(render.mean()),mean_effect_ms=float(eff.mean()),mean_render_effect_ms=float(times.mean()),p95_render_effect_ms=float(np.percentile(times,95)),max_render_effect_ms=float(times.max()),over_100ms=int((times>100).sum()),render_effect_fps=float(1000/times.mean()),training_gate='HOLD',training_approved=0,reason='Visual review + compatible label adapter required' if usable else 'At least one split lacks eligible flat visible mm samples after deduplication',limitations=['1200 generated records, not 1200 unique usable training images','Sequence mode: 20 sampled indices from 45-frame GD3 sequence; not real-time paced','Noisy and clean images screened against all old manifest rows and admitted new rows; pHash is not proof of physical independence','Centerline band mask is not physical gap mask; lap target is upper edge','Warp geometry mm is diagnostic only; flat mm null when warped or unobservable','Timing excludes segmentation, disk I/O, AI and control']),pairs

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--project',type=Path,default=Path(__file__).resolve().parent); p.add_argument('--mode',choices=('plan','generate','verify'),default='generate'); p.add_argument('--out',type=Path); p.add_argument('--gd3-manifest',type=Path); p.add_argument('--render-report',type=Path); p.add_argument('--seed',type=int,default=42); p.add_argument('--simulation-only',action='store_true',help='GD3.3 data used only for duplicate screening, never training approval'); p.add_argument('--visual-review-pass',action='store_true',help='Operator confirms actual GD3.1 visual review'); a=p.parse_args()
    root=a.project.resolve(); require(0<=a.seed<=1000000,'seed range'); out=(root/(a.out or Path('ket_qua_gd4_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')))).resolve()
    if a.mode=='verify' and (a.out is None or not out.is_dir()): p.error('verify requires existing --out')
    if a.mode!='verify': out.mkdir(parents=True,exist_ok=False)
    report=dict(status='BLOCKED',training_gate='HOLD',training_approved=0)
    try:
        if a.mode=='plan':
            gs=make_plan(a.seed); save(out/'plan.json',gs); report.update(status='PLAN_PASS',groups=60,frames=N,mode_counts={c:80 for c in CASES},note='No MuJoCo render executed')
        elif a.mode=='generate':
            old,evidence=old_inputs(a.gd3_manifest,a.render_report,a.simulation_only,a.visual_review_pass); gs=make_plan(a.seed); save(out/'plan.json',gs)
            import mujoco
            context=dict(seed=a.seed,project=str(root),mujoco_version=mujoco.__version__,modules_sha256={n:sha(root/n) for n in MODULES},evidence=evidence,plan_sha256=sha(out/'plan.json'))
            save(out/'context.json',context)
            for folder in ('images','clean','centerline_masks','ignore_masks','geometry_support','labels'): (out/folder).mkdir()
            rows=[]
            for i,g in enumerate(gs):
                rows.extend(render_group(root,out,g)); print(f'RENDER {i+1}/60: {g["group_id"]} | {len(rows)}/1200',flush=True)
                write_csv(out/'manifest_partial.csv',rows)
            report,pairs=audit(out,gs,rows,old,False); write_csv(out/'manifest_gd4.csv',rows)
            write_csv(out/'duplicate_rejections.csv',pairs,['sample_id','other_id','type','reason'])
            for split in SPLITS: write_csv(out/(split+'_candidates.csv'),[r for r in rows if r['split']==split])
            write_csv(out/'quarantine.csv',[r for r in rows if r['split']=='excluded']); contact_sheet(out,rows)
            report.update(manifest_sha256=sha(out/'manifest_gd4.csv'),plan_sha256=sha(out/'plan.json'),context_sha256=sha(out/'context.json'))
        else:
            context=load(out/'context.json'); e=context['evidence']; old,actual=old_inputs(local_evidence(e['manifest']),local_evidence(e['render_report']),e.get('scope')=='GD4_SIMULATION_ONLY',e.get('gd31_visual_review_declared') is True)
            actual.update(manifest=e['manifest'],render_report=e['render_report'])
            require(e==actual,'Prior evidence changed'); require(context['modules_sha256']=={n:sha(root/n) for n in MODULES},'Project code changed'); require(context['plan_sha256']==sha(out/'plan.json'),'Plan changed')
            gs=load(out/'plan.json'); require(gs==make_plan(context['seed']),'Plan not reproducible'); previous=load(out/'summary.json'); require(previous['manifest_sha256']==sha(out/'manifest_gd4.csv') and previous['context_sha256']==sha(out/'context.json'),'Manifest/context changed')
            rows=read_csv(out/'manifest_gd4.csv'); report,pairs=audit(out,gs,rows,old,True)
            for split in SPLITS:
                require(read_csv(out/(split+'_candidates.csv'))==[{k:str(r[k]) for k in FIELDS} for r in rows if r['split']==split],'Candidate list mismatch')
            report.update(manifest_sha256=sha(out/'manifest_gd4.csv'),plan_sha256=sha(out/'plan.json'),context_sha256=sha(out/'context.json'))
    except (Blocked,ModuleNotFoundError,FileNotFoundError) as e: report.update(status='BLOCKED',error=str(e),traceback=traceback.format_exc())
    except Exception as e: report.update(status='FAIL',error=str(e),traceback=traceback.format_exc())
    if a.mode!='plan' and 'context' in locals() and context.get('evidence',{}).get('scope')=='GD4_SIMULATION_ONLY':
        report.update(data_scope='GD4_SIMULATION_ONLY',old_data_training_approved=False,gd3_training_gate=context['evidence']['gd3_training_gate'])
    save(out/('kiem_tra_gd4.json' if a.mode=='verify' else 'summary.json'),report); print(json.dumps(report,ensure_ascii=False,indent=2)); print('RESULT:',report['status'],'OUTPUT:',out)
    return 0 if report['status'] in ('PASS','PLAN_PASS') else 1

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8',errors='backslashreplace')
    raise SystemExit(main())
