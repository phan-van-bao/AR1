"""AR1 GD2 acceptance tests. Run on a COPY of V6 patched with GD2. No input writes."""
import argparse, csv, hashlib, itertools, json, re, sys, traceback
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from PIL import Image, ImageDraw
from scipy.fft import dctn

W,H=240,180
PLANE=.17
TRAVEL=np.array([.4,.3,.25])
AXES=np.diag([1.,1.,-1.])
JOINTS=['x_slide','y_slide','z_slide']
ACTS=['x_position','y_position','z_position']

class Blocked(Exception): pass

def check(condition,message):
    if not condition: raise ValueError(message)

def close(a,b,tol=1e-8):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0)

def readcsv(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def writecsv(p,rows,fields):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def save(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def item(report,name,criterion,fn):
    try:
        details=fn() or {}; status=details.pop('_status','PASS')
    except (ImportError,ModuleNotFoundError,Blocked) as e:
        status='BLOCKED'; details={'reason':str(e)}
    except Exception as e:
        status='FAIL'; details={'reason':str(e),'traceback':traceback.format_exc(limit=5)}
    report['checks'][name]={'status':status,'criterion':criterion,'details':details}
    print(f'{name}: {status}',flush=True)

def finish(report,p):
    states=[x['status'] for x in report['checks'].values()]
    report['status']='FAIL' if 'FAIL' in states else 'BLOCKED' if 'BLOCKED' in states else 'PASS'
    report['warnings']=sum(x=='WARN' for x in states)
    save(p,report)
    return report['status']

def mj():
    import mujoco
    return mujoco

def pose(m,d,q):
    d.qpos[:]=q; d.qvel[:]=0; mj().mj_forward(m,d)
    return d.site('torch_tcp').xpos.copy()

def geometry(m,d):
    from hieu_chuan import CameraGeometry
    return CameraGeometry.from_mujoco(m,d,W,H)

def static(root):
    from kiem_tra_gd2 import static_checks
    result=static_checks(root/'cartesian.xml')
    check(result['independent_formula_max_mm']<=1e-6,'Analytic error')
    return result

def model_checks(root):
    mu=mj(); m=mu.MjModel.from_xml_path(str(root/'cartesian.xml')); d=mu.MjData(m)
    check(m.nq==m.nv==m.nu==3,'Expected 3 DOF and actuators')
    check(abs(m.opt.timestep-.001)<1e-12,'Unexpected physics timestep')
    ids=[m.joint(n).id for n in JOINTS]; acts=[m.actuator(n).id for n in ACTS]
    close(m.jnt_qposadr[ids],[0,1,2]); close(m.jnt_dofadr[ids],[0,1,2]); close(acts,[0,1,2])
    ranges=[]; forces=[]
    for i,(j,a) in enumerate(zip(ids,acts)):
        check(m.jnt_type[j]==mu.mjtJoint.mjJNT_SLIDE and bool(m.jnt_limited[j]),'Joint type/limit')
        close(m.jnt_axis[j],AXES[i]); close(m.jnt_range[j],[0,TRAVEL[i]])
        check(bool(m.actuator_ctrllimited[a]) and bool(m.actuator_forcelimited[a]),'Actuator limits absent')
        check(m.actuator_trntype[a]==mu.mjtTrn.mjTRN_JOINT and m.actuator_trnid[a,0]==j,'Wrong transmission')
        close(m.actuator_ctrlrange[a],[0,TRAVEL[i]])
        check(m.actuator_forcerange[a,0]<0<m.actuator_forcerange[a,1],'Invalid force range')
        check(m.actuator_gainprm[a,0]>0 and m.actuator_biasprm[a,1]<0,'Not position actuator')
        ranges.append(m.actuator_ctrlrange[a].tolist()); forces.append(m.actuator_forcerange[a].tolist())
    ram=m.body('z_ram').id; tcp=m.site('torch_tcp').id; cam=m.camera('seam_camera').id
    check(m.site_bodyid[tcp]==ram and m.cam_bodyid[cam]==ram,'TCP/camera not on same ram')
    for n in ['torch_nozzle','torch_neck','welding_wire','camera_lens']:
        check(m.geom_bodyid[m.geom(n).id]==ram,f'{n} not mounted on ram')
    m.light('workshop_light'); m.site('camera_optical_center')
    p0=pose(m,d,[0,0,0]); close(p0,[-.2,-.15,.4]); measured=[]
    for i in range(3):
        q=np.zeros(3); q[i]=TRAVEL[i]; delta=pose(m,d,q)-p0
        close(delta,TRAVEL[i]*AXES[i],1e-5); measured.append(float(np.linalg.norm(delta)*1000))
    checks=[]
    for q in itertools.product([.04,.20,.36],[.03,.15,.27],[.10,.20,.228]):
        p=pose(m,d,q); c=geometry(m,d); close(c.origin-p,[.07,0,.09]); close(c.rotation[:,2],[0,0,1])
        close(c.optical_target(PLANE)[:2]-p[:2],[.07,0]); close(d.site('camera_optical_center').xpos,c.origin)
        nozzle=d.geom('torch_nozzle'); close(nozzle.xmat.reshape(3,3)[:,2],[0,0,1]); check(nozzle.xpos[2]>p[2],'TCP not below nozzle')
        checks.append(q)
    mu.mj_resetDataKeyframe(m,d,m.key('weld_start').id); mu.mj_forward(m,d)
    close(d.site('torch_tcp').xpos[2]-PLANE,.002)
    return {'mujoco_version':mu.__version__,'travel_mm':measured,'poses_checked':len(checks),'ctrl_ranges_m':ranges,'force_ranges_N':forces,'camera_offset_mm':[70,0,90],'weld_start_clearance_mm':2}

def scene_checks():
    from mo_phong import build,W as width,H as height,PLANE as plane
    check((width,height)==(W,H) and abs(plane-PLANE)<1e-12,'Inconsistent camera config')
    mu=mj(); results=[]
    for shape in ['thang','song']:
        m,x,y=build(shape); d=mu.MjData(m)
        for n in ['plate_left','plate_right','backing']: m.geom(n)
        m.light('workshop_light'); check(len(x)==len(y) and np.all(np.diff(x)>0),'Invalid path')
        p=pose(m,d,[.145,.15,.228]); c=geometry(m,d); close(c.optical_target(PLANE)[:2]-p[:2],[.07,0])
        for name in ('plate_left','plate_right'):
            gid=m.geom(name).id; mid=int(m.geom_dataid[gid]); start=int(m.mesh_vertadr[mid]); n=int(m.mesh_vertnum[mid]); verts=m.mesh_vert[start:start+n] @ d.geom_xmat[gid].reshape(3,3).T+d.geom_xpos[gid]; close(np.max(verts[:,2]),PLANE,1e-5)
        results.append({'shape':shape,'path_points':len(x),'top_plane_mm':170,'plate_collision_enabled':bool(m.geom_contype[m.geom('plate_left').id] and m.geom_conaffinity[m.geom('plate_left').id])})
    return {'scenes':results,'limitation':'Plate collisions are disabled in V6/GD2; this is not a full collision safety certification.'}

def physics():
    from mo_phong import build
    mu=mj(); results=[]; failures=[]
    for shape in ['thang','song']:
        m,_,_=build(shape); d=mu.MjData(m); initial=np.array([.145,.15,.228]); pose(m,d,initial); d.ctrl[:]=initial
        max_limit=0.; min_clearance=1e9; max_force=0.; contacts=set(); max_err=0.
        # Small simulated motions only, away from mechanical extremes; not real welding commands.
        for i in range(1500):
            t=i*m.opt.timestep; target=initial+np.array([.015*t/1.5,.005*np.sin(t*2*np.pi/1.5),-.008*np.sin(np.pi*t/1.5)**2])
            d.ctrl[:]=target; mu.mj_step(m,d)
            check(all(np.isfinite(a).all() for a in (d.qpos,d.qvel,d.qacc,d.actuator_force)),f'{shape}: nonfinite physics')
            max_limit=max(max_limit,float(np.maximum(-d.qpos,d.qpos-TRAVEL).max()*1000)); min_clearance=min(min_clearance,float((d.site('torch_tcp').xpos[2]-PLANE)*1000))
            max_force=max(max_force,float(np.abs(d.actuator_force).max())); max_err=max(max_err,float(np.abs(d.qpos-target).max()*1000))
            for k in range(d.ncon):
                con=d.contact[k]
                if con.dist<-.0005: contacts.add(tuple(sorted([m.geom(int(con.geom1)).name,m.geom(int(con.geom2)).name])))
        warnings=[{'index':i,'count':int(w.number)} for i,w in enumerate(d.warning) if w.number]
        r={'shape':shape,'steps':1500,'simulated_s':float(d.time),'max_joint_limit_excess_mm':max_limit,'min_tcp_plane_clearance_mm':min_clearance,'max_abs_actuator_force_N':max_force,'max_joint_tracking_error_mm':max_err,'penetrating_contact_pairs':sorted(contacts),'mujoco_warnings':warnings}; results.append(r)
        if max_limit>.01 or min_clearance<-.01 or max_force>300.001 or warnings or max_err>5 or contacts: failures.append(shape)
    return {'_status':'FAIL' if failures else 'PASS','failed_scenes':failures,'scenes':results,'scope':'Short simulated motion only; disabled contacts and full workspace are not certified.'}

def render_markers(root,out):
    from hieu_chuan import verify_mm
    mu=mj(); results=[]; failures=[]
    for index,q in enumerate([[.145,.15,.228],[.17,.12,.214],[.20,.18,.20]]):
        # Known world coordinates from independent FK constants; flat disks with top at z=170 mm.
        x0=q[0]-.2+.07; y0=q[1]-.15
        gt=np.array([[x0+dx,y0+dy,PLANE] for dx in [-.024,0,.024] for dy in [-.024,0,.024]])
        xml=ET.parse(root/'cartesian.xml').getroot(); world=xml.find('worldbody')
        for i,p in enumerate(gt):
            ET.SubElement(world,'geom',name=f'gd2_marker_{i}',type='cylinder',pos=f'{p[0]} {p[1]} {PLANE-.0001}',size='.0018 .0001',rgba='1 0 1 1',contype='0',conaffinity='0')
        m=mu.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode')); d=mu.MjData(m); tcp=pose(m,d,q); c=geometry(m,d)
        try: renderer=mu.Renderer(m,H,W)
        except Exception as e: raise Blocked(f'Cannot initialize render backend: {e}') from e
        with renderer:
            renderer.update_scene(d,camera='seam_camera'); rgb=renderer.render().copy()
            renderer.enable_segmentation_rendering(); renderer.update_scene(d,camera='seam_camera'); seg=renderer.render().copy()
        image=Image.fromarray(rgb); draw=ImageDraw.Draw(image); observed=[]; missing=[]
        for i in range(len(gt)):
            v,u=np.where((seg[:,:,0]==m.geom(f'gd2_marker_{i}').id)&(seg[:,:,1]==int(mu.mjtObj.mjOBJ_GEOM)))
            if len(u)<3: missing.append(i); continue
            a,b=float(u.mean()),float(v.mean()); observed.append([a,b]); draw.ellipse((a-4,b-4,a+4,b+4),outline='lime'); draw.text((a+4,b),str(i),fill='yellow')
        image.save(out/f'markers_{index}.png')
        if missing: failures.append(index); results.append({'pose':q,'missing_markers':missing}); continue
        measurement=verify_mm(c,gt,PLANE,observed); errors=np.abs(c.offset_y_mm(observed,tcp,PLANE)-(gt[:,1]-tcp[1])*1000)
        measurement.update(pose=q,max_signed_offset_error_mm=float(errors.max()),image=f'markers_{index}.png'); results.append(measurement)
        if measurement['max_mm']>1 or errors.max()>1: failures.append(index)
    return {'_status':'FAIL' if failures else 'PASS','poses':results,'failed_poses':failures,'expected_points':27,'observed_points':sum(r.get('points',0) for r in results),'method':'Measured segmentation centroids of independent planar markers; no projection-generated observations.'}

def render_scenes(out):
    from mo_phong import build
    mu=mj(); results=[]; failures=[]
    for shape in ('thang','song'):
        m,x,y=build(shape); d=mu.MjData(m); tcp=pose(m,d,[.145,.15,.228]); c=geometry(m,d)
        xt=c.optical_target(PLANE)[0]; check(x[0]<=xt<=x[-1],'Target outside assembled seam')
        yt=float(np.interp(xt,x,y)); uv=c.world_to_pixel([xt,yt,PLANE],require_inside=True)
        try: renderer=mu.Renderer(m,H,W)
        except Exception as e: raise Blocked(f'Cannot initialize scene render backend: {e}') from e
        with renderer:
            renderer.update_scene(d,camera='seam_camera'); rgb=renderer.render().copy()
            renderer.enable_segmentation_rendering(); renderer.update_scene(d,camera='seam_camera'); seg=renderer.render().copy()
        surface=np.isin(seg[:,:,0],[m.geom(n).id for n in ('plate_left','plate_right','backing')]) & (seg[:,:,1]==int(mu.mjtObj.mjOBJ_GEOM))
        u,v=np.rint(uv).astype(int); supported=bool(surface[max(0,v-1):v+2,max(0,u-1):u+2].any()); fraction=float(surface.mean())
        image=Image.fromarray(rgb); draw=ImageDraw.Draw(image); draw.ellipse((u-4,v-4,u+4,v+4),outline='lime'); image.save(out/f'scene_{shape}.png')
        results.append({'shape':shape,'surface_fraction':fraction,'target_surface_supported':supported,'target_uv':uv.tolist(),'image':f'scene_{shape}.png'})
        if not supported or fraction<.25: failures.append(shape)
    return {'_status':'FAIL' if failures else 'PASS','scenes':results,'failed_scenes':failures,'limitation':'Checks camera field of view, not AI detection accuracy.'}

def legacy_labels(root,out):
    from chuan_hoa_nhan_mm_v6 import legacy_pose,reference
    from phoi_giap_moi import joint_parts
    folder=root/'data_mo_phong'; raw=readcsv(folder/'manifest.csv'); labels=readcsv(root/'ket_qua_gd2/manifest_v6_mm.csv')
    check(len(raw)==len(labels)==144,'Expected 144 legacy frames in both manifests')
    by={r['image']:r for r in labels}; check(len(by)==144 and set(by)=={r['image'] for r in raw},'Duplicate/missing image IDs')
    groups={}; rows=[]; failures=[]; offsets=[]; mask_errors=[]; counts=Counter(); look=[]
    for r in raw:
        name=r['image']; l=by[name]
        try:
            match=re.fullmatch(r'g(\d{2})_(\d{2})\.png',name); check(match is not None,'Unexpected name')
            g,i=map(int,match.groups()); check(0<=g<12 and 0<=i<12,'Unexpected frame')
            for k in r: check(r[k]==l[k],f'Original field changed: {k}')
            check(r['group_id']==f'sim_{g}' and r['split']==('train' if g<8 else 'val' if g<10 else 'test'),'Group/split mismatch')
            check(r['effect']==('sach','toi','khoi','tia','mo','loa')[i%6],'Effect mismatch')
            if g not in groups:
                x,y=reference(g); _,line=joint_parts(np.column_stack([x,y])); pts=np.asarray(line.coords)
                if pts[0,0]>pts[-1,0]: pts=pts[::-1]
                check(np.all(np.diff(pts[:,0])>0),'Nonmonotonic reference')
                rng=np.random.default_rng(6100+g); qs=[]
                for j in range(12):
                    base=-.09+.012*j; qs.append([base+.2,.15+np.interp(base,x,y)+rng.uniform(-.015,.015),rng.uniform(.20,.228)])
                groups[g]=(x,y,pts,qs)
            x,y,pts,qs=groups[g]; q=np.asarray(json.loads(r['pose_xyz_joint_m']),float); close(q,qs[i],1e-10)
            check(q.shape==(3,) and np.all((q>=0)&(q<=TRAVEL)),'Pose outside range')
            tcp,c=legacy_pose(q); center=c.optical_target(PLANE); xt=center[0]; check(pts[0,0]<=xt<=pts[-1,0],'Target outside path')
            ys=float(np.interp(xt,pts[:,0],pts[:,1])); offset=(ys-tcp[1])*1000; uv=c.world_to_pixel([xt,ys,PLANE],require_inside=True)
            # Independent closed-form old tilted camera center, derived from original XML axes.
            xt2=tcp[0]+.07-(tcp[2]+.09-PLANE)*.52/.85
            close(xt,xt2,1e-10)
            check(l['calibration_id']=='V6_LEGACY_TILTED' and l['label_source']=='reconstructed_geometry_not_measured','Wrong calibration provenance')
            keys=['tcp_x_mm','tcp_y_mm','tcp_z_mm','target_x_mm','lookahead_mm','seam_y_gt_mm','offset_y_gt_mm','target_u_px','target_v_px']
            expected=[*list(tcp*1000),xt*1000,(xt-tcp[0])*1000,ys*1000,offset,*uv]
            close([float(l[k]) for k in keys],expected,1e-6)
            close(c.pixel_to_world(uv,PLANE),[xt,ys,PLANE],1e-10)
            with Image.open(folder/name) as im:
                check(im.size==(W,H),'Image dimensions'); rgb=np.asarray(im.convert('RGB'))
            support=False; mask_error=None
            if r['status']=='UNOBSERVABLE':
                check(r['effect']=='loa' and not r['mask'] and np.all(rgb==255),'Unexpected unobservable frame')
                check(l['offset_y_mm']=='' and l['target_mask_support']=='0','Unobservable frame has command label')
            else:
                check(r['status']=='SIM_GEOMETRY' and r['mask'],'Missing mask')
                with Image.open(folder/r['mask']) as im:
                    check(im.size==(W,H),'Mask dimensions'); mask=np.asarray(im.convert('L'))
                check(set(np.unique(mask))<= {0,255} and mask.any(),'Invalid/empty mask')
                u,v=np.rint(uv).astype(int); support=bool(mask[max(0,v-1):v+2,max(0,u-2):u+3].any()); check(support and l['target_mask_support']=='1','Target not supported by existing mask')
                close(float(l['offset_y_mm']),offset,1e-6)
                # Nearest mask pixel at adjacent rows; measures agreement with old annotation, not independent optical GT.
                vv,uu=np.nonzero(mask[max(0,v-1):v+2]); vv=vv+max(0,v-1)
                points=c.pixel_to_world(np.column_stack([uu,vv]),PLANE)*1000
                k=int(np.argmin(np.linalg.norm(points[:,:2]-[xt*1000,ys*1000],axis=1)))
                mask_error=float(np.linalg.norm(points[k,:2]-[xt*1000,ys*1000])); mask_errors.append(mask_error)
                check(mask_error<=1.5,'Legacy mask/reference discrepancy > 1.5 mm')
            offsets.append(offset); look.append((xt-tcp[0])*1000); counts[(r['split'],r['status'])]+=1
            rows.append({'image':name,'split':r['split'],'status':'PASS','offset_gt_mm':offset,'lookahead_mm':look[-1],'mask_nearest_error_mm':mask_error})
        except Exception as e:
            failures.append({'image':name,'reason':str(e)}); rows.append({'image':name,'split':r['split'],'status':'FAIL','offset_gt_mm':'','lookahead_mm':'','mask_nearest_error_mm':''})
    writecsv(out/'legacy_frame_checks.csv',rows,['image','split','status','offset_gt_mm','lookahead_mm','mask_nearest_error_mm'])
    def stats(a):
        return {'min':float(np.min(a)),'max':float(np.max(a)),'mean':float(np.mean(a)),'p95_abs':float(np.percentile(np.abs(a),95))} if a else None
    return {'_status':'FAIL' if failures or len(mask_errors)!=120 or len(offsets)!=144 else 'PASS','frames':len(raw),'valid':len(raw)-len(failures),'mask_supported':len(mask_errors),'counts':{f'{k[0]}:{k[1]}':v for k,v in counts.items()},'offset_gt_mm':stats(offsets),'lookahead_mm':stats(look),'mask_nearest_error_mm':stats(mask_errors),'failed_frames':failures,'limitation':'Checks regenerated geometry, pose and old masks; not a measurement of actual camera or independent annotation. Old labels are not recalibrated with new camera.'}

def hash_image(path):
    with Image.open(path) as im:
        rgb=im.convert('RGB'); a=np.asarray(rgb.convert('L').resize((32,32)),float)
        sha=hashlib.sha256(rgb.tobytes()+str(rgb.size).encode()).hexdigest()
    coeff=dctn(a,norm='ortho')[:8,:8].ravel()[1:]; bits=''.join('1' if x>np.median(coeff) else '0' for x in coeff)
    return sha,int(bits,2)

def duplicate_checks(root,out):
    folder=root/'data_mo_phong'; rows=readcsv(folder/'manifest.csv'); groups=defaultdict(set); hashes=defaultdict(list); features=[]
    for r in rows:
        groups[r['group_id']].add(r['split']); sha,ph=hash_image(folder/r['image']); hashes[sha].append(r); features.append((r,sha,ph))
    leaks={g:sorted(s) for g,s in groups.items() if len(s)>1}; check(not leaks,f'Group leakage: {leaks}')
    exact=[]; quarantine=defaultdict(set); unexpected=[]
    for members in hashes.values():
        if len(members)<2: continue
        names=[r['image'] for r in members]; cross=len({r['split'] for r in members})>1
        known=all(r['status']=='UNOBSERVABLE' and r['effect']=='loa' for r in members)
        exact.append({'images':names,'cross_split':cross,'known_blank':known})
        if cross and not known: unexpected.append(names)
        for r in members: quarantine[r['image']].add('exact_duplicate')
    near=[]
    for (a,sa,pa),(b,sb,pb) in itertools.combinations(features,2):
        if a['split']==b['split'] or sa==sb or a['status']=='UNOBSERVABLE' or b['status']=='UNOBSERVABLE': continue
        dist=(pa^pb).bit_count()
        if dist<=4:
            near.append({'image_a':a['image'],'split_a':a['split'],'image_b':b['image'],'split_b':b['split'],'hamming':dist})
            for r in (a,b): quarantine[r['image']].add('near_duplicate_review')
    # Leave old manifest untouched, separate conservative proposed view. No old TEST retuning.
    for r in rows:
        if r['status']=='UNOBSERVABLE': quarantine[r['image']].add('unobservable_legacy_blank')
    view=[dict(r,eligible_for_new_training=int(r['image'] not in quarantine and r['split']=='train'),eligible_for_new_evaluation=int(r['image'] not in quarantine and r['split'] in ('val','test')),quarantine_reason=';'.join(sorted(quarantine.get(r['image'],set())))) for r in rows]
    active=[(r,s,p) for r,s,p in features if r['image'] not in quarantine]
    remaining=[(a['image'],b['image']) for (a,sa,pa),(b,sb,pb) in itertools.combinations(active,2) if a['split']!=b['split'] and (sa==sb or (pa^pb).bit_count()<=4)]
    writecsv(out/'legacy_quarantine_view.csv',view,list(view[0])); writecsv(out/'legacy_near_pairs.csv',near,['image_a','split_a','image_b','split_b','hamming'])
    counts=Counter(r['split'] for r,_,_ in active)
    return {'_status':'FAIL' if unexpected or remaining or not all(counts[s]>0 for s in ('train','val','test')) else 'PASS','raw_manifest_clean':not any(e['cross_split'] for e in exact) and not near,'raw_exact_groups':exact,'raw_near_cross_split_pairs':len(near),'raw_group_leaks':leaks,'quarantined_frames':len(quarantine),'proposed_view_counts':dict(counts),'remaining_cross_split_pairs':remaining,'unexpected_exact_groups':unexpected,'policy':'PASS only applies to proposed quarantine view, NOT raw legacy manifest. Keep old data/results unchanged; review pairs or exclude both ends in new experiments. Do not treat pHash as proof of independence.'}

def legacy_render(root,out):
    # Independent old-camera rendering of all 12 geometry groups. Compare actual rendered
    # seam surface segmentation to old masks for all 120 labeled frames; no retraining.
    from mo_phong import build
    from chuan_hoa_nhan_mm_v6 import reference,legacy_pose
    mu=mj(); rows=readcsv(root/'data_mo_phong/manifest.csv'); folder=root/'data_mo_phong'; records=[]; failures=[]
    for g in range(12):
        m,_,_=build('song',seed=g); cam=m.camera('seam_camera').id
        # Old camera rotation in local ram coordinates; quaternion computed by MuJoCo.
        _,c0=legacy_pose([0,0,0]); quat=np.empty(4); mu.mju_mat2Quat(quat,c0.rotation.ravel()); m.cam_quat[cam]=quat
        d=mu.MjData(m); x,y=reference(g)
        try: renderer=mu.Renderer(m,H,W)
        except Exception as e: raise Blocked(f'Cannot initialize legacy render backend: {e}') from e
        with renderer:
            renderer.enable_segmentation_rendering()
            for r in (r for r in rows if r['group_id']==f'sim_{g}' and r['status']=='SIM_GEOMETRY'):
                q=json.loads(r['pose_xyz_joint_m']); pose(m,d,q); _,old=legacy_pose(q); c=geometry(m,d); close(c.origin,old.origin); close(c.rotation,old.rotation)
                renderer.update_scene(d,camera='seam_camera'); seg=renderer.render().copy()
                vv,uu=np.indices((H,W)); world=c.pixel_to_world(np.stack([uu,vv],axis=-1),PLANE); wx,wy=world[...,0],world[...,1]
                sy=np.interp(wx,x,y); slope=np.interp(wx,x,np.gradient(y,x)); dist=np.abs(wy-sy)/np.sqrt(1+slope*slope)
                surface=np.isin(seg[:,:,0],[m.geom(n).id for n in ('plate_left','plate_right','backing')]) & (seg[:,:,1]==int(mu.mjtObj.mjOBJ_GEOM))
                new=(dist<=.001)&(np.abs(wx)<.125)&surface
                with Image.open(folder/r['mask']) as im: oldmask=np.asarray(im.convert('L'))>0
                union=np.count_nonzero(new|oldmask); iou=float(np.count_nonzero(new&oldmask)/union) if union else 0.
                records.append({'image':r['image'],'mask_iou':iou})
                if iou<.90: failures.append(r['image'])
                if len(records)==1:
                    overlay=np.zeros((H,W,3),np.uint8); overlay[...,0]=oldmask*255; overlay[...,1]=new*255; Image.fromarray(overlay).save(out/'legacy_mask_compare.png')
    writecsv(out/'legacy_render_iou.csv',records,['image','mask_iou'])
    return {'_status':'FAIL' if failures or len(records)!=120 else 'PASS','frames':len(records),'min_iou':min((r['mask_iou'] for r in records),default=None),'failed_frames':failures,'limitation':'Replays original mask generator against rendered segmentation, not independent semantic annotation. Backend changes may affect boundaries.'}

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--project',type=Path,default=Path('.')); p.add_argument('--out',type=Path,default=Path('ket_qua_nghiem_thu_gd2')); p.add_argument('--mode',choices=['all','mujoco','render'],default='all'); a=p.parse_args()
    root=a.project.resolve(); out=a.out.resolve(); out.mkdir(parents=True,exist_ok=True); sys.path.insert(0,str(root))
    reports=[]
    if a.mode in ('all','mujoco'):
        r={'project':str(root),'checks':{}}
        item(r,'static_geometry','Names, XML geometry, 27 analytic references <= 1e-6 mm',lambda:static(root))
        item(r,'compiled_model','3 slides, limited position actuators, FK tolerance 0.01 mm, camera +70/0/+90 mm',lambda:model_checks(root))
        item(r,'assembled_scenes','Both scene builders load and preserve camera geometry',scene_checks)
        item(r,'physics_smoke_test','1500 steps/scene, finite, joint excess <=0.01 mm, TCP above plane, <=300 N, tracking <=5 mm, no penetration >0.5 mm or warnings',physics)
        reports.append(finish(r,out/'kiem_tra_mujoco.json'))
    if a.mode in ('all','render'):
        r={'project':str(root),'checks':{}}
        item(r,'independent_render_markers','27 visible marker centroids, XY and signed Y max <=1 mm',lambda:render_markers(root,out))
        item(r,'new_scene_render','Both assembled scenes: seam target visible and surface fraction >=25%',lambda:render_scenes(out))
        item(r,'legacy_144_labels','144 consistent original poses/labels; 120 mask-supported; 24 unobservable without control label; nearest mask <=1.5 mm',lambda:legacy_labels(root,out))
        item(r,'legacy_split_audit','No group leak; known blanks and near candidates isolated in proposed view; no remaining cross-split exact/near pairs',lambda:duplicate_checks(root,out))
        item(r,'legacy_mask_rerender','120 legacy masks reproduced from old camera and original geometry; each IoU >=0.90',lambda:legacy_render(root,out))
        reports.append(finish(r,out/'kiem_tra_render.json'))
    print('RESULT:',reports,'OUTPUT:',out)
    return 1 if 'FAIL' in reports else 2 if 'BLOCKED' in reports else 0
if __name__=='__main__': raise SystemExit(main())
