"""AR1 GD7.2/GD8: virtual MuJoCo experiments only. No hardware interface.
Fresh fixed-policy vision benchmark, then gated virtual closed-loop comparison.
"""
import argparse, csv, hashlib, itertools, json, math, sys, time, traceback
from collections import deque
from pathlib import Path
from datetime import datetime
import numpy as np
from PIL import Image, ImageDraw
import torch
from scipy.fft import dctn
import train_ai_gd4_sim as T
import danh_gia_ai_gd6 as G
from mo_phong_gd3 import build_scene, reference, W, H
from phoi_gd3 import SHAPES, JOINTS, PLANE, make_seam
from anh_sang_gd3 import LIGHTS
from nhieu_gd3 import CASES, apply_effect
from sinh_du_lieu_gd4 import hash_geometry
from hieu_chuan import CameraGeometry

DT = .05
ROW = (H-1)/2
LIMITS = np.array([.4,.3,.25])
# Explicit, fixed virtual scan design. No tuning on fresh test scenes.
B4 = dict(contrast=.03,edge=.03,width=1.5)
NEGATIVE = {'MISSING','EFFECT_OCCLUDED','GEOMETRY_OCCLUDED'}

def stats(xs):
    if not xs: return dict(mean=None,p95=None,maximum=None)
    return dict(mean=float(np.mean(xs)),p95=float(np.percentile(xs,95)),maximum=float(np.max(xs)))

def fp(rgb):
    im=Image.fromarray(rgb).convert('RGB')
    px=hashlib.sha256(im.tobytes()+str(im.size).encode()).hexdigest()
    coeff=dctn(np.asarray(im.convert('L').resize((32,32)),float),norm='ortho')[:8,:8].ravel()[1:]
    ph=int(''.join('1' if x>np.median(coeff) else '0' for x in coeff),2)
    return px,ph

def old_hashes(rows3,rows4):
    pairs=set()
    for r in rows3+rows4:
        for prefix in ('','clean_'):
            px=r.get(prefix+'pixel_sha256'); ph=r.get(prefix+'phash')
            if px and ph: pairs.add((px,int(ph,16)))
    T.need(bool(pairs),'Missing old image hashes')
    return pairs

def near_old(rgb,clean,old):
    a=[fp(rgb),fp(clean)]
    return any(p==q or (h^j).bit_count()<=4 for p,h in a for q,j in old)

def scene_plan(stage,old_geom):
    combos=list(itertools.product(JOINTS,SHAPES)) if stage=='fresh' else [('giap-moi','thang'),('chu-v','cong'),('han-chong','song')]
    plans=[]; used=set(old_geom)
    for i,(joint,shape) in enumerate(combos):
        seed=(210000000 if stage=='fresh' else 310000000)+i
        # New seed and exact geometry hash distinct from all GD4 groups.
        while True:
            seam=make_seam(shape,joint,seed,joint!='han-chong',0)
            h=hash_geometry(seam)
            if h not in used: break
            seed+=100
        used.add(h)
        plans.append(dict(group_id=f'{stage}_{i+1:02d}',joint=joint,shape=shape,seed=seed,light=LIGHTS[i%3],variable_gap=joint!='han-chong',warp_mm=0.,geometry_sha256=h,case=('sach','bong','chuoi')[i%3] if stage=='loop' else 'mixed'))
    return plans

class SpatialFIFO:
    """Virtual spatial queue; invalid observations are retained as barriers.
    Interpolation requires two valid adjacent observations; never extrapolate.
    """
    def __init__(self): self.q=deque()
    def push(self,x,y,t):
        T.need(math.isfinite(x) and math.isfinite(t) and (y is None or math.isfinite(y)),'Nonfinite observation')
        if self.q and x<=self.q[-1][0]+1e-9: return False
        self.q.append((x,y,t)); return True
    def query(self,x,t):
        while len(self.q)>=2 and self.q[1][0]<=x: self.q.popleft()
        if len(self.q)<2: return None,None
        a,b=self.q[0],self.q[1]
        if not a[0]<=x<=b[0] or a[1] is None or b[1] is None: return None,None
        if b[0]-a[0]>.010: return None,None
        f=(x-a[0])/(b[0]-a[0]); age=t-((1-f)*a[2]+f*b[2])
        if not 0<=age<=10: return None,None
        return (1-f)*a[1]+f*b[1],age

def clamp(q):
    q=np.asarray(q,float); T.need(q.shape==(3,) and np.isfinite(q).all(),'Invalid virtual setpoint')
    return np.clip(q,0,LIMITS)

class Detector:
    def __init__(self,net,device,policy,baseline): self.net=net; self.device=device; self.policy=policy; self.baseline=baseline
    @torch.inference_mode()
    def warm(self):
        for _ in range(5): self.net(torch.zeros(1,1,H,W,device=self.device)); T.sync(self.device)
    @torch.inference_mode()
    def __call__(self,rgb,method,cam,tcp):
        start=time.perf_counter(); x,valid,_=T.letter(Image.fromarray(rgb)); inf=None
        if method=='AI':
            T.sync(self.device); z=torch.from_numpy(x.copy())[None,None].to(self.device); T.sync(self.device)
            t=time.perf_counter(); prob=self.net(z).sigmoid(); T.sync(self.device); inf=(time.perf_counter()-t)*1000
            prob=prob[0,0].cpu().numpy(); u,confidence,reason=G.decode(x,prob,valid,self.policy)
        elif method=='B4':
            if np.ptp(x)<1/255: u,confidence,reason=None,0.,'UNIFORM'
            else:
                prob=self.baseline(x,**B4).astype(np.float32)
                u,confidence,reason=G.decode(x,prob,valid,dict(threshold=.5,continuity=False))
        else: raise ValueError('Unknown method')
        point=None if u is None else cam.pixel_to_world((u,ROW),PLANE)
        if point is not None:
            T.need(np.isfinite(point).all(),'Bad projection')
        return dict(u=u,confidence=float(confidence),reason=reason,point=point,inference_ms=inf,vision_ms=(time.perf_counter()-start)*1000)

def check_pose(model,data,mj):
    T.need(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all(),'Nonfinite virtual state')
    T.need(np.all(data.qpos>=-1e-5) and np.all(data.qpos<=LIMITS+1e-5),'Virtual joint exceeded limit')
    tcp=data.site('torch_tcp').xpos.copy(); cam=CameraGeometry.from_mujoco(model,data,W,H)
    T.need(np.allclose(cam.origin-tcp,[.07,0,.09],atol=1e-5,rtol=0),'Camera offset changed')
    T.need(abs((cam.optical_target(PLANE)[0]-tcp[0])*1000-70)<.01,'Lookahead not 70 mm')
    T.need(tcp[2]>PLANE,'TCP below plane')
    return cam,tcp

def render_rgb(renderer,data,case,frame,seed):
    start=time.perf_counter(); renderer.update_scene(data,camera='seam_camera'); clean=renderer.render().copy()
    rgb,hidden,meta=apply_effect(clean,case,frame,seed,DT)
    return clean,rgb,hidden,meta,(time.perf_counter()-start)*1000

# Virtual fixed-pose multi-observation experiment. This is a different acquisition
# protocol from the original single-observation benchmark. No hardware interface.
ACQUISITION_PROTOCOL = 'VIRTUAL_MULTISAMPLE_REGRESSION_V4'

def virtual_observation(renderer,data,plan,frame,cycles,det,method,cam,tcp):
    """At one virtual pose try a bounded synthetic disturbance sequence.

    Synthetic effect indices are alternatives, not elapsed physics time. All
    attempts are logged and charged to compute latency. No GT, visibility mask,
    effect label, or clean image is used to choose an accepted prediction.
    Both methods receive the same predetermined candidate sequence. Static
    scenes have only one attempt; rejected final predictions remain missing.
    """
    case=plan['case']; first=min(44,frame*45//cycles) if case=='chuoi' else frame
    indices=[first] if case!='chuoi' else list(dict.fromkeys(min(44,first+3*k) for k in range(6)))
    attempts=[]; vision_sum=0.; render_sum=0.
    for ef in indices:
        _,rgb,_,meta,rms=render_rgb(renderer,data,case,ef,plan['seed']+90000000)
        pred=det(rgb,method,cam,tcp)
        accepted=pred['point'] is not None
        vision_sum+=pred['vision_ms']; render_sum+=rms
        attempts.append(dict(effect_index=ef,active_effect=meta['case'],accepted=int(accepted),decision=str(pred['reason']),vision_ms=float(pred['vision_ms']),render_ms=float(rms)))
        if accepted: break
    pred=dict(pred,vision_ms=vision_sum)
    info=dict(acquisition_protocol=ACQUISITION_PROTOCOL,attempt_count=len(attempts),first_camera_accepted=attempts[0]['accepted'],retry_recovered=int(not attempts[0]['accepted'] and pred['point'] is not None),attempts_json=json.dumps(attempts,separators=(',',':')))
    return rgb,meta,render_sum,pred,info

def gt_ref(mj,model,data,renderer,cam,seam,tcp,hidden,meta):
    # Audit-only segmentation and geometry, not passed to detector or queue.
    renderer.enable_segmentation_rendering()
    try: renderer.update_scene(data,camera='seam_camera'); seg=renderer.render().copy()
    finally: renderer.disable_segmentation_rendering()
    seg[:,:,0]=np.where(seg[:,:,1]==int(mj.mjtObj.mjOBJ_GEOM),seg[:,:,0],-1)
    ids=tuple(model.geom(n).id for n in ('plate_left','plate_right','backing'))
    ref=reference(cam,seam,tcp,hidden,seg,ids)
    if meta['frame_missing']: ref['reference_status']='MISSING'
    return ref

def scene(root,p,mj):
    model,seam=build_scene(p['shape'],p['joint'],p['seed'],p['light'],p['variable_gap'],0,root)
    T.need(hash_geometry(seam)==p['geometry_sha256'],'Scene geometry changed')
    T.need(model.nq==model.nv==model.nu==3,'Unexpected virtual robot dimensions')
    T.need(np.allclose(model.jnt_range,np.column_stack([np.zeros(3),LIMITS]),atol=1e-9),'Travel changed')
    T.need(np.allclose(model.actuator_ctrlrange,np.column_stack([np.zeros(3),LIMITS]),atol=1e-9),'Virtual command range changed')
    return model,seam,mj.MjData(model)

def vision_metrics(rows):
    positive=[r for r in rows if r['visibility']=='REFERENCE_IN_VIEW' and not r['near_old']]
    negative=[r for r in rows if r['visibility'] in NEGATIVE]
    errs=[r['abs_error_mm'] for r in positive if r['abs_error_mm'] is not None]
    ts=stats([r['vision_ms'] for r in rows]); pipe=stats([r['render_vision_ms'] for r in rows])
    return dict(frames=len(rows),visible_screened=len(positive),visible_screened_groups=len({r['group_id'] for r in positive}),visible_detected=len(errs),MAE_mm=float(np.mean(errs)) if errs else None,RMSE_mm=float(np.sqrt(np.mean(np.square(errs)))) if errs else None,Max_Error_mm=max(errs) if errs else None,lost_pct=100*(len(positive)-len(errs))/len(positive) if positive else None,negative_frames=len(negative),negative_groups=len({r['group_id'] for r in negative}),false_accept_pct=100*sum(r['accepted'] for r in negative)/len(negative) if negative else None,near_old_frames=sum(r['near_old'] for r in rows),vision_ms=ts,render_vision_ms=pipe,render_vision_fps=1000/pipe['mean'] if pipe['mean'] else None)

def fresh_bench(root,plans,det,old,out,mj):
    rows=[]
    for p in plans:
        model,seam,data=scene(root,p,mj)
        # All profiles in every group. Sequence sampled at five predetermined phases.
        schedule=[(c,i) for i,c in enumerate(CASES) if c!='chuoi']+[('chuoi',i) for i in (0,10,30,35,44)]
        with mj.Renderer(model,H,W) as renderer:
            for i,(case,ef) in enumerate(schedule):
                target_x=-.09+.18*i/(len(schedule)-1); y=.012*math.sin(2*math.pi*i/len(schedule)+p['seed']%7)
                q=clamp([target_x+.13,y+.15,.225]); data.qpos[:]=q; data.qvel[:]=0; data.ctrl[:]=q; mj.mj_forward(model,data)
                cam,tcp=check_pose(model,data,mj); clean,rgb,hidden,meta,rms=render_rgb(renderer,data,case,ef,p['seed']+90000000)
                predictions={m:det(rgb,m,cam,tcp) for m in ('B4','AI')}
                ref=gt_ref(mj,model,data,renderer,cam,seam,tcp,hidden,meta); duplicate=near_old(rgb,clean,old)
                for m,d in predictions.items():
                    pred=None if d['point'] is None else float((d['point'][1]-tcp[1])*1000)
                    actual=ref['offset_y_gt_mm'] if ref['reference_status']=='REFERENCE_IN_VIEW' else None
                    rows.append(dict(group_id=p['group_id'],shape=p['shape'],joint=p['joint'],frame=i,method=m,effect=case,active_effect=meta['case'],visibility=ref['reference_status'],near_old=int(duplicate),accepted=int(pred is not None),gt_mm=actual,pred_mm=pred,abs_error_mm=abs(pred-actual) if pred is not None and actual is not None else None,u=d['u'],decision=d['reason'],vision_ms=d['vision_ms'],render_vision_ms=rms+d['vision_ms'],inference_ms=d['inference_ms']))
        print('FRESH:',p['group_id'],flush=True)
    T.csvsave(out/'fresh_frames.csv',rows)
    result={m:vision_metrics([r for r in rows if r['method']==m]) for m in ('AI','B4')}
    per={m:{c:vision_metrics([r for r in rows if r['method']==m and r['active_effect']==c]) for c in CASES} for m in ('AI','B4')}
    a=result['AI']; checks=dict(coverage=a['visible_screened']>=10 and a['visible_screened_groups']>=3,mae=a['MAE_mm'] is not None and a['MAE_mm']<=3,maximum=a['Max_Error_mm'] is not None and a['Max_Error_mm']<=8,lost=a['lost_pct'] is not None and a['lost_pct']<=10,negative_support=a['negative_frames']>=10 and a['negative_groups']>=3,false_accept=a['false_accept_pct'] is not None and a['false_accept_pct']<=5,vision_p95=a['vision_ms']['p95'] is not None and a['vision_ms']['p95']<=40,render_vision_p95=a['render_vision_ms']['p95'] is not None and a['render_vision_ms']['p95']<=50)
    return dict(metrics=result,by_effect=per,checks=checks,status='PASS' if all(checks.values()) else 'FAIL')

def loop_metrics(rows):
    scored=[r for r in rows if r['tracking_region'] and r['tracking_error_mm'] is not None]
    e=[r['tracking_error_mm'] for r in scored]; times=stats([r['image_to_virtual_setpoint_ms'] for r in rows]); cycle=stats([r['compute_cycle_ms'] for r in rows])
    return dict(frames=len(rows),tracking_frames=len(e),MAE_tracking_mm=float(np.mean(e)) if e else None,RMSE_tracking_mm=float(np.sqrt(np.mean(np.square(e)))) if e else None,Max_tracking_mm=max(e) if e else None,queue_lost_pct=100*sum(not r['queue_valid'] for r in scored)/len(scored) if scored else None,camera_reject_pct=100*sum(not r['camera_accepted'] for r in rows)/len(rows),command_latency_ms=times,compute_cycle_ms=cycle,compute_fps=1000/cycle['mean'] if cycle['mean'] else None,over_50ms=sum(r['compute_cycle_ms']>50 for r in rows),clamped_cycles=sum(r['clamped'] for r in rows))

def virtual_loop(root,p,det,method,out,mj):
    model,seam,data=scene(root,p,mj); fifo=SpatialFIFO(); rows=[]; imgs=[]
    # Initial state set once only. Then MuJoCo integrator evolves the virtual state.
    # Fixed X sweep from the approach to the end of the observed interval.
    data.qpos[:]=[.01,.15,.225]; data.ctrl[:]=data.qpos; mj.mj_forward(model,data)
    nsteps=round(DT/model.opt.timestep); T.need(abs(nsteps*model.opt.timestep-DT)<1e-10,'Unexpected simulation timestep')
    cycles=161
    with mj.Renderer(model,H,W) as renderer:
        for i in range(cycles):
            t0=time.perf_counter(); cam,tcp=check_pose(model,data,mj); simt=float(data.time)
            rgb,meta,rms,d,acquisition=virtual_observation(renderer,data,p,i,cycles,det,method,cam,tcp)
            target=cam.optical_target(PLANE)
            fifo.push(float(target[0]),None if d['point'] is None else float(d['point'][1]),simt)
            y,age=fifo.query(float(tcp[0]),simt)
            # On unavailable queued observation, hold virtual Y at measured position.
            # The prescribed X sweep continues for scoring, not a physical safety policy.
            requested=np.array([min(.245,.01+.00145*(i+1)),float(data.qpos[1]) if y is None else y+.15,.225]); bounded=clamp(requested)
            data.ctrl[:]=bounded; command_ms=(time.perf_counter()-t0)*1000
            # Score at measured pre-step pose; GT cannot affect virtual setpoint.
            g=seam.point(float(tcp[0])); err=None if g is None else float(abs(g[1]-tcp[1])*1000)
            step0=time.perf_counter()
            for _ in range(nsteps): mj.mj_step(model,data)
            stepms=(time.perf_counter()-step0)*1000; check_pose(model,data,mj)
            rows.append(dict(group_id=p['group_id'],method=method,frame=i,sim_time_s=simt,tcp_x_mm=float(tcp[0]*1000),tcp_y_mm=float(tcp[1]*1000),gt_y_mm=None if g is None else float(g[1]*1000),tracking_region=int(-.115<=tcp[0]<=.035),tracking_error_mm=err,camera_accepted=int(d['point'] is not None),queue_valid=int(y is not None),queue_age_sim_ms=None if age is None else age*1000,active_effect=meta['case'],decision=d['reason'],virtual_y_setpoint_mm=float((bounded[1]-.15)*1000),clamped=int(not np.array_equal(requested,bounded)),vision_ms=d['vision_ms'],render_effect_ms=rms,image_to_virtual_setpoint_ms=command_ms,physics_step_ms=stepms,compute_cycle_ms=command_ms+stepms,**acquisition))
            if i%3==0:
                im=Image.fromarray(rgb); draw=ImageDraw.Draw(im)
                if d['u'] is not None: draw.ellipse((d['u']-3,ROW-3,d['u']+3,ROW+3),outline='lime',width=2)
                draw.rectangle((0,0,W,25),fill='black'); draw.text((3,2),f"{method} {p['shape']} {meta['case']}",fill='white'); draw.text((3,14),f"queue={int(y is not None)} tries={acquisition['attempt_count']} x={tcp[0]*1000:.1f}",fill='white'); imgs.append(im)
    T.csvsave(out/f"{p['group_id']}_{method}.csv",rows)
    imgs[0].save(out/f"{p['group_id']}_{method}.gif",save_all=True,append_images=imgs[1:],duration=150,loop=0)
    return rows

def trajectory_plot(rows,group,out):
    """Offline path visualization; no data fed back to the virtual robot."""
    subsets={m:sorted((r for r in rows if r['group_id']==group and r['method']==m and r['tracking_region'] and r['gt_y_mm'] is not None),key=lambda r:r['frame']) for m in ('AI','B4')}
    if not all(subsets.values()): return
    w,h=900,440; im=Image.new('RGB',(w,h),'white'); d=ImageDraw.Draw(im)
    l,t,r,b=80,55,870,365
    all_y=[z[k] for seq in subsets.values() for z in seq for k in ('tcp_y_mm','gt_y_mm')]; ymin=min(all_y)-2; ymax=max(all_y)+2
    xmin,xmax=-115,35
    def xy(x,y): return (l+(x-xmin)/(xmax-xmin)*(r-l), b-(y-ymin)/(ymax-ymin)*(b-t))
    d.text((l,12),f'{group}: measured virtual TCP path vs geometric reference',fill='black')
    for f in np.linspace(0,1,6):
        y=ymin+f*(ymax-ymin); yy=xy(xmin,y)[1]; d.line((l,yy,r,yy),fill='#dddddd'); d.text((4,yy-5),f'{y:.1f}',fill='black')
        x=xmin+f*(xmax-xmin); xx=xy(x,ymin)[0]; d.line((xx,t,xx,b),fill='#eeeeee'); d.text((xx-12,b+6),f'{x:.0f}',fill='black')
    d.rectangle((l,t,r,b),outline='black'); d.text((8,32),'Y (mm)',fill='black'); d.text((w//2,b+24),'X (mm)',fill='black')
    colors={'AI':'#1671b8','B4':'#d97706'}
    seq=subsets['AI']; d.line([xy(z['tcp_x_mm'],z['gt_y_mm']) for z in seq],fill='#303030',width=3)
    for m,seq in subsets.items():
        d.line([xy(z['tcp_x_mm'],z['tcp_y_mm']) for z in seq],fill=colors[m],width=2)
    for i,(label,col) in enumerate([('GT','#303030'),('AI',colors['AI']),('B4',colors['B4'])]):
        x=l+145*i; d.line((x,410,x+22,410),fill=col,width=3); d.text((x+28,404),label,fill='black')
    im.save(out/f'{group}_path.png')


def load_inputs(root,train,gd6,gd4,device):
    old=T.read(train/'summary.json'); gd=T.read(gd6/'summary.json'); ctx=old['context']; ckpath=train/'best.pt'
    if old['status']!='PASS' or gd.get('status')!='PASS' or gd.get('next_gate')!='READY_FOR_FRESH_SIMULATION_TESTS': raise T.Blocked('GD6/GD7.1 must PASS with next_gate READY_FOR_FRESH_SIMULATION_TESTS; do not bypass HOLD')
    T.need(ctx['data_scope']=='GD4_SIMULATION_ONLY','Unexpected scope')
    T.checked(ckpath,old['best_sha256']); T.checked(ckpath,gd['checkpoint_sha256'])
    T.checked(root/'danh_gia_ai_gd6.py',gd.get('guard_code_sha256'))
    for name,key in [('train_ai_gd4_sim.py','script_sha256'),('AR1_TRAIN_V5/model.py','model_sha256'),('hieu_chuan.py','calibration_sha256')]: T.checked(root/name,ctx[key])
    T.checked(gd4/'manifest_gd4.csv',ctx['gd4_sha256']); T.checked(gd4/'kiem_tra_gd4.json',ctx['gd4_verify_sha256']); g3=Path(ctx['gd3_manifest']); T.checked(g3,ctx['gd3_sha256'])
    gen=T.read(gd4/'summary.json'); T.checked(gd4/'context.json',gen['context_sha256']); T.checked(gd4/'plan.json',gen['plan_sha256'])
    for name,h in T.read(gd4/'context.json')['modules_sha256'].items(): T.checked(root/name,h)
    chosen=gd['selected_guard']; policy=T.read(gd6/'policy_candidate.json'); T.need(policy['policy']==chosen and policy['checkpoint_sha256']==gd['checkpoint_sha256'],'Guard policy mismatch')
    T.need(0<float(chosen['threshold'])<=1 and isinstance(chosen['continuity'],bool),'Invalid guard')
    cls,_,_=T.setup(root); from baseline import baseline_mask
    ck=torch.load(ckpath,map_location='cpu',weights_only=True); cfg=ck['config']; T.need(cfg['context']==ctx and cfg['epoch']==gd['original_epoch'] and cfg['threshold']==gd['original_threshold'] and cfg['mask_semantics']=='CENTERLINE_BAND' and (cfg['width'],cfg['height'])==(W,H),'Checkpoint mismatch')
    net=cls(cfg['base']).to(device); net.load_state_dict(ck['state_dict'],strict=True); net.eval(); det=Detector(net,device,chosen,baseline_mask); det.warm()
    manifest=T.csvread(gd4/'manifest_gd4.csv'); oldgeom={r['geometry_sha256'] for r in manifest}; T.need(len(oldgeom)==60,'Unexpected GD4 geometry count')
    evidence=dict(checkpoint_sha256=T.sha(ckpath),gd6_sha256=T.sha(gd6/'summary.json'),gd4_manifest_sha256=T.sha(gd4/'manifest_gd4.csv'),gd3_manifest_sha256=T.sha(g3),script_sha256=T.sha(__file__),guard_code_sha256=T.sha(root/'danh_gia_ai_gd6.py'),baseline_sha256=T.sha(root/'AR1_TRAIN_V5/baseline.py'),baseline_core_sha256=T.sha(root/'AR1_TRAIN_V5/core.py'),policy=chosen,baseline=B4,device=str(device))
    return det,oldgeom,old_hashes(T.csvread(g3),manifest),evidence

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--project',type=Path,default=Path('.')); p.add_argument('--training-dir',type=Path,default=Path('ket_qua_ai_sim')); p.add_argument('--gd6-dir',type=Path,default=Path('ket_qua_gd6')); p.add_argument('--gd4-dir',type=Path,default=Path('data_gd4_1200')); p.add_argument('--mode',choices=('fresh','loop'),default='fresh'); p.add_argument('--fresh-dir',type=Path,default=Path('ket_qua_gd7_fresh')); p.add_argument('--device',choices=('auto','cpu','cuda'),default='auto'); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    root=a.project.resolve(); out=(root/a.out).resolve(); out.mkdir(parents=True,exist_ok=False); result=dict(status='BLOCKED',scope='virtual MuJoCo simulation only; no physical robot or welding interface',mode=a.mode)
    try:
        import mujoco as mj
        torch.set_num_threads(4); device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
        det,oldgeom,old,evidence=load_inputs(root,root/a.training_dir,root/a.gd6_dir,root/a.gd4_dir,device); result['evidence']=evidence
        plans=scene_plan('fresh',oldgeom)
        if a.mode=='fresh':
            T.save(out/'plan.json',plans); result.update(fresh_bench(root,plans,det,old,out,mj)); result['next_gate']='READY_FOR_VIRTUAL_LOOP' if result['status']=='PASS' else 'HOLD'
        else:
            prior=T.read(root/a.fresh_dir/'summary.json'); T.need(prior['status']=='PASS' and prior['next_gate']=='READY_FOR_VIRTUAL_LOOP' and prior['evidence']==evidence,'Fresh benchmark missing, failed or evidence changed')
            T.need(T.read(root/a.fresh_dir/'plan.json')==plans,'Fresh plan changed'); oldgeom.update(p['geometry_sha256'] for p in plans)
            plans=scene_plan('loop',oldgeom); T.save(out/'plan.json',plans); allrows=[]; per={}
            for p1 in plans:
                for method in ('B4','AI'):
                    print('VIRTUAL:',p1['group_id'],method,flush=True); rr=virtual_loop(root,p1,det,method,out,mj); allrows.extend(rr); per[p1['group_id']+'_'+method]=loop_metrics(rr)
            T.csvsave(out/'all_frames.csv',allrows)
            for p1 in plans: trajectory_plot(allrows,p1['group_id'],out)
            metrics={m:loop_metrics([r for r in allrows if r['method']==m]) for m in ('AI','B4')}; ai=metrics['AI']
            # Proposed gate, not an instructor standard. Evaluate every scored region incl holds.
            checks=dict(coverage=all(v['tracking_frames']>=20 for k,v in per.items()),mae=ai['MAE_tracking_mm'] is not None and ai['MAE_tracking_mm']<=3,maximum=ai['Max_tracking_mm'] is not None and ai['Max_tracking_mm']<=8,lost=ai['queue_lost_pct'] is not None and ai['queue_lost_pct']<=10,cycle_p95=ai['compute_cycle_ms']['p95']<=50,clamp=ai['clamped_cycles']==0,per_scenario_accuracy=all(v['MAE_tracking_mm'] is not None and v['MAE_tracking_mm']<=3 and v['Max_tracking_mm']<=8 for k,v in per.items() if k.endswith('_AI')))
            acquisition_metrics={}
            for k in per:
                rr=[r for r in allrows if r['group_id']+'_'+r['method']==k]
                acquisition_metrics[k]=dict(total_observations=sum(r['attempt_count'] for r in rr),first_rejected=sum(not r['first_camera_accepted'] for r in rr),recovered=sum(r['retry_recovered'] for r in rr),final_rejected=sum(not r['camera_accepted'] for r in rr),max_attempts=max(r['attempt_count'] for r in rr))
            result.update(status='PASS' if all(checks.values()) else 'FAIL',checks=checks,metrics=metrics,by_run=per,acquisition_protocol=ACQUISITION_PROTOCOL,acquisition_by_run=acquisition_metrics,fresh_report_sha256=T.sha(root/a.fresh_dir/'summary.json'),next_gate='READY_FOR_DEMO_REVIEW' if all(checks.values()) else 'HOLD')
        result['limitations']=['Flat workpieces only; lap target is upper edge. Effects synthetic; no physical welding.', 'Fresh scenes use different exact geometry hashes; perceptual screening is not proof of physical independence. Fresh positive metrics exclude near-old images; negative diagnostics may repeat missing frames.', 'B4 fixed existing default parameters; no tuning on fresh or loop data. Comparison is not proof of best possible B4.', 'Virtual X sweep prescribed and continues during lost observations; virtual Y holds on invalid queued sample. This is a simulation experiment, not a hardware safety policy.', 'Timing includes synchronous inference, render, virtual command calculation and physics as separately indicated. Excludes audit segmentation, disk I/O, GUI, wall-clock pacing and reporting. Compute FPS is not guaranteed sustained real-time display FPS.', 'V4 loop is a revised fixed-pose multi-observation regression, not the original single-observation benchmark or an independent test. Alternative synthetic effect indices do not represent elapsed physics time; all render/inference attempts are included in compute latency. Original failures must remain archived. No physical acquisition or real-time guarantee.', 'No actual checkpoint quality or loop results inferred from unit tests.']
    except (FileNotFoundError,ModuleNotFoundError,T.Blocked) as e: result.update(status='BLOCKED',next_gate='HOLD',error=str(e),traceback=traceback.format_exc())
    except Exception as e: result.update(status='FAIL',next_gate='HOLD',error=str(e),traceback=traceback.format_exc())
    T.save(out/'summary.json',result); print(json.dumps({k:v for k,v in result.items() if k in ('status','next_gate','metrics','checks','error')},indent=2),flush=True); print('RESULT:',result['status'],'OUTPUT:',out,flush=True); return 0 if result['status']=='PASS' else 1

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8',errors='backslashreplace')
    raise SystemExit(main())
