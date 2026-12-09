"""AR1: GD4-only offline centerline fine tuning in simulation. No robot actuation."""
import argparse, csv, hashlib, itertools, json, math, random, sys, time, traceback, subprocess
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

SPLITS=('train','val','test')
SIZE=(240,180)
MODES=('sach','bong','phan-xa','xuoc','dom','cam-bien','loa','dao-tuong-phan','nhap-nhay','tia','khoi','mo','che-khuat','mat-anh','chuoi')
class Blocked(Exception): pass

def need(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def csvread(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def save(p,obj): Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def csvsave(p,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
def flag(r,k): return str(r.get(k,''))=='1'
def path(base,r,k): return (base/Path(r[k])).resolve()
def checked(p,h):
    need(bool(h) and sha(p)==h,'Hash mismatch: '+str(p)); return p

def setup(root):
    sys.path.insert(0,str(root)); sys.path.insert(0,str(root/'AR1_TRAIN_V5'))
    from model import SmallUNet
    from hieu_chuan import CameraGeometry
    from kiem_tra_600_gd3 import fingerprint
    return SmallUNet,CameraGeometry,fingerprint

def letter(im,nearest=False):
    W,H=SIZE; w,h=im.size; s=min(W/w,H/h); nw,nh=max(1,round(w*s)),max(1,round(h*s)); x,y=(W-nw)//2,(H-nh)//2
    res=Image.new('L',SIZE); res.paste(im.convert('L').resize((nw,nh),Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR),(x,y))
    valid=np.zeros((H,W),np.float32); valid[y:y+nh,x:x+nw]=1
    return np.asarray(res,dtype=np.float32)/255,valid,(nw/w,nh/h,x,y,w,h)
def mapped(p,t): return ((float(p[0])+.5)*t[0]-.5+t[2],(float(p[1])+.5)*t[1]-.5+t[3])
def unmapped(p,t): return ((p[0]-t[2]+.5)/t[0]-.5,(p[1]-t[3]+.5)/t[1]-.5)
def crosses(segments,y):
    xs=[]
    for seg in segments:
        for a,b in zip(seg,seg[1:]):
            if min(a[1],b[1])<=y<max(a[1],b[1]): xs.append(a[0]+(b[0]-a[0])*(y-a[1])/(b[1]-a[1]))
    unique=[]
    for x in sorted(xs):
        if not unique or abs(x-unique[-1])>1: unique.append(x)
    return unique

def make_sample(r,base,camclass):
    p=path(base,r,'image_path'); src=r['source_type']; img=Image.open(p).convert('RGB'); x,valid,t=letter(img); W,H=SIZE
    y=np.zeros_like(x); v=valid.copy(); refs=[]; cam=tcp=mm=None; missing=False
    if src=='SIMULATION_GD4':
        d=read(checked(path(base,r,'label_path'),r['label_sha256'])); c=d['camera']; tcp=np.array(d['tcp_xyz_m']); cam=camclass(W,H,c['fx'],c['fy'],c['origin_m'],c['rotation'])
        need(img.size==SIZE and d['sample_id']==r['sample_id'] and d['group_id']==r['group_id'] and d['mask_semantics']=='CENTERLINE_BAND_5PX_NOT_GAP_MASK','GD4 schema mismatch')
        y,_v,_t=letter(Image.open(checked(path(base,r,'mask_path'),r['mask_sha256'])),True)
        ig,_,_=letter(Image.open(checked(path(base,r,'ignore_path'),r['ignore_sha256'])),True); v[ig>.5]=0
        missing=flag(r,'frame_missing');
        if flag(r,'candidate_for_center'):
            u,yy=float(r['u_gt_px']),float(r['v_gt_px']); need(abs(yy-cam.cy)<1e-5,'GD4 target must be optical row'); refs=[(u,yy)]
        if flag(r,'candidate_for_mm'):
            mm=float(r['offset_y_mm']); need(r['calibration_id']=='GD2_GD3_70MM_PLANAR' and float(r['warp_mm'])==0 and abs(float(r['lookahead_mm'])-70)<.01,'Invalid planar label')
            need(abs(float(cam.offset_y_mm(refs[0],tcp,.17))-mm)<1e-6,'GD4 mm mismatch')
    elif src=='PUBLIC_IMAGE':
        need(not r['offset_y_mm'] and not r['calibration_id'],'Public mm not allowed')
        seg=json.loads(r['centerline_segments'] or '[]'); ig=json.loads(r['ignore_polygons'] or '[]')
        m=Image.new('L',SIZE); dr=ImageDraw.Draw(m)
        for s in seg:
            if len(s)>=2: dr.line([mapped(p,t) for p in s],fill=255,width=5)
        y=np.asarray(m,dtype=np.float32)/255
        ignore=Image.new('L',SIZE); dr=ImageDraw.Draw(ignore)
        for poly in ig: dr.polygon([mapped(p,t) for p in poly],fill=255)
        v[np.asarray(ignore)>0]=0
        # Public score in ORIGINAL pixels at fixed rows; ambiguous intersections excluded.
        for row in range(0,img.height,8):
            xs=crosses(seg,row)
            if len(xs)==1:
                u,yy=mapped((xs[0],row),t); ix,iy=int(round(u)),int(round(yy))
                if 0<=ix<W and 0<=iy<H and v[iy,ix]>0: refs.append((xs[0],float(row)))
    elif src=='SIMULATION_LEGACY':
        need(img.size==SIZE and r['calibration_id']=='V6_LEGACY_TILTED','Legacy schema')
        # Legacy has only a verified point at the optical row, not a centerline band.
        u,yy=float(r['u_gt_px']),float(r['v_gt_px']); refs=[(u,yy)]; need(abs(yy-89.5)<1e-5,'Legacy reference row')
        v[:]=0; v[89:91,:]=1; y[89:91,max(0,round(u)-2):min(W,round(u)+3)]=1
        # Recover the original pose from the GD2 label table (not the new calibration).
        label=checked(path(base,r,'label_path'),r['label_sha256']); rows=csvread(label)
        matches=[a for a in rows if Path(a['image']).name==p.name]; need(len(matches)==1,'Legacy pose missing')
        q=np.array(json.loads(matches[0]['pose_xyz_joint_m'])); tcp=np.array([q[0]-.2,q[1]-.15,.4-q[2]])
        a=np.array([0.,-1.,0.]); b=np.array([.85,0.,-.52]); b/=np.linalg.norm(b)
        cam=camclass.from_fovy(W,H,50,tcp+[.07,0,.09],np.column_stack((a,b,np.cross(a,b))))
        if flag(r,'use_for_mm'):
            mm=float(r['offset_y_mm']); need(abs(float(cam.offset_y_mm((u,yy),tcp,.17))-mm)<1e-6,'Legacy mm mismatch')
    else: raise ValueError('Unknown source: '+src)
    return dict(row=r,image_path=str(p),rgb=img,x=x,y=y,v=v,t=t,valid=valid,refs=refs,cam=cam,tcp=tcp,mm=mm,missing=missing)

def scope_gate(g3,g4):
    s3=read(g3.parent/'summary.json'); s4=read(g4/'summary.json'); v4=read(g4/'kiem_tra_gd4.json'); ctx=read(g4/'context.json'); e=ctx['evidence']; m4=g4/'manifest_gd4.csv'
    if s3.get('status')!='PASS' or s3.get('gd2_gate') is not True or s4.get('status')!='PASS' or v4.get('status')!='PASS': raise Blocked('Actual GD3/GD4 technical acceptance required')
    if not (e.get('scope')=='GD4_SIMULATION_ONLY' and e.get('old_data_training_approved') is False and e.get('gd31_visual_review_declared') is True and s4.get('data_scope')==v4.get('data_scope')=='GD4_SIMULATION_ONLY'): raise Blocked('Use updated GD4 simulation-only generation and verification')
    need(e.get('gd3_training_gate')==s3.get('training_gate'),'GD3 gate changed')
    need(Path(e['manifest']).resolve()==g3,'GD3 manifest path differs from generation')
    need(s3['manifest_sha256']==e['manifest_sha256']==sha(g3) and s4['manifest_sha256']==v4['manifest_sha256']==sha(m4),'Manifest hash changed')
    need(e['summary_sha256']==sha(g3.parent/'summary.json'),'GD3 summary changed')
    need(s4['context_sha256']==v4['context_sha256']==sha(g4/'context.json'),'GD4 context changed')
    if v4.get('pretrain_mm_coverage_ok') is not True: raise Blocked('GD4 mm support insufficient; inspect candidate counts and groups')
    return s3,s4,v4,ctx

def audit_inputs(a,root,fp,camclass,out):
    g3=(root/Path(a.gd3_manifest)).resolve(); g4=(root/Path(a.gd4_dir)).resolve(); m4=g4/'manifest_gd4.csv'
    if not a.visual_review_pass: raise Blocked('Review actual GD4 images and labels first; then --visual-review-pass')
    s3,s4,v4,ctx=scope_gate(g3,g4)
    # Existing verifier replays labels/masks, checks old evidence, duplicate screening and group splits.
    with (out/'gd4_verify.log').open('w',encoding='utf-8') as log:
        rc=subprocess.run([sys.executable,str(root/'sinh_du_lieu_gd4.py'),'--project',str(root),'--mode','verify','--out',str(g4)],cwd=root,stdout=log,stderr=subprocess.STDOUT).returncode
    need(rc==0,'GD4 verify failed; see gd4_verify.log')
    s3,s4,v4,ctx=scope_gate(g3,g4)
    r3=csvread(g3); r4=csvread(m4); need(len(r4)==1200 and len(r3)==s3['manifest_rows'],'Counts mismatch')
    need(len({r['sample_id'] for r in r3+r4})==len(r3+r4),'Duplicate ID')
    used=[]; diagnostic=[]; groups=defaultdict(set); hashrows=[]
    omitted=[dict(sample_id=r['sample_id'],reason='GD3_REFERENCE_ONLY_NOT_USED') for r in r3]
    for r in r4:
        sp=r['split']; need(r['source_type']=='SIMULATION_GD4','Unexpected source in GD4')
        need(r['planned_split'] in SPLITS and bool(r['group_id']),'Missing planned split/group')
        groups[r['group_id']].add(r['planned_split'])
        if sp not in SPLITS:
            need(sp=='excluded','Unknown split')
            omitted.append(dict(sample_id=r['sample_id'],reason=r['reason']))
            if r['planned_split']=='test' and r['visibility'] in ('MISSING','EFFECT_OCCLUDED','GEOMETRY_OCCLUDED'):
                diagnostic.append(make_sample(r,g4,camclass))
            continue
        need(flag(r,'candidate_for_center') and sp==r['planned_split'],'GD4 invalid candidate')
        p=path(g4,r,'image_path'); im,raw,pix,ph,_=fp(p)
        need((raw,pix,f'{ph:016x}')==(r['sha256_file'],r['pixel_sha256'],r['phash']),'Image changed: '+str(p))
        hashrows.append((r,[(pix,ph),(r['clean_pixel_sha256'],int(r['clean_phash'],16))]))
        sm=make_sample(r,g4,camclass)
        need(sm['v'].any() and (sm['y']*sm['v']).any() and len(sm['refs'])==1,'Empty visible target: '+r['sample_id'])
        used.append(sm)
    need(len(groups)==60 and all(len(s)==1 for s in groups.values()),'Group count/leakage')
    for (a1,ha),(b1,hb) in itertools.combinations(hashrows,2):
        for pa,aa in ha:
            for pb,bb in hb:
                need(pa!=pb and (a1['split']==b1['split'] or (aa^bb).bit_count()>4),'Active duplicate/cross-split near duplicate: '+a1['sample_id']+' '+b1['sample_id'])
    for sp in SPLITS:
        mm=[s for s in used if s['row']['split']==sp and s['mm'] is not None]
        need(len(mm)>=max(10,a.min_mm) and len({s['row']['group_id'] for s in mm})>=3,'Insufficient GD4 mm samples/groups in '+sp)
    csvsave(out/'training_manifest.csv',[dict(sample_id=s['row']['sample_id'],split=s['row']['split'],group_id=s['row']['group_id'],source_type=s['row']['source_type'],image_path=s['image_path'],pixel_sha256=s['row']['pixel_sha256'],label_sha256=s['row']['label_sha256'],mm_available=int(s['mm'] is not None)) for s in used]); csvsave(out/'omitted.csv',omitted)
    return used,diagnostic,dict(data_scope='GD4_SIMULATION_ONLY',old_data_training_approved=False,gd3_training_gate=s3.get('training_gate'),gd3_manifest=str(g3),gd3_sha256=sha(g3),gd4_manifest=str(m4),gd4_sha256=sha(m4),gd4_verify_sha256=sha(g4/'kiem_tra_gd4.json'),counts=dict(Counter(s['row']['split']+':'+s['row']['source_type'] for s in used)),mm_counts=dict(Counter(s['row']['split'] for s in used if s['mm'] is not None)))

class Samples(Dataset):
    def __init__(self,rows): self.rows=rows
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        s=self.rows[i]; return tuple(torch.from_numpy(s[k].copy())[None] for k in ('x','y','v'))

def loss_fn(z,y,v):
    p=z.sigmoid(); b=F.binary_cross_entropy_with_logits(z,y,reduction='none',pos_weight=z.new_tensor(12.)); b=(b*v).sum()/v.sum().clamp_min(1)
    dice=1-(2*(p*y*v).sum((1,2,3))+1)/((p*v).sum((1,2,3))+(y*v).sum((1,2,3))+1)
    return b+dice.mean()
def row_center(prob,y,valid,threshold):
    if not 0<=y<=prob.shape[0]-1: return None,0.
    a=int(math.floor(y)); b=min(a+1,prob.shape[0]-1); p=((1-y+a)*prob[a]+(y-a)*prob[b])*valid[a]*valid[b]
    peak=float(p.max()); ix=int(p.argmax())
    if peak<threshold: return None,peak
    above=p>=max(threshold,peak*.55); l=ix; r=ix
    while l>0 and above[l-1]: l-=1
    while r+1<len(p) and above[r+1]: r+=1
    if r-l+1>20 or above[:l].any() or above[r+1:].any(): return None,peak
    w=p[l:r+1].astype(np.float64); return float(np.dot(np.arange(l,r+1),w)/w.sum()),peak

def sync(device):
    if device.type=='cuda': torch.cuda.synchronize(device)
@torch.inference_mode()
def forward_rows(net,rows,device):
    net.eval(); results=[]
    for _ in range(5): net(torch.zeros(1,1,SIZE[1],SIZE[0],device=device)); sync(device)
    for s in rows:
        sync(device); start=time.perf_counter(); arr,_,_=letter(s['rgb']); x=torch.from_numpy(arr.copy())[None,None].to(device); sync(device); t=time.perf_counter()
        prob=net(x).sigmoid(); sync(device); end=time.perf_counter(); pr=prob[0,0].cpu().numpy(); sync(device)
        results.append((s,pr,(end-t)*1000,(time.perf_counter()-start)*1000))
    return results

def predict(s,prob,threshold,y):
    # No GT, ignore mask, or simulated visibility is used for prediction.
    if np.ptp(s['x'])<1/255: return None,0.
    return row_center(prob,y,s['valid'],threshold)

def evaluate(cache,threshold,diagnostic=False):
    rows=[]
    for s,pr,ms,pipe in cache:
        r=s['row']; src=r['source_type']; t=s['t']; ref=s['refs']; start=time.perf_counter()
        base=dict(sample_id=r['sample_id'],group_id=r['group_id'],split=r.get('planned_split',r['split']) if diagnostic else r['split'],source_type=src,source=r['source'],effect=r.get('effect') or 'unknown',active_effect=r.get('active_effect') or r.get('effect') or 'unknown',arc_effect=r.get('arc_effect',''),visibility=r['visibility'],diagnostic=int(diagnostic),inference_ms=ms,expected_points=len(ref),detected_points=0,abs_pixel_errors=[],gt_mm=s['mm'],pred_mm=None,abs_error_mm=None,confidence=None,false_accept=None)
        # Operational point is fixed optical row for simulations; public evaluated at annotated fixed rows.
        if src!='PUBLIC_IMAGE':
            u,conf=predict(s,pr,threshold,(SIZE[1]-1)/2); base['confidence']=conf
            if ref and u is not None:
                base['detected_points']=1; base['abs_pixel_errors']=[abs(u-ref[0][0])]
                if s['mm'] is not None:
                    pred=float(s['cam'].offset_y_mm((u,(SIZE[1]-1)/2),s['tcp'],.17)); base.update(pred_mm=pred,abs_error_mm=abs(pred-s['mm']))
            if diagnostic: base['false_accept']=int(u is not None)
        else:
            for gx,gy in ref:
                _, yy=mapped((gx,gy),t); u,_=predict(s,pr,threshold,yy)
                if u is not None:
                    ux,_=unmapped((u,yy),t); base['abs_pixel_errors'].append(abs(ux-gx)); base['detected_points']+=1
            if r['visibility']=='NO_SEAM': base['false_accept']=int(predict(s,pr,threshold,(SIZE[1]-1)/2)[0] is not None)
        base['inference_decode_ms']=pipe+(time.perf_counter()-start)*1000; rows.append(base)
    return rows

def metrics(rows):
    mm=[r for r in rows if r['gt_mm'] is not None]; errors=[r['abs_error_mm'] for r in mm if r['abs_error_mm'] is not None]; px=[e for r in rows for e in r['abs_pixel_errors']]; expected=sum(r['expected_points'] for r in rows); detected=sum(r['detected_points'] for r in rows); neg=[r['false_accept'] for r in rows if r['false_accept'] is not None]; ms=[r['inference_ms'] for r in rows]; pipe=[r['inference_decode_ms'] for r in rows]
    return dict(frames=len(rows),groups=len({r['group_id'] for r in rows}),mm_expected=len(mm),mm_detected=len(errors),MAE_mm=float(np.mean(errors)) if errors else None,RMSE_mm=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,Max_Error_mm=max(errors) if errors else None,mm_lost_pct=100*(len(mm)-len(errors))/len(mm) if mm else None,pixel_points=expected,pixel_detected=detected,MAE_px=float(np.mean(px)) if px else None,point_lost_pct=100*(expected-detected)/expected if expected else None,negative_frames=len(neg),false_accept_pct=100*sum(neg)/len(neg) if neg else None,mean_inference_ms=float(np.mean(ms)) if ms else None,p95_inference_ms=float(np.percentile(ms,95)) if ms else None,p95_inference_decode_ms=float(np.percentile(pipe,95)) if pipe else None,inference_decode_fps=1000/float(np.mean(pipe)) if pipe and np.mean(pipe)>0 else None)
def grouped(rows):
    ans={'all':metrics(rows)}
    for field in ('source_type','source','effect','active_effect','visibility','arc_effect'):
        vals=set(r[field] for r in rows)
        if field=='source_type': vals.update(('PUBLIC_IMAGE','SIMULATION_LEGACY','SIMULATION_GD4'))
        if field=='arc_effect': vals.update(('0','1'))
        if field in ('effect','active_effect'): vals.update(MODES)
        for v in sorted(vals): ans[field+':'+v]=metrics([r for r in rows if r[field]==v])
    for src in sorted({r['source_type'] for r in rows}):
        for eff in MODES: ans['source_effect:'+src+':'+eff]=metrics([r for r in rows if r['source_type']==src and r['active_effect']==eff])
    return ans

def fit(a,net,used,diag,device,out,context):
    train=[s for s in used if s['row']['split']=='train']; val=[s for s in used if s['row']['split']=='val']; test=[s for s in used if s['row']['split']=='test']; opt=torch.optim.AdamW(net.parameters(),lr=a.lr)
    loader=DataLoader(Samples(train),batch_size=a.batch,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(a.seed)); hist=[]; best=float('inf'); chosen=None
    for ep in range(1,a.epochs+1):
        net.train(); ls=[]
        for x,y,v in loader:
            x,y,v=x.to(device),y.to(device),v.to(device); opt.zero_grad(set_to_none=True); loss=loss_fn(net(x),y,v); need(torch.isfinite(loss).item(),'Nonfinite loss'); loss.backward(); opt.step(); ls.append(float(loss.detach()))
        cache=forward_rows(net,val,device); options=[]
        for th in (.25,.35,.45,.55,.65,.75):
            rr=evaluate(cache,th); m=metrics([r for r in rr if r['source_type']=='SIMULATION_GD4']); n=m['mm_expected']; e=[r['abs_error_mm'] for r in rr if r['source_type']=='SIMULATION_GD4' and r['gt_mm'] is not None and r['abs_error_mm'] is not None]; score=(sum(e)+20*(n-len(e)))/n; options.append((score,th,m))
        score,th,m=min(options,key=lambda z:(z[0],z[1])); hist.append(dict(epoch=ep,train_loss=float(np.mean(ls)),val_penalized_mm=score,threshold=th,val_MAE_mm=m['MAE_mm'],val_mm_lost_pct=m['mm_lost_pct'])); csvsave(out/'history.csv',hist); print(hist[-1],flush=True)
        if score<best:
            best=score; chosen=ep; torch.save(dict(state_dict=net.state_dict(),config=dict(base=a.base,width=SIZE[0],height=SIZE[1],threshold=th,epoch=ep,mask_semantics='CENTERLINE_BAND',selection='VAL_ONLY_PENALIZED_MM',context=context)),out/'best.pt')
    torch.save(dict(state_dict=net.state_dict(),config=dict(base=a.base,width=SIZE[0],height=SIZE[1],epoch=a.epochs,mask_semantics='CENTERLINE_BAND',note='last epoch; use best.pt for inference')),out/'last.pt')
    ck=torch.load(out/'best.pt',map_location=device,weights_only=True); net.load_state_dict(ck['state_dict']); th=ck['config']['threshold']
    vr=evaluate(forward_rows(net,val,device),th); tr=evaluate(forward_rows(net,test,device),th); dr=evaluate(forward_rows(net,diag,device),th,True) if diag else []
    csvsave(out/'test_predictions.csv',tr); csvsave(out/'val_predictions.csv',vr); csvsave(out/'loss_diagnostics.csv',dr)
    vm=metrics([r for r in vr if r['source_type']=='SIMULATION_GD4']); tm=metrics([r for r in tr if r['source_type']=='SIMULATION_GD4']); checks={}
    for name,m in [('val',vm),('test',tm)]:
        checks[name+'_support']=m['mm_expected']>=a.min_mm and len({r['group_id'] for r in (vr if name=='val' else tr) if r['source_type']=='SIMULATION_GD4' and r['gt_mm'] is not None})>=3
        checks[name+'_mae']=m['MAE_mm'] is not None and m['MAE_mm']<=a.mae_limit; checks[name+'_max']=m['Max_Error_mm'] is not None and m['Max_Error_mm']<=a.max_limit; checks[name+'_lost']=m['mm_lost_pct'] is not None and m['mm_lost_pct']<=a.lost_limit
    checks['test_latency']=tm['p95_inference_decode_ms'] is not None and tm['p95_inference_decode_ms']<=a.ms_limit
    return dict(status='PASS' if all(checks.values()) else 'FAIL',scope='GD4 simulation-only offline vision; no physical or closed-loop certification',checks=checks,selected_epoch=chosen,threshold=th,best_sha256=sha(out/'best.pt'),val=grouped(vr),test=grouped(tr),loss_diagnostics=grouped(dr),limits=dict(MAE_mm=a.mae_limit,Max_Error_mm=a.max_limit,lost_pct=a.lost_limit,p95_ms=a.ms_limit,min_mm=a.min_mm),context=context,limitations=['mm errors conditional on valid prediction; loss reported separately; mixed all-source metrics are descriptive, GD4 is primary','Public images: pixels only; no mm conversion','Legacy metrics use old camera and are not independent of prior experiments','Diagnostic excluded test-group frames are not certified independent; no fitting on them','Missing frames are rejected via image uniformity guard; no claim of physical tracking','Timing includes grayscale conversion/letterbox from decoded RGB in RAM, transfer, inference and postprocessing; excludes disk decoding, render, FIFO and control','Only fresh GD4 held-out candidate groups are primary benchmark; pHash does not prove physical independence'])

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--project',type=Path,default=Path('.')); p.add_argument('--gd3-manifest',required=True); p.add_argument('--gd4-dir',required=True); p.add_argument('--out',type=Path); p.add_argument('--mode',choices=['audit','train'],default='audit'); p.add_argument('--visual-review-pass',action='store_true'); p.add_argument('--init',type=Path,help='Optional trusted V5/V6 checkpoint'); p.add_argument('--epochs',type=int,default=25); p.add_argument('--batch',type=int,default=8); p.add_argument('--base',type=int,default=8); p.add_argument('--lr',type=float,default=.0002); p.add_argument('--seed',type=int,default=42); p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto'); p.add_argument('--mae-limit',type=float,default=3); p.add_argument('--max-limit',type=float,default=8); p.add_argument('--lost-limit',type=float,default=10); p.add_argument('--ms-limit',type=float,default=40); p.add_argument('--min-mm',type=int,default=10); a=p.parse_args(); root=a.project.resolve(); out=(root/(a.out or Path('ket_qua_ai_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')))).resolve(); out.mkdir(parents=True,exist_ok=False); report={'status':'BLOCKED'}
    try:
        need(a.epochs>0 and a.batch>0 and a.base>0 and a.base%4==0 and a.lr>0 and a.min_mm>0,'Invalid training arguments'); need(all(math.isfinite(v) and v>0 for v in (a.lr,a.mae_limit,a.max_limit,a.ms_limit)) and 0<=a.lost_limit<=100,'Invalid limits'); random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.set_num_threads(4)
        cls,cam,fp=setup(root); used,diag,ctx=audit_inputs(a,root,fp,cam,out); ctx.update(script_sha256=sha(__file__),model_sha256=sha(root/'AR1_TRAIN_V5/model.py'),calibration_sha256=sha(root/'hieu_chuan.py'),seed=a.seed,init_sha256=None)
        if a.mode=='audit': report=dict(status='AUDIT_PASS',context=ctx,diagnostic_frames=len(diag),note='No training run')
        else:
            device=torch.device('cuda' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device); net=cls(a.base).to(device)
            if a.init:
                with torch.serialization.safe_globals([torch.torch_version.TorchVersion]): ck=torch.load(a.init,map_location='cpu',weights_only=True)
                need(ck['config']['base']==a.base,'Checkpoint base mismatch'); net.load_state_dict(ck['state_dict'],strict=True); ctx['init_sha256']=sha(a.init)
            ctx.update(device=str(device),torch_version=str(torch.__version__),epochs=a.epochs,batch=a.batch,lr=a.lr); report=fit(a,net,used,diag,device,out,ctx)
    except (Blocked,FileNotFoundError,ModuleNotFoundError) as e: report.update(status='BLOCKED',error=str(e),traceback=traceback.format_exc())
    except Exception as e: report.update(status='FAIL',error=str(e),traceback=traceback.format_exc())
    save(out/'summary.json',report); print('RESULT:',report['status'],'OUTPUT:',out,flush=True); return 0 if report['status'] in ('PASS','AUDIT_PASS') else 1
if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8',errors='backslashreplace')
    raise SystemExit(main())
