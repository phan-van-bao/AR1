"""Offline image-segmentation experiment. No motion output or deployment approval."""
import argparse,csv,json,hashlib,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.fft import dctn
from scipy.ndimage import distance_transform_edt
ROOT=Path(__file__).resolve().parent; V5=ROOT/'AR1_TRAIN_V5'; AUD=ROOT/'ra_soat_600'; SIZE=(160,120)
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rs):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
def need(ok,msg):
    if not ok:raise ValueError(msg)
def sample(im,d):
    w,h=im.size;W,H=SIZE;s=min(W/w,H/h);nw,nh=max(1,round(w*s)),max(1,round(h*s));ox,oy=(W-nw)//2,(H-nh)//2
    x=Image.new('L',SIZE);x.paste(im.convert('L').resize((nw,nh),Image.Resampling.BILINEAR),(ox,oy));v=np.zeros((H,W),bool);v[oy:oy+nh,ox:ox+nw]=True;m=Image.new('L',SIZE);c=Image.new('L',SIZE);ig=Image.new('L',SIZE)
    def coords(ps):return [(round((float(a)+.5)*nw/w-.5+ox),round((float(b)+.5)*nh/h-.5+oy)) for a,b in ps]
    for seg in d['centerline_segments']:
        if len(seg)>=2:ImageDraw.Draw(m).line(coords(seg),fill=255,width=3);ImageDraw.Draw(c).line(coords(seg),fill=255,width=1)
    for poly in d.get('ignore_polygons',[]):
        if len(poly)>=3:ImageDraw.Draw(ig).polygon(coords(poly),fill=255)
    v &= np.asarray(ig)==0;return np.asarray(x).copy(),(np.asarray(m)>0)&v,v,(np.asarray(c)>0)&v

def prepare():
    rs=rows(AUD/'review_manifest.csv');need(len(rs)==600 and len({r['id'] for r in rs})==600,'600 unique IDs required');ds=read(AUD/'review_decisions.json') if (AUD/'review_decisions.json').exists() else {};parent={r['id']:r['id'] for r in rs}
    def find(a):
        while a!=parent[a]:parent[a]=parent[parent[a]];a=parent[a]
        return a
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[b]=a
    gmap={};hs=[];items=[];omit=[];seen=set()
    for r in rs:
        i=r['id'];lp=V5/'nhan_da_ra'/f'AR1_{int(i):04d}.json';d=read(lp)
        with Image.open(V5/'data'/r['image']) as f:im=f.convert('RGB')
        pix=hashlib.sha256(im.tobytes()+str(im.size).encode()).hexdigest();need(sha(lp)==r['label_sha256'] and pix==r['pixel_sha256'],'Changed input '+i)
        co=dctn(np.asarray(im.convert('L').resize((32,32)),dtype=float),norm='ortho')[:8,:8].ravel()[1:];ph=int(''.join('1' if x else '0' for x in co>np.median(co)),2);hs.append((i,pix,ph));rv=ds.get(i,{})
        if rv:need(rv.get('label_sha256')==r['label_sha256'] and rv.get('pixel_sha256')==pix,'Stale review '+i)
        g=str(d.get('group_id') or rv.get('group') or '').strip()
        if g:
            if g in gmap:union(i,gmap[g])
            else:gmap[g]=i
        reason=''
        if r['label_status']!='CO_RANH' or r['structural_errors']:reason='EXCLUDED_LABEL_OR_STRUCTURE'
        elif rv.get('decision') in ('REJECT','NEEDS_EDIT'):reason='REVIEW_REJECT_OR_EDIT'
        elif pix in seen:reason='EXACT_DUPLICATE'
        if reason:omit.append(dict(id=i,reason=reason));continue
        x,y,v,c=sample(im,d)
        if not c.any():omit.append(dict(id=i,reason='EMPTY_CENTERLINE'));continue
        seen.add(pix);items.append(dict(id=i,domain='real',kind=r['kind'],source=r['source'],review=rv.get('decision','PROVISIONAL'),image=r['image'],pixel_sha256=pix,label_sha256=r['label_sha256'],x=x,y=y,v=v,c=c))
    need(not set(ds)-set(parent),'Unknown review ID');pairs=0
    for j,(a,pa,ha) in enumerate(hs):
        for b,pb,hb in hs[:j]:
            if pa==pb or (ha^hb).bit_count()<=4:union(a,b);pairs+=1
    by=defaultdict(list)
    for r in items:by[find(r['id'])].append(r)
    kinds=sorted({r['kind'] for r in items});keys=sorted(by);target=np.array([.7,.15,.15])[:,None]*np.array([sum(r['kind']==k for r in items) for k in kinds])[None,:];counts={g:np.array([sum(r['kind']==k for r in by[g]) for k in kinds]) for g in keys};rng=np.random.default_rng(42);best=None
    for _ in range(32):
        acc=np.zeros_like(target);assign={}
        for g in rng.permutation(keys):
            delta=(((acc+counts[g]-target)/np.maximum(target,1))**2-((acc-target)/np.maximum(target,1))**2).sum(axis=1);j=int(np.argmin(delta));acc[j]+=counts[g];assign[g]=('train','val','test')[j]
        score=np.sum(((acc-target)/np.maximum(target,1))**2)
        if np.min(acc)>0 and (best is None or score<best[0]):best=(score,assign)
    need(best is not None,'Insufficient split support')
    for r in items:r.update(group='SIMILARITY_'+find(r['id']),split=best[1][find(r['id'])])
    return items,omit,pairs,hs

def add_sim(base,real_hashes):
    """Optional auxiliary synthetic images for offline training only; no control gate."""
    base=base.resolve();mp=base/'manifest_gd4.csv';a=read(base/'summary.json');b=read(base/'kiem_tra_gd4.json')
    need(a.get('status')==b.get('status')=='PASS' and a.get('manifest_sha256')==b.get('manifest_sha256')==sha(mp),'GD4 reports missing or stale')
    rr=rows(mp);need(len(rr)==1200 and len({r['sample_id'] for r in rr})==1200,'Expected 1200 unique GD4 rows');g=defaultdict(set)
    for r in rr:g[r['group_id']].add(r['planned_split'])
    need(len(g)==60 and all(len(v)==1 and v<= {'train','val','test'} for v in g.values()),'GD4 group mismatch')
    def checked(rel,digest):
        p=(base/rel).resolve();need(p.is_relative_to(base) and sha(p)==digest,'Changed GD4 input '+str(rel));return p
    def fingerprint(im):
        co=dctn(np.asarray(im.convert('L').resize((32,32)),dtype=float),norm='ortho')[:8,:8].ravel()[1:];return hashlib.sha256(im.tobytes()+str(im.size).encode()).hexdigest(),int(''.join('1' if x else '0' for x in co>np.median(co)),2)
    def readrgb(p):
        with Image.open(p) as f:return f.convert('RGB')
    held=[(r['pixel_sha256'],int(r['phash'],16),r['clean_pixel_sha256'],int(r['clean_phash'],16)) for r in rr if r['planned_split']!='train'];seen=set();items=[];omit=[]
    for r in rr:
        if r['split']!='train' or r['planned_split']!='train' or r['candidate_for_center']!='1':continue
        need(r['source_type']=='SIMULATION_GD4','Invalid source')
        im=readrgb(checked(r['image_path'],r['sha256_file']));cl=readrgb(checked(r['clean_path'],r['clean_sha256_file']));d=read(checked(r['label_path'],r['label_sha256']));need(im.size==cl.size==(240,180) and d['sample_id']==r['sample_id'] and d['group_id']==r['group_id'] and d['mask_semantics']=='CENTERLINE_BAND_5PX_NOT_GAP_MASK','GD4 schema mismatch')
        hs=[fingerprint(im),fingerprint(cl)];need(hs==[(r['pixel_sha256'],int(r['phash'],16)),(r['clean_pixel_sha256'],int(r['clean_phash'],16))],'GD4 pixel hash mismatch')
        conflict=any(p==q or (h^k).bit_count()<=4 for p,h in hs for _,q,k in real_hashes) or any(p==q or p==qc or (h^k).bit_count()<=4 or (h^kc).bit_count()<=4 for p,h in hs for q,k,qc,kc in held)
        if conflict or hs[0][0] in seen:omit.append(dict(id=r['sample_id'],reason='SIM_NEAR_MATCH_OR_DUPLICATE'));continue
        with Image.open(checked(r['mask_path'],r['mask_sha256'])) as f:m=np.asarray(f.convert('L').resize(SIZE,Image.Resampling.NEAREST))>0
        with Image.open(checked(r['ignore_path'],r['ignore_sha256'])) as f:v=np.asarray(f.convert('L').resize(SIZE,Image.Resampling.NEAREST))==0
        m=m&v
        if not m.any():omit.append(dict(id=r['sample_id'],reason='EMPTY_SIM_MASK'));continue
        seen.add(hs[0][0]);items.append(dict(id=r['sample_id'],domain='simulation',kind=r['shape'],source='MUJOCO_GD4',review='SYNTHETIC_CANDIDATE',image=r['image_path'],pixel_sha256=r['pixel_sha256'],label_sha256=r['label_sha256'],x=np.asarray(im.convert('L').resize(SIZE,Image.Resampling.BILINEAR)).copy(),y=m,v=v,c=m,group='SIM_'+r['group_id'],split='train'))
    need(items,'No eligible GD4 training candidates');return items,omit

def train(items,out,epochs,batch,device,visibility=False):
    import torch
    from torch import nn
    sys.path.insert(0,str(V5));from model import SmallUNet
    torch.manual_seed(42);torch.set_num_threads(3);dev='cuda' if device=='auto' and torch.cuda.is_available() else ('cpu' if device=='auto' else device);model=SmallUNet(8).to(dev);opt=torch.optim.AdamW(model.parameters(),lr=.001)
    def tensor(rs,key):return torch.from_numpy(np.stack([r[key] for r in rs]).astype(np.float32))[:,None].to(dev)
    def evaluate(rs,thresholds):
        probs=[];model.eval()
        with torch.inference_mode():
            for i in range(0,len(rs),batch):probs.extend(model(tensor(rs[i:i+batch],'x')/255).sigmoid()[:,0].cpu().numpy())
        res={}
        for th in thresholds:
            data=[]
            for r,p in zip(rs,probs):
                y,v,c=r['y'],r['v'],r['c'];pred=(p>=th)&v;inter=np.count_nonzero(pred&y);cover=float(np.mean(distance_transform_edt(~pred)[c]<=5)) if pred.any() else 0.;prec=float(np.mean(distance_transform_edt(~c)[pred]<=5)) if pred.any() else 0.
                data.append(dict(id=r['id'],kind=r['kind'],dice=float(2*inter/max(1,pred.sum()+y.sum())),coverage5=cover,precision5=prec,empty=int(not pred.any())))
            res[th]=data
        return res
    def agg(rr):return dict(n=len(rr),**{k:float(np.mean([r[k] for r in rr])) for k in ('dice','coverage5','precision5','empty')})
    tr=[r for r in items if r['split']=='train'];va=[r for r in items if r['split']=='val'];te=[r for r in items if r['split']=='test'];rng=np.random.default_rng(42);hist=[];best=-1
    if visibility:
        from photo_occlusion import augment_visibility
        from so_sanh_nghien_cuu import load
        previous=rows(ROOT/'thu_nghiem_anh_that/gd4_mix/manifest.csv')
        keys=('domain','id','pixel_sha256','label_sha256','split')
        need({tuple(r[k] for k in keys) for r in previous} ==
             {tuple(r[k] for k in keys) for r in items}, 'Warm start requires the original GD4 mix manifest')
        initial,_=load('gd4_mix')
        model.load_state_dict(initial.state_dict())
        for group in opt.param_groups:
            group['lr']=.0002
    mixed_gd4 = any(r.get("source")=="MUJOCO_GD4" for r in tr)
    if mixed_gd4:
        model.to(memory_format=torch.channels_last)
    for ep in range(1,epochs+1):
        model.train();losses=[]
        for inds in np.array_split(rng.permutation(len(tr)),int(np.ceil(len(tr)/batch))):
            rr=[tr[i] for i in inds];x=tensor(rr,'x')/255;y=tensor(rr,'y');v=tensor(rr,'v');x=(x*torch.empty((len(rr),1,1,1),device=dev).uniform_(.75,1.25)+torch.empty((len(rr),1,1,1),device=dev).uniform_(-.12,.12)).clamp(0,1)
            if visibility:
                images,labels=augment_visibility(rr,rng)
                x=torch.from_numpy(images).float()[:,None].to(dev)
                y=torch.from_numpy(labels).float()[:,None].to(dev)
            if mixed_gd4:
                for axis in (2,3):
                    if rng.random()<.5:
                        x,y,v=[t.flip([axis]) for t in (x,y,v)]
                if rng.random()<.35:
                    x=(x+torch.randn_like(x)*.025).clamp(0,1)
            z=model(x);p=z.sigmoid();bce=nn.functional.binary_cross_entropy_with_logits(z,y,reduction='none',pos_weight=torch.tensor(5.,device=dev));loss=(bce*v).sum()/v.sum().clamp_min(1)+(1-(2*(p*y*v).sum()+1)/((p*v).sum()+(y*v).sum()+1));opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach().cpu()))
        ev=evaluate(va,[.35,.5,.65]);th=max(ev,key=lambda t:agg(ev[t])['dice']);val=agg(ev[th]);h=dict(epoch=ep,loss=float(np.mean(losses)),threshold=th,**val);hist.append(h);print(h,flush=True)
        if val['dice']>best:
            best=val['dice'];selected=(ep,th,val);torch.save(dict(state_dict=model.state_dict(),config=dict(base=8,width=SIZE[0],height=SIZE[1],threshold=th,epoch=ep,mask_semantics='EXPERIMENTAL_CENTERLINE_BAND',scope='OFFLINE_ONLY_NOT_APPROVED')),out/'experimental.pt')
    ck=torch.load(out/'experimental.pt',map_location=dev,weights_only=True);model.load_state_dict(ck['state_dict']);rr=evaluate(te,[selected[1]])[selected[1]];write(out/'history.csv',hist);write(out/'test_per_image.csv',rr)
    return dict(device=dev,epochs=epochs,selected_epoch=selected[0],selected_threshold=selected[1],validation=selected[2],test=agg(rr),test_by_kind={k:agg([r for r in rr if r['kind']==k]) for k in sorted({r['kind'] for r in rr})},checkpoint_sha256=sha(out/'experimental.pt'))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['plan','train'],default='plan');p.add_argument('--out',type=Path,required=True);p.add_argument('--gd4',type=Path,help='Optional existing GD4 images for offline auxiliary training');p.add_argument('--epochs',type=int,default=25);p.add_argument('--batch',type=int,default=16);p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--visibility',action='store_true');a=p.parse_args();need(a.epochs>0 and a.batch>0,'Positive epochs and batch required');need(not a.out.exists(),'Output exists; choose new folder');items,omit,pairs,hs=prepare();
    if a.gd4:
        sim,om=add_sim(a.gd4,hs);items.extend(sim);omit.extend(om)
    a.out.mkdir(parents=True);write(a.out/'manifest.csv',[{k:v for k,v in r.items() if k not in ('x','y','v','c')} for r in items]);write(a.out/'excluded.csv',omit)
    s=dict(status='OFFLINE_EXPERIMENT_PLAN',scope='Image segmentation only; no robot/control acceptance',counts=dict(Counter(r['split'] for r in items)),domain_split=dict(Counter(r['domain']+':'+r['split'] for r in items)),by_kind_split=dict(Counter(r['kind']+':'+r['split'] for r in items if r['domain']=='real')),near_pairs=pairs,excluded=len(omit),review_counts=dict(Counter(r['review'] for r in items)),new_training_approved=0,limitations=['Historical provisional labels, not expert GT.','Similarity groups do not prove physical independence.',('Warm start from GD4 mix; historical dataset still not independent final test.' if a.visibility else 'Fresh random initialization; historical dataset still not independent final test.'),'GAP images excluded, not negatives.','Only auxiliary GD4 train candidates if supplied; validation/test are real historical labels.','Pixel metrics refer to resized 160x120 centerline bands, not V5 gap masks.','Checkpoint never replaces existing project model.']);save(a.out/'summary.json',s);print(json.dumps(s,ensure_ascii=False,indent=2),flush=True)
    if a.mode=='train':s.update(train(items,a.out,a.epochs,a.batch,a.device,a.visibility));s['visibility_augmentation']=a.visibility;s['status']='OFFLINE_EXPERIMENT_COMPLETE';save(a.out/'summary.json',s);print(json.dumps(s,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
