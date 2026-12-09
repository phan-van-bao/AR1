"""Offline mask research, not a robot controller. Reuse old synthetic train images."""
from thu_nghiem_nhan_dien import *
import argparse
BASE=ROOT/'thu_nghiem_anh_that'
def fingerprint(im):
    co=dctn(np.asarray(im.convert('L').resize((32,32)),dtype=float),norm='ortho')[:8,:8].ravel()[1:]
    return hashlib.sha256(im.tobytes()+str(im.size).encode()).hexdigest(),int(''.join('1' if x else '0' for x in co>np.median(co)),2)
def build(hs):
    folder=ROOT/'data_mo_phong'; rr=rows(folder/'manifest.csv');need(len(rr)==144,'Expected 144 legacy rows'); integrity=read(ROOT/'merge_manifest.json');cache=[];groups=defaultdict(set)
    def verify(p):need(sha(p)==integrity[p.relative_to(ROOT.parent).as_posix()],'Changed '+str(p))
    verify(folder/'manifest.csv')
    for r in rr:
        groups[r['group_id']].add(r['split']);p=folder/r['image'];verify(p)
        with Image.open(p) as f:im=f.convert('RGB')
        cache.append((r,im,fingerprint(im)))
    need(all(len(g)==1 for g in groups.values()),'Legacy group overlap')
    held=[h for r,im,h in cache if r['split']!='train'];seen=set();out=[];omitted=[]
    for r,im,(p,h) in cache:
        if r['split']!='train' or r['status']!='SIM_GEOMETRY':continue
        if p in seen or any(p==q or (h^k).bit_count()<=4 for q,k in held) or any(p==q or (h^k).bit_count()<=4 for _,q,k in hs):omitted.append(dict(id=r['image'],reason='NEAR_MATCH'));continue
        mp=folder/r['mask'];verify(mp)
        with Image.open(mp) as f:y=np.asarray(f.convert('L').resize(SIZE,Image.Resampling.NEAREST))>0
        if not y.any():omitted.append(dict(id=r['image'],reason='EMPTY'));continue
        seen.add(p);out.append(dict(id='legacy_'+r['image'],domain='simulation_legacy',kind='legacy',source='MUJOCO_LEGACY',review='SYNTHETIC_PROVISIONAL',image=r['image'],pixel_sha256=p,label_sha256=sha(mp),group=r['group_id'],split='train',x=np.asarray(im.convert('L').resize(SIZE,Image.Resampling.BILINEAR)).copy(),y=y,v=np.ones_like(y),c=y))
    return out,omitted

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--epochs',type=int,default=2);a=p.parse_args();need(a.epochs>0 and not a.out.exists(),'Positive epochs and new output required')
    items,om,pairs,hs=prepare();old=rows(BASE/'extended_cpu/manifest.csv');need({(r['id'],r['split'],r['pixel_sha256'],r['label_sha256']) for r in items}=={(r['id'],r['split'],r['pixel_sha256'],r['label_sha256']) for r in old},'Changed real split')
    sim,excluded=build(hs);need(sim,'No eligible simulation');items+=sim;om+=excluded;print('counts',Counter(r['domain']+':'+r['split'] for r in items),flush=True)
    a.out.mkdir(parents=True);write(a.out/'manifest.csv',[{k:v for k,v in r.items() if k not in ('x','y','v','c')} for r in items]);write(a.out/'excluded.csv',om)
    s=dict(status='OFFLINE_EXPERIMENT_PLAN',scope='Image only',counts=dict(Counter(r['domain']+':'+r['split'] for r in items)),legacy_train=len(sim),legacy_excluded=len(excluded),limitations=['Provisional historical labels; test reused.','Legacy projected masks resized, not equivalent to GD4 or real centerline labels.','Fresh random initialization; no control use.','100 GAP excluded; 1200 GD4 absent.']);save(a.out/'summary.json',s);s.update(train(items,a.out,a.epochs,16,'cpu'));s['status']='OFFLINE_EXPERIMENT_COMPLETE';save(a.out/'summary.json',s);print(json.dumps(s,indent=2),flush=True)
if __name__=='__main__':main()
