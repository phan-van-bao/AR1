"""Offline image-label QA, using frozen V5 weights. No training approval or motion output."""
import argparse,csv,hashlib,json,sys,html
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent
V5=ROOT/'AR1_TRAIN_V5'; AUD=ROOT/'ra_soat_600'
sys.path.insert(0,str(V5))
from inference import load_model,predict
from core import prepared_sample,confusion,scores,load_label
from danh_gia import point_metrics

def read_csv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write_csv(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def clusters(rows,pairs):
    parent={r['id']:r['id'] for r in rows}
    def find(a):
        while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
        return a
    for p in pairs:
        a,b=find(p['id_a']),find(p['id_b'])
        if a!=b:parent[b]=a
    groups=defaultdict(list)
    for k in parent:groups[find(k)].append(k)
    return {i:('PHASH_'+min(ids,key=int).zfill(4),len(ids)) for ids in groups.values() for i in ids}

def aggregate(ds):
    c=np.array([sum(x[k] for x in ds) for k in ('tp','fp','fn','tn')]);return dict(images=len(ds),with_points=sum(x['has_points'] for x in ds),dice_micro=scores(c)['f1_dice'],coverage_5px_macro=float(np.mean([x['coverage_5px'] for x in ds])),distance_px_macro=float(np.mean([x['distance_px'] for x in ds])),p95_ms=float(np.percentile([x['latency_ms'] for x in ds],95)))

def main():
    import torch,cv2
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=AUD/'priority');a=p.parse_args();out=a.out
    if out.exists():raise FileExistsError(f'Không ghi đè: {out}')
    if out.resolve().parent!=AUD.resolve():raise ValueError('Chọn thư mục kết quả con của ra_soat_600 để liên kết ảnh đúng')
    rs=read_csv(AUD/'review_manifest.csv');g=clusters(rs,read_csv(AUD/'near_pairs.csv'))
    run=V5/'ket_qua/holdout';s=json.loads((run/'settings_val.json').read_text());ck=run/'best.pt'
    if s['selected_on']!='VAL only' or sha(ck)!=s['checkpoint_sha256'] or sha(V5/'chia_tap/manifest.json')!=s['manifest_sha256']:raise ValueError('Archived V5 evidence mismatch')
    torch.set_num_threads(2);cv2.setNumThreads(1)
    net,cfg,dev=load_model(ck,'cpu');size=(cfg['width'],cfg['height'])
    with Image.open(V5/'data'/rs[0]['image']) as f:
        for m in ('baseline','unet'):predict(f.convert('RGB'),net,cfg,dev,m,s)
    records=[];diag=[]
    for idx,r in enumerate(rs,1):
        i=r['id'];label_path=V5/'nhan_da_ra'/f'AR1_{int(i):04d}.json'
        if sha(label_path)!=r['label_sha256']:raise ValueError('Label changed: '+i)
        with Image.open(V5/'data'/r['image']) as f:im=f.convert('RGB')
        if hashlib.sha256(im.tobytes()+str(im.size).encode()).hexdigest()!=r['pixel_sha256']:raise ValueError('Pixels changed: '+i)
        rec=dict(id=i,source=r['source'],kind=r['kind'],historical_split=r['historical_split'],label_status=r['label_status'],near_cluster=g[i][0],cluster_size=g[i][1],mv_dice='',unet_dice='',mv_coverage_5px='',unet_coverage_5px='',mv_mean_px='',unet_mean_px='',mv_ms='',unet_ms='',review_priority='',reason='',training_approved=False)
        if r['label_status']=='CO_RANH' and not r['structural_errors']:
            predictions={m:predict(im,net,cfg,dev,m,s) for m in ('baseline','unet')}
            # Predictions computed before reference is read.
            label=load_label(r);_,gt,valid,_=prepared_sample(r,size)
            for m,v in predictions.items():
                sc=scores(confusion(v['mask'],gt,valid));mt=point_metrics(v,label);k='mv' if m=='baseline' else 'unet';rec.update({k+'_dice':sc['f1_dice'],k+'_coverage_5px':mt['center_coverage_5px'],k+'_mean_px':mt['center_distance_mean_px_including_failures'],k+'_ms':v['elapsed_ms']})
                diag.append(dict(id=i,source=r['source'],kind=r['kind'],historical_split=r['historical_split'],method=m,**sc,coverage_5px=mt['center_coverage_5px'],distance_px=mt['center_distance_mean_px_including_failures'],has_points=not mt['no_center'],latency_ms=v['elapsed_ms']))
            low=min(rec['mv_coverage_5px'],rec['unet_coverage_5px']);high=max(rec['mv_coverage_5px'],rec['unet_coverage_5px'])
            rec['review_priority']=round(1-high+0.25*(high-low),6);rec['reason']='Model/reference disagreement; inspect label and image; not proof of label error'
        else:rec['reason']='Excluded or structurally invalid; separate review, no negative scoring'
        records.append(rec)
        if idx%100==0:print('QA',idx,'/',len(rs),flush=True)
    records.sort(key=lambda r:(r['review_priority']=='',-float(r['review_priority'] or 0),int(r['id'])))
    for j,r in enumerate(records,1):r['rank']=j
    by={}
    for field in ('historical_split','source','kind'):
        by[field]={v:{m:aggregate([d for d in diag if d[field]==v and d['method']==m]) for m in ('baseline','unet')} for v in sorted({d[field] for d in diag})}
    by['overall']={m:aggregate([d for d in diag if d['method']==m]) for m in ('baseline','unet')}
    split_by_group=defaultdict(set)
    for r in rs:
        if r['historical_split'] in ('train','val','test'):split_by_group[g[r['id']][0]].add(r['historical_split'])
    summary=dict(scope='Historical V5 offline diagnostics; not independent test or training clearance',records=len(rs),scored_positive_labels=len(diag)//2,excluded_unscored=len(rs)-len(diag)//2,near_clusters=len(set(v[0] for v in g.values())),multi_image_near_clusters=len(set(v[0] for v in g.values() if v[1]>1)),historical_cross_split_clusters=sum(len(s)>1 for s in split_by_group.values()),confirmed_new_training=0,checkpoint_sha256=sha(ck),size=list(size),device=dev,results=by,limitations=['Historical labels not expert verified; low coverage may reflect prediction or label error.','Historical splits previously used; pooled metrics not generalization estimates.','pHash clusters are image similarity, not physical group identity.','Pixel units; timings exclude GUI, decode and simulation.','Excluded GAP images are not verified negatives.','No new training or control validation.'])
    out.mkdir(parents=True);write_csv(out/'priority.csv',records);write_csv(out/'per_image.csv',diag);summary.update(review_manifest_sha256=sha(AUD/'review_manifest.csv'),priority_csv_sha256=sha(out/'priority.csv'));(out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    entries=[]
    for r in records[:50]:
        i=int(r['id']);entries.append(f'<article><h3>#{r["rank"]} · ID {i:04d} · {html.escape(r["source"])} / {html.escape(r["kind"])}</h3><p>MV: {float(r["mv_coverage_5px"])*100:.1f}% · U-Net: {float(r["unet_coverage_5px"])*100:.1f}% độ phủ so với nhãn cũ</p><img src="../thumbs/{i:04d}_raw.jpg" alt="Ảnh gốc"><img src="../thumbs/{i:04d}_label.jpg" alt="Nhãn cũ"></article>')
    (out/'index.html').write_text('<!doctype html><html lang="vi"><meta charset="utf-8"><title>AR1 · Ưu tiên rà soát</title><style>body{font:16px system-ui;max-width:1000px;margin:24px auto;padding:0 16px;background:#f4f6f8;color:#17212b}article{background:white;border:1px solid #d6dde4;padding:14px;margin:12px 0}img{width:320px;max-width:100%;margin-right:8px}</style><h1>50 ảnh ưu tiên rà soát</h1><p>Chỉ số so với nhãn lịch sử, không phải kết luận nhãn sai. Không tự duyệt train.</p><p><a href="priority.csv">Danh sách 600 ảnh</a> · <a href="summary.json">Kết quả tổng hợp</a></p>'+''.join(entries),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2));print('OFFLINE_QA_COMPLETE',out)
if __name__=='__main__':main()
