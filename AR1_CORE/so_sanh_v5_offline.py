"""Offline diagnostic only: compare current image methods on historically exposed V5 TEST.
No training, no calibration or movement output. V5 threshold frozen; size is Studio 240x180.
"""
import argparse,csv,json,sys,time,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
CORE=Path(__file__).resolve().parent; V5=CORE/'AR1_TRAIN_V5'
sys.path.insert(0,str(V5))
from inference import load_model
from core import sample_segments
sys.path.pop(0)
from ar1_hybrid import analyze

def metric(gt,pred):
    if len(pred)==0: return 0.,None,0.
    d=cKDTree(pred).query(gt)[0]; d2=cKDTree(gt).query(pred)[0]
    return float(np.mean(d<=5)),float(np.mean(d)),float(np.mean(d2<=5))

def main():
    import torch,cv2
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=CORE/'ra_soat_600'/'diagnostic_v5');a=p.parse_args();out=a.out
    if out.exists():raise FileExistsError(out)
    torch.set_num_threads(2);cv2.setNumThreads(1)
    folder=V5/'ket_qua/holdout';settings=json.loads((folder/'settings_val.json').read_text()); ck=folder/'best.pt'; sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(ck)==settings['checkpoint_sha256'];assert sha(V5/'chia_tap/manifest.json')==settings['manifest_sha256']
    net,cfg,dev=load_model(ck,'cpu'); ai=(net,dev,{'threshold':settings['unet_threshold']},'V5 archived weights')
    records=list(csv.DictReader((V5/'chia_tap/test.csv').open(encoding='utf-8-sig'))); rows=[]
    with Image.open(V5/'data'/records[0]['image']) as im: analyze(im,ai,'Tối')
    for r in records:
        i=int(r['id']);t0=time.perf_counter()
        with Image.open(V5/'data'/r['image']) as im: _,_,t,res,_=analyze(im.convert('RGB'),ai,'Tối')
        ms=(time.perf_counter()-t0)*1000
        # Read historical reference only after predictions have been produced.
        d=json.loads((V5/'nhan_da_ra'/f'AR1_{i:04d}.json').read_text());gt=sample_segments(d['centerline_segments']);sx,sy,ox,oy=t
        for method,v in res.items():
            pr=np.empty((0,2)) if v['path'] is None else (np.asarray(v['path'])-[ox,oy]+.5)/[sx,sy]-.5
            recall,err,prec=metric(gt,pr)
            rows.append(dict(id=i,method=method,accepted=bool(len(pr)),gt_coverage_5px=recall,pred_precision_5px=prec,mean_reference_distance_px_if_accepted=err,full_three_method_wall_ms=ms,decision=v['reason']))
    out.mkdir(parents=True)
    with (out/'per_image.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    metrics={}
    for method in dict.fromkeys(r['method'] for r in rows):
        rs=[r for r in rows if r['method']==method]; errors=[r['mean_reference_distance_px_if_accepted'] for r in rs if r['accepted']]
        metrics[method]=dict(n_images=len(rs),accepted=sum(r['accepted'] for r in rs),mean_image_gt_coverage_5px=float(np.mean([r['gt_coverage_5px'] for r in rs])),mean_image_pred_precision_5px=float(np.mean([r['pred_precision_5px'] for r in rs])),mean_reference_distance_px_on_accepted_images=float(np.mean(errors)) if errors else None)
    result=dict(scope='historical V5 wave test reanalysis, not independent test or expert GT',checkpoint_sha256=sha(ck),device='cpu',size=[240,180],historical_training_size=[cfg['width'],cfg['height']],polarity='dark fixed, full image, no ROI from labels',n_images=len(records),metrics=metrics,limitations=['References screened only; physical groups unknown','Checkpoint V5 trained at 256x192; Studio reanalysis uses 240x180, no retuning','Rejected images have zero coverage and precision; conditional distance excludes rejected images','No mm, no motion, no real-time acceptance'])
    (out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
