"""So sánh V5 và phiên bản thích nghi, giữ nguyên checkpoint V5."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'AR1_TRAIN_V5'))
from core import preprocess, letterbox, prepared_sample, load_manifest
from inference import load_model

def main():
    torch.manual_seed(61)
    torch.set_num_threads(3)
    rng=np.random.default_rng(61)
    base=ROOT/'AR1_TRAIN_V5/ket_qua/holdout/best.pt'
    net,cfg,device=load_model(base)
    folder=ROOT/'data_mo_phong'
    rows=list(csv.DictReader((folder/'manifest.csv').open()))
    real=load_manifest()
    size=(cfg['width'],cfg['height'])
    def samples(split):
        sim=[]
        for r in rows:
            if r['split']!=split or not r['mask']:
                continue
            x,_=preprocess(Image.open(folder/r['image']),size)
            im,_=letterbox(Image.open(folder/r['mask']),size,True)
            sim.append((x,np.asarray(im,dtype=np.float32)/255,np.ones_like(x)))
        orig=[prepared_sample(r,size)[:3] for r in real if r['split']==split]
        return sim,orig
    def batch(rows):
        return [torch.from_numpy(np.stack(a))[:,None].to(device) for a in zip(*rows)]
    @torch.no_grad()
    def score(rows):
        net.eval()
        tp=fp=fn=0
        for i in range(0,len(rows),8):
            x,y,v=batch(rows[i:i+8])
            pred=net(x).sigmoid()>=.6
            tp+=int((pred*(y*v)).sum())
            fp+=int((pred*((1-y)*v)).sum())
            fn+=int(((~pred)*(y*v)).sum())
        return 2*tp/max(1,2*tp+fp+fn)
    train_sim,train_real=samples('train')
    val=samples('val')
    out=ROOT/'thich_nghi'
    out.mkdir(exist_ok=True)
    log=[]
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0001)
    best=-1
    for epoch in range(4):
        if epoch:
            net.train()
            mixed=train_sim+[train_real[j] for j in rng.choice(len(train_real),len(train_sim),replace=False)]
            for ids in np.array_split(rng.permutation(len(mixed)),(len(mixed)+7)//8):
                x,y,v=batch([mixed[j] for j in ids])
                z=net(x)
                p=z.sigmoid()
                loss=torch.nn.functional.binary_cross_entropy_with_logits(z,y,weight=v,pos_weight=z.new_tensor(16.))
                loss+=1-(2*(p*y*v).sum()+1)/((p*v).sum()+(y*v).sum()+1)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        scores=[score(group) for group in val]
        log.append(dict(epoch=epoch,val_sim=scores[0],val_real=scores[1]))
        if np.mean(scores)>best:
            best=np.mean(scores)
            chosen=epoch
            torch.save(dict(config=cfg,state_dict=net.state_dict()),out/'best.pt')
    test=samples('test')
    report={'validation':log,'selected_epoch':chosen,'device':device,'metric':'pooled raw-mask Dice at fixed 0.60 before cleanup','test':{}}
    for name,path in [('v5',base),('selected',out/'best.pt')]:
        net,_,_=load_model(path,device)
        report['test'][name]=dict(sim=score(test[0]),real_previously_seen_benchmark=score(test[1]))
    (out/'experiment.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':
    main()
