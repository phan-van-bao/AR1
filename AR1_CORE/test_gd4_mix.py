"""Compare the mixed image model, real-only model and B4 on GD4 TEST."""
from auto_route import mixed_mask, load
from thu_nghiem_nhan_dien import ROOT, rows, write, save, read
from hieu_chuan import CameraGeometry
from inference import baseline_mask,preprocess,torch
from PIL import Image
import numpy as np


def main():
    torch.set_num_threads(1)
    folder=ROOT/'data_gd4_1200'
    models={tag:load(tag) for tag in ('gd4_mix','extended_cpu')}
    settings=read(ROOT/'AR1_TRAIN_V5/ket_qua/holdout/settings_val.json')['baseline']
    results=[]
    for r in rows(folder/'test_candidates.csv'):
        if r['candidate_for_mm']!='1':
            continue
        with Image.open(folder/r['image_path']) as f:
            im=f.convert('RGB')
        label=read(folder/r['label_path'])
        c=label['camera']
        camera=CameraGeometry(*im.size,c['fx'],c['fy'],c['origin_m'],c['rotation'])
        masks={tag:mixed_mask(im,model) for tag,model in models.items()}
        from trough import supported_mask
        masks['gd4_checked']=supported_mask(im,masks['gd4_mix'])
        masks['B4']=baseline_mask(preprocess(im,(256,192))[0],**settings)
        for name,mask in masks.items():
            h,w=mask.shape
            estimates=[]
            for row in (h//2-1,h//2):
                edges=np.flatnonzero(np.diff(np.r_[False,mask[row],False]))
                if len(edges)==2:
                    estimates.append(edges.mean()*im.width/w-.5)
            error=None
            if len(estimates)==2 and abs(estimates[0]-estimates[1])<8:
                y=camera.pixel_to_world([np.mean(estimates),(im.height-1)/2],.17)[1]
                pred=1000*(y-label['tcp_xyz_m'][1])
                error=abs(pred-float(r['offset_y_mm']))
            results.append(dict(method=name,id=r['sample_id'],shape=r['shape'],
                                effect=r['active_effect'],error_mm=error))
    out=ROOT/'thu_nghiem_anh_that/gd4_mix'
    write(out/'test_mm.csv',results)
    summary={}
    for name in masks:
        all_errors=[r['error_mm'] for r in results if r['method']==name]
        valid=[e for e in all_errors if e is not None]
        summary[name]=dict(n=len(all_errors),returned=len(valid),
            within_1mm=sum(int(e<=1) for e in valid),mae_mm=float(np.mean(valid)) if valid else None,
            max_mm=max(valid,default=None))
    save(out/'test_mm.json',summary)
    print(summary)

if __name__=='__main__':
    main()
