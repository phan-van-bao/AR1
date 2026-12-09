"""Audit the actual live detector on held-out GD4 frames with geometry-only scoring."""
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import csv
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from hieu_chuan import CameraGeometry
from live_engine import ROOT, detector, W, H


def main():
    source = ROOT/'data_gd4_1200'
    output = ROOT/'bang_chung_nhan_dien'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=True)
    measure = detector('AI')
    with (source/'test_candidates.csv').open(encoding='utf-8-sig', newline='') as f:
        candidates = [r for r in csv.DictReader(f) if r['split']=='test' and r['candidate_for_mm']=='1']
    records=[]
    drawings=[]
    font=ImageFont.load_default()
    for entry in candidates:
        label=json.loads((source/entry['label_path']).read_text(encoding='utf-8'))
        with Image.open(source/entry['image_path']) as f:
            rgb=np.asarray(f.convert('RGB'))
        camera=label['camera']
        pose=SimpleNamespace(cam_xpos=np.asarray([camera['origin_m']]),
                             cam_xmat=np.asarray([np.asarray(camera['rotation']).reshape(-1)]))
        points,valid,panel=measure(rgb,pose,camera['fy'],False)
        ref=label['geometry']['geometry_target_xyz_m']
        gt_x,gt_y=map(float,ref[:2])
        row=label['geometry']['v_gt_px']
        near=points[abs(points[:,0]-gt_x)<.004] if len(points) else np.empty((0,2))
        # Choose the nearest observed point in X. The geometry target is scoring only.
        chosen=near[np.argmin(abs(near[:,0]-gt_x))] if valid and len(near) else None
        pred_y=float(chosen[1]) if chosen is not None else None
        err=abs(pred_y-gt_y)*1000 if pred_y is not None else None
        rec=dict(sample_id=entry['sample_id'],group_id=entry['group_id'],shape=entry['shape'],
                 effect=entry['active_effect'],found=pred_y is not None,gt_y_mm=gt_y*1000,
                 predicted_y_mm=pred_y*1000 if pred_y is not None else None,error_mm=err,
                 gt_u_px=float(entry['u_gt_px']),gt_v_px=float(row))
        records.append(rec)
        if len(drawings)<24 or err is None or err>1:
            im=Image.fromarray(panel).convert('RGB')
            draw=ImageDraw.Draw(im)
            u,v=float(entry['u_gt_px']),float(row)
            draw.line((u-7,v,u+7,v),fill='#ffcf55',width=2)
            draw.line((u,v-7,u,v+7),fill='#ffcf55',width=2)
            if chosen is not None:
                geom=CameraGeometry(W,H,camera['fx'],camera['fy'],camera['origin_m'],camera['rotation'])
                pu,pv=geom.world_to_pixel([float(chosen[0]),pred_y,.17])
                draw.ellipse((pu-4,pv-4,pu+4,pv+4),outline='#f04b4b',width=2)
            desc=f"{entry['sample_id']} {entry['active_effect']} err={'LOST' if err is None else f'{err:.2f}mm'}"
            im2=Image.new('RGB',(W,H+22),'#ffffff');im2.paste(im,(0,22))
            ImageDraw.Draw(im2).text((2,4),desc,font=font,fill='#111111')
            drawings.append((float('inf') if err is None else err,im2))
    with (output/'tung_anh.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader();writer.writerows(records)
    def summarize(rows):
        errors=[r['error_mm'] for r in rows if r['found']]
        return dict(total=len(rows),found=len(errors),lost=len(rows)-len(errors),
                    lost_pct=100*(len(rows)-len(errors))/len(rows),
                    mae_mm=float(np.mean(errors)) if errors else None,
                    max_mm=max(errors,default=None),
                    recall_within_1mm_pct=100*sum(e<=1 for e in errors)/len(rows))
    by_effect=defaultdict(list)
    for r in records:by_effect[r['effect']].append(r)
    report=dict(scope='TEST GD4 simulated images only; geometry label used for scoring, not inference; 5px band is a centerline training target, not physical groove width.',
                selection='held-out TEST with candidate_for_mm=1; no samples removed after model output',
                overall=summarize(records),by_effect={k:summarize(v) for k,v in sorted(by_effect.items())},
                calibration='Plane z=170 mm; camera pose and intrinsics from each frame label; mm are simulated units; physical camera uncalibrated.')
    (output/'ket_qua.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    drawings.sort(key=lambda item:item[0],reverse=True)
    tile=Image.new('RGB',(W*4,(H+22)*6),'white')
    for i,(_,im) in enumerate(drawings[:24]):tile.paste(im,((i%4)*W,(i//4)*(H+22)))
    tile.save(output/'anh_doi_chieu.png')
    print('KET_QUA_TEST',output,report['overall'],flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
