"""Sensitivity of pixel-to-mm mapping to assumed camera and workpiece geometry."""
import csv
import json
from dataclasses import replace
from datetime import datetime
from hieu_chuan import CameraGeometry
from live_engine import ROOT, PLANE


def main():
    with (ROOT/'data_gd4_1200/test_candidates.csv').open(encoding='utf-8-sig',newline='') as f:
        sample=next(r for r in csv.DictReader(f) if r['candidate_for_mm']=='1')
    label=json.loads((ROOT/'data_gd4_1200'/sample['label_path']).read_text(encoding='utf-8'))
    c=label['camera']
    camera=CameraGeometry(label['width'],label['height'],c['fx'],c['fy'],c['origin_m'],c['rotation'])
    point=label['geometry']['geometry_target_uv_px']
    baseline=camera.pixel_to_world(point,PLANE)[1]*1000
    scenarios=[]
    for title,cam,uv,z in [
        ('Nominal',camera,point,PLANE),
        ('Pixel u +1',camera,[point[0]+1,point[1]],PLANE),
        ('Pixel u -1',camera,[point[0]-1,point[1]],PLANE),
        ('Camera Y +1 mm',replace(camera,origin=camera.origin+[0,.001,0]),point,PLANE),
        ('Camera Y -1 mm',replace(camera,origin=camera.origin-[0,.001,0]),point,PLANE),
        ('Plane Z +2 mm',camera,point,PLANE+.002),
        ('Plane Z -2 mm',camera,point,PLANE-.002),
    ]:
        y=cam.pixel_to_world(uv,z)[1]*1000
        scenarios.append(dict(assumption=title,mapped_y_mm=float(y),difference_mm=float(y-baseline)))
    out=ROOT/'do_nhay_hieu_chuan'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    report=dict(scope='Analytical one-at-a-time sensitivity, not measured calibration error; arbitrary illustrative perturbations.',
                sample_id=sample['sample_id'],base_plane_z_mm=PLANE*1000,scenarios=scenarios,
                note='A real camera needs intrinsic/lens and camera-to-torch calibration on the actual plate surface.')
    (out/'ket_qua.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('DO_NHAY_HIEU_CHUAN',out,flush=True)
    for item in scenarios:print(item,flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
