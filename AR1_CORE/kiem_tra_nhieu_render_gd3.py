"""AR1 GD3.1 supplemental camera-effect test. Simulation only; no control/training."""
import argparse
import json
import time
import traceback
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from nhieu_gd3 import CASES, ARC_CASES, apply_effect
from mo_phong_gd3 import build_scene, W, H

SEQUENCE = ('sach','bong','loa','nhap-nhay','tia','khoi','che-khuat','mat-anh','sach')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_frame(rgb, case, frame, seed, expected):
    before = rgb.copy()
    t = time.perf_counter()
    a, hidden, meta = apply_effect(rgb, case, frame, seed)
    elapsed = (time.perf_counter()-t)*1000
    b, mask2, meta2 = apply_effect(rgb, case, frame, seed)
    require(a.shape == rgb.shape and a.dtype == np.uint8, 'Invalid image: '+case)
    require(hidden.shape == rgb.shape[:2] and hidden.dtype == bool, 'Invalid mask: '+case)
    require(np.array_equal(rgb, before), 'Input modified: '+case)
    require(np.array_equal(a,b) and np.array_equal(hidden,mask2) and meta==meta2, 'Not deterministic: '+case)
    require(meta['case']==expected, 'Wrong phase: '+case)
    require(meta['arc_effect']==(expected in ARC_CASES), 'Wrong arc flag: '+case)
    require(meta['frame_missing']==(expected=='mat-anh'), 'Wrong missing flag: '+case)
    require(abs(meta['hidden_fraction']-float(hidden.mean()))<1e-9, 'Wrong hidden fraction: '+case)
    changed=float(np.any(a!=rgb,axis=2).mean())
    if expected=='sach':
        require(changed==0 and not hidden.any(), 'Clean/recovered image changed')
    else:
        require(changed>0, 'No effect: '+expected)
    if expected=='mat-anh':
        require(not a.any() and hidden.all(), 'Missing frame not fully marked')
    if expected in ('loa','che-khuat','tia'):
        require(0<hidden.sum()<hidden.size, 'Expected partial hidden mask: '+expected)
    return a, dict(requested_case=case,frame=frame,active_case=expected,changed_fraction=changed,effect_ms=elapsed,**meta)


def effects_check(rgb, out, seed=13):
    require(rgb.shape==(H,W,3) and rgb.dtype==np.uint8 and np.ptp(rgb)>12, 'Unexpected or uniform source frame')
    rows=[]
    sheet=Image.new('RGB',(3*W,5*(H+24)),'white')
    draw=ImageDraw.Draw(sheet)
    for i,case in enumerate(CASES):
        expected=SEQUENCE[1] if case=='chuoi' else case
        a,row=check_frame(rgb,case,6,seed,expected)
        rows.append(row)
        Image.fromarray(a).save(out/f'case_{case}.png')
        x,y=(i%3)*W,(i//3)*(H+24)
        draw.text((x+4,y+4),case,fill='black')
        sheet.paste(Image.fromarray(a),(x,y+24))
    sheet.save(out/'all_profiles.png')
    seq=[]; frames=[]
    for i in range(45):
        a,row=check_frame(rgb,'chuoi',i,seed,SEQUENCE[i//5])
        seq.append(row)
        im=Image.fromarray(a)
        d=ImageDraw.Draw(im); d.rectangle((0,0,W,19),fill='black'); d.text((4,3),f"{i:02d} | {row['active_case']}",fill='white')
        frames.append(im)
    frames[0].save(out/'sequence_fixed_camera.gif',save_all=True,append_images=frames[1:],duration=100,loop=0)
    for case in ('nhap-nhay','tia','khoi'):
        a=apply_effect(rgb,case,0,seed)[0]; b=apply_effect(rgb,case,1,seed)[0]
        require(not np.array_equal(a,b), 'Temporal effect unchanged: '+case)
    return dict(profiles_checked=len(rows),sequence_frames=len(seq),profiles=rows,sequence=seq,
                effect_p95_ms=float(np.percentile([r['effect_ms'] for r in rows+seq],95)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); out=a.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    report=dict(status='BLOCKED',scope='Fixed pose render + synthetic visual effects; no AI, no commands, no training')
    try:
        import mujoco
        from hieu_chuan import CameraGeometry
        model,seam=build_scene('song','giap-moi',13,'deu',True,0,a.project.resolve())
        data=mujoco.MjData(model)
        # Same fixed survey pose convention as kiem_tra_gd3.py.
        x=-.04; point=seam.point(x)
        data.qpos[:]=[x+.13,.15+point[1],.225]
        mujoco.mj_forward(model,data)
        tcp=data.site('torch_tcp').xpos.copy()
        cam=CameraGeometry.from_mujoco(model,data,W,H)
        require(np.allclose((cam.origin-tcp)*1000,[70,0,90],atol=.01,rtol=0),'Camera offset changed')
        with mujoco.Renderer(model,H,W) as renderer:
            t=time.perf_counter(); renderer.update_scene(data,camera='seam_camera'); rgb=renderer.render().copy()
            report['single_render_ms']=(time.perf_counter()-t)*1000
        Image.fromarray(rgb).save(out/'camera_clean.png')
        report['details']=effects_check(rgb,out)
        report['status']='PASS'
    except ModuleNotFoundError as e:
        report['error']=str(e)
    except Exception as e:
        report.update(status='FAIL',error=str(e),traceback=traceback.format_exc())
    (out/'kiem_tra_nhieu_render.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print('RESULT:',report['status'],'OUTPUT:',out)
    if 'error' in report: print(report['error'])
    return 0 if report['status']=='PASS' else 1

if __name__=='__main__':
    raise SystemExit(main())
