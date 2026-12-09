"""A/B MuJoCo evidence: identical seam, vision feedback on versus lateral correction off."""
from pathlib import Path
from datetime import datetime
import csv
import json
import math
import shutil
from PIL import Image, ImageDraw, ImageFont

from live_engine import ROOT, Session


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def polyline(draw, points, color, width=3):
    if len(points)>1:draw.line(points,fill=color,width=width,joint='curve')

def format_metric(value, digits):
    return f'{value:.{digits}f}' if value is not None else '—'


def main():
    output=ROOT/'bang_chung_vong_bam'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True)
    runs={}
    for mode in ('closed','open'):
        s=Session()
        s.run('song','AI','sach',None,mode)
        if s.error:raise RuntimeError(f'{mode}: {s.error}')
        if mode=='closed' and s.frame is not None:
            Image.fromarray(s.frame[0]).save(output/'robot_cham_tcp_camera.png')
            Image.fromarray(s.frame[1]).save(output/'camera_mask_tam.png')
        runs[mode]=dict(summary=s.result,folder=str(s.folder),tcp=rows(s.folder/'tcp.csv'),
                        camera=rows(s.folder/'camera.csv'),
                        vision=rows(s.folder/'vision_points.csv'))
        print(mode,s.result['reason'],s.result['mae_mm'],s.result['fresh_hz'],flush=True)
    a,b=(runs[k]['summary'] for k in ('closed','open'))
    valid=(a['reason']=='END' and b['reason']=='END' and a['nonzero_lateral_commands']>0
           and b['nonzero_lateral_commands']==0 and a['vision_points_logged']>0)
    improvement=(b['mae_mm']-a['mae_mm']) if a['mae_mm'] is not None and b['mae_mm'] is not None else None
    metrics = ('reason','mae_mm','max_mm','fresh_hz','camera_hz','p95_ms',
               'capture_to_command_p95_ms','command_source_frames','rtf',
               'no_center_pct','live_no_center_pct','nonzero_lateral_commands',
               'vision_points_logged')
    report={
        'scope':'MuJoCo only; true seam is geometry and is read only for scoring, never as the controller measurement.',
        'closed':{k:a[k] for k in metrics},
        'open':{k:b[k] for k in metrics},
        'mae_reduction_mm':improvement,
        'causal_check_pass':bool(valid and improvement is not None and improvement>0),
        'soft_realtime_gate':bool(a['soft20'] and a['no_center_pct'] is not None
                                  and a['no_center_pct']<=5),
        'limitations':'A/B timing measured on this host without the Tk interface. Millimetres refer to MuJoCo geometry.',
        'log_directories':{k:str(Path(v['folder']).relative_to(ROOT.parent)) for k,v in runs.items()},
    }
    for mode, run in runs.items():
        folder=output/mode
        folder.mkdir()
        for filename in ('tcp.csv','camera.csv','vision_points.csv','detection_frames.csv','first_y_commands.csv','summary.json'):
            source=Path(run['folder'])/filename
            if source.exists():
                shutil.copy2(source,folder/filename)
    (output/'ket_luan.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=float),encoding='utf-8')
    W,H=1200,520
    im=Image.new('RGB',(W,H),'#f6f9fb');d=ImageDraw.Draw(im)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16) if Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf').exists() else ImageFont.load_default()
    d.text((24,16),'AR1 · Cùng khe cong MuJoCo: bật và tắt hiệu chỉnh ngang',font=font,fill='#172839')
    x0,y0,x1,y1=80,70,1140,425
    d.rectangle((x0,y0,x1,y1),outline='#9eb0bf',width=2)
    to_xy=lambda x,y:(x0+(x+125)/250*(x1-x0),y0+(20-y)/40*(y1-y0))
    trace=runs['closed']['tcp']
    ref=[to_xy(float(r['x_mm']),float(r['ref_y_mm'])) for r in trace if -55<=float(r['x_mm'])<=65]
    polyline(d,ref,'#283e53',4)
    for mode,color in [('open','#e2853d'),('closed','#13a889')]:
        points=[to_xy(float(r['x_mm']),float(r['y_mm'])) for r in runs[mode]['tcp'] if -55<=float(r['x_mm'])<=65]
        polyline(d,points,color,3)
    d.text((25,445),f"Khe chuẩn (xám) | AI (xanh): MAE {format_metric(a['mae_mm'],3)} mm | Tắt hiệu chỉnh Y (cam): MAE {format_metric(b['mae_mm'],3)} mm",font=font,fill='#172839')
    d.text((25,475),f"P95 ảnh → quyết định {format_metric(a['p95_ms'],1)} ms | P95 ảnh → lệnh Y {format_metric(a['capture_to_command_p95_ms'],1)} ms",font=font,fill='#172839')
    im.save(output/'doi_chung.png')
    print('BANG_CHUNG',output,'CAUSAL_CHECK',report['causal_check_pass'],'SOFT_REALTIME',report['soft_realtime_gate'],flush=True)
    return 0 if report['causal_check_pass'] and report['soft_realtime_gate'] else 2


if __name__=='__main__':raise SystemExit(main())
