"""GD3.1: dựng cảnh và xem camera; không điều khiển bám rãnh, không ghi đè dữ liệu."""
import argparse, csv, json, time
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from PIL import Image, ImageDraw
from phoi_gd3 import SHAPES, JOINTS, PLANE, make_seam, add_workpieces
from anh_sang_gd3 import LIGHTS, configure_lighting
from nhieu_gd3 import CASES, apply_effect

ROOT=Path(__file__).resolve().parent
W,H=240,180
DT=.1


def build_scene(shape,joint,seed,light,variable_gap,warp_mm,root=ROOT):
    import mujoco
    seam=make_seam(shape,joint,seed,variable_gap,warp_mm)
    xml=ET.parse(Path(root)/'cartesian.xml').getroot()
    add_workpieces(xml,seam); configure_lighting(xml,light)
    return mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode')),seam


def reference(camera,seam,tcp,hidden,seg=None,geom_ids=()):
    """GT chỉ cho kiểm tra hình học. Không dùng để quyết định lệnh hoặc kết luận AI thấy rãnh."""
    target=camera.optical_target(PLANE)
    p=seam.point(target[0]); info=dict(target_x_mm=float(target[0]*1000),lookahead_mm=float((target[0]-tcp[0])*1000),
        seam_y_gt_mm=None,offset_y_gt_mm=None,u_gt_px=None,v_gt_px=None,plane_offset_error_mm=None,
        reference_status='OUTSIDE_SEAM',command_allowed=False)
    if p is None: return info
    info.update(seam_y_gt_mm=float(p[1]*1000),offset_y_gt_mm=float((p[1]-tcp[1])*1000))
    try: uv=camera.world_to_pixel(p,require_inside=True)
    except ValueError:
        info['reference_status']='OUTSIDE_IMAGE'; return info
    u,v=map(int,np.rint(uv)); err=camera.offset_y_mm(uv,tcp,PLANE)-info['offset_y_gt_mm']
    info.update(u_gt_px=float(uv[0]),v_gt_px=float(uv[1]),plane_offset_error_mm=float(err))
    if hidden[v,u]: info['reference_status']='EFFECT_OCCLUDED'
    elif seg is not None and int(seg[v,u,0]) not in geom_ids: info['reference_status']='GEOMETRY_OCCLUDED'
    elif seam.warp_mm>0: info['reference_status']='NONPLANAR_RESEARCH_ONLY'
    else: info['reference_status']='REFERENCE_IN_VIEW'
    return info


def preview(args):
    import mujoco
    from hieu_chuan import CameraGeometry
    model,seam=build_scene(args.shape,args.joint,args.seed,args.light,args.variable_gap,args.warp_mm,args.project)
    data=mujoco.MjData(model); ids=tuple(model.geom(n).id for n in ('plate_left','plate_right','backing'))
    out=Path(args.out); out.mkdir(parents=True,exist_ok=False)
    rows=[]; images=[]
    with mujoco.Renderer(model,H,W) as renderer:
        for i in range(args.frames):
            # Pose đặt trực tiếp để khảo sát ảnh, không phải điều khiển vòng kín.
            x=-.13+.26*i/max(1,args.frames-1); qx=x+.13
            y0=float(seam.y[0])+float(args.initial_offset_mm)/1000
            requested=np.array([qx,.15+y0,.225]); q=np.clip(requested,[0,0,0],[.4,.3,.25])
            data.qpos[:]=q; data.qvel[:]=0; data.ctrl[:]=q; mujoco.mj_forward(model,data)
            tcp=data.site('torch_tcp').xpos.copy(); camera=CameraGeometry.from_mujoco(model,data,W,H)
            start=time.perf_counter(); renderer.update_scene(data,camera='seam_camera'); rgb=renderer.render().copy(); mid=time.perf_counter()
            noisy,hidden,meta=apply_effect(rgb,args.case,i,args.seed,DT); end=time.perf_counter()
            renderer.enable_segmentation_rendering()
            try:
                renderer.update_scene(data,camera='seam_camera'); seg=renderer.render().copy()
            finally: renderer.disable_segmentation_rendering()
            seg[:,:,0]=np.where(seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM),seg[:,:,0],-1)
            ref=reference(camera,seam,tcp,hidden,seg,ids)
            row=dict(frame=i,shape=args.shape,joint=args.joint,light=args.light,warp_mm=args.warp_mm,
                tcp_x_mm=float(tcp[0]*1000),tcp_y_mm=float(tcp[1]*1000),tcp_z_mm=float(tcp[2]*1000),pose_clamped=bool(np.any(q!=requested)),
                render_ms=(mid-start)*1000,effect_ms=(end-mid)*1000,render_effect_ms=(end-start)*1000,**meta,**ref)
            rows.append(row); im=Image.fromarray(noisy); im.save(out/f'frame_{i:03d}.png')
            overlay=im.copy(); d=ImageDraw.Draw(overlay)
            if ref['u_gt_px'] is not None:
                u,v=ref['u_gt_px'],ref['v_gt_px']; d.ellipse((u-3,v-3,u+3,v+3),outline='lime',width=1)
            d.rectangle((0,0,W,26),fill='black'); d.text((3,2),f"{meta['case']} | {args.joint}",fill='white'); d.text((3,14),ref['reference_status'],fill='white'); images.append(overlay)
    with (out/'frames.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    images[0].save(out/'preview.gif',save_all=True,append_images=images[1:],duration=100,loop=0)
    times=np.array([r['render_effect_ms'] for r in rows]); summary=dict(frames=len(rows),mode='POSE_SWEEP_NOT_CONTROL',
        mean_render_effect_ms=float(times.mean()),p95_render_effect_ms=float(np.percentile(times,95)),
        max_render_effect_ms=float(times.max()),over_100ms=int((times>100).sum()),
        render_effect_throughput_fps=float(1000/times.mean()),command_latency_ms=None,
        notes='Không tính segmentation/ghi ảnh/suy luận/điều khiển; FPS chỉ của render+hiệu ứng; overlay là GT.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8'); print(json.dumps(summary,indent=2,ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--project',type=Path,default=ROOT); p.add_argument('--shape',choices=SHAPES,default='song'); p.add_argument('--joint',choices=JOINTS,default='giap-moi'); p.add_argument('--light',choices=LIGHTS,default='deu'); p.add_argument('--case',choices=CASES,default='chuoi'); p.add_argument('--seed',type=int,default=13); p.add_argument('--frames',type=int,default=45); p.add_argument('--variable-gap',action='store_true'); p.add_argument('--warp-mm',type=float,default=0); p.add_argument('--initial-offset-mm',type=float,default=10); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    if not 2<=a.frames<=300 or not abs(a.initial_offset_mm)<=150 or a.seed<0: p.error('frames 2..300, initial offset ±150 mm, seed >=0')
    preview(a)
