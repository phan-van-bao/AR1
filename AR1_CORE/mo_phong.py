"""Vòng kín trên hai phôi phẳng, hướng tiến +X. Đơn vị nội bộ mét."""
import argparse
import csv
import json
import sys
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from chi_so import tracking_metrics
from nhieu_camera import CASES, disturb
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from PIL import Image
from phoi_giap_moi import add_joint
from hieu_chuan import CameraGeometry

ROOT = Path(__file__).resolve().parent
W, H = 240, 180
PLANE = .17
DT = .1
CLOCK = time.perf_counter


def build(shape, seed=None, path=None, joint='giap-moi',reverse=False,warp_mm=0,crossing=False):
    x = np.linspace(-.125, .125, 101)
    y = np.full_like(x, .003)
    if shape == 'song':
        y += .012 * np.sin(x * 38)
    if shape in ('nghieng','cong','doi-ban-kinh'):
        from phoi_gd3 import make_seam
        seam=make_seam(shape,joint,0 if seed is None else seed)
        x,y=seam.x,seam.y
    elif seed is not None and shape=='song':
        rng = np.random.default_rng(6100+seed)
        y = rng.uniform(-.01,.01)+rng.uniform(-.18,.18)*x+rng.uniform(.002,.018)*np.sin(rng.uniform(20,45)*x+rng.uniform(0,6))
    elif shape=='thang' and seed is not None:
        y.fill(np.random.default_rng(seed).uniform(-.015,.015))
    if path:
        pts = np.loadtxt(path,delimiter=',',skiprows=1,ndmin=2)/1000
        if pts.shape[1]!=2 or len(pts)<2 or not np.isfinite(pts).all() or np.any(np.diff(pts[:,0])<=0):
            raise ValueError("CSV cần hai cột x_mm,y_mm, X tăng liên tục")
        x,y = pts.T
        if x[0]>-.056 or x[-1]<.100 or max(abs(y))>.095 or max(abs(x))>.1251:
            raise ValueError("Đường vượt phôi hoặc thiếu chiều dài chạy")
    xml = ET.parse(ROOT / 'cartesian.xml').getroot()
    if reverse:
        for node in xml.iter():
            if node.get('name') in ('camera_arm','camera_housing','camera_lens','camera_front_ring','seam_camera','camera_optical_center'):
                p=node.get('pos').split()
                p[0]=str(.230-float(p[0]))
                node.set('pos',' '.join(p))
    if joint!='giap-moi' or warp_mm or crossing:
        from phoi_gd3 import JOINTS, Seam, add_workpieces
        if joint not in JOINTS or path is not None:
            raise ValueError('Unsupported joint or external path for this joint')
        if not 0<=warp_mm<=1: raise ValueError('Z warp outside 0..1 mm')
        gap = {'chu-v':.006,'han-chong':0.,'giap-moi':.002}[joint]
        z=PLANE+.001*warp_mm*np.sin(np.pi*x/.125)*np.cos(.4*np.pi*x/.125)
        seam = Seam(x, y, z, np.full_like(x, gap), joint, warp_mm)
        add_workpieces(xml, seam,crossing)
        model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'))
        return model, x, y
    _, centerline = add_joint(xml, np.column_stack((x, y)))
    # Score against the simplified/clipped centerline used by the mesh.
    xy = np.asarray(centerline.coords, dtype=float)
    if xy[0, 0] > xy[-1, 0]:
        xy = xy[::-1]
    if np.any(np.diff(xy[:, 0]) <= 0):
        raise ValueError("Rãnh phải là hàm Y(X) với X tăng nghiêm ngặt")
    x, y = xy.T
    world = xml.find('worldbody')
    for name in ('left', 'right'):
        world.find(f"geom[@name='plate_{name}']").set('pos', '0 0 .04')
    ET.SubElement(world, 'geom', name='backing', type='box', pos='0 0 .145', size='.16 .13 .008', rgba='.025 .028 .03 1')
    # Camera pose and workshop_light are defined only in cartesian.xml.
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'))
    return model, x, y


def projected_centers(rgb, mask, data, camera, focal):
    gray = rgb.mean(axis=2)
    geometry = CameraGeometry(W, H, focal, focal, data.cam_xpos[camera],
                              data.cam_xmat[camera].reshape(3, 3))
    points = []
    for row in range(15, H-15, 3):
        line = gray[row]
        if mask is None:
            # Local dark trough bounded by brighter metal on both sides.
            level = np.percentile(line, 65)
            selected = line < level * .62
        else:
            selected = mask[row]
        bounds = np.flatnonzero(np.diff(np.r_[False, selected, False]))
        runs = [(a,b) for a,b in zip(bounds[::2],bounds[1::2])
                if 5 < a and b < W-5 and 2 <= b-a <= 20]
        if len(runs) != 1:
            continue
        a,b = runs[0]
        u = (a+b-1)/2
        try:
            point = geometry.pixel_to_world([u, row], PLANE)
        except ValueError:
            continue
        points.append(point[:2])
    return np.asarray(sorted(points, key=lambda p:p[0]), dtype=float).reshape(-1, 2)


def run(args):
    model, refx, refy = build(args.shape,path=args.path)
    data = mujoco.MjData(model)
    data.qpos[:] = [.145, .15, .228]
    data.ctrl[:] = data.qpos
    mujoco.mj_forward(model, data)
    cam = model.camera('seam_camera').id
    tcp = model.site('torch_tcp').id
    focal = H / (2*np.tan(np.radians(model.cam_fovy[cam])/2))
    renderer = mujoco.Renderer(model,H,W)
    mask_fn = lambda im: None
    if args.method.startswith('unet'):
        sys.path.insert(0,str(ROOT/'AR1_TRAIN_V5'))
        from inference import load_model, predict, torch
        torch.set_num_threads(2)
        folder = ROOT/'AR1_TRAIN_V5/ket_qua/holdout'
        net,cfg,device = load_model(ROOT/'thich_nghi/best.pt' if args.method=='unet-moi' else folder/'best.pt')
        settings = json.loads((folder/'settings_val.json').read_text())
        def mask_fn(rgb):
            result = predict(Image.fromarray(rgb),net,cfg,device,'unet',settings)
            t = result['transform']
            px,py = t['pad_x'],t['pad_y']
            mask = result['mask'][py:py+t['resized_height'],px:px+t['resized_width']]
            return np.asarray(Image.fromarray(mask).resize((W,H),Image.Resampling.NEAREST))
    out = ROOT/'ket_qua_v6'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    ctx = nullcontext(None)
    if args.view:
        from mujoco import viewer
        ctx = viewer.launch_passive(model,data)
    overview = mujoco.MjvCamera()
    overview.distance = .88
    overview.lookat[:] = [0,0,.35]
    overview.azimuth,overview.elevation = 125,-22
    rows = []
    frames = []
    history = {}
    start = CLOCK()
    try:
        with ctx as view:
            if view:
                view.cam.distance=.85
                view.cam.lookat[:]=[0,0,.35]
            for i in range(180):
                if view and not view.is_running():
                    break
                tick = CLOCK()
                renderer.update_scene(data,camera=cam)
                rgb = renderer.render().copy()
                rgb = disturb(rgb,args.case,i)
                if args.case == "tre" and 22 <= i < 30:
                    time.sleep(.12)
                points = projected_centers(rgb,mask_fn(rgb),data,cam,focal)
                pos = data.site_xpos[tcp].copy()
                target_x = min(.065,data.ctrl[0]-.2 + .0015)
                valid = len(points)>=5 and np.max(np.abs(np.diff(points[:,1]))) < .008
                approach = False
                if valid and CLOCK()-tick < DT and np.ptp(rgb)>12:
                    for wx,wy in points:
                        history[round(wx,4)] = wy
                    xs = sorted(history)
                    approach = target_x < xs[0]
                    valid = target_x <= xs[-1]
                    y = np.interp(target_x,xs,[history[x] for x in xs])
                    valid = valid and abs(y-pos[1]) < .020
                fresh = CLOCK()-tick < DT
                valid = valid and fresh and np.ptp(rgb)>12
                if valid:
                    data.ctrl[:2] = [target_x+.2, np.clip(y+.15,0,.3)]
                else:
                    data.ctrl[:2] = data.qpos[:2]
                delay = CLOCK()-tick
                if i in (0,24):
                    Image.fromarray(rgb).save(out/f'camera_{i}.png')
                mujoco.mj_step(model,data,nstep=100)
                actual = data.site_xpos[tcp].copy()
                error = abs(actual[1]-np.interp(actual[0],refx,refy))*1000
                if view:
                    view.set_images((mujoco.MjrRect(12,12,W,H),rgb))
                    view.sync()
                if args.record and i%2 == 0:
                    renderer.update_scene(data,camera=overview)
                    frames.append(np.concatenate((renderer.render().copy(),rgb),axis=1))
                rows.append(dict(frame=i,sim_s=data.time,wall_s=CLOCK()-start,
                                 command_x_mm=data.ctrl[0]*1000-200,command_y_mm=data.ctrl[1]*1000-150,
                                 x_mm=actual[0]*1000,y_mm=actual[1]*1000,error_y_mm=error,
                                 approach=int(approach),visible=int(valid),capture_to_ctrl_ms=delay*1000,
                                 cycle_ms=(CLOCK()-tick)*1000))
                if actual[0] >= .064 or (i>=15 and not any(r['visible'] for r in rows[-15:])):
                    break
                if args.pace or view:
                    time.sleep(max(0,start+(i+1)*DT-CLOCK()))
    finally:
        renderer.close()
    wall_duration = CLOCK()-start
    if frames:
        imgs = [Image.fromarray(f) for f in frames]
        imgs[0].save(out/"demo.gif",save_all=True,append_images=imgs[1:],duration=200,loop=0)
    if not rows:
        return
    with (out/'frames.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    values=lambda key: np.array([r[key] for r in rows])
    summary=dict(custom_path=str(args.path) if args.path else None,shape=args.shape,method=args.method,case=args.case,frames=len(rows),
                 reached_end=bool(rows[-1]['x_mm']>=64),lost_pct=100*(1-values('visible').mean()),
                 **tracking_metrics(rows),
                 p95_capture_to_ctrl_ms=np.percentile(values('capture_to_ctrl_ms'),95),
                 cycles_over_100ms=int((values('cycle_ms')>100).sum()),rtf=data.time/wall_duration, paced=bool(args.pace or args.view),
                 p99_capture_to_ctrl_ms=np.percentile(values("capture_to_ctrl_ms"),99),
                 max_capture_to_ctrl_ms=values("capture_to_ctrl_ms").max())
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--shape',choices=['thang','song'],default='song')
    parser.add_argument('--method',choices=['khe-toi','unet','unet-moi'],default='khe-toi')
    parser.add_argument('--case',choices=CASES,default='sach')
    parser.add_argument('--record',action='store_true')
    parser.add_argument('--path',type=Path,help='CSV vật mẫu dựng từ ảnh đã duyệt')
    parser.add_argument('--view',action='store_true')
    parser.add_argument('--pace',action='store_true')
    run(parser.parse_args())
