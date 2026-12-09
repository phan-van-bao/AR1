"""Recover labels for ORIGINAL V6 simulation frames; never apply V7 pose to old RGB."""
import argparse, csv, json, re, sys
from pathlib import Path
import numpy as np
from PIL import Image
from hieu_chuan import CameraGeometry

PLANE = .17
W,H = 240,180

def legacy_pose(q):
    tcp = np.array([q[0]-.2,q[1]-.15,.4-q[2]])
    origin = tcp + [.07,0,.09]
    a = np.array([0.,-1.,0.]); b = np.array([.85,0.,-.52]); b /= np.linalg.norm(b)
    return tcp, CameraGeometry.from_fovy(W,H,50,origin,np.column_stack((a,b,np.cross(a,b))))

def reference(group):
    x = np.linspace(-.125,.125,101)
    rng = np.random.default_rng(6100+group)
    y = rng.uniform(-.01,.01)+rng.uniform(-.18,.18)*x+rng.uniform(.002,.018)*np.sin(rng.uniform(20,45)*x+rng.uniform(0,6))
    return x,y

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=Path('.'))
    p.add_argument('--out',type=Path,default=Path('ket_qua_gd2/manifest_v6_mm.csv'))
    a=p.parse_args(); root=a.project.resolve(); folder=root/'data_mo_phong'
    if a.out.resolve() == (folder/'manifest.csv').resolve(): raise ValueError('Never overwrite original manifest')
    if a.out.exists(): raise FileExistsError('Choose a new --out path; existing output is preserved')
    sys.path.insert(0,str(root))
    from phoi_giap_moi import joint_parts
    src=list(csv.DictReader((folder/'manifest.csv').open(encoding='utf-8-sig',newline='')))
    if len(src)!=144: raise ValueError('Expected original V6 144-frame manifest; do not use for new dataset')
    groups={}; result=[]
    for r in src:
        m=re.fullmatch(r'sim_(\d+)',r['group_id']); k=re.fullmatch(r'g(\d+)_(\d+)\.png',r['image'])
        if not m or not k or int(m[1])!=int(k[1]): raise ValueError('Unknown V6 group/frame')
        g,i=int(m[1]),int(k[2])
        if not (0<=g<12 and 0<=i<12): raise ValueError('Unexpected V6 group/frame index')
        if g not in groups:
            x,y=reference(g); _,line=joint_parts(np.column_stack((x,y)))
            actual=np.asarray(line.coords,float)
            if actual[0,0]>actual[-1,0]: actual=actual[::-1]
            if np.any(np.diff(actual[:,0])<=0): raise ValueError('Nonmonotonic V6 geometry')
            rng=np.random.default_rng(6100+g)
            poses=[]
            for j in range(12):
                base=-.09+.012*j
                poses.append([base+.2,.15+np.interp(base,x,y)+rng.uniform(-.015,.015),rng.uniform(.20,.228)])
            groups[g]=(actual,poses)
        actual,poses=groups[g]; q=np.asarray(json.loads(r['pose_xyz_joint_m']),float)
        if q.shape!=(3,) or not np.allclose(q,poses[i],atol=1e-10,rtol=0): raise ValueError(f'Pose does not match original generator: {r["image"]}')
        with Image.open(folder/r['image']) as im:
            if im.size!=(W,H): raise ValueError('Unexpected legacy image dimensions')
        tcp,cam=legacy_pose(q); target=cam.optical_target(PLANE); x=target[0]
        in_path=actual[0,0]<=x<=actual[-1,0]
        y=float(np.interp(x,actual[:,0],actual[:,1])) if in_path else None
        uv=None; support=False
        if y is not None:
            uv=cam.world_to_pixel([x,y,PLANE]); u,v=uv
            if r['status']=='SIM_GEOMETRY' and r['mask'] and 0<=u<=W-1 and 0<=v<=H-1:
                with Image.open(folder/r['mask']) as im:
                    if im.size!=(W,H): raise ValueError('Mask dimensions do not match image')
                    mask=np.asarray(im.convert('L'))>0
                # Existing V6 mask is a proxy, not an independent annotation of visibility.
                uc,vc=int(round(u)),int(round(v))
                support=bool(mask[max(0,vc-1):min(H,vc+2),max(0,uc-2):min(W,uc+3)].any())
        offset=None if y is None else (y-tcp[1])*1000
        result.append(dict(r,calibration_id='V6_LEGACY_TILTED',label_source='reconstructed_geometry_not_measured',
                           tcp_x_mm=tcp[0]*1000,tcp_y_mm=tcp[1]*1000,tcp_z_mm=tcp[2]*1000,
                           target_x_mm=x*1000,lookahead_mm=(x-tcp[0])*1000,
                           seam_y_gt_mm=None if y is None else y*1000,offset_y_gt_mm=offset,
                           target_u_px=None if uv is None else uv[0],target_v_px=None if uv is None else uv[1],
                           target_mask_support=int(support),offset_y_mm=offset if support else None))
    if len({r['image'] for r in result})!=144: raise ValueError('Duplicate frame identifiers')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0])); w.writeheader(); w.writerows(result)
    summary=dict(frames=len(result),geometry_labels=sum(r['offset_y_gt_mm'] is not None for r in result),
                 mask_supported_labels=sum(r['target_mask_support'] for r in result),
                 unobservable_frames=sum(r['status']=='UNOBSERVABLE' for r in result),
                 lookahead_min_mm=min(r['lookahead_mm'] for r in result),lookahead_max_mm=max(r['lookahead_mm'] for r in result),
                 output=str(a.out),note='Reconstructed from old poses, old camera orientation and original generator; not measured physical labels')
    print(json.dumps(summary,indent=2,ensure_ascii=False))
if __name__=='__main__': main()
