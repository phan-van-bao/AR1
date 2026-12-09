"""Hiệu chuẩn ảnh đã khử méo của một mặt phẳng bằng cặp pixel-mm do người dùng đo."""
import csv
import json
import argparse
import numpy as np
from pathlib import Path

def norm(p):
    mean=p.mean(axis=0)
    scale=np.sqrt(2)/max(np.mean(np.linalg.norm(p-mean,axis=1)),1e-12)
    mat=np.array([[scale,0,-scale*mean[0]],[0,scale,-scale*mean[1]],[0,0,1]])
    return project(mat,p),mat

def project(mat,p):
    q=np.column_stack((p,np.ones(len(p)))) @ mat.T
    if np.any(abs(q[:,2])<1e-10):
        raise ValueError('Phép chiếu suy biến.')
    return q[:,:2]/q[:,2,None]

def fit(p,q):
    if len(p)<4: raise ValueError('Cần ít nhất 4 điểm fit phân bố trên mặt phẳng.')
    p,src=norm(p)
    q,dst=norm(q)
    a=[]
    for (u,v),(x,y) in zip(p,q):
        a.extend([[-u,-v,-1,0,0,0,x*u,x*v,x],[0,0,0,-u,-v,-1,y*u,y*v,y]])
    if np.linalg.matrix_rank(a)<8:
        raise ValueError('Điểm trùng hoặc thẳng hàng.')
    _,_,vt=np.linalg.svd(a)
    mat=np.linalg.inv(dst)@vt[-1].reshape(3,3)@src
    return mat/np.linalg.norm(mat)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('csv',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    rows=list(csv.DictReader(args.csv.open(encoding='utf-8-sig')))
    def points(role,keys):
        return np.array([[float(r[k]) for k in keys] for r in rows if r['role']==role])
    mat=fit(points('fit',['u','v']),points('fit',['x_mm','y_mm']))
    held=points('check',['u','v'])
    if not len(held): raise ValueError('Cần điểm check đo độc lập.')
    errors=np.linalg.norm(project(mat,held)-points('check',['x_mm','y_mm']),axis=1)
    args.out.write_text(json.dumps(dict(pixel_to_plane_mm=mat.tolist(),check_points=len(held),
                         check_mean_mm=errors.mean(),check_max_mm=errors.max()),indent=2))

# Shared camera model for stage 2. World coordinates in meters; pixels use
# centers indexed 0..W-1 and 0..H-1. MuJoCo camera looks along local -Z.
from dataclasses import dataclass

@dataclass(frozen=True)
class CameraGeometry:
    width: int
    height: int
    fx: float
    fy: float
    origin: np.ndarray
    rotation: np.ndarray

    def __post_init__(self):
        o = np.asarray(self.origin, dtype=float).copy()
        r = np.asarray(self.rotation, dtype=float).copy()
        if (self.width < 2 or self.height < 2 or not np.isfinite([self.fx,self.fy]).all()
                or min(self.fx,self.fy) <= 0 or o.shape != (3,) or r.shape != (3,3)
                or not np.isfinite(o).all() or not np.isfinite(r).all()
                or not np.allclose(r.T @ r, np.eye(3), atol=1e-7)
                or not np.isclose(np.linalg.det(r), 1, atol=1e-7)):
            raise ValueError('Invalid camera intrinsics or pose')
        o.setflags(write=False); r.setflags(write=False)
        object.__setattr__(self, 'origin', o)
        object.__setattr__(self, 'rotation', r)

    @property
    def cx(self): return (self.width - 1) / 2

    @property
    def cy(self): return (self.height - 1) / 2

    @classmethod
    def from_fovy(cls, width, height, fovy_deg, origin, rotation):
        if not 0 < fovy_deg < 180: raise ValueError('Invalid fovy')
        f = height / (2*np.tan(np.deg2rad(fovy_deg)/2))
        return cls(width, height, f, f, origin, rotation)

    @classmethod
    def from_mujoco(cls, model, data, width, height, camera='seam_camera'):
        cam = model.camera(camera).id
        # Valid for the project's perspective fovy camera, square pixels.
        return cls.from_fovy(width, height, model.cam_fovy[cam],
                             data.cam_xpos[cam], data.cam_xmat[cam].reshape(3,3))

    def pixel_to_world(self, uv, plane_z_m, require_inside=True):
        p = np.asarray(uv, dtype=float)
        if p.ndim == 0 or p.shape[-1] != 2 or not np.isfinite(p).all() or not np.isfinite(plane_z_m):
            raise ValueError('Expected finite (...,2) full-image pixel coordinates')
        if require_inside and np.any((p < 0) | (p > [self.width-1,self.height-1])):
            raise ValueError('Pixel outside image')
        local = np.stack(((p[...,0]-self.cx)/self.fx,
                          (self.cy-p[...,1])/self.fy, -np.ones(p.shape[:-1])), axis=-1)
        ray = local @ self.rotation.T
        if np.any(np.abs(ray[...,2]) < 1e-10): raise ValueError('Ray parallel to plane')
        t = (plane_z_m-self.origin[2])/ray[...,2]
        if np.any(t <= 0): raise ValueError('Plane behind camera or at origin')
        return self.origin + t[...,None]*ray

    def world_to_pixel(self, xyz, require_inside=False):
        p = np.asarray(xyz, dtype=float)
        if p.ndim == 0 or p.shape[-1] != 3 or not np.isfinite(p).all():
            raise ValueError('Expected finite (...,3) world coordinates in m')
        local = (p-self.origin) @ self.rotation
        depth = -local[...,2]
        if np.any(depth <= 1e-10): raise ValueError('Point behind camera')
        uv = np.stack((self.cx+self.fx*local[...,0]/depth,
                       self.cy-self.fy*local[...,1]/depth), axis=-1)
        if require_inside and np.any((uv < 0) | (uv > [self.width-1,self.height-1])):
            raise ValueError('Point outside image')
        return uv

    def optical_target(self, plane_z_m):
        return self.pixel_to_world([self.cx,self.cy], plane_z_m)

    def offset_y_mm(self, uv, tcp_xyz_m, plane_z_m):
        tcp = np.asarray(tcp_xyz_m, dtype=float)
        if tcp.shape != (3,) or not np.isfinite(tcp).all(): raise ValueError('Invalid TCP')
        return (self.pixel_to_world(uv, plane_z_m)[...,1]-tcp[1])*1000


def verify_mm(camera, world_xyz_m, plane_z_m, observed_uv=None):
    """Observed UV from independent markers is preferable to analytical roundtrip."""
    gt = np.asarray(world_xyz_m, dtype=float)
    if gt.ndim != 2 or gt.shape[1] != 3 or not len(gt) or not np.allclose(gt[:,2], plane_z_m):
        raise ValueError('Need nonempty reference points on calibration plane')
    uv = camera.world_to_pixel(gt, require_inside=True) if observed_uv is None else np.asarray(observed_uv,float)
    if uv.shape != (len(gt),2): raise ValueError('Reference/observation count mismatch')
    back = camera.pixel_to_world(uv, plane_z_m)
    delta = (back-gt)*1000
    norm_mm = np.linalg.norm(delta[:,:2],axis=1)
    return dict(mode='analytical_roundtrip' if observed_uv is None else 'observed_pixels',
                points=len(gt), mean_mm=float(norm_mm.mean()), max_mm=float(norm_mm.max()),
                mae_y_mm=float(np.abs(delta[:,1]).mean()), max_y_mm=float(np.abs(delta[:,1]).max()),
                details=[dict(u=float(p[0]),v=float(p[1]),x_gt_mm=float(g[0]*1000),y_gt_mm=float(g[1]*1000),
                              x_reconstructed_mm=float(b[0]*1000),y_reconstructed_mm=float(b[1]*1000),
                              error_mm=float(e)) for p,g,b,e in zip(uv,gt,back,norm_mm)])

if __name__ == '__main__':
    main()
