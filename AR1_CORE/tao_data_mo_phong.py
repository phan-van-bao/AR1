"""Tạo ảnh RGB có nhãn từ hai phôi. Chia nhóm theo hình học trước khi chụp."""
import csv
import json
from pathlib import Path
import mujoco
import numpy as np
from PIL import Image
from mo_phong import ROOT, W, H, PLANE, build
from nhieu_camera import disturb


def main():
    folder = ROOT/'data_mo_phong'
    folder.mkdir(exist_ok=True)
    records = []
    for group in range(12):
        rng = np.random.default_rng(6100+group)
        model,x,y = build('song', seed=group)
        data = mujoco.MjData(model)
        cam = model.camera('seam_camera').id
        focal = H/(2*np.tan(np.radians(model.cam_fovy[cam])/2))
        yy,xx = np.indices((H,W))
        rays = np.stack(((xx-(W-1)/2)/focal,((H-1)/2-yy)/focal,-np.ones_like(xx)),axis=-1)
        split = 'train' if group<8 else ('val' if group<10 else 'test')
        with mujoco.Renderer(model,H,W) as renderer:
            for i in range(12):
                base_x = -.09+.012*i
                data.qpos[:] = [base_x+.2,.15+np.interp(base_x,x,y)+rng.uniform(-.015,.015),rng.uniform(.20,.228)]
                mujoco.mj_forward(model,data)
                renderer.update_scene(data,camera=cam)
                rgb = renderer.render().copy()
                renderer.enable_segmentation_rendering()
                renderer.update_scene(data,camera=cam)
                seg = renderer.render().copy()
                renderer.disable_segmentation_rendering()
                direction = rays @ data.cam_xmat[cam].reshape(3,3).T
                origin = data.cam_xpos[cam]
                world = origin + direction*((PLANE-origin[2])/direction[:,:,2,None])
                wx,wy=world[:,:,0],world[:,:,1]
                seam_y = np.interp(wx,x,y)
                slope = np.interp(wx,x,np.gradient(y,x))
                dist = abs(wy-seam_y)/np.sqrt(1+slope*slope)
                visible_surface = np.isin(seg[:,:,0],[model.geom(n).id for n in ('plate_left','plate_right','backing')]) & (seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
                positive = (dist<=.001)&(abs(wx)<.125)&visible_surface
                effect = ('sach','toi','khoi','tia','mo','loa')[i%6]
                rgb = disturb(rgb,effect,25)
                status = 'UNOBSERVABLE' if effect=='loa' else 'SIM_GEOMETRY'
                key=f'g{group:02d}_{i:02d}'
                Image.fromarray(rgb).save(folder/(key+'.png'))
                mask_name = ''
                if status != 'UNOBSERVABLE':
                    mask_name=key+'_mask.png'
                    Image.fromarray(positive.astype('uint8')*255).save(folder/mask_name)
                records.append(dict(image=key+'.png',mask=mask_name,group_id=f'sim_{group}',split=split,
                                    effect=effect,status=status,pose_xyz_joint_m=json.dumps(data.qpos.tolist())))
    with (folder/'manifest.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    print(len(records),'ảnh RGB')
if __name__=='__main__':
    main()
