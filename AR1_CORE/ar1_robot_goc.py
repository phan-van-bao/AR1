"""Original Cartesian MuJoCo model for visual previews only.
No actuator commands, physical device interface, or acceptance modifications.
The offline path uses an explicitly arbitrary display scale, not image calibration.
"""
from pathlib import Path
import hashlib
import xml.etree.ElementTree as ET
import numpy as np

CORE = Path(__file__).resolve().parent
SHAPES = {'Thẳng':'thang', 'Cong':'cong', 'Sóng':'song'}
FRAMES = 161
DISPLAY_SCALE = .20  # arbitrary scene size, not a calibrated measurement


def original_xml(root=CORE):
    return ET.parse(Path(root)/'cartesian.xml').getroot()


def photo_xml(points, root=CORE):
    pts = np.asarray(points, float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts)<2 or not np.isfinite(pts).all() or np.max(np.abs(pts))>.51:
        raise ValueError('Đường ảnh chuẩn hóa không hợp lệ')
    tree = original_xml(root)
    world = tree.find('worldbody')
    for name in ('plate_left','plate_right','backing'):
        node = world.find(f"geom[@name='{name}']")
        if node is not None: world.remove(node)
    ET.SubElement(world,'geom',name='photo_preview_board',type='box',pos='0 0 .155',size='.13 .13 .015',rgba='.30 .35 .40 1',contype='0',conaffinity='0')
    for i,(a,b) in enumerate(zip(pts[:-1],pts[1:])):
        if np.linalg.norm(a-b)<1e-8: continue
        xy = np.r_[a*DISPLAY_SCALE,.173,b*DISPLAY_SCALE,.173]
        ET.SubElement(world,'geom',name=f'photo_preview_line_{i}',type='capsule',size='.0015',fromto=' '.join(f'{v:.8f}' for v in xy),rgba='.08 .85 .38 1',contype='0',conaffinity='0')
    return ET.tostring(tree,encoding='unicode')


def photo_pose(point):
    p=np.asarray(point,float)
    if p.shape!=(2,) or not np.isfinite(p).all() or np.max(np.abs(p))>.51:
        raise ValueError('Điểm ảnh chuẩn hóa không hợp lệ')
    # Graphical pose, with tool displayed above board. Not a robot command.
    return np.array([.20+p[0]*DISPLAY_SCALE,.15+p[1]*DISPLAY_SCALE,.10])


def sweep_pose(index):
    if not 0<=index<FRAMES: raise ValueError('Frame ngoài lượt quan sát')
    # Visualization sweep, deliberately independent of recognition.
    return np.array([.01+.00145*index,.15,.225])


def observation_scene(mj,shape,root=CORE):
    from mo_phong_gd3 import build_scene
    from phoi_gd3 import JOINTS
    model,_=build_scene(SHAPES[shape],JOINTS[0],24017,'deu',True,0,root)
    return model,mj.MjData(model)


def set_preview_pose(s,q):
    # No mj_step, no actuator outputs: set pose for render only.
    d=s['data']; m=s['model']; q=np.asarray(q,float)
    if q.shape!=(3,) or m.nq!=3 or not np.isfinite(q).all() or np.any(q<m.jnt_range[:,0]) or np.any(q>m.jnt_range[:,1]):
        raise ValueError('Vị trí hiển thị ảo ngoài giới hạn mô hình')
    d.qpos[:]=q; d.qvel[:]=0
    s['mj'].mj_forward(m,d)


def check():
    raw=(CORE/'cartesian.xml').read_bytes(); tree=original_xml()
    assert tree.find(".//camera[@name='seam_camera']") is not None
    assert tree.find(".//site[@name='torch_tcp']") is not None
    joints={n.attrib['name']:n.attrib['range'] for n in tree.findall('.//joint') if 'name' in n.attrib}
    assert joints=={'x_slide':'0 .4','y_slide':'0 .3','z_slide':'0 .25'}
    preview=ET.fromstring(photo_xml([[-.3,-.2],[0,0],[.3,.2]]))
    assert ET.tostring(preview.find(".//body[@name='frame']"))==ET.tostring(tree.find(".//body[@name='frame']"))
    assert len(preview.findall('.//geom[@name="photo_preview_line_0"]'))==1
    for q in [photo_pose([-.5,-.5]),photo_pose([.5,.5]),sweep_pose(0),sweep_pose(FRAMES-1)]:
        assert np.all(q>=0) and np.all(q<=np.array([.4,.3,.25]))
    assert (CORE/'cartesian.xml').read_bytes()==raw
    print('ORIGINAL_MODEL_STATIC_PASS',hashlib.sha256(raw).hexdigest())


if __name__=='__main__': check()
