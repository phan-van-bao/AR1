"""Hình học phôi GD3, mét; không thay đổi mô hình/nhãn lịch sử GD2."""
from dataclasses import dataclass
from xml.etree import ElementTree as ET
import numpy as np

SHAPES = ('thang','nghieng','cong','song','doi-ban-kinh')
JOINTS = ('giap-moi','chu-v','han-chong')
PLANE = .17

@dataclass(frozen=True)
class Seam:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    gap: np.ndarray
    joint: str
    warp_mm: float

    def point(self, x):
        if not np.isfinite(x) or not self.x[0] <= x <= self.x[-1]:
            return None
        return np.array([x, np.interp(x,self.x,self.y), np.interp(x,self.x,self.z)])


def make_seam(shape='song', joint='giap-moi', seed=0, variable_gap=False, warp_mm=0):
    if shape not in SHAPES or joint not in JOINTS or not 0 <= warp_mm <= 1:
        raise ValueError('shape/joint không hợp lệ hoặc warp ngoài 0..1 mm')
    rng=np.random.default_rng(seed)
    x=np.linspace(-.125,.125,101); t=x/.125
    y=np.full_like(x,rng.uniform(-.006,.006))
    if shape=='nghieng': y+=rng.choice([-1,1])*rng.uniform(.12,.25)*x
    elif shape=='cong': y+=rng.uniform(.012,.026)*(t*t-.5)
    elif shape=='song': y+=rng.uniform(.008,.018)*np.sin(rng.uniform(2.7,4.5)*t+rng.uniform(-1,1))
    elif shape=='doi-ban-kinh': y+=.016*t*t+.010*t**3
    # Biến dạng bề mặt Z nhẹ: thử thách giả thiết mặt phẳng, không phải FEM nhiệt.
    z=PLANE+warp_mm/1000*np.sin(np.pi*t)*np.cos(.4*np.pi*t)
    gap=np.full_like(x,.002 if joint=='giap-moi' else .006 if joint=='chu-v' else 0.)
    if variable_gap and joint!='han-chong': gap*=1+.35*np.sin(3*t+.4)
    return Seam(x,y,z,gap,joint,float(warp_mm))


def strip_mesh(x, sections):
    """Mặt cắt YZ ngược chiều kim đồng hồ; lưới kín, mỗi mặt chia 2 tam giác."""
    sections=np.asarray(sections,float)
    if sections.shape!=(len(x),4,2): raise ValueError('Bad sections')
    v=np.column_stack((np.repeat(x,4),sections.reshape(-1,2)))
    f=[(0,2,1),(0,3,2)]
    for i in range(len(x)-1):
        for j in range(4):
            a=4*i+j; b=4*i+(j+1)%4; c=b+4; d=a+4
            f.extend([(a,b,c),(a,c,d)])
    k=4*(len(x)-1); f.extend([(k,k+1,k+2),(k,k+2,k+3)])
    return v,np.asarray(f,int)


def meshes(seam):
    left=[]; right=[]
    for y,z,g in zip(seam.y,seam.z,seam.gap):
        if seam.joint=='han-chong':
            # Đường mục tiêu là mép trên tấm chồng, không phải chân mối hàn dưới.
            left.append([[-.105,z-.010],[.105,z-.010],[.105,z-.004],[-.105,z-.004]])
            right.append([[y,z-.004],[.105,z-.004],[.105,z],[y,z]])
        else:
            root=g if seam.joint=='giap-moi' else .0015
            left.append([[-.105,z-.010],[y-root/2,z-.010],[y-g/2,z],[-.105,z]])
            right.append([[y+root/2,z-.010],[.105,z-.010],[.105,z],[y+g/2,z]])
    return {name:strip_mesh(seam.x,s) for name,s in [('left',left),('right',right)]}


def add_workpieces(xml,seam,crossing=False):
    world=xml.find('worldbody'); assets=xml.find('asset')
    for name in ('plate_left','plate_right','backing'):
        node=world.find(f"geom[@name='{name}']")
        if node is not None: world.remove(node)
    parts=[('',seam)]
    if crossing:
        parts=[]
        for suffix,edge in [('',(-.125,-.00125)),('_far',(.00125,.125))]:
            xx=np.linspace(*edge,51)
            parts.append((suffix,Seam(xx,*(np.interp(xx,seam.x,a) for a in
                (seam.y,seam.z,seam.gap)),seam.joint,seam.warp_mm)))
    for name,(v,f) in [(n+suffix,data) for suffix,part in parts for n,data in meshes(part).items()]:
        mesh='gd3_sheet_'+name
        ET.SubElement(assets,'mesh',name=mesh,vertex=' '.join(f'{a:.9f}' for a in v.ravel()),face=' '.join(map(str,f.ravel())))
        ET.SubElement(world,'geom',name='plate_'+name,type='mesh',mesh=mesh,material='steel',rgba='.52 .56 .60 1' if name=='left' else '.59 .62 .65 1',contype='0',conaffinity='0')
    ET.SubElement(world,'geom',name='backing',type='box',pos='0 0 .145',size='.125 .105 .008',rgba='.025 .028 .03 1',contype='0',conaffinity='0')
    return xml
