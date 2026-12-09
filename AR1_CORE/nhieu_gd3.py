"""Hiệu ứng thị giác tổng hợp RGB, không mô phỏng vật lý hàn. Mask chỉ mô tả vùng che do hiệu ứng."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
CASES=('sach','bong','phan-xa','xuoc','dom','cam-bien','loa','dao-tuong-phan','nhap-nhay','tia','khoi','mo','che-khuat','mat-anh','chuoi')
ARC_CASES={'loa','dao-tuong-phan','nhap-nhay','tia','khoi'}

def phase(case,frame):
    if case not in CASES or frame<0: raise ValueError('Bad case/frame')
    if case!='chuoi': return case
    sequence=('sach','bong','loa','nhap-nhay','tia','khoi','che-khuat','mat-anh','sach')
    return sequence[min(frame//5,len(sequence)-1)]


def apply_effect(rgb,case,frame=0,seed=0,dt=.1):
    rgb=np.asarray(rgb)
    if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8 or min(rgb.shape[:2])<12 or dt<=0: raise ValueError('Expected RGB uint8 HxWx3')
    active=phase(case,frame); h,w=rgb.shape[:2]; yy,xx=np.indices((h,w),dtype=np.float32)
    x=xx/(w-1); y=yy/(h-1); t=frame*dt
    rng=np.random.default_rng(np.random.SeedSequence([seed,frame]))
    fixed=np.random.default_rng(seed); a=rgb.astype(np.float32); hidden=np.zeros((h,w),bool)
    if active=='bong': a*= (.40+.60/(1+np.exp(-18*(x-.48+.10*y))))[...,None]
    elif active=='phan-xa':
        g=np.exp(-((x-.28-.10*y)/.16)**2); a=a*(1-.28*g[...,None])+125*g[...,None]
    elif active in ('xuoc','dom','tia','che-khuat'):
        im=Image.fromarray(rgb.copy()); d=ImageDraw.Draw(im)
        if active=='xuoc':
            for _ in range(18):
                u,v=fixed.integers([0,0],[w,h]); length=int(fixed.integers(8,max(9,w//3)))
                shade=int(fixed.integers(45,220)); d.line((int(u),int(v),int(u+length),int(v+length*.12)),fill=(shade,)*3,width=1)
        elif active=='dom':
            for _ in range(28):
                u,v=fixed.integers([0,0],[w,h]); r=int(fixed.integers(1,4)); shade=int(fixed.integers(30,210)); d.ellipse((int(u-r),int(v-r),int(u+r),int(v+r)),fill=(shade,)*3)
        elif active=='tia':
            m=Image.new('L',(w,h)); md=ImageDraw.Draw(m)
            for _ in range(12):
                u,v=rng.integers([0,0],[w,h]); dx,dy=rng.integers(-10,11,2); line=(int(u),int(v),int(u+dx),int(v+dy))
                d.line(line,fill=(255,220,145),width=2); md.line(line,fill=255,width=2)
            hidden=np.asarray(m)>0
        else:
            u=int(w*(.45+.13*np.sin(t*3))); v=int(h*.35); r=int(w*.18); b=(max(0,u-r),v,min(w-1,u+r),int(h*.75)); d.rectangle(b,fill=(102,106,110)); hidden[b[1]:b[3]+1,b[0]:b[2]+1]=True
        a=np.asarray(im,dtype=np.float32)
    elif active=='cam-bien': a+=rng.normal(0,3,a.shape)+rng.normal(0,1,a.shape)*np.sqrt(np.maximum(a,1))*.35
    elif active=='loa':
        # Nguồn chói giả lập gần biên phía TCP (phía dưới ảnh), có đuôi bloom.
        u=.50+.05*np.sin(t*4); g=np.exp(-(((x-u)/.20)**2+((y-.87)/.26)**2)); a+=300*g[...,None]; hidden=np.all(a>=250,axis=2)
    elif active=='dao-tuong-phan': a=255-a
    elif active=='nhap-nhay': a*=.85+.32*np.sin(2*np.pi*1.7*t)+.12*np.sin(2*np.pi*3.1*t)
    elif active=='khoi':
        g=.76*np.exp(-(((x-.45-.15*np.sin(t*2))/.33)**2+((y-.6)/.40)**2)); blur=np.asarray(Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(1.4)),dtype=np.float32); a=blur*(1-g[...,None])+205*g[...,None]
    elif active=='mo': a=np.asarray(Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(2.2)),dtype=np.float32)
    elif active=='mat-anh': a[:]=0; hidden[:]=True
    out=np.clip(a,0,255).astype(np.uint8)
    return out,hidden,{'case':active,'arc_effect':active in ARC_CASES,'sim_time_s':float(t),'hidden_fraction':float(hidden.mean()),'frame_missing':active=='mat-anh'}
