"""Image-only comparison on the same ROI. No calibrated coordinates or device I/O."""
import numpy as np
from PIL import Image, ImageDraw
from ar1_studio import extract_trace


def letter(im):
    w,h=im.size; s=min(240/w,180/h); nw,nh=max(1,round(w*s)),max(1,round(h*s)); x,y=(240-nw)//2,(180-nh)//2
    canvas=Image.new('L',(240,180)); canvas.paste(im.convert('L').resize((nw,nh),Image.Resampling.BILINEAR),(x,y))
    valid=np.zeros((180,240),bool); valid[y:y+nh,x:x+nw]=True
    return np.asarray(canvas,dtype=np.float32)/255,valid,(nw/w,nh/h,x,y)


def mv_map(x,v,polarity='Tối'):
    import cv2
    ys,xs=np.where(v); y0,y1=ys.min(),ys.max()+1; x0,x1=xs.min(),xs.max()+1
    a=np.uint8(np.clip(x[y0:y1,x0:x1]*255,0,255)); out=np.zeros_like(x)
    if min(a.shape)<15: return out
    # Contrast enhancement then local ridge response, restricted to the selected ROI.
    a=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(a)
    a=cv2.GaussianBlur(a,(3,3),0)
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13))
    op=cv2.MORPH_BLACKHAT if polarity=='Tối' else cv2.MORPH_TOPHAT
    r=cv2.morphologyEx(a,op,k)
    cutoff=max(12.,float(np.percentile(r,88)))
    keep=(r>=cutoff).astype(np.uint8)
    keep=cv2.morphologyEx(keep,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
    # Suppress ROI edges; never fill missing rows artificially.
    keep[:3]=0; keep[-3:]=0; keep[:,:3]=0; keep[:,-3:]=0
    out[y0:y1,x0:x1]=keep
    return out


def get_trace(prob,v,threshold):
    try:
        p,c=extract_trace(prob,v,threshold); return dict(path=p,coverage=c,reason='Có đoạn liên tục')
    except ValueError as e: return dict(path=None,coverage=0.,reason=str(e))


def combine(a,b,v):
    if a['path'] is None or b['path'] is None:
        return dict(path=None,coverage=0.,reason='Từ chối: một phương pháp không có đường'),None
    da={int(y):float(x) for x,y in a['path']}; db={int(y):float(x) for x,y in b['path']}; common=sorted(da.keys() & db.keys())
    if not common: return dict(path=None,coverage=0.,reason='Không có hàng ảnh chung'),None
    dif=np.asarray([abs(da[y]-db[y]) for y in common]); agreement=dict(common_rows=len(common),mean_px=float(dif.mean()),max_px=float(dif.max()))
    # Agreement is not accuracy. Conservative default, only on continuous overlapping rows.
    height=np.ptp(np.where(v)[0])+1
    if len(common)<max(15,.30*height) or np.any(np.diff(common)!=1) or dif.max()>5:
        return dict(path=None,coverage=0.,reason='Từ chối: hai phương pháp không đồng thuận'),agreement
    p=np.asarray([((da[y]+db[y])/2,y) for y in common]); return dict(path=p,coverage=len(common)/height,reason='Đồng thuận trên đoạn chung'),agreement


def analyze(im,ai=None,polarity='Tối'):
    x,v,t=letter(im); mv=get_trace(mv_map(x,v,polarity),v,.5)
    unet=dict(path=None,coverage=0.,reason='Chưa nạp AI')
    if ai is not None:
        import torch
        net,dev,policy,_=ai
        with torch.inference_mode(): p=net(torch.from_numpy(x.copy())[None,None].to(dev)).sigmoid()[0,0].cpu().numpy()
        unet=get_trace(p,v,float(policy['threshold']))
    hybrid,agreement=combine(mv,unet,v)
    return x,v,t,{'MV (ảnh)':mv,'AI':unet,'Kết hợp (ảnh)':hybrid},agreement


def overlay(x,result):
    im=Image.fromarray(np.repeat(np.uint8(np.clip(x*255,0,255))[...,None],3,axis=2))
    if result['path'] is not None: ImageDraw.Draw(im).line([tuple(p) for p in result['path']],fill='#1fe28a',width=2)
    return im


def self_test():
    im=Image.new('L',(240,180),190); d=ImageDraw.Draw(im); d.line([(100+y//12,y) for y in range(180)],fill=20,width=5)
    x,v,t,r,_=analyze(im); assert r['MV (ảnh)']['path'] is not None, r
    a=r['MV (ảnh)']; b=dict(path=a['path'].copy(),coverage=a['coverage']); c,g=combine(a,b,v); assert c['path'] is not None and g['max_px']==0
    b['path'][:,0]+=12; c,g=combine(a,b,v); assert c['path'] is None and g['max_px']==12
    d.line([(35,y) for y in range(180)],fill=20,width=5); _,_,_,r,_=analyze(im); assert r['MV (ảnh)']['path'] is None
    _,_,_,r,_=analyze(Image.new('L',(240,180),180)); assert r['MV (ảnh)']['path'] is None
    print('HYBRID_IMAGE_FIXTURES_PASS (synthetic image logic; no real-image accuracy claim)')

if __name__=='__main__': self_test()
