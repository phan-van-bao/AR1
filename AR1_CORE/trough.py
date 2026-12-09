"""Check dark groove evidence on both sides of predicted band."""
import numpy as np
from PIL import Image

def supported_mask(im,mask):
    h,w=mask.shape
    a=np.asarray(im.convert('L').resize((w,h),Image.Resampling.BILINEAR),dtype=float)
    a=(np.roll(a,1,axis=0)+2*a+np.roll(a,-1,axis=0))/4
    delta=np.zeros_like(a)
    for k in (3,6,9):
        rise=np.minimum(a[:,:-2*k],a[:,2*k:])-a[:,k:-k]
        delta[:,k:-k]=np.maximum(delta[:,k:-k],rise)
    evidence=(delta>=12)&mask
    # Only keep runs that include a supported pixel.
    from scipy.ndimage import label
    labels,n=label(mask,[[0,0,0],[1,1,1],[0,0,0]])
    keep=np.zeros(n+1,bool)
    keep[labels[evidence]]=True
    return keep[labels]

def enhanced_view(im):
    """Suppress slow illumination changes and bright grid lines for dark joints."""
    from scipy.ndimage import gaussian_filter,grey_closing
    a=np.asarray(im.convert('L'),dtype=float)
    a=gaussian_filter(a, max(.6,im.width/640))
    radius=max(5,round(im.width*.023))
    residual=grey_closing(a,size=(1,2*radius+1))-a
    gain=100/max(12,np.percentile(residual,99.5))
    return Image.fromarray(np.clip(155-gain*residual,10,155).astype('uint8'))

def dark_path(im,model):
    """Preview a single elongated dark structure overlapping the AI band."""
    from auto_route import mixed_mask
    from scipy.ndimage import label,find_objects
    view=enhanced_view(im)
    seed=supported_mask(view,mixed_mask(view,model))
    seed=np.asarray(Image.fromarray(seed).resize(im.size,Image.Resampling.NEAREST))
    strength=155-np.asarray(view,dtype=float)
    blobs,_=label(strength>10,np.ones((3,3)))
    paths=[]
    for idx,bounds in enumerate(find_objects(blobs),1):
        vert,horiz=bounds
        length=vert.stop-vert.start
        if length<im.height*.4:
            continue
        region=blobs[bounds]==idx
        if np.mean((seed[bounds]&region).any(axis=1))<.30:
            continue
        points=[]
        for i,line in enumerate(region):
            cols=np.flatnonzero(line)
            if not len(cols) or np.ptp(cols)>.045*im.width:
                continue
            x=np.average(cols,weights=strength[bounds][i,cols])+horiz.start
            points.append((x,i+vert.start))
        if len(points)>.9*length and np.max(np.abs(np.diff(points,axis=0)))<.02*im.width:
            paths.append(points)
    return paths[0] if len(paths)==1 else None
