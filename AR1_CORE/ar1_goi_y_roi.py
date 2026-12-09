"""Static image inspection only. Generic centered crop proposals, not automatic ground truth."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from ar1_hybrid import analyze


def proposals(photo):
    w,h=photo.size
    # Include entire image, and bounded central crops at several scales.
    boxes=[(0,0,w,h)]
    for ww in (.8,.65,.5,.4):
        for y0,y1 in ((0.,1.),(.1,.95),(.15,.9)):
            box=(round(w*(1-ww)/2),round(h*y0),round(w*(1+ww)/2),round(h*y1))
            if min(box[2]-box[0],box[3]-box[1])>=40 and box not in boxes: boxes.append(box)
    choices=[]
    for box in boxes:
        im=photo.crop(box)
        for polarity in ('Tối','Sáng'):
            _,v,t,res,_=analyze(im,None,polarity); r=res['MV (ảnh)']
            if r['path'] is None: continue
            sx,sy,ox,oy=t
            p=(r['path']-[ox,oy]+.5)/[sx,sy]-.5+[box[0],box[1]]
            span=(np.ptp(p[:,1])+1)/h
            # Prefer long supported traces in original image, not tiny crops with high coverage.
            if span<.22: continue
            score=span*(.65+.35*r['coverage'])
            choices.append(dict(box=box,polarity=polarity,coverage=r['coverage'],span=float(span),path=p,score=float(score)))
    choices.sort(key=lambda r:r['score'],reverse=True)
    # Avoid showing nearly identical copies; preserve alternatives with distinct geometry.
    out=[]
    for r in choices:
        duplicate=False
        for a in out:
            y0=max(a['path'][0,1],r['path'][0,1]); y1=min(a['path'][-1,1],r['path'][-1,1])
            if y1-y0<.65*min(np.ptp(a['path'][:,1]),np.ptp(r['path'][:,1])): continue
            y=np.linspace(y0,y1,40)
            x1=np.interp(y,a['path'][:,1],a['path'][:,0]); x2=np.interp(y,r['path'][:,1],r['path'][:,0])
            if np.mean(np.abs(x1-x2))<.025*w: duplicate=True;break
        if not duplicate: out.append(r)
        if len(out)==3: break
    return out


def preview(photo,item):
    out=photo.convert('RGB').copy(); d=ImageDraw.Draw(out)
    d.rectangle(item['box'],outline='#ffcf35',width=max(2,photo.width//240))
    d.line([tuple(p) for p in item['path']],fill='#20f080',width=max(2,photo.width//160))
    return out


def self_test():
    im=Image.new('L',(320,240),180); ImageDraw.Draw(im).line([(150+y//15,y) for y in range(240)],fill=15,width=5)
    c=proposals(im); assert c and c[0]['span']>.7 and c[0]['polarity']=='Tối'
    assert not proposals(Image.new('L',(320,240),180))
    assert preview(im,c[0]).size==im.size
    for item in c: assert np.all(item['path']>=0) and np.all(item['path']<[320,240])
    print('ROI_PROPOSAL_FIXTURES_PASS (synthetic images; proposals require review)')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--image',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
    if a.self_test:self_test()
    elif a.image:
        im=Image.open(a.image);c=proposals(im)
        for i,r in enumerate(c): print(i+1,r['polarity'],r['box'],round(r['coverage']*100,2),round(r['span']*100,2))
        if a.out and c: preview(im,c[0]).save(a.out)
