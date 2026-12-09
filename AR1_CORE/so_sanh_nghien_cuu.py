"""Offline mask comparison only; no motion commands, no control integration."""
import argparse, json, sys, time, hashlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageDraw
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'thu_nghiem_anh_that'
sys.path.insert(0,str(ROOT/'AR1_TRAIN_V5'))

def load(tag):
    import torch
    from model import SmallUNet
    p=BASE/tag; s=json.loads((p/'summary.json').read_text(encoding='utf-8')); f=p/'experimental.pt'
    if s.get('status')!='OFFLINE_EXPERIMENT_COMPLETE' or hashlib.sha256(f.read_bytes()).hexdigest()!=s.get('checkpoint_sha256'): raise ValueError('Incomplete or modified checkpoint: '+tag)
    ck=torch.load(f,map_location='cpu',weights_only=True); cfg=ck['config']
    if cfg.get('scope')!='OFFLINE_ONLY_NOT_APPROVED' or cfg.get('mask_semantics')!='EXPERIMENTAL_CENTERLINE_BAND': raise ValueError('Unexpected checkpoint scope')
    if (cfg['width'],cfg['height'])!=(160,120):raise ValueError('Unexpected image size')
    if cfg['threshold']!=s['selected_threshold'] or cfg['epoch']!=s['selected_epoch']:raise ValueError('Checkpoint metadata mismatch')
    net=SmallUNet(cfg['base']);net.load_state_dict(ck['state_dict']);net.eval();return net,cfg

def predict(im,model):
    import torch
    net,cfg=model;w,h=im.size;W,H=cfg['width'],cfg['height'];scale=min(W/w,H/h);nw,nh=max(1,round(w*scale)),max(1,round(h*scale));ox,oy=(W-nw)//2,(H-nh)//2
    x=Image.new('L',(W,H));x.paste(im.convert('L').resize((nw,nh),Image.Resampling.BILINEAR),(ox,oy));t=time.perf_counter()
    with torch.inference_mode():p=net(torch.from_numpy(np.asarray(x).copy()).float()[None,None]/255).sigmoid()[0,0].numpy()
    elapsed=(time.perf_counter()-t)*1000
    mask=(p[oy:oy+nh,ox:ox+nw]>=cfg['threshold']);m=Image.fromarray(mask.astype(np.uint8)*255).resize(im.size,Image.Resampling.NEAREST)
    overlay=Image.composite(Image.blend(im,Image.new('RGB',im.size,(25,240,105)),.55),im,m)
    return overlay,float(mask.mean()),elapsed

def compare(im,models):
    out=[im];info=[]
    for model in models:
        overlay,frac,ms=predict(im,model);out.append(overlay);info.append((frac,ms))
    return out,info

def sheet(images,info,out):
    canvas=Image.new('RGB',(1200,350),'#ffffff');d=ImageDraw.Draw(canvas)
    for i,(title,pic) in enumerate(zip(('Original','Pilot: 2 epochs','Extended experiment'),images)):
        pic=ImageOps.contain(pic,(390,285));canvas.paste(pic,(i*400+(400-pic.width)//2,35+(285-pic.height)//2));d.text((i*400+12,10),title,fill='black')
        if i:d.text((i*400+12,325),f'Predicted area: {info[i-1][0]*100:.2f}% | inference: {info[i-1][1]:.1f} ms',fill='black')
    canvas.save(out)

def main():
    import torch
    torch.set_num_threads(3);p=argparse.ArgumentParser(description=__doc__);p.add_argument('--image',type=Path);p.add_argument('--out',type=Path);a=p.parse_args();models=[load(t) for t in ('pilot_cpu','extended_cpu')]
    if a.image:
        if not a.out: p.error('--out required with --image')
        with Image.open(a.image) as f:im=f.convert('RGB')
        images,info=compare(im,models);sheet(images,info,a.out);print('Saved:',a.out);return
    import tkinter as tk
    from tkinter import ttk,filedialog,messagebox
    from PIL import ImageTk
    win=tk.Tk();win.title('AR1 | So sanh AI nghien cuu anh tinh');win.geometry('1250x650');status=tk.StringVar(value='Chon anh. Mau xanh la mask du doan, khong phai duong da xac minh.')
    ttk.Label(win,textvariable=status,wraplength=1150).pack(pady=10);body=ttk.Frame(win);body.pack(fill='both',expand=True);body.rowconfigure(1,weight=1);panels=[]
    for j,t in enumerate(('Anh goc','Pilot 2 epoch','AI thu nghiem mo rong')):
        body.columnconfigure(j,weight=1);ttk.Label(body,text=t).grid(row=0,column=j);lab=ttk.Label(body,anchor='center');lab.grid(row=1,column=j,sticky='nsew');panels.append(lab)
    def choose():
        name=filedialog.askopenfilename(filetypes=[('Anh','*.png *.jpg *.jpeg *.tif *.tiff *.bmp'),('Tat ca','*.*')]);
        if not name:return
        try:
            with Image.open(name) as f:im=f.convert('RGB')
            pics,info=compare(im,models)
            for lab,pic in zip(panels,pics):
                photo=ImageTk.PhotoImage(ImageOps.contain(pic,(400,500)));lab.configure(image=photo);lab.photo=photo
            status.set(f'{Path(name).name} | Pilot {info[0][1]:.1f} ms | Extended {info[1][1]:.1f} ms | Mask du doan, khong phai do chinh xac.')
        except Exception as e:messagebox.showerror('Loi',str(e))
    ttk.Button(win,text='Chon anh',command=choose).pack(pady=10);win.mainloop()
if __name__=='__main__':main()
