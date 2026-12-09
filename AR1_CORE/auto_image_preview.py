"""Automatic offline mask preview, independent of simulation and hardware."""
import argparse,json,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,ImageDraw
from so_sanh_nghien_cuu import load
from thu_nghiem_nhan_dien import ROOT, V5, rows, save, write
BASE=ROOT/'thu_nghiem_anh_that'
TAGS=('extended_cpu','mixed_legacy_6','gd4_mix')

def models():
    import torch
    torch.set_num_threads(3)
    candidates=[]
    for tag in TAGS:
        path=BASE/tag/'summary.json'
        if not path.is_file():continue
        s=json.loads(path.read_text(encoding='utf-8'))
        if s.get('status')=='OFFLINE_EXPERIMENT_COMPLETE':candidates.append((tag,s['validation']['dice'],load(tag)))
    if not candidates:raise ValueError('No complete research checkpoint')
    return sorted(candidates,key=lambda v:v[1],reverse=True)

def probability(x,net,cfg):
    import torch
    with torch.inference_mode():return net(torch.from_numpy(x.copy()).float()[None,None]/255).sigmoid()[0,0].numpy()

def analyze(im,cache):
    t=time.perf_counter();im=im.convert('RGB');w,h=im.size;W,H=160,120;s=min(W/w,H/h);nw,nh=max(1,round(w*s)),max(1,round(h*s));ox,oy=(W-nw)//2,(H-nh)//2
    gray=im.convert('L').resize((nw,nh),Image.Resampling.BILINEAR);x=Image.new('L',(W,H));x.paste(gray,(ox,oy));x=np.asarray(x);contrast=float(np.percentile(np.asarray(gray),95)-np.percentile(np.asarray(gray),5)); masks=[]
    for tag,score,(net,cfg) in cache:
        p=probability(x,net,cfg)[oy:oy+nh,ox:ox+nw];masks.append(p>=cfg['threshold'])
    m=masks[0];area=float(m.mean());agreement=None if len(masks)<2 else float(np.count_nonzero(m&masks[1])/max(1,np.count_nonzero(m|masks[1])))
    flags=[]
    if contrast<8:flags.append('LOW_CONTRAST')
    if not m.any():flags.append('EMPTY_MASK')
    if area>.20:flags.append('LARGE_MASK')
    if agreement is None:flags.append('NO_SECOND_MODEL')
    elif agreement<.30:flags.append('MODEL_DISAGREEMENT')
    from scipy.ndimage import label
    components,n=label(m,np.ones((3,3),dtype=int));sizes=np.bincount(components.ravel())[1:]
    largest_share=float(sizes.max()/m.sum()) if len(sizes) and m.any() else 0.
    if m.any() and largest_share<.80:flags.append('FRAGMENTED_MASK')
    # Heuristics are not calibrated confidence. All outputs require inspection.
    overlay=im.copy();color=(245,180,50) if flags else (25,230,105)
    if m.any() and contrast>=8:
        mask=Image.fromarray(m.astype(np.uint8)*255).resize(im.size,Image.Resampling.NEAREST);overlay=Image.composite(Image.blend(im,Image.new('RGB',im.size,color),.55),im,mask)
    mv=im.copy();mv_info=None
    from trough import dark_path
    mixed=next((model for tag,_,model in cache if tag=='gd4_mix'),None)
    path=dark_path(im,mixed) if mixed and contrast>=8 else None
    if path:
        ImageDraw.Draw(mv).line(path,fill='#ff982d',width=max(2,im.width//240))
        mv_info=dict(span=len(path)/im.height,polarity='dark',method='GD4 + local contrast')
    elif flags and contrast>=8:
        from ar1_goi_y_roi import proposals,preview
        choices=proposals(im)
        if choices:
            c=choices[0];mv=preview(im,c);mv_info=dict(span=c['span'],coverage=c['coverage'],polarity=c['polarity'])
    elapsed=(time.perf_counter()-t)*1000
    return overlay,mv,dict(mv_proposal=mv_info,largest_component_share=largest_share,selected=cache[0][0],area_fraction=area,agreement_iou=agreement,contrast=contrast,flags=flags,status='REVIEW_REQUIRED' if flags else 'UNVERIFIED_PREVIEW',elapsed_ms=elapsed)

def sheet(im,pred,mv,info,path):
    canvas=Image.new('RGB',(1536,490),'#f2f5f8');d=ImageDraw.Draw(canvas)
    for i,(pic,title) in enumerate(((im,'Original'),(pred,'Automatic AI - NOT verified'),(mv,'Center proposal - review required' if info['mv_proposal'] else 'No MV alternative shown'))):
        pic=ImageOps.contain(pic,(492,380));canvas.paste(pic,(i*512+(512-pic.width)//2,38+(380-pic.height)//2));d.text((i*512+12,12),title,fill='#17212b')
    a=info['agreement_iou'];d.text((12,438),f"Selected by validation: {info['selected']} | predicted area: {100*info['area_fraction']:.2f}% | agreement IoU: {a if a is None else round(a,3)} | {info['elapsed_ms']:.1f} ms",fill='#17212b');d.text((12,460),f"{info['status']} | {', '.join(info['flags']) or 'No heuristic warning'} | No motion output.",fill='#17212b');canvas.save(path)

def benchmark(out):
    cache=models();rs=[r for r in rows(BASE/'extended_cpu/manifest.csv') if r['split']=='test'];records=[]
    for r in rs:
        t=time.perf_counter()
        with Image.open(V5/'data'/r['image']) as f:im=f.convert('RGB')
        _,_,info=analyze(im,cache);records.append(dict(id=r['id'],kind=r['kind'],elapsed_ms=(time.perf_counter()-t)*1000,status=info['status'],agreement=info['agreement_iou'],flags=';'.join(info['flags'])))
    out.mkdir(parents=True,exist_ok=False);write(out/'latency.csv',records);v=np.array([r['elapsed_ms'] for r in records]);s=dict(scope='Offline image read + preprocessing + two CPU inferences + overlay + conditional MV proposal; excludes MuJoCo and GUI',count=len(v),selected=cache[0][0],mean_ms=float(v.mean()),p95_ms=float(np.percentile(v,95)),max_ms=float(v.max()),over_50ms=int((v>50).sum()),review_flags=sum(r['status']=='REVIEW_REQUIRED' for r in records),limitations='Historical test images reused; heuristic flags not validated confidence. No camera cadence or robot real-time claim.');save(out/'summary.json',s);print(json.dumps(s,indent=2),flush=True)

def gui(cache):
    import tkinter as tk
    from tkinter import ttk,filedialog,messagebox
    from PIL import ImageTk
    win=tk.Tk();win.title('AR1 | Nhận diện ảnh tự động — nghiên cứu ngoại tuyến');win.geometry(f'{min(1450,win.winfo_screenwidth()-50)}x{min(880,win.winfo_screenheight()-90)}');status=tk.StringVar(value='Chọn ảnh: tự phân tích, không chọn ROI. Kết quả chỉ để kiểm tra ảnh.');last=[];panels=[]
    bar=ttk.Frame(win);bar.pack(fill='x',padx=10,pady=10);body=ttk.Frame(win);body.pack(fill='both',expand=True,padx=8,pady=4);body.rowconfigure(0,weight=1)
    for i,title in enumerate(('Ảnh gốc','AI tự động (chưa xác minh)','Tâm đề xuất · cần đối chiếu')):
        body.columnconfigure(i,weight=1);fr=ttk.LabelFrame(body,text=title);fr.grid(row=0,column=i,sticky='nsew',padx=4);lab=ttk.Label(fr,anchor='center');lab.pack(fill='both',expand=True);panels.append(lab)
    def draw(e=None):
        if not last:return
        for lab,pic in zip(panels,last[:3]):
            photo=ImageTk.PhotoImage(ImageOps.contain(pic,(max(1,body.winfo_width()//3-20),max(1,body.winfo_height()-35))));lab.configure(image=photo);lab.photo=photo
    def choose():
        name=filedialog.askopenfilename(filetypes=[('Ảnh','*.png *.jpg *.jpeg *.tif *.tiff *.bmp')]);
        if not name:return
        try:
            with Image.open(name) as f:im=ImageOps.exif_transpose(f).convert('RGB')
            pred,mv,info=analyze(im,cache);last[:]=[im,pred,mv,info];draw();a=info['agreement_iou'];status.set(f"{Path(name).name} | {info['selected']} | {info['elapsed_ms']:.1f} ms | IoU giữa mô hình: {a if a is None else round(a,3)} | {'Cần kiểm tra: '+', '.join(info['flags']) if info['flags'] else 'Dự đoán chưa xác minh'}")
        except Exception as e:messagebox.showerror('Lỗi',str(e))
    def export():
        if last:
            f=filedialog.asksaveasfilename(defaultextension='.png',filetypes=[('PNG','*.png')]);
            if f:sheet(*last,Path(f))
    ttk.Button(bar,text='Chọn ảnh — tự phân tích',command=choose).pack(side='left',padx=4);ttk.Button(bar,text='Lưu ảnh đối chiếu',command=export).pack(side='left',padx=4);ttk.Label(win,textvariable=status,wraplength=1200).pack(fill='x',padx=12,pady=10);body.bind('<Configure>',draw);win.mainloop()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--image',type=Path);p.add_argument('--out',type=Path);p.add_argument('--benchmark',type=Path);a=p.parse_args()
    if a.benchmark:benchmark(a.benchmark);return
    cache=models()
    if a.image:
        if not a.out:p.error('--out required')
        with Image.open(a.image) as f:im=ImageOps.exif_transpose(f).convert('RGB')
        pred,mv,info=analyze(im,cache);sheet(im,pred,mv,info,a.out);print(json.dumps(info,indent=2));return
    gui(cache)
if __name__=='__main__':main()
