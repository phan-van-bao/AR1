"""Offline image demo: no MuJoCo movement, no robot interface, no mm claims."""
import argparse
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
import train_ai_gd4_sim as T
import danh_gia_ai_gd6 as G


def load(root):
    folder=root/'ket_qua_ai_sim'; report=T.read(folder/'summary.json'); ctx=report['context']; ckpath=folder/'best.pt'
    T.need(report.get('status')=='PASS' and ctx['data_scope']=='GD4_SIMULATION_ONLY','Training summary not accepted')
    T.checked(ckpath,report['best_sha256']); T.checked(root/'AR1_TRAIN_V5/model.py',ctx['model_sha256'])
    cls,_,_=T.setup(root); ck=torch.load(ckpath,map_location='cpu',weights_only=True); cfg=ck['config']
    T.need(cfg['context']==ctx and cfg['threshold']==report['threshold'] and (cfg['width'],cfg['height'])==T.SIZE,'Checkpoint metadata mismatch')
    torch.set_num_threads(4); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); net=cls(cfg['base']).to(dev); net.load_state_dict(ck['state_dict'],strict=True); net.eval()
    policy=dict(threshold=float(cfg['threshold']),continuity=False); label='U-Net gốc; chưa có bộ lọc mới được xác minh'
    try:
        gd=T.read(root/'ket_qua_gd6/summary.json')
        if gd.get('status')=='PASS' and gd.get('checkpoint_sha256')==report['best_sha256'] and gd.get('guard_code_sha256')==T.sha(root/'danh_gia_ai_gd6.py'):
            policy=gd['selected_guard']; label='Bộ lọc ứng viên GĐ6: '+gd.get('next_gate','HOLD')
    except (OSError,KeyError,ValueError): pass
    return net,dev,policy,label


@torch.inference_mode()
def infer_image(im,net,dev,policy):
    start=time.perf_counter(); x,v,t=T.letter(im); p=net(torch.from_numpy(x.copy())[None,None].to(dev)).sigmoid()[0,0].cpu().numpy(); T.sync(dev)
    u,conf,reason=G.decode(x,p,v,policy); ms=(time.perf_counter()-start)*1000
    a=np.repeat((x*255).astype(np.uint8)[:,:,None],3,axis=2); b=a.copy(); hit=(p>=policy['threshold']) & (v>0)
    b[hit]=(.55*b[hit]+.45*np.array([30,210,90])).astype(np.uint8)
    over=Image.fromarray(b); dr=ImageDraw.Draw(over); dr.line((0,89.5,239,89.5),fill=(255,210,40),width=1)
    if u is not None:
        dr.ellipse((u-4,85.5,u+4,93.5),outline=(255,40,40),width=2)
    return Image.fromarray(a),over,dict(u_px=None if u is None else float(u),confidence=float(conf),decision=reason,processing_ms=ms)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--project',type=Path,default=Path('.')); p.add_argument('--image',type=Path); p.add_argument('--out',type=Path); a=p.parse_args(); root=a.project.resolve()
    try: net,dev,policy,label=load(root)
    except Exception as e: print('DEMO_BLOCKED:',e); return 1
    if a.image:
        with Image.open(a.image) as im: _,over,m=infer_image(im.convert('RGB'),net,dev,policy)
        if a.out: over.save(a.out)
        print(m); print(label); return 0
    import tkinter as tk
    from tkinter import ttk,filedialog,messagebox
    from PIL import ImageTk
    win=tk.Tk(); win.title('AR1 - Demo nhận diện ảnh (offline)'); win.geometry('1040x650'); win.minsize(940,600)
    ttk.Label(win,text='AR1 | DEMO NHẬN DIỆN ĐƯỜNG TÂM',font=('Segoe UI',18,'bold')).pack(pady=14)
    ttk.Label(win,text='Chỉ xem kết quả thị giác trên ảnh. Không chạy robot hoặc xác nhận nghiệm thu.').pack()
    ttk.Label(win,text=label,wraplength=940).pack(pady=5)
    frame=ttk.Frame(win); frame.pack(fill='both',expand=True,padx=20,pady=10)
    for i in (0,1): frame.columnconfigure(i,weight=1)
    ttk.Label(frame,text='Ảnh đầu vào (240 × 180)').grid(row=0,column=0); ttk.Label(frame,text='Xác suất tâm + điểm dự đoán').grid(row=0,column=1)
    left=ttk.Label(frame); right=ttk.Label(frame); left.grid(row=1,column=0,padx=8,pady=10); right.grid(row=1,column=1,padx=8,pady=10)
    status=tk.StringVar(value='Chọn một ảnh mô phỏng để kiểm tra.'); ttk.Label(win,textvariable=status,wraplength=940,font=('Segoe UI',11)).pack(pady=8)
    def choose():
        name=filedialog.askopenfilename(initialdir=str(root/'data_gd4_1200/images'),filetypes=[('Ảnh','*.png *.jpg *.jpeg *.bmp *.tif *.tiff'),('All files','*.*')]);
        if not name: return
        try:
            with Image.open(name) as im: x,over,m=infer_image(im.convert('RGB'),net,dev,policy)
            for panel,img in ((left,x),(right,over)):
                panel.photo=ImageTk.PhotoImage(img.resize((460,345),Image.Resampling.NEAREST)); panel.configure(image=panel.photo)
            point='TỪ CHỐI' if m['u_px'] is None else f"u = {m['u_px']:.2f} px (ảnh đầu vào đã chuẩn hóa)"
            status.set(f"{Path(name).name} | {point} | {m['decision']} | {m['processing_ms']:.2f} ms | {dev}")
        except Exception as e: messagebox.showerror('Không đọc được ảnh',str(e))
    ttk.Button(win,text='Chọn ảnh mô phỏng',command=choose).pack(pady=12)
    win.mainloop(); return 0

if __name__=='__main__': raise SystemExit(main())
