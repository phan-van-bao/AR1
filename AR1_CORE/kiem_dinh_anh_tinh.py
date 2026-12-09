"""Compare archived V5 image masks, offline only. No robot interface or ordered path export."""
from pathlib import Path
import sys,json,hashlib
from PIL import Image,ImageOps,ImageTk
ROOT=Path(__file__).resolve().parent;V5=ROOT/'AR1_TRAIN_V5';sys.path.insert(0,str(V5))
from inference import load_model,predict,render_prediction

def load():
    import torch
    torch.set_num_threads(2);p=V5/'ket_qua/holdout';s=json.loads((p/'settings_val.json').read_text())
    if s['selected_on']!='VAL only' or hashlib.sha256((p/'best.pt').read_bytes()).hexdigest()!=s['checkpoint_sha256'] or hashlib.sha256((V5/'chia_tap/manifest.json').read_bytes()).hexdigest()!=s['manifest_sha256']:raise ValueError('V5 evidence mismatch')
    net,cfg,dev=load_model(p/'best.pt','cpu');return net,cfg,dev,s

def main():
    import tkinter as tk
    from tkinter import ttk,filedialog,messagebox
    win=tk.Tk();win.title('AR1 | So sánh mask ảnh tĩnh V5');win.geometry('1200x650');status=tk.StringVar(value='Chọn ảnh để so sánh mask. Không cần train lại.')
    ttk.Label(win,textvariable=status,wraplength=1150).pack(padx=12,pady=10)
    body=ttk.Frame(win);body.pack(fill='both',expand=True);body.rowconfigure(1,weight=1);panels=[];cache=[]
    for j,t in enumerate(('Ảnh gốc','Machine Vision V5','U-Net V5')):
        body.columnconfigure(j,weight=1);ttk.Label(body,text=t).grid(row=0,column=j);lab=ttk.Label(body,anchor='center');lab.grid(row=1,column=j,sticky='nsew');panels.append(lab)
    def choose():
        name=filedialog.askopenfilename(filetypes=[('Ảnh','*.png *.jpg *.jpeg *.tif *.tiff *.bmp'),('Tất cả','*.*')]);
        if not name:return
        try:
            if not cache:cache.append(load())
            net,cfg,dev,s=cache[0]
            with Image.open(name) as f:im=f.convert('RGB')
            pred=[predict(im,net,cfg,dev,m,s) for m in ('baseline','unet')]
            for lab,pic in zip(panels,[im]+[render_prediction(im,p,m) for p,m in zip(pred,('MV','U-Net'))]):
                photo=ImageTk.PhotoImage(ImageOps.contain(pic,(385,480)));lab.configure(image=photo);lab.photo=photo
            status.set(f'{Path(name).name} | MV {pred[0]["elapsed_ms"]:.1f} ms | U-Net {pred[1]["elapsed_ms"]:.1f} ms | Xanh: mask; cam: điểm tâm. Đây không phải đường bám đã xác minh.')
        except Exception as e:messagebox.showerror('Lỗi',str(e))
    ttk.Button(win,text='Chọn ảnh',command=choose).pack(pady=10);win.mainloop()
if __name__=='__main__':main()
