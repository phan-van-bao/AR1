"""Offline image-only comparison; no robot commands, paths or control integration."""
import argparse,time
from pathlib import Path
from PIL import Image,ImageDraw,ImageOps
from kiem_dinh_anh_tinh import load as load_v5,predict,render_prediction
from so_sanh_nghien_cuu import load as load_research,predict as research_predict
TITLES=('Original','Machine Vision V5','U-Net V5','Experimental 6 epochs')
def models():return load_v5(),load_research('extended_cpu')
def compare(im,cache):
    net,cfg,dev,s=cache[0];imgs=[im];details=['Original image']
    for m,label in [('baseline','MV'),('unet','U-Net')]:
        p=predict(im,net,cfg,dev,m,s);imgs.append(render_prediction(im,p,label));details.append(f'{label}: {p["elapsed_ms"]:.1f} ms')
    pic,frac,ms=research_predict(im,cache[1]);imgs.append(pic);details.append(f'Experimental: {ms:.1f} ms | mask {100*frac:.2f}%')
    return imgs,details

def sheet(imgs,details,out):
    canvas=Image.new('RGB',(1400,900),'#f5f7fa');d=ImageDraw.Draw(canvas)
    for i,(im,title,detail) in enumerate(zip(imgs,TITLES,details)):
        x=(i%2)*700;y=(i//2)*435;im=ImageOps.contain(im,(680,380));canvas.paste(im,(x+(700-im.width)//2,y+32+(380-im.height)//2));d.text((x+12,y+10),title,fill='black');d.text((x+12,y+415),detail,fill='black')
    d.text((12,880),'Offline prediction only. V5 gap masks and experimental centerline bands differ; no accuracy or control approval.',fill='black');canvas.save(out)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--image',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
    if a.image:
        if not a.out:p.error('--out required')
        with Image.open(a.image) as f:im=ImageOps.exif_transpose(f).convert('RGB')
        imgs,details=compare(im,models());sheet(imgs,details,a.out);print(*details,sep='\n');return
    import tkinter as tk
    from tkinter import ttk,filedialog,messagebox
    from PIL import ImageTk
    win=tk.Tk();win.title('AR1 | Phòng thử ảnh ngoại tuyến');win.geometry('1280x780');status=tk.StringVar(value='Chọn ảnh để tự so sánh 3 phương pháp. Không xuất quỹ đạo hoặc điều khiển.')
    ttk.Label(win,textvariable=status,wraplength=1200).pack(padx=10,pady=8);body=ttk.Frame(win);body.pack(fill='both',expand=True);panels=[];cache=[];last=[]
    for j,t in enumerate(TITLES):
        col=j%2;row=j//2;body.columnconfigure(col,weight=1);body.rowconfigure(row,weight=1);frame=ttk.LabelFrame(body,text=t);frame.grid(row=row,column=col,sticky='nsew',padx=5,pady=5);lab=ttk.Label(frame,anchor='center');lab.pack(fill='both',expand=True);panels.append(lab)
    def draw():
        if not last:return
        for lab,im in zip(panels,last[0]):
            pic=ImageTk.PhotoImage(ImageOps.contain(im,(max(1,body.winfo_width()//2-24),max(1,body.winfo_height()//2-40))));lab.configure(image=pic);lab.photo=pic
    def choose():
        name=filedialog.askopenfilename(filetypes=[('Ảnh','*.png *.jpg *.jpeg *.tif *.tiff *.bmp')]);
        if not name:return
        try:
            if not cache:cache.append(models())
            with Image.open(name) as f:im=ImageOps.exif_transpose(f).convert('RGB')
            imgs,details=compare(im,cache[0]);last[:]=[imgs,details];draw();status.set(' | '.join(details[1:])+' | Mask dự đoán, không phải độ chính xác.')
        except Exception as e:messagebox.showerror('Lỗi',str(e))
    def save():
        if not last:return
        path=filedialog.asksaveasfilename(defaultextension='.png',filetypes=[('PNG','*.png')]);
        if path:sheet(*last,Path(path))
    bar=ttk.Frame(win);bar.pack(pady=8);ttk.Button(bar,text='Chọn ảnh',command=choose).pack(side='left',padx=4);ttk.Button(bar,text='Lưu ảnh so sánh',command=save).pack(side='left',padx=4);body.bind('<Configure>',lambda e:draw());win.mainloop()
if __name__=='__main__':main()
