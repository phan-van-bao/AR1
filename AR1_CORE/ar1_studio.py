"""AR1 Studio: virtual vision observation and normalized 3D photo path preview.
No hardware I/O, no physical operation, no actuator commands. GD8 acceptance unchanged.
"""
import argparse
from pathlib import Path
import time
import traceback
from collections import deque
import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent
DT = .05


def extract_trace(prob, valid, threshold):
    """Extract a single contiguous supported trace; never bridge a missing row."""
    from scipy.ndimage import label
    prob, valid = np.asarray(prob, float), np.asarray(valid, bool)
    if prob.ndim != 2 or prob.shape != valid.shape or not np.isfinite(prob).all():
        raise ValueError('Bản đồ xác suất không hợp lệ')
    if not 0 < threshold < 1 or not valid.any():
        raise ValueError('Ngưỡng hoặc vùng ảnh không hợp lệ')
    mask = (prob >= threshold) & valid
    labels, n = label(mask, structure=np.ones((3, 3), int))
    if not n: raise ValueError('AI không tìm được đường đủ rõ')
    counts = np.bincount(labels.ravel()); counts[0] = 0
    order = np.argsort(counts)[::-1]; best = int(order[0]); area = counts[best]
    if area < 12 or (len(order) > 1 and counts[order[1]] >= .35 * area):
        raise ValueError('Ảnh có nhiều đường cạnh tranh hoặc đường quá ngắn')
    comp = labels == best
    y0, y1 = np.where(valid)[0].min(), np.where(valid)[0].max()
    height = int(y1-y0+1)
    runs, run = [], []
    for y in range(y0, y1+1):
        xs = np.flatnonzero(comp[y])
        # Reject fragmented/ambiguous or unusually thick rows.
        if not len(xs) or (len(xs)>1 and np.any(np.diff(xs)>1)) or len(xs)>max(10, int(.13*valid[y].sum())):
            if run: runs.append(run); run=[]
            continue
        u=float(np.average(xs, weights=prob[y,xs]))
        if run and abs(u-run[-1][0])>8:
            runs.append(run); run=[]
        run.append((u,float(y)))
    if run: runs.append(run)
    if not runs: raise ValueError('Không có đoạn liên tục đủ rõ')
    runs.sort(key=len, reverse=True)
    if len(runs)>1 and len(runs[1])>=.7*len(runs[0]):
        raise ValueError('Có nhiều đoạn rời tương đương, không tự nối đường')
    path=np.asarray(runs[0],float)
    if len(path)<max(15, .30*height):
        raise ValueError('Đường nhận diện liên tục quá ngắn; thử xoay ảnh hoặc chọn ảnh rõ hơn')
    return path, float(len(path)/height)


def normalized_path(path, valid):
    """Preserve aspect ratio in a synthetic board, not calibrated millimetres."""
    ys,xs=np.where(valid); lo=np.array([xs.min(),ys.min()]); hi=np.array([xs.max(),ys.max()]); mid=(lo+hi)/2
    scale=max(float(np.max(hi-lo)),1.)
    p=(np.asarray(path,float)-mid)/scale
    p[:,1]*=-1
    return p


def board_xml(points):
    p=np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=2 or len(p)<2 or not np.isfinite(p).all() or np.max(np.abs(p))>.51:
        raise ValueError('Invalid normalized trace')
    segments=[]
    for a,b in zip(p[:-1],p[1:]):
        if np.linalg.norm(a-b)<1e-8: continue
        coords=' '.join(f'{v:.8f}' for v in [a[0],a[1],.026,b[0],b[1],.026])
        segments.append(f'<geom type="capsule" size=".004" fromto="{coords}" rgba=".12 .67 .45 1" contype="0" conaffinity="0"/>')
    return '''<mujoco model="AR1_photo_normalized_preview"><visual><global offwidth="800" offheight="600"/></visual><worldbody>
    <light pos="0 0 2" dir="0 0 -1"/><geom type="box" pos="0 0 0" size=".55 .55 .02" rgba=".24 .30 .36 1" contype="0" conaffinity="0"/>
    '''+''.join(segments)+'''<body name="preview_marker" mocap="true" pos="0 0 .055"><geom type="sphere" size=".018" rgba=".95 .63 .14 1" contype="0" conaffinity="0"/></body></worldbody></mujoco>'''


def resolve_source(path):
    p=Path(path).expanduser().resolve()
    if (p/'AR1_CORE').is_dir(): p=p/'AR1_CORE'
    if not (p/'ket_qua_ai_sim/best.pt').is_file() or not (p/'ket_qua_ai_sim/summary.json').is_file():
        raise ValueError('Chọn thư mục AR1 đã train, có ket_qua_ai_sim/best.pt và summary.json')
    return p


def self_test():
    p=np.zeros((180,240)); v=np.ones_like(p,bool)
    for y in range(20,160): p[y,100+y//20:105+y//20]=.9
    path,c=extract_trace(p,v,.5); assert len(path)==140 and c>0.7
    norm=normalized_path(path,v); assert np.max(np.abs(norm))<=.5
    import xml.etree.ElementTree as ET
    xml=ET.fromstring(board_xml(norm)); assert xml.find('actuator') is None
    assert len(xml.findall('.//body[@mocap="true"]'))==1
    for bad in (np.zeros_like(p), np.full_like(p,np.nan), np.maximum(p,np.roll(p,60,axis=1))):
        try: extract_trace(bad,v,.5)
        except ValueError: pass
        else: raise AssertionError('Ambiguous or invalid map was accepted')
    # Missing rows must not be interpolated.
    g=p.copy(); g[70:110]=0
    try: extract_trace(g,v,.5)
    except ValueError: pass
    else: raise AssertionError('Disconnected trace accepted')
    print('STUDIO_TRACE_FIXTURES_PASS (không phải nghiệm thu GĐ8 hoặc GUI MuJoCo)')


class Studio:
    def __init__(self, win, source=None):
        import tkinter as tk
        from tkinter import ttk
        self.tk,self.ttk,self.win=tk,ttk,win
        self.source=source; self.ai=None; self.session=None; self.job=None; self.running=False
        self.trace=None; self.photo=None; self.photo_path=None; self.rotation=0; self.img_refs={}
        self.intervals=deque(maxlen=60); self.last=None; self.i=0
        win.title('AR1 Studio | Vision & virtual 3D'); win.geometry('1080x760'); win.minsize(820,620)
        win.protocol('WM_DELETE_WINDOW',self.close)
        header=ttk.Frame(win,padding=(14,10)); header.pack(fill='x')
        ttk.Label(header,text='AR1  /  STUDIO THỊ GIÁC',font=('Segoe UI',19,'bold')).pack(anchor='w')
        ttk.Label(header,text='Chỉ mô phỏng ảo • GĐ8 chưa nghiệm thu • Không điều khiển thiết bị thật').pack(anchor='w')
        sourcebar=ttk.Frame(win,padding=(12,3)); sourcebar.pack(fill='x')
        self.source_label=tk.StringVar(value=str(source) if source else 'Chưa chọn AI đã train')
        ttk.Button(sourcebar,text='Chọn thư mục AI',command=self.pick_source).pack(side='left',padx=(0,10))
        ttk.Label(sourcebar,textvariable=self.source_label,wraplength=760).pack(side='left',fill='x',expand=True)
        bar=ttk.Frame(win,padding=(12,6)); bar.pack(fill='x')
        self.mode=tk.StringVar(value='Camera ảo'); self.shape=tk.StringVar(value='Đường thẳng'); self.noise=tk.StringVar(value='Sạch')
        for var,values,width in [(self.mode,['Camera ảo','Ảnh thật'],13),(self.shape,['Đường thẳng','Đường cong','Đường sóng'],14),(self.noise,['Sạch','Nhiễu gốc'],10)]:
            c=ttk.Combobox(bar,textvariable=var,values=values,state='readonly',width=width); c.pack(side='left',padx=(0,6))
            c.bind('<<ComboboxSelected>>',self.selection_changed)
        ttk.Button(bar,text='Chọn ảnh',command=self.pick_photo).pack(side='left',padx=3)
        ttk.Button(bar,text='Xoay 90°',command=self.rotate).pack(side='left',padx=3)
        controls=ttk.Frame(win,padding=(12,3)); controls.pack(fill='x')
        for text,cmd in [('Bắt đầu',self.start),('Tạm dừng / tiếp tục',self.toggle),('Dừng',self.stop)]:
            ttk.Button(controls,text=text,command=cmd).pack(side='left',padx=(0,6))
        self.status=tk.StringVar(value='Chọn Camera ảo để xem ảnh render mới, hoặc Chọn ảnh để trích đường.')
        ttk.Label(win,textvariable=self.status,wraplength=1000,padding=(12,7)).pack(fill='x')
        panels=ttk.Frame(win,padding=(12,4)); panels.pack(fill='both',expand=True)
        panels.columnconfigure(0,weight=1,uniform='image'); panels.columnconfigure(1,weight=1,uniform='image'); panels.rowconfigure(1,weight=1)
        ttk.Label(panels,text='ẢNH / KẾT QUẢ NHẬN DIỆN',font=('Segoe UI',11,'bold')).grid(row=0,column=0,sticky='w',pady=3)
        ttk.Label(panels,text='KHÔNG GIAN 3D MUJOCO',font=('Segoe UI',11,'bold')).grid(row=0,column=1,sticky='w',pady=3)
        self.left=tk.Canvas(panels,bg='#17212b',highlightthickness=0,width=400,height=280); self.left.grid(row=1,column=0,sticky='nsew',padx=(0,5))
        self.right=tk.Canvas(panels,bg='#17212b',highlightthickness=0,width=400,height=280); self.right.grid(row=1,column=1,sticky='nsew',padx=(5,0))
        for canvas in (self.left,self.right): canvas.bind('<Configure>',lambda e,c=canvas:self.redraw(c))
        self.info=tk.StringVar(value='Chưa chạy. FPS đo từ khoảng thời gian cập nhật GUI, không phải FPS suy luận đơn lẻ.')
        ttk.Label(win,textvariable=self.info,wraplength=1000,padding=(12,7)).pack(fill='x')
        self.plot=tk.Canvas(win,height=130,bg='white',highlightthickness=1,highlightbackground='#ccd4da'); self.plot.pack(fill='x',padx=12,pady=(0,12))
        self.history=[]; self.frames={}; self.win.after_idle(lambda:[self.redraw(c) for c in (self.left,self.right)])

    def redraw(self, canvas):
        from PIL import ImageTk
        canvas.delete('all'); w=max(1,canvas.winfo_width()); h=max(1,canvas.winfo_height())
        im=self.frames.get(canvas)
        if im is None:
            canvas.create_text(w/2,h/2,text='Chưa có ảnh — chọn chế độ và bắt đầu',fill='#aab9c7',width=max(10,w-24)); return
        im=ImageOps.contain(im,(w,h),Image.Resampling.BILINEAR)
        self.img_refs[canvas]=ImageTk.PhotoImage(im); canvas.create_image(w/2,h/2,image=self.img_refs[canvas])

    def show(self,canvas,img): self.frames[canvas]=img; self.redraw(canvas)

    def fail(self,e):
        from tkinter import messagebox
        traceback.print_exc(); self.stop(); self.status.set('LỖI: '+str(e)); messagebox.showerror('AR1 Studio',str(e),parent=self.win)

    def selection_changed(self,event=None):
        self.stop(); self.status.set('Đã đổi chế độ. Bấm Bắt đầu để chạy, hoặc chọn ảnh mới.')

    def pick_source(self):
        from tkinter import filedialog
        name=filedialog.askdirectory(title='Chọn thư mục AR1 đã train',parent=self.win)
        if not name: return
        try:
            self.stop(); self.source=resolve_source(name); self.ai=None; self.trace=None; self.source_label.set(str(self.source)); self.status.set('Đã chọn nguồn AI. Chưa tải trọng số.')
        except Exception as e: self.fail(e)

    def load_ai(self):
        if self.ai is None:
            if not self.source: raise ValueError('Chọn thư mục AI đã train trước (không cần train lại).')
            import demo_nhan_dien_ar1 as D
            self.ai=D.load(resolve_source(self.source))
        return self.ai

    def pick_photo(self):
        from tkinter import filedialog
        name=filedialog.askopenfilename(parent=self.win,filetypes=[('Ảnh','*.png *.jpg *.jpeg *.bmp *.tif *.tiff'),('Tất cả','*.*')])
        if not name: return
        try:
            self.stop(); self.mode.set('Ảnh thật'); self.rotation=0; self.photo_path=Path(name)
            with Image.open(name) as im:
                self.photo=ImageOps.exif_transpose(im).convert('RGB'); self.photo.thumbnail((2400,2400))
            self.show(self.left,self.photo); self.analyze_photo()
        except Exception as e: self.fail(e)

    def rotate(self):
        if self.photo is None: return
        self.stop(); self.rotation=(self.rotation+90)%360
        try: self.analyze_photo()
        except Exception as e: self.fail(e)

    def analyze_photo(self):
        import torch
        import train_ai_gd4_sim as T
        self.trace=None
        net,dev,policy,_=self.load_ai(); im=self.photo.rotate(self.rotation,expand=True)
        t0=time.perf_counter(); x,v,t=T.letter(im)
        with torch.inference_mode(): p=net(torch.from_numpy(x.copy())[None,None].to(dev)).sigmoid()[0,0].cpu().numpy()
        if np.ptp(x[v>0])<1/255: raise ValueError('Ảnh không có tương phản đủ để nhận diện')
        # Show raw model mask even if the trace is rejected; no GT, no fabricated path.
        base=np.repeat((x*255).astype(np.uint8)[...,None],3,axis=2)
        mask=(p>=policy['threshold'])&(v>0); base[mask]=(.60*base[mask]+.40*np.array([20,220,100])).astype(np.uint8)
        overlay=Image.fromarray(base); self.show(self.left,overlay)
        path,coverage=extract_trace(p,v,float(policy['threshold']))
        points=normalized_path(path,v); dr=ImageDraw.Draw(overlay); dr.line([tuple(pt) for pt in path],fill='#f8d363',width=2)
        self.trace=(path,points,overlay.copy()); self.show(self.left,overlay)
        self.status.set(f'{self.photo_path.name} | Đoạn liên tục {coverage:.1%} chiều cao ảnh chuẩn hóa. Xem đường vàng; chỉ bấm Bắt đầu khi đúng.')
        self.info.set(f'AI {dev} | {(time.perf_counter()-t0)*1000:.1f} ms | Ảnh thật ngoài miền train; chưa kiểm định. Không có tọa độ mm.')

    def camera_view(self,mj,model,lookat,distance):
        v=mj.MjvCamera(); mj.mjv_defaultCamera(v); v.type=mj.mjtCamera.mjCAMERA_FREE; v.lookat[:]=lookat; v.distance=distance; v.azimuth=135; v.elevation=-35; return v

    def start(self):
        self.stop(); self.history=[]; self.intervals.clear(); self.last=None; self.i=0
        try:
            import mujoco as mj
            self.session={'mj':mj,'renderers':[]}
            if self.mode.get()=='Ảnh thật':
                if self.photo is None: raise ValueError('Chọn ảnh trước')
                if self.trace is None: self.analyze_photo()
                model=mj.MjModel.from_xml_string(board_xml(self.trace[1])); data=mj.MjData(model)
                self.session.update(kind='photo',model=model,data=data,view=self.camera_view(mj,model,[0,0,0],1.8))
                self.session['overview']=mj.Renderer(model,height=360,width=480); self.session['renderers'].append(self.session['overview'])
                self.status.set('Ảnh thật → đường chuẩn hóa → dấu điểm 3D. Đây là minh họa hình học, không phải vòng kín robot.')
            else:
                import gd7_gd8_mujoco as M
                import demo_nhan_dien_ar1 as D
                net,dev,policy,label=self.load_ai(); plans=M.scene_plan('loop',set()); idx=['Đường thẳng','Đường cong','Đường sóng'].index(self.shape.get()); plan=plans[idx]
                model,_,data=M.scene(ROOT,plan,mj)
                self.session.update(kind='camera',M=M,D=D,net=net,dev=dev,policy=policy,model=model,data=data,plan=plan,view=self.camera_view(mj,model,[0,0,.42],1.65))
                for name,h,w in [('camera',M.H,M.W),('overview',360,480)]:
                    r=mj.Renderer(model,height=h,width=w); self.session[name]=r; self.session['renderers'].append(r)
                self.status.set('Camera ảo: render và suy luận mới mỗi frame; quét vị trí ảo định trước, không dùng CSV, không điều khiển vòng kín.')
            self.running=True; self.tick()
        except Exception as e: self.fail(e)

    def tick(self):
        self.job=None
        if not self.running or not self.session: return
        try:
            t0=time.perf_counter(); s=self.session; i=self.i; mj=s['mj']; d=s['data']; m=s['model']
            if s['kind']=='photo':
                path,p,overlay=self.trace
                if i>=len(p): self.running=False; self.status.set('Hoàn thành minh họa đoạn nhận diện. Không có đánh giá sai số mm.'); return
                d.mocap_pos[0]=[p[i,0],p[i,1],.055]; mj.mj_forward(m,d)
                im=overlay.copy(); u,v=path[i]; ImageDraw.Draw(im).ellipse((u-4,v-4,u+4,v+4),fill='#f6b63c',outline='white'); self.history.append(float(p[i,0])); detail=f'Điểm {i+1}/{len(p)} | X chuẩn hóa {p[i,0]:.3f}, Y chuẩn hóa {p[i,1]:.3f}'
            else:
                if i>=161: self.running=False; self.status.set('Hoàn thành lượt quét camera ảo. Đây không phải nghiệm thu GĐ8.'); return
                M=s['M']; plan=s['plan']; q=np.array([.01+.00145*i,.15,.225]); d.qpos[:]=q; d.qvel[:]=0; mj.mj_forward(m,d)
                cam,tcp=M.check_pose(m,d,mj); case='sach' if self.noise.get()=='Sạch' else plan['case']
                _,rgb,_,meta,_=M.render_rgb(s['camera'],d,case,min(44,i*45//161),plan['seed']+90000000)
                _,im,res=s['D'].infer_image(Image.fromarray(rgb),s['net'],s['dev'],s['policy']); u=res['u_px']; self.history.append(float(u) if u is not None else None)
                detail=f'Frame {i+1}/161 | {res["decision"]} | u={"--" if u is None else f"{u:.1f} px"} | AI {res["processing_ms"]:.1f} ms | {meta["case"]}'
            s['overview'].update_scene(d,camera=s['view']); view=Image.fromarray(s['overview'].render().copy())
            self.show(self.left,im); self.show(self.right,view); self.draw_plot()
            now=time.perf_counter(); elapsed=(now-t0)*1000
            if self.last is not None: self.intervals.append(now-self.last)
            self.last=now; fps='--' if not self.intervals else f'{1/np.mean(self.intervals):.1f}'
            self.info.set(f'{detail} | GUI {fps} FPS | Xử lý + hiển thị {elapsed:.1f} ms')
            self.i+=1; self.job=self.win.after(max(1,round(1000*DT-elapsed)),self.tick)
        except Exception as e: self.fail(e)

    def draw_plot(self):
        c=self.plot; c.delete('all'); w=max(c.winfo_width(),300); h=max(c.winfo_height(),100); hist=self.history
        photo=self.session['kind']=='photo'; lo,hi=(-.5,.5) if photo else (0.,239.); n=len(self.trace[0]) if photo else 161
        c.create_text(12,10,anchor='nw',text='X chuẩn hóa theo điểm' if photo else 'Tâm AI theo frame (px); khoảng trống = từ chối',fill='#263746')
        l,t,r,b=42,28,w-12,h-18
        for f in (0,.5,1):
            y=b-f*(b-t); c.create_line(l,y,r,y,fill='#e2e7eb'); c.create_text(l-5,y,anchor='e',text=f'{lo+f*(hi-lo):.1f}',fill='#576674')
        prev=None
        for i,v in enumerate(hist):
            if v is None: prev=None; continue
            pos=(l+i/max(1,n-1)*(r-l),b-(v-lo)/(hi-lo)*(b-t))
            if prev is not None: c.create_line(*prev,*pos,fill='#1877b7',width=2)
            else: c.create_oval(pos[0]-2,pos[1]-2,pos[0]+2,pos[1]+2,fill='#1877b7',outline='')
            prev=pos

    def toggle(self):
        if not self.session: return
        if self.running:
            self.running=False; self.cancel(); self.last=None; self.status.set('Đã tạm dừng')
        else:
            self.last=None; self.running=True; self.tick()

    def cancel(self):
        if self.job is not None: self.win.after_cancel(self.job); self.job=None

    def stop(self):
        self.running=False; self.cancel()
        if self.session:
            for r in self.session['renderers']:
                try: r.close()
                except Exception: traceback.print_exc()
            self.session=None
        self.last=None

    def close(self): self.stop(); self.win.destroy()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--source',type=Path); p.add_argument('--self-test',action='store_true'); a=p.parse_args(argv)
    if a.self_test: self_test(); return 0
    source=None
    if a.source: source=resolve_source(a.source)
    else:
        for candidate in (ROOT,ROOT.parent.parent/'AR1_DOC_LAP_3D',ROOT.parent.parent/'AR1_DOC_LAP'):
            try: source=resolve_source(candidate); break
            except ValueError: pass
    import tkinter as tk
    win=tk.Tk(); Studio(win,source); win.mainloop(); return 0

if __name__=='__main__':
    raise SystemExit(main())
