"""AR1: standalone GUI entry in the existing AR1_STUDIO folder.
Original Cartesian visual preview with offline and video analysis. No hardware,
robot actuator commands, physical welding or GĐ8 acceptance changes.
"""
import argparse
import sys
import time
import traceback
from collections import deque
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps

CORE = Path(__file__).resolve().parent
ROOT = CORE.parent
DT = 0.05
W, H = 240, 180


def find_source(explicit=None):
    candidates = [Path(explicit)] if explicit else [CORE, ROOT, ROOT.parent/'AR1_HYBRID_FULL', ROOT.parent/'AR1_HYBRID', ROOT.parent/'AR1_THI_GIAC', ROOT.parent/'AR1_STUDIO', ROOT.parent/'AR1_DOC_LAP_3D', ROOT.parent/'AR1_DOC_LAP']
    for p in candidates:
        p = p.expanduser().resolve()
        for q in (p, p/'AR1_CORE'):
            if (q/'ket_qua_ai_sim/best.pt').is_file() and (q/'ket_qua_ai_sim/summary.json').is_file():
                return q
    return None


def trace_x(shape, y):
    if shape == 'Thẳng': return 0.08 + 0*y
    if shape == 'Cong': return 0.36*y*y - 0.09
    if shape == 'Sóng': return 0.12*np.sin(2*np.pi*y/0.72)
    raise ValueError('Unknown board pattern')


def scene_xml(shape):
    ys = np.linspace(-.50, .50, 101)
    xs = trace_x(shape, ys)
    segments = []
    for i in range(len(ys)-1):
        p = [xs[i],ys[i],.022,xs[i+1],ys[i+1],.022]
        segments.append('<geom type="capsule" fromto="'+' '.join(f'{v:.8f}' for v in p)+'" size=".006" rgba=".025 .025 .025 1" contype="0" conaffinity="0"/>')
    return '''<mujoco model="normalized_visual_point"><visual><global offwidth="800" offheight="600"/><headlight ambient=".45 .45 .45" diffuse=".65 .65 .65" specular="0 0 0"/></visual><worldbody>
    <light pos="0 0 2" dir="0 0 -1"/>
    <geom type="box" pos="0 0 0" size=".55 .55 .02" rgba=".80 .80 .80 1" contype="0" conaffinity="0"/>
    '''+''.join(segments)+'''<body name="virtual_point" mocap="true" pos="0 -.35 .06"><geom type="sphere" size=".021" rgba=".12 .55 .95 1" group="1" contype="0" conaffinity="0"/><camera name="local_view" pos="0 0 .50" fovy="50" xyaxes="1 0 0 0 1 0"/></body></worldbody></mujoco>'''


def gantry_visual(xml):
    """Decorative virtual gantry, no joints/actuators or hardware units."""
    import xml.etree.ElementTree as ET
    tree=ET.fromstring(xml); world=tree.find('worldbody')
    def geom(parent,pos,size,color):
        ET.SubElement(parent,'geom',type='box',pos=pos,size=size,rgba=color,group='1',contype='0',conaffinity='0')
    for x in (-.63,.63):
        geom(world,f'{x} 0 .05','.035 .64 .045','.23 .31 .40 1')
        for y in (-.59,.59): geom(world,f'{x} {y} .29','.035 .035 .25','.46 .55 .65 1')
        geom(world,f'{x} 0 .54','.035 .64 .035','.35 .43 .52 1')
    head=world.find('body[@mocap="true"]')
    geom(head,'0 0 .27','.035 .035 .22','.60 .68 .76 1')
    geom(head,'0 0 .47','.06 .065 .045','.12 .40 .68 1')
    bridge=ET.SubElement(world,'body',name='visual_bridge',mocap='true',pos='0 0 .54')
    geom(bridge,'0 0 0','.65 .035 .035','.36 .46 .55 1')
    return ET.tostring(tree,encoding='unicode')


def set_visual_pose(s,x,y,z):
    data=s['data']; model=s['model']; mj=s['mj']; data.mocap_pos[0]=[x,y,z]
    bid=mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,'visual_bridge')
    if bid>=0: data.mocap_pos[int(model.body_mocapid[bid])]=[0,y,.54]
    mj.mj_forward(model,data)


def baseline(im):
    """Simple dark trace in an artificial high-contrast board, not B4."""
    g = np.asarray(im.convert('L').resize((W,H)), dtype=float)
    a = np.median(g[H//2-2:H//2+3], axis=0)
    bg = float(np.median(a))
    mask = a < bg-40
    ids = np.flatnonzero(mask)
    runs = np.split(ids,np.where(np.diff(ids)>1)[0]+1) if len(ids) else []
    good = [r for r in runs if 2 <= len(r) <= 30 and r[0]>0 and r[-1]<W-1]
    if len(good)!=1: return None, 'BASELINE_REJECT'
    return float(np.mean(good[0])), 'BASELINE_ACCEPT'


def advance_point(pos, u):
    """Purely graphical marker movement on a normalized board; no hardware units."""
    x,y = map(float,pos)
    if not np.isfinite([x,y]).all(): raise ValueError('Invalid virtual point')
    if u is None or not np.isfinite(u) or not 0 <= u < W: return x,y
    # Visual residual nudges a graphic marker; advance only on an accepted image.
    residual = (u-(W-1)/2)/W
    return float(np.clip(x+np.clip(.32*residual,-.018,.018),-.35,.35)), min(y+.004,.35)


def check():
    import xml.etree.ElementTree as ET
    for s in ('Thẳng','Cong','Sóng'):
        tree=ET.fromstring(scene_xml(s)); assert tree.find('actuator') is None
        assert len(tree.findall('.//camera'))==1
        assert len(tree.findall('.//body[@mocap="true"]'))==1
    im=Image.new('L',(W,H),220); ImageDraw.Draw(im).rectangle((145,0,150,H-1),fill=15)
    u,why=baseline(im); assert u==147.5 and why=='BASELINE_ACCEPT'
    x,y=advance_point((0,-.35),u); assert x>0 and y>-.35
    assert advance_point((x,y),None)==(x,y)
    assert advance_point((x,y),float('nan'))==(x,y)
    assert baseline(Image.new('L',(W,H),220))[0] is None
    ImageDraw.Draw(im).rectangle((20,0,25,H-1),fill=15); assert baseline(im)[0] is None
    assert advance_point((0,.349),120)[1]==.35
    from ar1_hybrid import self_test
    self_test()
    from danh_gia_anh_that import reference_errors
    n,e=reference_errors(np.array([[12.,10.],[12.,11.]]),[[10.,10.],[10.,12.]],(1.,1.,0.,0.))
    assert n==3 and e==[2.,2.]
    n,e=reference_errors(None,[[10.,10.],[10.,12.]],(1.,1.,0.,0.)); assert n==3 and not e
    tree=ET.fromstring(gantry_visual(scene_xml('Thẳng'))); assert tree.find('actuator') is None and len(tree.findall('.//body[@mocap="true"]'))==2
    print('VIRTUAL_POINT_FIXTURES_PASS: XML structure, detection, missing-frame hold, bounds. Not MuJoCo runtime or GD8 acceptance.')


class App:
    def __init__(self,win,source):
        import tkinter as tk
        from tkinter import ttk
        self.win,self.tk,self.ttk=win,tk,ttk
        self.source=source; self.ai=None; self.photo=None; self.original_photo=None; self.video=None; self.path=None; self.session=None; self.job=None; self.running=False; self.finished=False
        self.frames={}; self.refs={}; self.times=deque(maxlen=5000); self.periods=deque(maxlen=120); self.last=None; self.rows=[]; self.count=0; self.good=0; self.miss=0
        win.title('AR1 | Studio thị giác ảo'); win.geometry(f'{min(1440,win.winfo_screenwidth()-70)}x{min(930,win.winfo_screenheight()-100)}'); win.minsize(850,640); win.protocol('WM_DELETE_WINDOW',self.close)
        head=ttk.Frame(win,padding=12); head.pack(fill='x')
        ttk.Label(head,text='AR1 / THỊ GIÁC TRỰC TIẾP',font=('Segoe UI',19,'bold')).pack(anchor='w')
        ttk.Label(head,text='Robot Descartes gốc • chỉ mô phỏng ảo • quan sát camera trực tiếp không phải điều khiển vòng kín').pack(anchor='w')
        bar=ttk.Frame(win,padding=(12,3)); bar.pack(fill='x')
        self.src_label=tk.StringVar(value=str(source) if source else 'Chưa có AI đã train — thử MV hoặc chạy python AR1.py prepare')
        ttk.Button(bar,text='Chọn thư mục AI',command=self.pick_source).pack(side='left',padx=(0,8)); ttk.Label(bar,textvariable=self.src_label,wraplength=850).pack(side='left',fill='x',expand=True)
        bar=ttk.Frame(win,padding=(12,3)); bar.pack(fill='x')
        self.mode=tk.StringVar(value='Camera ảo trực tiếp'); self.method=tk.StringVar(value='AI' if source else 'MV (ảnh)'); self.shape=tk.StringVar(value='Sóng')
        for var,values,width in [(self.mode,('Camera ảo trực tiếp','Ảnh thật (offline)','Video (nhận diện)'),22),(self.method,('AI','MV (ảnh)','Kết hợp (ảnh)'),17),(self.shape,('Thẳng','Cong','Sóng'),10)]:
            cb=ttk.Combobox(bar,textvariable=var,values=values,width=width,state='readonly'); cb.pack(side='left',padx=(0,6)); cb.bind('<<ComboboxSelected>>',lambda e:self.reset_selection())
        ttk.Button(bar,text='Chọn ảnh / video',command=self.pick_media).pack(side='left',padx=5); ttk.Button(bar,text='Xoay ảnh 90°',command=self.rotate).pack(side='left')
        bar=ttk.Frame(win,padding=(12,3)); bar.pack(fill='x')
        self.polarity=tk.StringVar(value='Tối'); ttk.Label(bar,text='Đường ảnh:').pack(side='left'); ttk.Combobox(bar,textvariable=self.polarity,values=('Tối','Sáng'),state='readonly',width=7).pack(side='left',padx=4)
        ttk.Button(bar,text='Chọn ROI',command=self.pick_roi).pack(side='left',padx=4); ttk.Button(bar,text='Bỏ ROI',command=self.clear_roi).pack(side='left',padx=4); ttk.Button(bar,text='So sánh MV / AI',command=self.compare_photo).pack(side='left',padx=4)
        bar=ttk.Frame(win,padding=(12,4)); bar.pack(fill='x')
        for label,fn in [('Bắt đầu / đặt lại',self.start),('Tạm dừng / tiếp tục',self.toggle),('Dừng',self.stop),('Lưu số liệu',self.export)]: ttk.Button(bar,text=label,command=fn).pack(side='left',padx=(0,6))
        self.status=tk.StringVar(value='Chọn chế độ và bấm Bắt đầu. Camera mới liên tục, vị trí quét ảo định trước; vòng kín dùng lệnh live khi đạt.')
        ttk.Label(win,textvariable=self.status,wraplength=1040,padding=(12,6)).pack(fill='x')
        panel=ttk.Frame(win,padding=(12,3)); panel.pack(fill='both',expand=True); panel.rowconfigure(1,weight=1)
        for i,title in enumerate(('CAMERA / NHẬN DIỆN','MUJOCO / KHÔNG GIAN ẢO')):
            panel.columnconfigure(i,weight=2 if i==0 else 3); ttk.Label(panel,text=title,font=('Segoe UI',11,'bold')).grid(row=0,column=i,sticky='w')
        self.left=tk.Canvas(panel,bg='#17212b',highlightthickness=0,width=400,height=280); self.right=tk.Canvas(panel,bg='#17212b',highlightthickness=0,width=400,height=280)
        for i,c in enumerate((self.left,self.right)):
            c.grid(row=1,column=i,sticky='nsew',padx=3,pady=4); c.bind('<Configure>',lambda e,c=c:self.redraw(c))
        self.panel=panel
        self.view_large=False
        self.view_zoom=tk.StringVar(value='Toàn cảnh')
        controls=ttk.Frame(win,padding=(12,2)); controls.pack(fill='x')
        ttk.Button(controls,text='Phóng to / chia đôi 3D',command=self.toggle_view_size).pack(side='left',padx=(0,8))
        ttk.Label(controls,text='Góc nhìn:').pack(side='left')
        cb=ttk.Combobox(controls,textvariable=self.view_zoom,values=('Toàn cảnh','Cận cảnh','Nhìn từ trên'),state='readonly',width=16); cb.pack(side='left',padx=6); cb.bind('<<ComboboxSelected>>',lambda e:self.update_view())
        ttk.Button(controls,text='Xem 600 ảnh và nhãn',command=self.review_data).pack(side='right')
        self.stats=tk.StringVar(value='Chưa chạy')
        ttk.Label(win,textvariable=self.stats,wraplength=1040,padding=(12,8)).pack(fill='x')
        self.plot=tk.Canvas(win,height=94,bg='white',highlightthickness=1,highlightbackground='#ccd4da'); self.plot.pack(fill='x',padx=12,pady=(0,10))
        win.after_idle(lambda:[self.redraw(c) for c in (self.left,self.right)])

    def toggle_view_size(self):
        self.view_large=not self.view_large
        self.panel.columnconfigure(0,weight=1 if self.view_large else 2)
        self.panel.columnconfigure(1,weight=5 if self.view_large else 3)
        self.win.update_idletasks()
    def review_data(self):
        import webbrowser
        path=Path(__file__).resolve().parent/'ra_soat_600'/'index.html'
        if path.is_file(): webbrowser.open(path.as_uri())
        else: self.status.set('Chưa có báo cáo rà soát: chạy python AR1.py audit-real')
    def update_view(self):
        # Only view orientation/zoom. Never changes robot position or simulation evidence.
        s=self.session
        if not s or 'view' not in s: return
        v=s['view']; choice=self.view_zoom.get()
        if choice=='Cận cảnh': v.lookat[:]=[0,0,.25]; v.distance=1.0; v.azimuth=110; v.elevation=-40
        elif choice=='Nhìn từ trên': v.lookat[:]=[0,0,.3]; v.distance=1.45; v.azimuth=90; v.elevation=-89
        else: v.lookat[:]=[0,0,.34]; v.distance=1.35; v.azimuth=110; v.elevation=-35
    def redraw(self,c):
        from PIL import ImageTk
        c.delete('all'); w,h=max(1,c.winfo_width()),max(1,c.winfo_height()); im=self.frames.get(c)
        if im is None: c.create_text(w/2,h/2,text='Chưa có hình',fill='#afbfce'); return
        im=ImageOps.contain(im,(w,h)); self.refs[c]=ImageTk.PhotoImage(im); c.create_image(w/2,h/2,image=self.refs[c])
    def show(self,c,im): self.frames[c]=im; self.redraw(c)
    def fail(self,e):
        traceback.print_exc(); self.stop(); self.status.set('LỖI: '+str(e))
    def reset_selection(self): self.stop(); self.status.set('Đã đổi chế độ; bấm Bắt đầu.')
    def pick_source(self):
        from tkinter import filedialog
        p=filedialog.askdirectory(parent=self.win,title='Chọn project đã train hoặc AR1_CORE')
        if not p: return
        found=find_source(p)
        if not found: self.status.set('Không tìm thấy best.pt và summary.json trong ket_qua_ai_sim.'); return
        self.stop(); self.source=found; self.ai=None; self.method.set('AI'); self.src_label.set(str(found))
    def load_ai(self):
        if self.ai is None:
            if not self.source: self.source=find_source()
            if not self.source: raise ValueError('Chưa có AI. Đóng GUI, chạy python AR1.py prepare, hoặc chọn MV (ảnh).')
            import demo_nhan_dien_ar1 as D
            self.ai=D.load(self.source); self.src_label.set(str(self.source)+' | '+self.ai[3])
        return self.ai
    def pick_media(self):
        from tkinter import filedialog
        if self.mode.get()=='Video (nhận diện)':
            p=filedialog.askopenfilename(parent=self.win,filetypes=[('Video','*.mp4 *.avi *.mov *.mkv'),('All files','*.*')]);
            if p: self.stop(); self.video=Path(p); self.status.set('Đã chọn '+self.video.name+'; bấm Bắt đầu.')
        else:
            p=filedialog.askopenfilename(parent=self.win,filetypes=[('Images','*.png *.jpg *.jpeg *.tif *.tiff *.bmp'),('All files','*.*')]);
            if p:
                self.stop(); self.mode.set('Ảnh thật (offline)')
                with Image.open(p) as im: self.photo=ImageOps.exif_transpose(im).convert('RGB'); self.photo.thumbnail((2400,2400))
                self.original_photo=self.photo.copy()
                if self.method.get()=='Baseline ảo': self.method.set('MV (ảnh)')
                self.show(self.left,self.photo); self.status.set('Đã chọn ảnh; bấm Bắt đầu để nhận diện offline.')
    def rotate(self):
        if self.photo is not None: self.stop(); self.photo=self.photo.rotate(90,expand=True); self.original_photo=self.photo.copy(); self.show(self.left,self.photo)
    def clear_roi(self):
        if self.original_photo is not None:
            self.stop(); self.photo=self.original_photo.copy(); self.show(self.left,self.photo); self.status.set('Đã bỏ ROI.')
    def pick_roi(self):
        if self.original_photo is None: self.status.set('Chọn ảnh trước.'); return
        from PIL import ImageTk
        self.stop(); original=self.original_photo; preview=ImageOps.contain(original,(850,570)); w,h=preview.size
        top=self.tk.Toplevel(self.win); top.title('Kéo chuột chọn vùng cần phân tích'); top.transient(self.win)
        self.ttk.Label(top,text='Khoanh riêng vùng đường cần nhận diện, tránh biên sáng; không phải nhãn tự động.').pack(padx=8,pady=8)
        c=self.tk.Canvas(top,width=w,height=h,highlightthickness=0,cursor='cross'); c.pack(); c.photo=ImageTk.PhotoImage(preview); c.create_image(0,0,image=c.photo,anchor='nw'); drag={}
        def press(e):
            drag['start']=(e.x,e.y); c.delete('roi'); c.create_rectangle(e.x,e.y,e.x,e.y,outline='#ffcb3b',width=2,tags='roi')
        def move(e):
            if 'start' in drag: c.coords('roi',*drag['start'],e.x,e.y); drag['end']=(e.x,e.y)
        def accept():
            if 'end' not in drag: return
            a,b=drag['start']; q,r=drag['end']; x0,x1=sorted((a,q)); y0,y1=sorted((b,r)); x0,x1=np.clip([x0,x1],0,w); y0,y1=np.clip([y0,y1],0,h)
            if x1-x0<20 or y1-y0<20: return
            box=(round(x0*original.width/w),round(y0*original.height/h),round(x1*original.width/w),round(y1*original.height/h))
            self.photo=original.crop(box); self.show(self.left,self.photo); self.status.set(f'ROI {box} trên ảnh đang nạp. Bấm So sánh hoặc Bắt đầu.'); top.destroy()
        c.bind('<Button-1>',press); c.bind('<B1-Motion>',move); c.bind('<ButtonRelease-1>',move); self.ttk.Button(top,text='Dùng vùng đã chọn',command=accept).pack(pady=8)
    def analyze_photo(self,require_ai=False):
        if self.photo is None: raise ValueError('Chọn ảnh trước.')
        from ar1_hybrid import analyze
        ai=None
        if require_ai: ai=self.load_ai()
        elif self.source is not None:
            try: ai=self.load_ai()
            except Exception as e: self.src_label.set('AI chưa nạp được: '+str(e))
        return analyze(self.photo,ai,self.polarity.get())
    def compare_photo(self):
        from PIL import ImageTk
        from ar1_hybrid import overlay
        try:
            self.stop(); x,v,t,results,agreement=self.analyze_photo()
            top=self.tk.Toplevel(self.win); top.title('So sánh cùng ROI – chưa có nhãn chuẩn'); top.refs=[]
            for i,(name,r) in enumerate(results.items()):
                self.ttk.Label(top,text=name,font=('Segoe UI',11,'bold')).grid(row=0,column=i,padx=6,pady=6)
                im=ImageTk.PhotoImage(overlay(x,r).resize((300,225))); top.refs.append(im); self.ttk.Label(top,image=im).grid(row=1,column=i,padx=6)
                self.ttk.Label(top,text=f"{r['reason']} | phủ {r['coverage']:.0%}",wraplength=290).grid(row=2,column=i,padx=6,pady=6)
            info='Chưa đủ đường chung' if agreement is None else f"Độ lệch giữa hai phương pháp: TB {agreement['mean_px']:.2f}px, max {agreement['max_px']:.2f}px, {agreement['common_rows']} hàng chung."
            self.ttk.Label(top,text=info+' Không phải MAE so với nhãn thật.',wraplength=890).grid(row=3,column=0,columnspan=3,pady=10)
        except Exception as e: self.fail(e)
    def infer(self,im):
        if self.method.get()=='Baseline ảo':
            u,why=baseline(im); over=im.resize((W,H)).convert('RGB'); dr=ImageDraw.Draw(over); dr.line((0,H//2,W-1,H//2),fill='#d9b445');
            if u is not None: dr.ellipse((u-4,H//2-4,u+4,H//2+4),outline='#19da85',width=2)
            return over,u,why
        if self.method.get() in ('MV (ảnh)','Kết hợp (ảnh)'):
            from ar1_hybrid import analyze,overlay
            ai=self.load_ai() if self.method.get()=='Kết hợp (ảnh)' else None
            x,v,t,results,agreement=analyze(im,ai,self.polarity.get()); result=results[self.method.get()]
            over=overlay(x,result); u=None
            if result['path'] is not None:
                rows=result['path']; matches=rows[rows[:,1]==H//2]
                if len(matches)==1: u=float(matches[0,0])
            why='Đoạn hợp lệ ở hàng giữa' if u is not None else 'Không có tâm hợp lệ ở hàng giữa: '+result['reason']
            return over,u,why
        import demo_nhan_dien_ar1 as D
        net,dev,policy,_=self.load_ai(); _,over,r=D.infer_image(im,net,dev,policy)
        return over,r['u_px'],r['decision']
    def view(self,mj,lookat=(0,0,0),dist=2.4):
        v=mj.MjvCamera(); mj.mjv_defaultCamera(v); v.type=mj.mjtCamera.mjCAMERA_FREE; v.lookat[:]=lookat; v.distance=dist; v.azimuth=110; v.elevation=-35; return v
    def start(self):
        self.stop(); self.finished=False; self.rows=[]; self.times.clear(); self.periods.clear(); self.last=None; self.count=self.good=self.miss=0
        self.frames.pop(self.right,None); self.redraw(self.right); self.plot.delete('all')
        try:
            mode=self.mode.get()
            if mode=='Video (nhận diện)' and self.method.get()=='Baseline ảo': self.method.set('MV (ảnh)')
            if mode=='Ảnh thật (offline)' and self.method.get()=='Baseline ảo': self.method.set('MV (ảnh)')
            if self.method.get() in ('AI','Kết hợp (ảnh)'): self.load_ai()
            s={'renderers':[]}; self.session=s
            if mode=='Video (nhận diện)':
                import cv2
                if not self.video: raise ValueError('Chọn video trước')
                cap=cv2.VideoCapture(str(self.video)); s.update(kind='video',cap=cap)
                if not cap.isOpened(): raise ValueError('Không mở được video')
                fps=cap.get(cv2.CAP_PROP_FPS); s['period']=1/fps if np.isfinite(fps) and fps>0 else DT
                self.status.set('Video: nhận diện frame mới từ file, không điều khiển mô hình.')
            else:
                try:
                    import mujoco as mj
                except ImportError as e:
                    raise RuntimeError('Thiếu MuJoCo. Dùng môi trường Python đã chạy AR1 hoặc cài thư viện trong requirements.txt.') from e
                s['mj']=mj
                if mode=='Ảnh thật (offline)':
                    if self.photo is None: raise ValueError('Chọn ảnh trước')
                    from ar1_hybrid import overlay
                    from ar1_studio import normalized_path
                    from ar1_robot_goc import photo_xml
                    x,v,t,results,agreement=self.analyze_photo(self.method.get() in ('AI','Kết hợp (ảnh)'))
                    chosen=results[self.method.get()]; over=overlay(x,chosen); self.show(self.left,over)
                    if chosen['path'] is None: raise ValueError(chosen['reason']+'; chọn ROI hoặc So sánh MV / AI.')
                    path,coverage=chosen['path'],chosen['coverage']; pts=normalized_path(path,v)
                    from tkinter import messagebox
                    if not messagebox.askyesno('Xác nhận đường ảnh tĩnh','Đường màu xanh có đúng đoạn cần nhận diện không? Đây chỉ là mô phỏng hình học chuẩn hóa.',parent=self.win):
                        self.stop(); self.status.set('Đã hủy dựng đường ảnh tĩnh.'); return
                    model=mj.MjModel.from_xml_string(photo_xml(pts)); s.update(kind='photo',points=pts,path=path,overlay=over,period=DT); data=mj.MjData(model)
                    self.status.set(f'Ảnh tĩnh: đoạn nhận diện {coverage:.1%}; robot gốc hiển thị tư thế ảo theo đường chuẩn hóa, không có mm.')
                else:
                    from ar1_robot_goc import observation_scene
                    model,data=observation_scene(mj,self.shape.get()); s.update(kind='observe',period=DT)
                    self.status.set('Robot gốc: ảnh mới mỗi frame, quét vị trí định trước; không phải vòng kín, không dùng CSV.')
                mj.mj_forward(model,data); s.update(model=model,data=data,view=self.view(mj,lookat=(0,0,.42),dist=1.65))
                overview=mj.Renderer(model,height=360,width=480); s['overview']=overview; s['renderers'].append(overview)
                self.update_view()
                if s['kind']=='observe':
                    cam=mj.Renderer(model,height=H,width=W); s['camera']=cam; s['renderers'].append(cam)
            self.running=True; self.tick()
        except Exception as e: self.fail(e)
    def finish(self,msg): self.stop(); self.finished=True; self.status.set(msg)
    def tick(self):
        self.job=None
        if not self.running or self.session is None: return
        try:
            t=time.perf_counter(); s=self.session; kind=s['kind']; u=None; accepted=None; x=y=None; why=''
            if kind=='video':
                import cv2
                ok,arr=s['cap'].read()
                if not ok: self.finish('Hết video. FPS đọc file không phải FPS camera vật lý.'); return
                over,u,why=self.infer(Image.fromarray(cv2.cvtColor(arr,cv2.COLOR_BGR2RGB))); self.show(self.left,over); accepted=u is not None
            elif kind=='photo':
                if self.count>=len(s['points']): self.finish('Hoàn thành phát lại đoạn ảnh tĩnh.'); return
                from ar1_robot_goc import photo_pose,set_preview_pose
                x,y=s['points'][self.count]; set_preview_pose(s,photo_pose((x,y))); over=s['overlay'].copy(); a,b=s['path'][self.count]; ImageDraw.Draw(over).ellipse((a-4,b-4,a+4,b+4),fill='#eeb843'); self.show(self.left,over); why='OFFLINE_PATH'
            else:
                from ar1_robot_goc import FRAMES,sweep_pose,set_preview_pose
                if self.count>=FRAMES: self.finish('Hoàn thành lượt camera trực tiếp; không phải nghiệm thu vòng kín.'); return
                set_preview_pose(s,sweep_pose(self.count))
                s['camera'].update_scene(s['data'],camera='seam_camera'); rgb=s['camera'].render().copy()
                over,u,why=self.infer(Image.fromarray(rgb)); self.show(self.left,over); accepted=u is not None
            if kind!='video':
                s['overview'].update_scene(s['data'],camera=s['view']); self.show(self.right,Image.fromarray(s['overview'].render().copy()))
            self.count+=1
            if accepted is not None: self.good+=int(accepted); self.miss=0 if accepted else self.miss+1
            self.rows.append(dict(frame=self.count,mode=kind,method=self.method.get(),u_px=u,accepted=accepted,x_normalized=x,y_normalized=y,decision=why))
            self.draw_plot(kind)
            # Flush Tk drawing before measuring display preparation latency.
            self.win.update_idletasks(); now=time.perf_counter(); ms=(now-t)*1000; self.times.append(ms); self.rows[-1]['gui_processing_ms']=ms
            interval=None if self.last is None else now-self.last
            if interval is not None: self.periods.append(interval)
            self.rows[-1]['gui_interval_ms']=None if interval is None else interval*1000
            self.rows[-1]['target_period_ms']=s['period']*1000
            self.last=now; fps=1/np.mean(self.periods) if self.periods else None
            self.stats.set(f'Frame {self.count} | {why} | GUI {fps:.1f} FPS' if fps else f'Frame {self.count} | {why} | GUI -- FPS')
            self.stats.set(self.stats.get()+f' | P95 xử lý GUI {np.percentile(self.times,95):.1f} ms | '+(f'Nhận diện {self.good}/{self.count}' if accepted is not None else 'Phát lại offline')+(f' | X,Y chuẩn hóa: {x:.3f}, {y:.3f}' if x is not None else ''))
            if kind=='observe':
                self.stats.set(self.stats.get()+f' | Xử lý >50 ms: {sum(v>50 for v in self.times)}/{len(self.times)} | Chu kỳ GUI >50 ms: {sum(v>.05 for v in self.periods)}/{len(self.periods)} | quét ảo')
            self.job=self.win.after(max(1,round(1000*s['period']-ms)),self.tick)
        except Exception as e: self.fail(e)
    def draw_plot(self,kind):
        c=self.plot; c.delete('all'); w=max(c.winfo_width(),300); h=max(c.winfo_height(),100); l,r,t,b=45,w-12,26,h-14
        c.create_text(10,9,anchor='nw',text='Tâm nhận diện theo frame (px); khoảng trống = từ chối' if kind!='photo' else 'X chuẩn hóa theo điểm',fill='#263746')
        rows=self.rows[-200:]; lo,hi=(0,W-1) if kind!='photo' else (-.5,.5); prev=None
        for q in (0,.5,1):
            yy=b-q*(b-t); c.create_line(l,yy,r,yy,fill='#e2e7eb'); c.create_text(l-4,yy,anchor='e',text=f'{lo+q*(hi-lo):.1f}',fill='#576674')
        for i,row in enumerate(rows):
            v=row['u_px'] if kind!='photo' else row['x_normalized']
            if v is None: prev=None; continue
            p=(l+i/max(1,len(rows)-1)*(r-l),b-(v-lo)/(hi-lo)*(b-t))
            if prev is not None: c.create_line(*prev,*p,fill='#1978b6',width=2)
            else: c.create_oval(p[0]-2,p[1]-2,p[0]+2,p[1]+2,fill='#1978b6',outline='')
            prev=p
    def export(self):
        import csv
        from tkinter import filedialog
        if not self.rows: self.status.set('Chưa có số liệu để lưu.'); return
        p=filedialog.asksaveasfilename(parent=self.win,defaultextension='.csv',filetypes=[('CSV','*.csv')]);
        if p:
            with open(p,'w',encoding='utf-8-sig',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(self.rows[0])); w.writeheader(); w.writerows(self.rows)
            self.status.set('Đã lưu số liệu chẩn đoán: '+p)
    def toggle(self):
        if not self.session:return
        if self.running:
            self.running=False
            if self.job is not None: self.win.after_cancel(self.job); self.job=None
            self.last=None; self.status.set('Tạm dừng')
        else: self.running=True; self.last=None; self.tick()
    def stop(self):
        self.running=False
        if self.job is not None: self.win.after_cancel(self.job); self.job=None
        if self.session:
            if 'cap' in self.session: self.session['cap'].release()
            for r in reversed(self.session['renderers']):
                try:r.close()
                except Exception:traceback.print_exc()
        self.session=None; self.last=None
    def close(self):self.stop(); self.win.destroy()


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--source',type=Path); p.add_argument('--self-test',action='store_true'); p.add_argument('--gui-test',action='store_true'); a=p.parse_args()
    if a.self_test: check(); return 0
    if not (CORE/'ar1_studio.py').is_file(): print('Thiếu AR1_CORE; giải nén toàn bộ ZIP.'); return 2
    sys.path.insert(0,str(CORE))
    source=find_source(a.source)
    if a.source and not source: print('Không tìm thấy AI tại đường dẫn chỉ định; vẫn mở GUI để chọn lại hoặc dùng Baseline ảo.')
    import tkinter as tk
    win=tk.Tk(); app=App(win,source)
    if a.gui_test:
        win.update_idletasks(); win.update(); assert app.left.winfo_width()>1 and app.right.winfo_width()>1
        app.close(); print('GUI_INIT_PASS (no MuJoCo rendering or AI test)'); return 0
    win.mainloop(); return 0

if __name__=='__main__': raise SystemExit(main())
