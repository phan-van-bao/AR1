"""AR1 live virtual demo: MuJoCo only, no physical hardware interface.
Uses the approved GD7/GD8 virtual scene and detector without modifying old files.
Interactive runs are demonstrations, not independent benchmark data.
"""
import argparse
import json
import math
import time
import traceback
from datetime import datetime
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageTk
import tkinter as tk
from tkinter import ttk, messagebox

DT = 0.05
N = 161


def timing(rows):
    if not rows:
        return dict(frames=0, compute_p95_ms=None, compute_fps=None,
                    display_interval_p95_ms=None, display_fps=None)
    c = np.array([r['compute_cycle_ms'] for r in rows], float)
    d = np.array([r['display_interval_ms'] for r in rows if r['display_interval_ms'] is not None], float)
    return dict(frames=len(rows), compute_p95_ms=float(np.percentile(c,95)),
                compute_fps=1000/float(c.mean()) if c.mean()>0 else None,
                display_interval_p95_ms=float(np.percentile(d,95)) if len(d) else None,
                display_fps=1000/float(d.mean()) if len(d) and d.mean()>0 else None,
                compute_over_50ms=int((c>50).sum()), display_intervals=len(d))


def fmt(x):
    return 'N/A' if x is None else f'{x:.2f}'


def accepted_inputs(root, args):
    import torch
    import gd7_gd8_mujoco as M
    import giao_dien_ar1_gd9 as R
    train, gd6, fresh, loop = [root / getattr(args,k+'_dir') for k in ('train','gd6','fresh','loop')]
    ev=R.Evidence(root,train,gd6,fresh,loop)
    if not ev.verified or ev.report_status!='PASS':
        raise ValueError('GĐ6–GĐ8 chưa đủ bằng chứng PASS: '+ '; '.join(ev.notes))
    torch.set_num_threads(4)
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    det, oldgeom, _, evidence=M.load_inputs(root,train,gd6,root/args.gd4_dir,device)
    # The accepted benchmark evidence is device-specific.
    M.T.need(evidence==ev.reports['loop']['evidence'],'Bằng chứng hoặc thiết bị chạy khác bản nghiệm thu GĐ8')
    M.T.need(M.scene_plan('fresh',oldgeom)==M.T.read(fresh/'plan.json'),'Fresh plan mismatch')
    oldgeom.update(p['geometry_sha256'] for p in M.T.read(fresh/'plan.json'))
    M.T.need(M.scene_plan('loop',oldgeom)==list(ev.plans.values()),'Loop plan mismatch')
    return M,det,ev.plans,evidence


class VirtualDemo:
    def __init__(self,root,M,det,plan,method):
        import mujoco as mj
        self.mj,self.M,self.det,self.plan,self.method=mj,M,det,plan,method
        self.model,self.seam,self.data=M.scene(root,plan,mj)
        self.data.qpos[:]=[.01,.15,.225]; self.data.ctrl[:]=self.data.qpos
        mj.mj_forward(self.model,self.data)
        self.nsteps=round(DT/self.model.opt.timestep)
        M.T.need(abs(self.nsteps*self.model.opt.timestep-DT)<1e-10,'Unexpected simulation timestep')
        self.fifo=M.SpatialFIFO(); self.rows=[]; self.camera=None; self.overview=None
        try:
            self.camera=mj.Renderer(self.model,M.H,M.W)
            self.overview=mj.Renderer(self.model,height=360,width=480)
            self.view=mj.MjvCamera(); mj.mjv_defaultCamera(self.view)
            self.view.type=mj.mjtCamera.mjCAMERA_FREE
            self.view.lookat[:]=[0,0,.42]; self.view.distance=1.65
            self.view.azimuth=135; self.view.elevation=-24
        except Exception:
            self.close(); raise

    def cycle(self):
        M,mj,d,p=self.M,self.mj,self.data,self.plan
        i=len(self.rows)
        if i>=N: raise StopIteration
        t0=time.perf_counter(); cam,tcp=M.check_pose(self.model,d,mj); simt=float(d.time)
        rgb,meta,rms,pred,acquisition=M.virtual_observation(self.camera,d,p,i,N,self.det,self.method,cam,tcp)
        target=cam.optical_target(M.PLANE)
        self.fifo.push(float(target[0]),None if pred['point'] is None else float(pred['point'][1]),simt)
        y,age=self.fifo.query(float(tcp[0]),simt)
        # This reproduces the fixed virtual experiment, not a physical robot policy.
        requested=np.array([min(.245,.01+.00145*(i+1)),float(d.qpos[1]) if y is None else y+.15,.225])
        bounded=M.clamp(requested); d.ctrl[:]=bounded
        command_ms=(time.perf_counter()-t0)*1000
        g=self.seam.point(float(tcp[0]))  # evaluation only, never used above
        err=None if g is None else float(abs(g[1]-tcp[1])*1000)
        # Show both views at the same pre-step pose as the measurement.
        tview=time.perf_counter(); self.overview.update_scene(d,camera=self.view)
        image3d=Image.fromarray(self.overview.render().copy())
        view_ms=(time.perf_counter()-tview)*1000
        st=time.perf_counter()
        for _ in range(self.nsteps): mj.mj_step(self.model,d)
        stepms=(time.perf_counter()-st)*1000; M.check_pose(self.model,d,mj)
        row=dict(group_id=p['group_id'],method=self.method,frame=i,sim_time_s=simt,
                 tcp_x_mm=float(tcp[0]*1000),tcp_y_mm=float(tcp[1]*1000),tcp_z_mm=float(tcp[2]*1000),
                 gt_y_mm=None if g is None else float(g[1]*1000),tracking_region=int(-.115<=tcp[0]<=.035),tracking_error_mm=err,
                 camera_accepted=int(pred['point'] is not None),queue_valid=int(y is not None),queue_age_sim_ms=None if age is None else age*1000,
                 active_effect=meta['case'],decision=pred['reason'],virtual_y_setpoint_mm=float((bounded[1]-.15)*1000),
                 clamped=int(not np.array_equal(requested,bounded)),vision_ms=pred['vision_ms'],render_effect_ms=rms,
                 image_to_virtual_setpoint_ms=command_ms,physics_step_ms=stepms,compute_cycle_ms=command_ms+stepms,
                 overview_render_ms=view_ms,display_interval_ms=None,gui_cycle_ms=None,**acquisition)
        image=Image.fromarray(rgb); draw=ImageDraw.Draw(image)
        if pred['u'] is not None:
            u=pred['u']; draw.ellipse((u-3,M.ROW-3,u+3,M.ROW+3),outline='lime',width=2)
        draw.rectangle((0,0,M.W,20),fill='black'); draw.text((4,4),f"{self.method} | {meta['case']} | {pred['reason']}",fill='white')
        self.rows.append(row)
        return row,image,image3d

    def close(self):
        for name in ('camera','overview'):
            r=getattr(self,name,None)
            if r is not None: r.close(); setattr(self,name,None)


class LiveGUI:
    def __init__(self,win,root,M,det,plans,evidence,out,session_factory=VirtualDemo):
        self.win,self.root,self.M,self.det,self.plans,self.evidence,self.out=win,root,M,det,plans,evidence,out
        self.factory=session_factory; self.session=None; self.running=False; self.job=None; self.last_display=None; self.photos={}; self.run_count=0
        win.title('AR1 – MuJoCo live | Chỉ mô phỏng'); win.geometry('1120x820'); win.protocol('WM_DELETE_WINDOW',self.close)
        header=ttk.Frame(win,padding=12); header.pack(fill='x')
        ttk.Label(header,text='AR1  |  Robot Descartes 3 trục',font=('Segoe UI',19,'bold')).pack(anchor='w')
        ttk.Label(header,text='Demo trực tiếp trong MuJoCo • Không kết nối thiết bị thật • Không thay đổi checkpoint').pack(anchor='w')
        bar=ttk.Frame(win,padding=8); bar.pack(fill='x')
        self.group=tk.StringVar(value=next(iter(plans))); self.method=tk.StringVar(value='AI')
        self.group_box=ttk.Combobox(bar,values=list(plans),textvariable=self.group,state='readonly',width=15); self.group_box.pack(side='left',padx=4)
        self.method_box=ttk.Combobox(bar,values=['AI','B4'],textvariable=self.method,state='readonly',width=6); self.method_box.pack(side='left',padx=4)
        self.start_btn=ttk.Button(bar,text='Bắt đầu',command=self.start); self.start_btn.pack(side='left',padx=4)
        self.pause_btn=ttk.Button(bar,text='Tạm dừng / tiếp tục',command=self.toggle,state='disabled'); self.pause_btn.pack(side='left',padx=4)
        self.stop_btn=ttk.Button(bar,text='Kết thúc & lưu',command=self.stop,state='disabled'); self.stop_btn.pack(side='left',padx=4)
        self.status=tk.StringVar(value='Sẵn sàng | Chọn kịch bản và phương pháp'); ttk.Label(win,textvariable=self.status,padding=8).pack(fill='x')
        images=ttk.Frame(win,padding=8); images.pack(fill='x'); images.columnconfigure(0,weight=1); images.columnconfigure(1,weight=1)
        self.cam_label=ttk.Label(images,text='Camera trực tiếp'); self.cam_label.grid(row=0,column=0,sticky='nsew',padx=5)
        self.robot_label=ttk.Label(images,text='Robot 3D trực tiếp'); self.robot_label.grid(row=0,column=1,sticky='nsew',padx=5)
        self.info=tk.StringVar(value='Chưa có dữ liệu'); ttk.Label(win,textvariable=self.info,padding=10,font=('Segoe UI',11)).pack(fill='x')
        self.plot=tk.Canvas(win,height=220,bg='white',highlightthickness=1,highlightbackground='#cbd5e1'); self.plot.pack(fill='both',expand=True,padx=12,pady=8)
        ttk.Label(win,text='Đồ thị: xám = tham chiếu hình học; xanh = TCP đo trong mô phỏng. FPS hiển thị đo riêng, không tính thời gian tạm dừng.').pack(pady=4)

    def start(self):
        if self.session is not None: return
        try:
            self.session=self.factory(self.root,self.M,self.det,self.plans[self.group.get()],self.method.get())
            self.run_count+=1; self.running=True; self.last_display=None
            for w in (self.start_btn,self.group_box,self.method_box): w.configure(state='disabled')
            self.pause_btn.configure(state='normal'); self.stop_btn.configure(state='normal'); self.tick()
        except Exception as e: self.fail(e)

    def toggle(self):
        if self.session is None: return
        if self.running:
            self.running=False; self.cancel(); self.last_display=None; self.status.set('Đã tạm dừng mô phỏng')
        else:
            self.running=True; self.last_display=None; self.tick()

    def cancel(self):
        if self.job is not None: self.win.after_cancel(self.job); self.job=None

    def tick(self):
        self.job=None
        if not self.running or self.session is None: return
        start=time.perf_counter()
        try:
            row,cam,robot=self.session.cycle()
            for key,im,label in [('cam',cam,self.cam_label),('robot',robot,self.robot_label)]:
                if key=='cam': im=im.resize((480,360),Image.Resampling.NEAREST)
                self.photos[key]=ImageTk.PhotoImage(im); label.configure(image=self.photos[key],text='')
            self.draw_path(self.session.rows)
            # Timestamp after Tk image/plot updates; not a monitor-refresh measurement.
            self.win.update_idletasks(); now=time.perf_counter()
            row['display_interval_ms']=None if self.last_display is None else (now-self.last_display)*1000
            self.last_display=now
            row['gui_cycle_ms']=(now-start)*1000
            stats=timing(self.session.rows)
            self.status.set(f"{row['group_id']} | {row['method']} | frame {row['frame']+1}/{N} | {row['active_effect']} | FIFO={'OK' if row['queue_valid'] else 'N/A'}")
            self.info.set(f"TCP X/Y/Z: {fmt(row['tcp_x_mm'])} / {fmt(row['tcp_y_mm'])} / {fmt(row['tcp_z_mm'])} mm     Sai số: {fmt(row['tracking_error_mm'])} mm\nThị giác: {fmt(row['vision_ms'])} ms     Ảnh→lệnh ảo: {fmt(row['image_to_virtual_setpoint_ms'])} ms     P95 tính toán: {fmt(stats['compute_p95_ms'])} ms\nFPS tính toán: {fmt(stats['compute_fps'])}     FPS cập nhật GUI: {fmt(stats['display_fps'])}")
            if len(self.session.rows)>=N: self.finish('COMPLETED'); return
            self.job=self.win.after(max(1,round(1000*DT-(time.perf_counter()-start)*1000)),self.tick)
        except Exception as e: self.fail(e)

    def draw_path(self,rows):
        c=self.plot; c.delete('all'); w=max(c.winfo_width(),300); h=max(c.winfo_height(),180)
        l,r,t,b=48,w-20,15,h-32
        def xy(x,y): return l+(x+200)/400*(r-l), b-(y+150)/300*(b-t)
        c.create_rectangle(l,t,r,b,outline='#b8c4d0')
        for x in (-200,-100,0,100,200):
            xx=xy(x,0)[0]; c.create_line(xx,t,xx,b,fill='#eeeeee'); c.create_text(xx,b+12,text=str(x))
        for y in (-150,0,150):
            yy=xy(0,y)[1]; c.create_line(l,yy,r,yy,fill='#eeeeee'); c.create_text(l-22,yy,text=str(y))
        for key,color in [('gt_y_mm','#77838d'),('tcp_y_mm','#1574b8')]:
            pts=[]
            for row in rows:
                if row[key] is None:
                    if len(pts)>=4: c.create_line(*pts,fill=color,width=2)
                    pts=[]
                else: pts.extend(xy(row['tcp_x_mm'],row[key]))
            if len(pts)>=4: c.create_line(*pts,fill=color,width=2)
        c.create_text(w/2,h-7,text='X (mm)'); c.create_text(18,8,text='Y mm')

    def finish(self,status,error=None):
        self.cancel(); self.running=False; s=self.session; self.session=None
        try:
            if s is not None:
                target=self.out/f'run_{self.run_count:03d}'; target.mkdir(exist_ok=False)
                if s.rows: self.M.T.csvsave(target/'frames.csv',s.rows)
                self.M.T.save(target/'summary.json',dict(status=status,scope='interactive virtual demo, not independent benchmark',method=s.method,plan=s.plan,evidence=self.evidence,timing=timing(s.rows),metrics=self.M.loop_metrics(s.rows) if s.rows else None,error=error))
        finally:
            if s is not None: s.close()
            self.start_btn.configure(state='normal'); self.group_box.configure(state='readonly'); self.method_box.configure(state='readonly')
            self.pause_btn.configure(state='disabled'); self.stop_btn.configure(state='disabled'); self.status.set(status+' | '+str(self.out))

    def fail(self,e):
        try: self.finish('ERROR',str(e))
        finally: messagebox.showerror('Lỗi demo mô phỏng',str(e),parent=self.win)

    def stop(self): self.finish('STOPPED')
    def close(self):
        try:
            if self.session is not None: self.finish('STOPPED')
        finally: self.win.destroy()


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--project',type=Path,default=Path('.'))
    for k,v in [('train','ket_qua_ai_sim'),('gd6','ket_qua_gd6'),('fresh','ket_qua_gd7_fresh'),('loop','ket_qua_gd7_gd8'),('gd4','data_gd4_1200')]: p.add_argument('--'+k+'-dir',type=Path,default=Path(v))
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto'); p.add_argument('--out',type=Path); p.add_argument('--check-only',action='store_true'); a=p.parse_args()
    root=a.project.resolve()
    try: M,det,plans,evidence=accepted_inputs(root,a)
    except Exception as e:
        print('RESULT: BLOCKED',str(e),flush=True); return 1
    if a.check_only: print('RESULT: LIVE_INPUTS_PASS',flush=True); return 0
    out=root/(a.out or Path('demo_live_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))); out.mkdir(parents=True,exist_ok=False)
    try:
        win=tk.Tk(); LiveGUI(win,root,M,det,plans,evidence,out); win.mainloop()
    except Exception as e:
        (out/'error.txt').write_text(traceback.format_exc(),encoding='utf-8'); print('RESULT: FAIL',e); return 1
    return 0

if __name__=='__main__': raise SystemExit(main())
