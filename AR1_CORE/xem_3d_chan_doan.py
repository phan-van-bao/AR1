"""Diagnostic viewer: reconstruct recorded virtual poses, not closed-loop control.
Optional frozen AI inference on newly rendered virtual images. No hardware IO,
no actuation or physics stepping, no acceptance report modification.
"""
import argparse, csv, json, math, time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
DT=.05

def read_log(folder):
    folder=Path(folder)
    plans={p['group_id']:p for p in json.loads((folder/'plan.json').read_text(encoding='utf-8-sig'))}
    groups={}
    with (folder/'all_frames.csv').open(newline='',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            k=(r['group_id'],r['method'])
            if k[0] not in plans or k[1] not in ('AI','B4'): raise ValueError('Invalid recorded group or method')
            r['frame']=int(r['frame']); r['sim_time_s']=float(r['sim_time_s'])
            for name in ('tcp_x_mm','tcp_y_mm','gt_y_mm','tracking_error_mm'):
                r[name]=float(r[name]) if r[name] else None
                if r[name] is not None and not math.isfinite(r[name]): raise ValueError('Nonfinite recorded value')
            for name in ('tracking_region','camera_accepted','queue_valid','attempt_count'): r[name]=int(r[name])
            r['attempts']=json.loads(r['attempts_json'])
            if len(r['attempts'])!=r['attempt_count'] or not r['attempts']: raise ValueError('Invalid recorded attempts')
            groups.setdefault(k,[]).append(r)
    for k,rr in groups.items():
        rr.sort(key=lambda r:r['frame'])
        if [r['frame'] for r in rr]!=list(range(len(rr))): raise ValueError('Missing frame: '+str(k))
        if any(abs(r['sim_time_s']-i*DT)>1e-6 for i,r in enumerate(rr)): raise ValueError('Unexpected frame timing')
    if set(groups)!={(g,m) for g in plans for m in ('AI','B4')}: raise ValueError('Missing method or group')
    return plans,groups

def diagnostic_metrics(groups):
    result={}
    for (g,m),rr in groups.items():
        scored=[r for r in rr if r['tracking_region'] and r['tracking_error_mm'] is not None]
        errors=[r['tracking_error_mm'] for r in scored]; valid=[r['tracking_error_mm'] for r in scored if r['queue_valid']]
        worst=max(scored,key=lambda r:r['tracking_error_mm'])
        result[g+'_'+m]={'frames':len(rr),'scored':len(scored),'mae_mm':sum(errors)/len(errors),'max_mm':max(errors),'worst_frame':worst['frame'],'missing_queue_frames':sum(not r['queue_valid'] for r in scored),'mae_valid_queue_mm':sum(valid)/len(valid) if valid else None}
    return result

def recorded_qpos(row):
    # Geometry of the existing virtual model only; reconstructed pose for rendering.
    q=(row['tcp_x_mm']/1000+.2,row['tcp_y_mm']/1000+.15,.225)
    if not all(math.isfinite(v) and 0<=v<=lim for v,lim in zip(q,(.4,.3,.25))): raise ValueError('Recorded pose outside virtual model')
    return q

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--log',type=Path,default=ROOT/'chan_doan_v4'); p.add_argument('--source',type=Path,help='Optional read-only existing AR1_CORE with accepted GD6 checkpoint'); p.add_argument('--check-only',action='store_true'); a=p.parse_args()
    plans,groups=read_log(a.log)
    if a.check_only:
        for rr in groups.values():
            for r in rr: recorded_qpos(r)
        print(json.dumps(diagnostic_metrics(groups),indent=2)); print('DIAGNOSTIC_LOG_PASS (not GD8 acceptance)'); return 0
    import tkinter as tk
    from tkinter import ttk,messagebox
    import mujoco as mj
    from PIL import Image,ImageDraw,ImageTk
    import numpy as np
    import gd7_gd8_mujoco as M
    det=None
    if a.source:
        import torch
        source=a.source.resolve()
        if (source/'AR1_CORE').is_dir(): source=source/'AR1_CORE'
        torch.set_num_threads(4)
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        det,_,_,_=M.load_inputs(source,source/'ket_qua_ai_sim',source/'ket_qua_gd6',source/'data_gd4_1200',device)
    win=tk.Tk(); win.title('AR1 | MuJoCo diagnostic - GD8 FAIL / HOLD'); win.geometry('1100x750')
    ttk.Label(win,text='AR1 – Xem 3D theo dữ liệu đã ghi',font=('Segoe UI',18,'bold')).pack(pady=8)
    ttk.Label(win,text='CHẨN ĐOÁN / REPLAY POSE – KHÔNG PHẢI AI ĐIỀU KHIỂN VÒNG KÍN – GĐ8 CHƯA ĐẠT').pack()
    bar=ttk.Frame(win,padding=8); bar.pack(fill='x'); group=tk.StringVar(value='loop_03'); method=tk.StringVar(value='AI')
    ttk.Combobox(bar,textvariable=group,values=list(plans),state='readonly',width=15).pack(side='left',padx=4)
    ttk.Combobox(bar,textvariable=method,values=['AI','B4'],state='readonly',width=6).pack(side='left',padx=4)
    view=ttk.Frame(win); view.pack(fill='both',expand=True); left=ttk.Label(view,text='Camera tái tạo'); left.pack(side='left',expand=True); right=ttk.Label(view,text='MuJoCo 3D'); right.pack(side='left',expand=True)
    info=tk.StringVar(value='Chọn kịch bản và Bắt đầu.'); ttk.Label(win,textvariable=info,padding=12,justify='left').pack(fill='x')
    mode='Suy luận mới, không tác động vị trí' if det is not None else 'Không nạp AI; trạng thái nhận diện lấy từ log gốc'
    ttk.Label(win,text=mode).pack(pady=6)
    session={'camera':None,'overview':None,'job':None,'running':False,'i':0,'photos':None}
    def cancel():
        if session['job'] is not None: win.after_cancel(session['job']); session['job']=None
    def close_render():
        cancel(); session['running']=False
        for k in ('camera','overview'):
            r=session[k]
            if r is not None: r.close(); session[k]=None
    def tick():
        session['job']=None
        if not session['running']: return
        try:
            start=time.perf_counter(); i=session['i']; rows=session['rows']
            if i>=len(rows): session['running']=False; return
            r=rows[i]; model=session['model']; data=session['data']; plan=session['plan']
            # Render a stored pose; no mj_step, no actuator command, no live tracking.
            data.qpos[:]=recorded_qpos(r); data.qvel[:]=0; mj.mj_forward(model,data)
            cam,tcp=M.check_pose(model,data,mj)
            if not np.allclose(tcp[:2]*1000,[r['tcp_x_mm'],r['tcp_y_mm']],atol=.01): raise ValueError('Recorded pose reconstruction mismatch')
            ef=int(r['attempts'][-1]['effect_index'])
            _,rgb,_,meta,_=M.render_rgb(session['camera'],data,plan['case'],ef,plan['seed']+90000000)
            im=Image.fromarray(rgb); predtext='Không suy luận mới'
            if det is not None:
                pred=det(rgb,r['method'],cam,tcp); predtext=f"Suy luận mới: {pred['reason']} | {pred['vision_ms']:.2f} ms"
                if pred['u'] is not None:
                    u=pred['u']; ImageDraw.Draw(im).ellipse((u-3,M.ROW-3,u+3,M.ROW+3),outline='lime',width=2)
            session['overview'].update_scene(data,camera=session['view']); im3=Image.fromarray(session['overview'].render().copy())
            photos=(ImageTk.PhotoImage(im.resize((480,360))),ImageTk.PhotoImage(im3)); session['photos']=photos
            left.configure(image=photos[0]); right.configure(image=photos[1]); err=r['tracking_error_mm']; es='N/A' if err is None else f'{err:.3f}'
            elapsed=(time.perf_counter()-start)*1000
            info.set(f"{r['group_id']} / {r['method']} | Frame {i+1}/{len(rows)} | t log={r['sim_time_s']:.2f} s\nX={r['tcp_x_mm']:.2f} mm  Y={r['tcp_y_mm']:.2f} mm | Sai số log={es} mm | FIFO log={r['queue_valid']} | Camera log={r['camera_accepted']}\nẢnh tái tạo: {meta['case']} | {predtext} | Render/GUI cycle={elapsed:.1f} ms")
            session['i']+=1; session['job']=win.after(max(1,round(DT*1000-elapsed)),tick)
        except Exception as e: close_render(); messagebox.showerror('Lỗi xem mô phỏng',str(e),parent=win)
    def start():
        close_render()
        try:
            plan=plans[group.get()]; model,_,data=M.scene(ROOT,plan,mj)
            session.update(model=model,data=data,plan=plan,rows=groups[(group.get(),method.get())],i=0)
            session['camera']=mj.Renderer(model,M.H,M.W); session['overview']=mj.Renderer(model,height=360,width=480)
            v=mj.MjvCamera(); mj.mjv_defaultCamera(v); v.type=mj.mjtCamera.mjCAMERA_FREE; v.lookat[:]=[0,0,.42]; v.distance=1.65; v.azimuth=135; v.elevation=-24
            session['view']=v; session['running']=True; tick()
        except Exception as e: close_render(); messagebox.showerror('Lỗi xem mô phỏng',str(e),parent=win)
    def toggle():
        if session['camera'] is None or session['i']>=len(session['rows']): return
        session['running']=not session['running']
        if session['running']: tick()
        else: cancel()
    ttk.Button(bar,text='Bắt đầu / chạy lại',command=start).pack(side='left',padx=4); ttk.Button(bar,text='Tạm dừng / tiếp tục',command=toggle).pack(side='left',padx=4); ttk.Button(bar,text='Dừng',command=close_render).pack(side='left',padx=4)
    def exit_ui(): close_render(); win.destroy()
    win.protocol('WM_DELETE_WINDOW',exit_ui); win.mainloop(); return 0

if __name__=='__main__': raise SystemExit(main())
