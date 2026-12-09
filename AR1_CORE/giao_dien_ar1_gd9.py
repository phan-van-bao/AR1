"""AR1 GD9: read-only evidence dashboard and simulation replay. No robot commands."""
import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from pathlib import Path
from collections import defaultdict
from PIL import Image, ImageTk

METHODS = ('AI', 'B4')
EXPECTED_RUNS = 6
EXPECTED_FRAMES = 161
NUM_FIELDS = ('sim_time_s','tcp_x_mm','tcp_y_mm','gt_y_mm','tracking_error_mm',
              'queue_age_sim_ms','virtual_y_setpoint_mm','vision_ms','render_effect_ms',
              'image_to_virtual_setpoint_ms','physics_step_ms','compute_cycle_ms')
FLAGS = ('tracking_region','camera_accepted','queue_valid','clamped')
COLORS = {'AI':'#147dce','B4':'#c97714','GT':'#263746'}


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'), parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSON: '+x)))


def num(x, optional=False):
    if optional and (x is None or x == ''):
        return None
    v = float(x)
    need(math.isfinite(v), 'Nonfinite numeric field')
    return v


def fmt(v, n=3):
    return 'N/A' if v is None else f'{v:.{n}f}'


def p95(xs):
    xs = sorted(xs)
    x = .95*(len(xs)-1)
    lo, hi = math.floor(x), math.ceil(x)
    return xs[lo]+(xs[hi]-xs[lo])*(x-lo)


def metrics(rows):
    scored = [r for r in rows if r['tracking_region'] and r['tracking_error_mm'] is not None]
    errors = [r['tracking_error_mm'] for r in scored]
    cycle = [r['compute_cycle_ms'] for r in rows]
    latency = [r['image_to_virtual_setpoint_ms'] for r in rows]
    return dict(frames=len(rows), tracking_frames=len(scored),
                MAE_tracking_mm=statistics.mean(errors) if errors else None,
                RMSE_tracking_mm=math.sqrt(statistics.mean(e*e for e in errors)) if errors else None,
                Max_tracking_mm=max(errors) if errors else None,
                queue_lost_pct=100*sum(not r['queue_valid'] for r in scored)/len(scored) if scored else None,
                camera_reject_pct=100*sum(not r['camera_accepted'] for r in rows)/len(rows),
                command_latency_ms=dict(mean=statistics.mean(latency),p95=p95(latency),maximum=max(latency)),
                compute_cycle_ms=dict(mean=statistics.mean(cycle),p95=p95(cycle),maximum=max(cycle)),
                compute_fps=1000/statistics.mean(cycle),over_50ms=sum(x>50 for x in cycle),
                clamped_cycles=sum(r['clamped'] for r in rows))


def equal_metrics(actual, stored, tag):
    for k, v in actual.items():
        need(k in stored, f'Missing metric {tag}:{k}')
        s = stored[k]
        if isinstance(v, dict):
            equal_metrics(v, s, tag+':'+k)
        elif v is None:
            need(s is None, f'Metric mismatch {tag}:{k}')
        else:
            need(s is not None and math.isclose(v, num(s), rel_tol=1e-8, abs_tol=1e-7), f'Metric mismatch {tag}:{k}')


def load_rows(p):
    runs = defaultdict(list)
    with p.open(newline='', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            need(r['method'] in METHODS, 'Invalid method')
            r['frame'] = int(r['frame'])
            for k in NUM_FIELDS:
                r[k] = num(r[k], k in ('gt_y_mm','tracking_error_mm','queue_age_sim_ms'))
            for k in FLAGS:
                r[k] = int(r[k]); need(r[k] in (0,1), 'Invalid flag '+k)
            for k in ('vision_ms','render_effect_ms','image_to_virtual_setpoint_ms','physics_step_ms','compute_cycle_ms'):
                need(r[k] >= 0, 'Negative timing '+k)
            if r.get('acquisition_protocol'):
                need(r['acquisition_protocol']=='VIRTUAL_MULTISAMPLE_REGRESSION_V4','Unknown acquisition protocol')
                attempts=json.loads(r['attempts_json']); count=int(r['attempt_count'])
                need(1<=count<=6 and len(attempts)==count,'Invalid observation count')
                need(all(v['accepted'] in (0,1) for v in attempts),'Invalid attempt status')
                need(all(v['accepted']==0 for v in attempts[:-1]),'Retry after accepted observation')
                need(int(r['first_camera_accepted'])==attempts[0]['accepted'] and r['camera_accepted']==attempts[-1]['accepted'],'Attempt status mismatch')
                need(int(r['retry_recovered'])==int(not attempts[0]['accepted'] and r['camera_accepted']),'Retry recovery mismatch')
                need(all(num(v['vision_ms'])>=0 and num(v['render_ms'])>=0 for v in attempts),'Negative attempt timing')
                need(math.isclose(sum(num(v['vision_ms']) for v in attempts),r['vision_ms'],abs_tol=1e-7),'Vision time does not include retries')
                need(math.isclose(sum(num(v['render_ms']) for v in attempts),r['render_effect_ms'],abs_tol=1e-7),'Render time does not include retries')
                need(r['active_effect']==attempts[-1]['active_effect'] and r['decision']==attempts[-1]['decision'],'Final observation mismatch')
                need(r['image_to_virtual_setpoint_ms']+1e-6>=r['vision_ms']+r['render_effect_ms'],'Retry time omitted')
            need(r['compute_cycle_ms']>0, 'Zero cycle timing')
            need(math.isclose(r['compute_cycle_ms'],r['image_to_virtual_setpoint_ms']+r['physics_step_ms'],abs_tol=1e-7), 'Cycle timing mismatch')
            if r['gt_y_mm'] is not None:
                need(r['tracking_error_mm'] is not None and math.isclose(r['tracking_error_mm'],abs(r['gt_y_mm']-r['tcp_y_mm']),abs_tol=1e-7), 'Tracking error mismatch')
            else:
                need(r['tracking_error_mm'] is None,'Error without reference')
            need(r['tracking_region']==int(-115<=r['tcp_x_mm']<=35),'Tracking interval mismatch')
            need(-200.011<=r['tcp_x_mm']<=200.011 and -150.011<=r['tcp_y_mm']<=150.011,'Recorded TCP outside model limits')
            runs[r['group_id'],r['method']].append(r)
    need(len(runs)==EXPECTED_RUNS,'Expected six runs')
    for key, rows in runs.items():
        need([r['frame'] for r in rows]==list(range(EXPECTED_FRAMES)),f'Missing or unordered frames: {key}')
        need(all(math.isclose(r['sim_time_s'],i*.05,abs_tol=1e-7) for i,r in enumerate(rows)),f'Unexpected simulated time: {key}')
    return dict(runs)


class Evidence:
    def __init__(self, root, train, gd6, fresh, loop):
        self.root = root
        self.dirs = dict(train=train, gd6=gd6, fresh=fresh, loop=loop)
        self.reports = {}; self.hashes = {}; self.notes = []; self.runs = {}; self.plans = {}; self.calculated = {}
        self.report_status = 'BLOCKED'; self.verified = False
        for key, d in self.dirs.items():
            p = d/'summary.json'
            try:
                self.reports[key] = read(p); self.hashes[key+'/summary.json'] = sha(p)
            except (OSError,ValueError) as e:
                self.notes.append(f'{key}: {e}')
        try:
            self.validate()
        except FileNotFoundError as e:
            self.notes.append(str(e)); self.report_status = 'BLOCKED'
        except (ValueError,KeyError,TypeError,OSError) as e:
            self.notes.append(str(e)); self.report_status = 'FAIL'

    def validate(self):
        if len(self.reports)!=4:
            return
        tr, gd, fresh, loop = (self.reports[k] for k in ('train','gd6','fresh','loop'))
        # Upstream FAIL is a diagnostic, not a successful demo.
        need(tr.get('status')=='PASS' and tr.get('context',{}).get('data_scope')=='GD4_SIMULATION_ONLY','Training scope/status not accepted')
        need(gd.get('status')=='PASS' and gd.get('next_gate')=='READY_FOR_FRESH_SIMULATION_TESTS','GD6 not ready')
        need(fresh.get('status')=='PASS' and fresh.get('next_gate')=='READY_FOR_VIRTUAL_LOOP','Fresh test not ready')
        need(loop.get('mode')=='loop','Not a loop report')
        ck = self.dirs['train']/'best.pt'
        h = sha(ck); self.hashes['train/best.pt']=h
        need(h==tr['best_sha256']==gd['checkpoint_sha256']==fresh['evidence']['checkpoint_sha256']==loop['evidence']['checkpoint_sha256'],'Checkpoint evidence mismatch')
        need(fresh['evidence']==loop['evidence'],'Fresh/loop evidence mismatch')
        need(loop['fresh_report_sha256']==self.hashes['fresh/summary.json'],'Fresh report mismatch')
        need(loop['evidence']['gd6_sha256']==self.hashes['gd6/summary.json'],'GD6 report mismatch')
        for name, key in [('gd7_gd8_mujoco.py','script_sha256'),('danh_gia_ai_gd6.py','guard_code_sha256'),('AR1_TRAIN_V5/baseline.py','baseline_sha256'),('AR1_TRAIN_V5/core.py','baseline_core_sha256')]:
            need(sha(self.root/name)==loop['evidence'][key], 'Source changed: '+name)
        d = self.dirs['loop']
        plans = read(d/'plan.json')
        need(isinstance(plans,list) and len(plans)==3,'Expected three loop scenes')
        pp = {p['group_id']:p for p in plans}
        need(set(pp)=={'loop_01','loop_02','loop_03'} and all(p['warp_mm']==0 for p in plans),'Unexpected scene plan')
        runs = load_rows(d/'all_frames.csv')
        need(set(runs)=={(g,m) for g in pp for m in METHODS},'Scene/run mismatch')
        for (g,m), rows in runs.items():
            equal_metrics(metrics(rows),loop['by_run'][g+'_'+m],g+'_'+m)
            # Check individual CSV agrees with combined log, not only a summary.
            individual = d/f'{g}_{m}.csv'
            with individual.open(encoding='utf-8-sig',newline='') as f1, (d/'all_frames.csv').open(encoding='utf-8-sig',newline='') as f2:
                need(list(csv.DictReader(f1))==[r for r in csv.DictReader(f2) if r['group_id']==g and r['method']==m], 'Individual CSV mismatch')
            gif = d/f'{g}_{m}.gif'
            with Image.open(gif) as im:
                need(im.size==(240,180) and im.n_frames==54,'Unexpected camera GIF dimensions/frame count')
                for i in range(im.n_frames):
                    im.seek(i); im.load()
            self.hashes[gif.name]=sha(gif)
            self.hashes[individual.name]=sha(individual)
        if loop.get('acquisition_protocol'):
            need(loop['acquisition_protocol']=='VIRTUAL_MULTISAMPLE_REGRESSION_V4','Unknown loop protocol')
            for (g,m), rr in runs.items():
                need(all(r.get('acquisition_protocol')==loop['acquisition_protocol'] for r in rr),'Missing acquisition log')
                a=dict(total_observations=sum(int(r['attempt_count']) for r in rr),first_rejected=sum(not int(r['first_camera_accepted']) for r in rr),recovered=sum(int(r['retry_recovered']) for r in rr),final_rejected=sum(not r['camera_accepted'] for r in rr),max_attempts=max(int(r['attempt_count']) for r in rr))
                equal_metrics(a,loop['acquisition_by_run'][g+'_'+m],g+'_'+m+':acquisition')
        calculated = {m:metrics([r for (g,k), seq in runs.items() if k==m for r in seq]) for m in METHODS}
        for m in METHODS:
            equal_metrics(calculated[m],loop['metrics'][m],m)
        self.hashes['plan.json']=sha(d/'plan.json'); self.hashes['all_frames.csv']=sha(d/'all_frames.csv')
        self.runs,self.plans,self.calculated=runs,pp,calculated
        self.verified=True
        if loop.get('status')=='PASS' and loop.get('next_gate')=='READY_FOR_DEMO_REVIEW' and loop.get('checks') and all(loop['checks'].values()):
            self.report_status='PASS'
        else:
            self.report_status='HOLD'; self.notes.append('Loop did not pass its acceptance criteria. Replay is diagnostic only.')

    def summary(self):
        return dict(status=self.report_status,scope='GD9 offline evidence replay, simulation only',
                    upstream={k:v.get('status') for k,v in self.reports.items()},
                    loop_metrics_recomputed=self.calculated,files_sha256=self.hashes,notes=self.notes,
                    limitations=['Existing CSV/GIF were not hash-bound by GD7/GD8 at creation; current hashes record replay inputs, not independent proof of original integrity.',
                    'Camera GIF sampled every third cycle; exact frame index shown. Playback is not live vision or measured compute FPS.',
                    'Optional MuJoCo scene reconstructs recorded TCP X/Y at nominal Z. Actual Z was not logged.',
                    'V4 acquisition retries sample alternative synthetic effect indices at the same pose. Compare with original single-image protocol separately; compute timing includes attempts but does not measure physical wait time.', 'No physical robot, no actuator commands, no new training or benchmark runs.'])

    def report(self):
        lines=['# AR1 – Tổng hợp bằng chứng GĐ9','',f'Trạng thái kiểm tra giao diện/dữ liệu: {self.report_status}',
               'Phạm vi: phát lại kết quả mô phỏng; không phải thực nghiệm phần cứng.','', '## Trạng thái các bước']
        for k in self.dirs:
            r=self.reports.get(k,{}); lines.append(f'- {k}: {r.get("status","CHƯA CÓ")} / {r.get("next_gate","")}')
        tr=self.reports.get('train',{}); tm=tr.get('test',{}).get('all',{})
        lines+=['','## AI offline (từ báo cáo huấn luyện; chưa tái đo tại GĐ9)',f'- Epoch chọn: {tr.get("selected_epoch","N/A")}',f'- MAE TEST: {fmt(tm.get("MAE_mm"))} mm',f'- RMSE TEST: {fmt(tm.get("RMSE_mm"))} mm',f'- Max TEST: {fmt(tm.get("Max_Error_mm"))} mm',f'- Mất nhận diện: {fmt(tm.get("mm_lost_pct"))} %',f'- P95 thị giác: {fmt(tm.get("p95_inference_decode_ms"))} ms','','## So sánh vòng kín (tính lại từ log nếu đủ bằng chứng)']
        if self.calculated:
            lines+=['| Chỉ tiêu | AI | B4 |','|---|---:|---:|']
            for label,key in [('MAE (mm)','MAE_tracking_mm'),('RMSE (mm)','RMSE_tracking_mm'),('Max (mm)','Max_tracking_mm'),('Mất dữ liệu FIFO (%)','queue_lost_pct'),('FPS tính toán','compute_fps')]:
                lines.append(f'| {label} | {fmt(self.calculated["AI"][key])} | {fmt(self.calculated["B4"][key])} |')
            for label,key in [('P95 ảnh → lệnh ảo (ms)','command_latency_ms'),('P95 chu kỳ (ms)','compute_cycle_ms')]:
                lines.append(f'| {label} | {fmt(self.calculated["AI"][key]["p95"])} | {fmt(self.calculated["B4"][key]["p95"])} |')
        else:
            lines.append('Chưa có bộ log vòng kín được kiểm tra. Không điền số giả.')
        lines+=['','## Hạn chế']+['- '+s for s in self.summary()['limitations']+self.notes]
        return '\n'.join(lines)+'\n'


class Replay3D:
    """Render a reconstructed pose, not a simulation rerun. No mj_step or ctrl writes."""
    def __init__(self, root, plan):
        import mujoco as mj
        from mo_phong_gd3 import build_scene
        from sinh_du_lieu_gd4 import hash_geometry
        self.mj=mj
        self.model,seam=build_scene(plan['shape'],plan['joint'],plan['seed'],plan['light'],plan['variable_gap'],0,root)
        need(hash_geometry(seam)==plan['geometry_sha256'],'Reconstructed scene hash mismatch')
        self.data=mj.MjData(self.model)
        self.renderer=mj.Renderer(self.model,height=360,width=480)
        self.cam=mj.MjvCamera(); mj.mjv_defaultCamera(self.cam)
        self.cam.type=mj.mjtCamera.mjCAMERA_FREE
        self.cam.lookat[:]=[0,0,.42]; self.cam.distance=1.65; self.cam.azimuth=135; self.cam.elevation=-24

    def frame(self,row):
        # Z nominal from GD7 initial pose, not a measured logged Z.
        self.data.qpos[:]=[row['tcp_x_mm']/1000+.2,row['tcp_y_mm']/1000+.15,.225]
        self.mj.mj_forward(self.model,self.data)
        self.renderer.update_scene(self.data,camera=self.cam)
        return Image.fromarray(self.renderer.render().copy())

    def close(self):
        self.renderer.close()


class Dashboard:
    def __init__(self, win, evidence, out):
        import tkinter as tk
        from tkinter import ttk
        self.tk,self.ttk=tk,ttk; self.win=win; self.ev=evidence; self.out=out
        self.running=False; self.job=None; self.frame=0; self.replay=None; self.gif=[]; self.images={}
        win.title('AR1 | GĐ9 – Phát lại mô phỏng và đánh giá AI'); win.geometry('1280x850'); win.minsize(1000,720)
        win.configure(bg='#f0f4f8'); win.protocol('WM_DELETE_WINDOW',self.close)
        header=tk.Frame(win,bg='#173348',padx=16,pady=12); header.pack(fill='x')
        tk.Label(header,text='AR1  /  Robot Descartes ba trục',font=('Segoe UI',20,'bold'),fg='white',bg='#173348').pack(anchor='w')
        tk.Label(header,text='PRRO317129  •  MuJoCo  •  Look-ahead 70 mm  •  PHÁT LẠI – không điều khiển trực tiếp',fg='#bcd2df',bg='#173348').pack(anchor='w')
        color={'PASS':'#19734b','HOLD':'#995c0c','BLOCKED':'#995c0c','FAIL':'#a02b35'}[evidence.report_status]
        tk.Label(win,text='KIỂM TRA BẰNG CHỨNG GĐ9: '+evidence.report_status,fg=color,bg='#f0f4f8',font=('Segoe UI',12,'bold')).pack(anchor='w',padx=16,pady=5)
        bar=ttk.Frame(win,padding=(16,4)); bar.pack(fill='x')
        self.group=tk.StringVar(value=next(iter(evidence.plans),'Chưa có log vòng kín'))
        self.method=tk.StringVar(value='AI'); self.speed=tk.StringVar(value='1x')
        ttk.Label(bar,text='Kịch bản').pack(side='left'); self.groups=ttk.Combobox(bar,textvariable=self.group,values=list(evidence.plans),state='readonly',width=16); self.groups.pack(side='left',padx=8)
        ttk.Label(bar,text='Phương pháp').pack(side='left'); self.methods=ttk.Combobox(bar,textvariable=self.method,values=METHODS,state='readonly',width=8); self.methods.pack(side='left',padx=8)
        for w in (self.groups,self.methods): w.bind('<<ComboboxSelected>>',lambda e:self.select_run())
        ttk.Button(bar,text='Phát / Dừng',command=self.toggle).pack(side='left',padx=4)
        ttk.Button(bar,text='Về đầu',command=self.reset).pack(side='left',padx=4)
        ttk.Combobox(bar,textvariable=self.speed,values=('0.5x','1x','2x'),state='readonly',width=6).pack(side='left',padx=4)
        self.use3d=tk.BooleanVar(value=False)
        ttk.Checkbutton(bar,text='Dựng lại 3D MuJoCo',variable=self.use3d,command=self.switch3d).pack(side='left',padx=8)
        ttk.Button(bar,text='Xuất báo cáo GĐ9',command=self.export).pack(side='right')
        self.slider=tk.Scale(win,from_=0,to=160,orient='horizontal',showvalue=False,resolution=1,command=self.seek,length=500)
        self.slider.pack(fill='x',padx=16); self.slider.configure(state='disabled')
        self.position=ttk.Label(win,text='Chưa có dữ liệu phát lại'); self.position.pack(anchor='w',padx=16)
        body=ttk.Frame(win,padding=(16,8)); body.pack(fill='both',expand=True)
        body.columnconfigure(0,weight=1); body.columnconfigure(1,weight=1); body.rowconfigure(0,weight=1); body.rowconfigure(1,weight=1)
        self.camera=self.panel(body,'Camera đã ghi (GIF gốc)',0,0,480,280)
        self.view=self.panel(body,'Robot 3D dựng lại (Z danh định)',0,1,480,280)
        self.path=self.panel(body,'Quỹ đạo XY ghi nhận • mm',1,0,480,250)
        details=ttk.LabelFrame(body,text='Chỉ tiêu và trạng thái',padding=8); details.grid(row=1,column=1,sticky='nsew',padx=5,pady=5)
        self.details=tk.Text(details,height=12,wrap='word',font=('Consolas',10),bg='#ffffff',fg='#243646',relief='flat'); scroll=ttk.Scrollbar(details,orient='vertical',command=self.details.yview); self.details.configure(yscrollcommand=scroll.set); scroll.pack(side='right',fill='y'); self.details.pack(fill='both',expand=True)
        self.status=ttk.Label(win,text='Phát lại ngoại tuyến. FPS tính toán trong log khác tốc độ hiển thị.',wraplength=1180); self.status.pack(anchor='w',padx=16,pady=5)
        if evidence.runs: self.select_run()
        else:
            self.text(self.camera,'Chưa có camera vòng kín'); self.text(self.view,'Chạy GĐ6 → fresh → loop trước'); self.text(self.path,'Chưa có quỹ đạo'); self.show_details()

    def panel(self,parent,name,r,c,w,h):
        lf=self.ttk.LabelFrame(parent,text=name,padding=4); lf.grid(row=r,column=c,sticky='nsew',padx=5,pady=5)
        can=self.tk.Canvas(lf,width=w,height=h,bg='#f8fafc',highlightthickness=0); can.pack(fill='both',expand=True)
        return can

    def text(self,can,s):
        can.delete('all'); can.create_text(15,20,text=s,anchor='nw',width=max(220,can.winfo_width()-30),font=('Segoe UI',11),fill='#405568')

    def image(self,can,im):
        w=max(can.winfo_width(),int(can.cget('width'))); h=max(can.winfo_height(),int(can.cget('height')))
        scale=min(w/im.width,h/im.height); im=im.resize((max(1,round(im.width*scale)),max(1,round(im.height*scale))),Image.Resampling.LANCZOS); photo=ImageTk.PhotoImage(im)
        self.images[str(can)]=photo; can.delete('all'); can.create_image(w//2,h//2,image=photo)

    def select_run(self):
        self.stop(); self.close3d(); self.frame=0
        key=(self.group.get(),self.method.get()); self.rows=self.ev.runs.get(key,[])
        if not self.rows: return
        p=self.ev.dirs['loop']/f'{key[0]}_{key[1]}.gif'
        with Image.open(p) as im:
            self.gif=[]
            for i in range(im.n_frames): im.seek(i); self.gif.append(im.convert('RGB'))
        self.slider.configure(state='normal',to=len(self.rows)-1); self.slider.set(0)
        self.switch3d(); self.draw()

    def close3d(self):
        if self.replay is not None:
            self.replay.close(); self.replay=None

    def switch3d(self):
        self.close3d()
        if self.use3d.get() and self.ev.runs:
            try: self.replay=Replay3D(self.ev.root,self.ev.plans[self.group.get()])
            except Exception as e:
                self.use3d.set(False); self.status.configure(text='Không mở được MuJoCo 3D: '+str(e))
        if self.ev.runs: self.draw()

    def draw_path(self,row):
        can=self.path; can.delete('all'); w=max(480,can.winfo_width()); h=max(210,can.winfo_height())
        left,top,right,bottom=50,28,w-18,h-38
        sets={m:self.ev.runs[self.group.get(),m] for m in METHODS}
        values=[(r['tcp_x_mm'],r[k]) for seq in sets.values() for r in seq for k in ('tcp_y_mm','gt_y_mm') if r[k] is not None]
        xmin,xmax=min(x for x,y in values)-1,max(x for x,y in values)+1
        ymin,ymax=min(y for x,y in values)-2,max(y for x,y in values)+2
        def xy(x,y):return (left+(x-xmin)/(xmax-xmin)*(right-left),bottom-(y-ymin)/(ymax-ymin)*(bottom-top))
        for i in range(5):
            y=ymin+(ymax-ymin)*i/4; yy=xy(xmin,y)[1]; can.create_line(left,yy,right,yy,fill='#dce5eb'); can.create_text(left-5,yy,text=f'{y:.1f}',anchor='e',fill='#405568')
            x=xmin+(xmax-xmin)*i/4; xx=xy(x,ymin)[0]; can.create_line(xx,top,xx,bottom,fill='#dce5eb'); can.create_text(xx,bottom+10,text=f'{x:.0f}',fill='#405568')
        can.create_rectangle(left,top,right,bottom,outline='#8fa3b3'); can.create_text(4,8,text='Y (mm)',anchor='nw'); can.create_text(right,bottom+27,text='X (mm)',anchor='e')
        for i,(name,seq,k) in enumerate([('GT',sets['AI'],'gt_y_mm')]+[(m,sets[m],'tcp_y_mm') for m in METHODS]):
            segment=[]
            for r in seq:
                if r[k] is None:
                    if len(segment)>1: can.create_line(*[a for p in segment for a in p],fill=COLORS[name],width=2)
                    segment=[]
                else: segment.append(xy(r['tcp_x_mm'],r[k]))
            if len(segment)>1: can.create_line(*[a for p in segment for a in p],fill=COLORS[name],width=2)
            can.create_text(left+80+i*65,10,text=name,fill=COLORS[name],font=('Segoe UI',10,'bold'))
        x,y=xy(row['tcp_x_mm'],row['tcp_y_mm']); can.create_oval(x-5,y-5,x+5,y+5,fill=COLORS[self.method.get()],outline='white',width=1)

    def show_details(self,row=None):
        tr=self.ev.reports.get('train',{}); tm=tr.get('test',{}).get('all',{})
        lines=['AI offline | TEST (báo cáo đã lưu)',f"Epoch: {tr.get('selected_epoch','N/A')}   Threshold: {tr.get('threshold','N/A')}",f"MAE: {fmt(tm.get('MAE_mm'))} mm   Max: {fmt(tm.get('Max_Error_mm'))} mm",f"P95 thị giác: {fmt(tm.get('p95_inference_decode_ms'))} ms",'']
        for name in ('gd6','fresh','loop'):
            r=self.ev.reports.get(name,{}); lines.append(f"{name}: {r.get('status','CHƯA CÓ')} / {r.get('next_gate','')}")
        if row is not None:
            lines+=['',f"Frame {row['frame']} | {row['active_effect']}",f"TCP X/Y: {fmt(row['tcp_x_mm'],2)} / {fmt(row['tcp_y_mm'],2)} mm",f"Sai số bám: {fmt(row['tracking_error_mm'])} mm",f"Camera: {row['camera_accepted']}   FIFO: {row['queue_valid']}",f"Ảnh → lệnh ảo: {fmt(row['image_to_virtual_setpoint_ms'])} ms",f"Chu kỳ tính toán: {fmt(row['compute_cycle_ms'])} ms",'', 'Tổng hợp 3 kịch bản (tính lại từ CSV)']
            for m in METHODS:
                a=self.ev.calculated[m]; lines.append(f"{m}: MAE {fmt(a['MAE_tracking_mm'])} mm | Max {fmt(a['Max_tracking_mm'])} mm | FIFO mất {fmt(a['queue_lost_pct'],2)}% | {fmt(a['compute_fps'],1)} FPS")
        if self.ev.notes: lines+=['','Ghi chú:']+self.ev.notes
        self.details.configure(state='normal'); self.details.delete('1.0','end'); self.details.insert('end','\n'.join(lines)); self.details.configure(state='disabled')

    def draw(self):
        if not self.ev.runs or not getattr(self,'rows',None): return
        row=self.rows[self.frame]; gi=self.frame//3
        self.image(self.camera,self.gif[gi]); self.position.configure(text=f"Frame {self.frame+1}/{len(self.rows)} | thời gian mô phỏng {row['sim_time_s']:.2f} s | camera ghi tại frame {gi*3} (mỗi 3 chu kỳ)")
        if self.replay:
            try: self.image(self.view,self.replay.frame(row))
            except Exception as e: self.close3d(); self.use3d.set(False); self.status.configure(text='Lỗi render 3D phát lại: '+str(e))
        if not self.replay:
            p=self.ev.plans[self.group.get()]; self.text(self.view,f"Cảnh: {p['shape']} / {p['joint']}\nÁnh sáng: {p['light']}\n\nBật ‘Dựng lại 3D MuJoCo’ để xem robot từ log XY.\n\nZ danh định, không phải Z đo.\nKhông điều khiển robot và không chạy lại AI.")
        self.draw_path(row); self.show_details(row)

    def seek(self,value):
        if getattr(self,'rows',None): self.frame=max(0,min(len(self.rows)-1,int(float(value)))); self.draw()

    def tick(self):
        if not self.running:return
        self.job=None
        if self.frame>=len(self.rows)-1: self.stop(); return
        self.slider.set(self.frame+1)
        self.job=self.win.after(round(50/float(self.speed.get()[:-1])),self.tick)

    def toggle(self):
        if not self.ev.runs:return
        if self.running: self.stop()
        else:
            if self.frame>=len(self.rows)-1:self.reset()
            self.running=True; self.tick()

    def stop(self):
        self.running=False
        if self.job is not None: self.win.after_cancel(self.job); self.job=None

    def reset(self):
        self.stop()
        if self.ev.runs:self.slider.set(0); self.frame=0; self.draw()

    def export(self):
        from tkinter import messagebox
        try:
            export(self.ev,self.out); messagebox.showinfo('Đã xuất',str(self.out))
        except Exception as e: messagebox.showerror('Không xuất được',str(e))

    def close(self):
        self.stop(); self.close3d(); self.win.destroy()


def export(ev,out):
    out.mkdir(parents=True,exist_ok=False)
    (out/'summary.json').write_text(json.dumps(ev.summary(),indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    (out/'tong_hop_bang_chung.md').write_text(ev.report(),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=Path('.')); p.add_argument('--training-dir',type=Path,default=Path('ket_qua_ai_sim')); p.add_argument('--gd6-dir',type=Path,default=Path('ket_qua_gd6')); p.add_argument('--fresh-dir',type=Path,default=Path('ket_qua_gd7_fresh')); p.add_argument('--loop-dir',type=Path,default=Path('ket_qua_gd7_gd8')); p.add_argument('--mode',choices=('gui','verify'),default='gui'); p.add_argument('--out',type=Path,default=Path('ket_qua_gd9'))
    a=p.parse_args(); root=a.project.resolve(); ev=Evidence(root,root/a.training_dir,root/a.gd6_dir,root/a.fresh_dir,root/a.loop_dir)
    if a.mode=='verify':
        export(ev,root/a.out); print(json.dumps(ev.summary(),indent=2,ensure_ascii=True)); print('RESULT:',ev.report_status,'OUTPUT:',root/a.out); return 0 if ev.report_status=='PASS' else 1
    import tkinter as tk
    win=tk.Tk(); Dashboard(win,ev,root/a.out); win.mainloop(); return 0

if __name__=='__main__':
    raise SystemExit(main())
