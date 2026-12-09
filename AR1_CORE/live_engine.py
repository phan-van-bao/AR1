"""Wall-clock paced MuJoCo. Coordinates in metres, CSV in mm."""
import os
os.environ.setdefault("LP_NUM_THREADS","2")
if __name__=='__main__':
    from gl_start import prime
    prime()
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from threading import Event
from time import perf_counter as clock, sleep
from mo_phong import (ROOT, W, H, build, CameraGeometry, PLANE, disturb, mujoco, np,
                      Image, datetime, csv, json, sys)
from PIL import ImageDraw
from nhieu_camera import ARC_CASES, LATE_OUTAGE, ArcEffect


PERIOD = 1/30
DEADLINE = .050
OBSERVATION_TIMEOUT = 1.5
RUN_END_X = .050  # camera projection remains inside the 125 mm plate edge


def lateral_at_station(points, x, max_gap=.008):
    """Interpolate Y at a fixed X only within an observed segment."""
    if not len(points):
        return None
    index = np.searchsorted(points[:, 0], x)
    if index < len(points) and abs(points[index, 0]-x) <= 1e-9:
        return float(points[index, 1])
    if index == 0 or index == len(points):
        return None
    segment = points[index-1:index+1]
    if segment[1, 0]-segment[0, 0] >= max_gap:
        return None
    return float(np.interp(x, segment[:, 0], segment[:, 1]))

def centers(mask,pose,focal,rgb=None):
    rows = np.arange(15,H-15,3)
    edges = np.diff(np.pad(mask[rows].astype(np.int8),((0,0),(1,1))),axis=1)
    r,left = np.where(edges==1)
    _,right = np.where(edges==-1)
    ok = (left>5)&(right<W-5)&(right-left>=2)&(right-left<=20)
    ok &= np.bincount(r[ok],minlength=len(rows))[r]==1
    if not ok.any():
        return np.empty((0,2))
    uv = np.column_stack(((left[ok]+right[ok]-1)/2,rows[r[ok]]))
    if rgb is not None:
        # Refine only inside the local dark valley selected by U-Net.
        cols=np.rint(uv[:,0]).astype(int)[:,None]+np.arange(-6,7)
        profile=rgb[uv[:,1].astype(int)[:,None],cols].mean(axis=2)
        shoulder=np.minimum(profile[:,0],profile[:,-1])
        weight=np.maximum(shoulder[:,None]-profile-10,0)
        mass=weight.sum(axis=1)
        refined=(weight*cols).sum(axis=1)/np.maximum(1,mass)
        stable=(mass>30)&(abs(refined-uv[:,0])<3)
        uv[stable,0]=refined[stable]
    camera = CameraGeometry(W,H,focal,focal,pose.cam_xpos[0],pose.cam_xmat[0].reshape(3,3))
    xy = camera.pixel_to_world(uv,PLANE)[:,:2]
    return xy[np.argsort(xy[:,0])]

def classify_joint(rgb):
    """Vote across metal rows in the first raised-tool scan, before the arc."""
    a=rgb[18:-18,:,1].astype(float)
    a=a[np.median(a,axis=1)>95]
    if len(a)<20:return None
    width=(a<.65*np.median(a,axis=1)[:,None]).sum(1)
    edge=(a[:,:-5]-a[:,5:]).max(1)
    votes={'giap-moi':(width>=2)&(width<=6),'chu-v':(width>=7)&(width<=16),
           'han-chong':(width<2)&(edge>28)}
    return next((k for k,v in votes.items() if v.mean()>.65),None)

def joint_profile(rgb,pose,focal,joint):
    """Measure the upper lap edge or the midpoint of the two V shoulders."""
    gray=rgb[...,1].astype(np.float32)
    rows=np.arange(15,H-15)
    a=gray[rows]
    if joint=='han-chong':
        step=a[:,:-1]-a[:,1:]
        # Require metal on both sides. Ignore plate boundaries and isolated sparks.
        c=np.argmax(step[:,6:-6],axis=1)+6
        i=np.arange(len(c))
        l=a[i,c-3]; r=a[i,c+4]
        ok=(l-r>23)&(r>65)&(step[i,c]>13)
        u=c+.5
    else:
        dark=a<(.66*np.median(a,axis=1))[:,None]
        left=dark.argmax(1);right=W-1-dark[:,::-1].argmax(1)
        ok=(left>5)&(right<W-6)&(right-left>=5)&(right-left<=19)
        u=(left+right)*.5
    # Retain locally continuous samples without imposing a straight-line fit.
    pair=ok[1:]&ok[:-1]&(np.abs(np.diff(u))<=2)
    ok &= np.r_[pair,False] | np.r_[False,pair]
    ok[[0,-1]]=False
    if ok.sum()<8:
        return np.empty((0,2))
    uv=np.column_stack((u[ok],rows[ok]))
    cam=CameraGeometry(W,H,focal,focal,pose.cam_xpos[0],pose.cam_xmat[0].reshape(3,3))
    pts=cam.pixel_to_world(uv,PLANE)[:,:2]
    return pts[np.argsort(pts[:,0])]

def detector(method, refine=True, simulated_groove=False, joint='giap-moi'):
    sys.path.insert(0, str(ROOT/'AR1_TRAIN_V5'))
    from inference import load_model, preprocess, clean_prediction, pad_valid, baseline_mask, torch
    from baseline import lap_edge_mask
    folder = ROOT/'AR1_TRAIN_V5/ket_qua/holdout'
    settings = json.loads((folder/'settings_val.json').read_text())
    torch.set_num_threads(1)
    ai_method=method in ('AI','AI_no_refinement','AI_anh_sang','AI_can_chinh')
    if ai_method:
        from so_sanh_nghien_cuu import load
        from trough import enhanced_view, supported_mask
        net,cfg=load('gd4_mix')
        device='cuda' if torch.cuda.is_available() else 'cpu'
        net.to(device)
    elif method=='legacy':
        net, cfg, device = load_model(ROOT/'thich_nghi/best.pt')
    elif method=='B4_mep':
        cfg={'width':W, 'height':H}
    elif method=='B4':
        cfg={'width':160, 'height':120}
    else:
        raise ValueError(f'Unknown detector: {method}')
    if method not in ('B4','B4_mep'):
        net.to(memory_format=torch.channels_last)
    size = cfg['width'], cfg['height']

    def measure(rgb, pose, focal, delayed):
        measure.source=method
        if delayed:
            sleep(.12)
        if np.ptp(rgb)<=12:
            return np.empty((0,2)), False, rgb.copy()
        gray_image = Image.fromarray(rgb).convert('L')
        x,t = preprocess(gray_image, size)
        if ai_method:
            im=(Image.fromarray(np.rint(x*255).astype(np.uint8))
                if method=='AI_can_chinh' else gray_image)
            with torch.inference_mode():
                p=net(torch.from_numpy(x)[None,None].to(device)).sigmoid()[0,0].cpu().numpy()
            mask=supported_mask(im,p>=cfg['threshold'])
            if method=='AI_anh_sang':
                normalized=enhanced_view(Image.fromarray(np.rint(x*255).astype(np.uint8)))
                gray=np.asarray(normalized,dtype='float32')/255
                with torch.inference_mode():
                    p=net(torch.from_numpy(gray)[None,None].to(device)).sigmoid()[0,0].cpu().numpy()
                alternative=supported_mask(normalized,p>=cfg['threshold'])
                fused=np.zeros_like(mask)
                for row,(original,corrected) in enumerate(zip(mask,alternative)):
                    a,b=np.flatnonzero(original),np.flatnonzero(corrected)
                    a=a if len(a) and a[-1]-a[0]+1==len(a) else np.array([])
                    b=b if len(b) and b[-1]-b[0]+1==len(b) else np.array([])
                    if len(a) and len(b):
                        if abs(a.mean()-b.mean())<=3:
                            lo,hi=np.rint((np.array([a[0],a[-1]])+[b[0],b[-1]])/2).astype(int)
                            fused[row,lo:hi+1]=True
                    else:
                        fused[row]=original if len(a) else corrected if len(b) else False
                mask=fused
        elif method=='legacy':
            with torch.inference_mode():
                prob = net(torch.from_numpy(x.copy())[None,None].to(device)).sigmoid()[0,0].cpu().numpy()
            mask = clean_prediction(prob,settings['unet_threshold'],pad_valid(t,size))
        elif method=='B4_mep':
            mask = lap_edge_mask(x)
        else:
            mask = baseline_mask(x, **settings['baseline'])
        a,b = t['pad_x'],t['pad_y']
        crop = mask[b:b+t['resized_height'],a:a+t['resized_width']]
        mask = np.array(Image.fromarray(crop).resize((W,H),Image.Resampling.NEAREST),bool)
        if ai_method and joint=='giap-moi':
            # A transverse slot darkens both shoulders across most of a row.
            # Exclude only narrow interior bands bounded by bright metal.
            level=rgb[:,W//5:4*W//5:4,1].mean(axis=1)
            dark=level < .65*level.max()
            transitions=np.diff(np.r_[0,dark,0])
            for lo,hi in zip(np.flatnonzero(transitions==1),np.flatnonzero(transitions==-1)):
                if 0<lo and hi<H and 2<=hi-lo<=8:
                    mask[lo-1:hi+1]=False
        points = centers(mask,pose,focal,rgb if ai_method and refine else None)
        # Split jumps caused by false positives at the plate edge.
        chains = np.split(points,np.where(abs(np.diff(points[:,1]))>=.006)[0]+1)
        chains.sort(key=len,reverse=True)
        points = chains[0]
        unique = len(chains)==1 or len(points)>2*len(chains[1])
        valid = unique and len(points)>=5
        if method=='AI' and joint!='giap-moi':
            profile=joint_profile(rgb,pose,focal,joint)
            if len(profile)>=8:
                measure.source='profile_only'
                if valid:
                    nearby=np.abs(points[:,1]-np.interp(points[:,0],profile[:,0],profile[:,1]))<.003
                    if nearby.sum()>=5:
                        measure.source='unet_guided_profile'
                        # Select the measured continuous edge supported by the network.
                        # Keep its observed ends even if the network misses the plate rim.
                        steps=np.abs(np.diff(profile,axis=0))
                        segments=np.split(profile,np.flatnonzero((steps[:,0]>.003)|(steps[:,1]>.003))+1)
                        anchors=points[nearby,0]
                        profile=max(segments,key=lambda p: (np.count_nonzero(
                            (anchors>=p[0,0]-.001)&(anchors<=p[-1,0]+.001)),len(p)))
                points=profile
                valid=len(points)>=8
        if simulated_groove and ai_method:
            gray=rgb.mean(axis=2)
            background=np.percentile(gray,75,axis=1,keepdims=True)
            dark_mask=(gray<background-32)&(background>95)
            dark_points=centers(dark_mask,pose,focal)
            if len(dark_points)>=8 and np.count_nonzero(abs(np.diff(dark_points[:,1]))>.009)==0:
                if valid:
                    within=(points[:,0]>=dark_points[0,0])&(points[:,0]<=dark_points[-1,0])
                    delta=points[within,1]-np.interp(points[within,0],dark_points[:,0],dark_points[:,1])
                    corroborated=len(delta)>=5 and np.median(abs(delta))<.003
                else:
                    corroborated=True
                if corroborated and (not valid or len(dark_points)>len(points)):
                    points,valid,mask=dark_points,True,dark_mask
                    measure.source='dark_groove'
        return points, valid, rgb.copy()
    return measure


class Session:
    def __init__(self, full_course=False):
        self.full_course = full_course
        # Keep 1 mm inside each edge for two-sided interpolation from camera samples.
        self.start_x = -.124 if full_course else -.055
        self.end_x = .124 if full_course else RUN_END_X
        self.pause, self.stop = Event(), Event()
        self.angle = (105,-26,.48)
        self.frame = self.result = self.error = self.folder = None
        self.speed_mm_s = 15
        self.reverse=self.crossing=self.auto_joint=False
        self.warp_mm=0.
        self.shift_at_40 = False
        self.blackout_at_40 = False
        self.request_shift = Event()
        self.request_blackout = Event()

    def run(self, shape='song', method='AI', case='sach', path=None, control='closed', seed=None, joint='giap-moi'):
        try:
            from gl_start import prime
            prime()
            self.loop(shape,method,case,path,control,seed,joint)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.error = str(e) or type(e).__name__

    def loop(self,shape,method,case,path,control,seed=None,joint='giap-moi'):
        if control not in ('closed','open'):
            raise ValueError('control must be closed or open')
        sign=-1 if self.reverse else 1
        if self.full_course and self.reverse:
            # The mirrored view clips the first few millimetres at the rail edge.
            self.start_x=-.120
        m,xref,yref = build(shape,seed=seed,path=path,joint=joint,reverse=self.reverse,
                             warp_mm=self.warp_mm,crossing=self.crossing)
        if self.reverse:
            xref,yref=-xref[::-1],yref[::-1]
        heights={}
        z_log=[]
        z_ready=False
        z_cmd=.228
        def height_command(x,previous):
            # Reject isolated slot-wall depth returns using neighboring metal.
            k=round(x*1000)
            values=sorted(heights[i] for i in range(k-6,k+7) if i in heights)
            if len(values)<3:
                return previous
            return .228-(values[len(values)//2]-PLANE)
        self.detected_joint=None
        speed = self.speed_mm_s / 1000
        if not .005 <= speed <= .025:
            raise ValueError('Speed must be between 5 and 25 mm/s')
        plates = [m.geom('plate_'+side).id for side in (('left','right','left_far','right_far') if self.crossing else ('left','right'))] if joint=='giap-moi' else []
        shift_time = None
        blackout_until = -1.
        corrections = []
        pending_shift = None
        original_y = yref.copy()
        m.vis.quality.offsamples = 0
        arc_geom = m.geom('arc_visual').id
        m.geom_rgba[arc_geom] = (1., .52, .12, 0.)
        d = mujoco.MjData(m)
        # During the look-ahead scan the TCP is parked above the plate.
        # The 70 mm sensor offset means the first images are ahead of the torch.
        # Reserve camera overlap before the first seam sample in both directions.
        scan_start = .165 if self.full_course and self.reverse else .195 if self.full_course else .125
        d.qpos[:] = [.2-sign*scan_start,.15,.195]
        d.ctrl[:] = d.qpos
        mujoco.mj_forward(m,d)
        cam,tcp = m.camera('seam_camera').id,m.site('torch_tcp').id
        delta=d.cam_xpos[cam]-d.site_xpos[tcp]
        if not np.allclose(delta[:2],[sign*.070,0],atol=1e-6):
            raise RuntimeError(f'Camera/TCP mount drift: {delta[:2]*1000} mm')
        focal = H/(2*np.tan(np.radians(m.cam_fovy[cam])/2))
        if case in ARC_CASES:
            geometry = CameraGeometry(W,H,focal,focal,d.cam_xpos[cam],
                                      d.cam_xmat[cam].reshape(3,3))
            # Both are fixed to the same body across all three translation axes.
            source_uv = geometry.world_to_pixel(d.site_xpos[tcp])
            if self.reverse: source_uv=(source_uv[0],H-1-source_uv[1])
            arc_effect = ArcEffect(W,H,source_uv,filtered=case=='ho-quang-loc')
        view = mujoco.MjvCamera()
        simulated_groove = (shape=='photo' and path is not None
                            and (Path(path).parent/'nguon_duong.txt').is_file())
        history = {}
        sources = {}
        xs = np.array([])
        ys = np.array([])
        cached_mode = False
        trace = []
        images,track,observations,detections = [],[],[],[]
        timing_samples=[]
        snapshots={}
        first_commands = {}
        decision_by_capture = {}
        good = missed = captures = renders = fresh_frames = 0
        source_counts={}
        last_source=None
        last_ms = 0
        reason = 'STOP'
        state = 'Tìm khe'
        last_target = float('nan')
        last_delta = 0.0
        last_fresh_stamp = None
        latest_decision = 'Chưa có ảnh'
        last_detection_error = None
        overlay_points = None
        arc_captures = []
        arc_active = False
        outage_start_x = None
        dropouts = []
        recovering = None
        buffer_steps = 0
        thread_changes = []
        warm_costs = {}
        recent_costs = []
        tried_threads = set()
        def warm_worker(panel, pose):
            import torch
            # Benchmark the actual detector on the initial camera frame before
            # starting the clock. Keep the selected budget on the worker.
            candidates = [1]
            if method.startswith('AI') and not torch.cuda.is_available():
                candidates += [n for n in (2, 4) if n <= (os.cpu_count() or 1)]
            costs = {}
            for threads in candidates:
                torch.set_num_threads(threads)
                measure(panel, pose, focal, False)
                samples = []
                for _ in range(8):
                    start = clock()
                    measure(panel, pose, focal, False)
                    samples.append(clock() - start)
                costs[threads] = float(np.percentile(samples, 75))
            chosen = min(costs, key=costs.get)
            warm_costs.update(costs)
            tried_threads.add(chosen)
            torch.set_num_threads(chosen)
            return chosen

        with mujoco.Renderer(m,H,W) as camera, mujoco.Renderer(m,288,384) as overview, ThreadPoolExecutor(1) as pool:
            # Initialize Windows OpenGL contexts before loading the CPU inference runtime.

            last_depth_x=None
            def grab():
                nonlocal last_depth_x
                camera.update_scene(d,camera=cam)
                pose = SimpleNamespace(cam_xpos=d.cam_xpos[[cam]].copy(),cam_xmat=d.cam_xmat[[cam]].copy())
                rgb=camera.render().copy()
                # Work in distance along the pass, while the physical slide moves in world X.
                if self.reverse:
                    pose.cam_xpos[0,0]*=-1
                    rgb=rgb[::-1].copy()
                if self.warp_mm and (last_depth_x is None or abs(pose.cam_xpos[0,0]-last_depth_x)>=.004):
                    last_depth_x=pose.cam_xpos[0,0]
                    camera.enable_depth_rendering()
                    try:
                        depth=camera.render().copy()
                    finally:
                        camera.disable_depth_rendering()
                    if self.reverse: depth=depth[::-1]
                    # Upper metal surface across the field, excluding the groove floor.
                    for row in range(18,H-18,4):
                        zrow=pose.cam_xpos[0,2]-depth[row,20:-20]
                        metal=zrow[abs(zrow-PLANE)<.0018]
                        if len(metal)>=30:
                            h=float(np.median(metal))
                            sx=pose.cam_xpos[0,0]+((H-1)/2-row)*(pose.cam_xpos[0,2]-h)/focal
                            heights[round(sx*1000)]=h
                return rgb,pose

            def timed_measure(rgb,pose,focal,delayed):
                nonlocal worker_threads
                started=clock()
                result=measure(rgb,pose,focal,delayed)
                if not delayed and len(warm_costs)>1 and contrast:
                    recent_costs.append(clock()-started)
                    if len(recent_costs)>=32:
                        # Re-evaluate under rendering load in either direction.
                        # A pair of scheduling spikes must not pin us to one core.
                        cost=float(np.percentile(recent_costs,90))
                        recent_costs.clear()
                        warm_costs[worker_threads]=cost
                        choices=set(warm_costs)-tried_threads
                        if cost > DEADLINE*.78 and choices:
                            chosen=min(choices,key=warm_costs.get)
                        else:
                            chosen=min(tried_threads,key=warm_costs.get)
                            if cost <= DEADLINE*.78 or warm_costs[chosen] >= .85*cost:
                                chosen=worker_threads
                        if chosen==worker_threads:
                            return result,started,clock()
                        import torch
                        worker_threads=chosen
                        tried_threads.add(chosen)
                        torch.set_num_threads(worker_threads)
                        thread_changes.append((clock()-begin, worker_threads))
                return result,started,clock()

            panel,pose = grab()
            if self.auto_joint:
                self.detected_joint=classify_joint(panel)
                if not self.detected_joint:
                    raise ValueError('Joint ambiguous: select the joint manually')
            measure = detector(method,refine=method!='AI_no_refinement',simulated_groove=simulated_groove,
                               joint=self.detected_joint or joint)
            worker_threads = pool.submit(warm_worker,panel,pose).result()
            overview.update_scene(d)
            overview.render()
            for _ in range(12):
                if self.stop.is_set(): break
                rgb,pose=grab()
                warm=pool.submit(measure,rgb,pose,focal,False)
                overview.render()
                warm.result()
            future = None
            begin = next_capture = next_view = last_good = clock()
            view_cost=.006
            inference_cost = .015
            while not self.stop.is_set():
                if self.pause.is_set():
                    pause_start = clock()
                    while self.pause.is_set() and not self.stop.wait(.02):
                        pass
                    paused = clock()-pause_start
                    begin += paused
                    last_good += paused
                    if last_fresh_stamp is not None:
                        last_fresh_stamp += paused
                    next_capture = next_view = clock()
                    pending_shift=None
                    if future:
                        future.cancel()
                    future = None
                    good = 0
                    state = 'Tìm lại'
                    d.ctrl[:2] = d.qpos[:2]
                    continue
                now = clock()
                decision = None
                if future and future.done():
                    (pts,valid,panel),inference_start,inference_end = future.result()
                    inference_cost = .85*inference_cost + .15*(inference_end-inference_start)
                    future = None
                    # Reference geometry is used for display and scoring only.
                    # The measured points are still the sole controller input.
                    ref_x=float(np.clip(pose.cam_xpos[0,0],xref[0],xref[-1]))
                    ref_y=float(np.interp(ref_x,xref,yref))
                    station_y = lateral_at_station(pts, ref_x) if valid else None
                    measured = (ref_x, station_y) if station_y is not None else None
                    last_detection_error = abs(station_y-ref_y)*1000 if measured is not None else None
                    decision = 'Mất tâm'
                    tail = bool(len(xs)) and (
                        (pose.cam_xpos[0,0]>=self.end_x and xs[-1]>self.end_x)
                        if self.full_course else ((sign*d.site_xpos[tcp,0])>.010 and xs[-1]>.065)
                    )
                    if not valid or tail:
                        pending_shift=None
                    if clock()-stamp >= DEADLINE:
                        pending_shift=None
                        decision = 'Ảnh trễ'
                    elif tail and contrast:
                        decision = "Đoạn đã quét"
                    elif valid and len(xs)>4 and np.count_nonzero((pts[:,0]>=xs[0])&(pts[:,0]<=xs[-1]))>=3 and np.median(np.abs(
                        pts[(pts[:,0]>=xs[0])&(pts[:,0]<=xs[-1]),1]-
                        np.interp(pts[(pts[:,0]>=xs[0])&(pts[:,0]<=xs[-1]),0],xs,ys)))>.004:
                        pending_shift=None
                        decision = 'Nhảy tâm'
                    elif valid:
                        previous = history
                        old_sources=sources
                        correction = 0.
                        if plates and len(xs)>4:
                            overlap_pts=pts[(pts[:,0]>=xs[0]) & (pts[:,0]<=xs[-1])]
                            if len(overlap_pts)>=10:
                                residual=overlap_pts[:,1]-np.interp(overlap_pts[:,0],xs,ys)
                                delta_y=float(np.median(residual))
                                if (.0015<abs(delta_y)<.004 and
                                        np.median(abs(residual-delta_y))<.00045):
                                    correction=delta_y
                        if correction and (pending_shift is None or abs(correction-pending_shift)>.0006):
                            pending_shift=correction
                            valid=False
                        else:
                            pending_shift=None
                    if not contrast:
                        pending_shift=None
                    if valid and decision=='Mất tâm':
                        new_points = {round(x,4): y for x,y in pts}
                        # The X axis advances monotonically. Retain a margin behind
                        # the torch for overlap checks and interpolation.
                        cutoff = (sign*d.site_xpos[tcp,0]) - .012
                        history = {k:v+correction for k,v in previous.items() if k >= cutoff}
                        sources = {k:old_sources[k] for k in history}
                        sources.update(dict.fromkeys(new_points, stamp-begin))
                        history.update(new_points)
                        xs = np.array(sorted(history))
                        ys = np.array([history[x] for x in xs])
                        decision = 'Hợp lệ'
                    latest_decision = decision
                    previous_last_good, previous_cached_mode = last_good, cached_mode
                    if decision in ('Hợp lệ','Đoạn đã quét'):
                        last_good = stamp
                        cached_mode = decision=='Đoạn đã quét'
                        good += 1
                        state = 'Tìm khe'
                    else:
                        good = 0
                        state = decision
                if now-last_good > .2:
                    good = 0
                    state = 'Mất tâm'
                n = min(20,max(0,int((now-begin-d.time)/m.opt.timestep)))
                dt = n*m.opt.timestep
                last_delta = 0.0
                keys=[]
                if sign*d.site_xpos[tcp,0]>=self.start_x and abs(d.site_xpos[tcp,2]-(.4-z_cmd))<.00015:
                    z_ready=True
                buffered_target=max(self.start_x,min(self.end_x,sign*(d.ctrl[0]-.2)+speed*dt))
                buffered_index=np.searchsorted(xs,buffered_target)
                use_buffer=(good<2 and control=='closed'
                            and (sign*d.site_xpos[tcp,0])>=self.start_x
                            and z_ready and now-last_good<=OBSERVATION_TIMEOUT
                            and 0<buffered_index<len(xs)
                            and xs[buffered_index]-xs[buffered_index-1]<.008)
                if control=='open':
                    x = min(self.end_x,sign*(d.ctrl[0]-.2)+speed*dt)
                    if (sign*d.site_xpos[tcp,0])>=self.start_x and not z_ready:
                        x = min(x,self.start_x+.0001)
                    d.ctrl[0] = .2+sign*x
                    if self.warp_mm and heights:
                        z_cmd=height_command(x,z_cmd)
                    d.ctrl[2] = z_cmd if (sign*d.site_xpos[tcp,0])>=self.start_x else .195
                    state = 'Quỹ đạo danh nghĩa'
                elif good >= 2 or use_buffer:
                    x = min(self.end_x,sign*(d.ctrl[0]-.2)+speed*dt)
                    if self.full_course and not z_ready:
                        x = min(x,self.start_x+.0001)
                    target = max(x,self.start_x)
                    j = np.searchsorted(xs,target,side='right')
                    if j==len(xs) and j>1 and xs[-1]==target:
                        j-=1
                    if not (0<j<len(xs) and xs[j]-xs[j-1]<.008):
                        reason = 'GAP'
                        break
                    y = np.interp(target,xs,ys)
                    near = ys[abs(xs-target)<.0006]
                    if len(near)>=3:
                        y = np.median(near)
                    keys=xs[abs(xs-target)<.0006] if len(near)>=3 else xs[j-1:j+1]
                    last_target = float(y)
                    large_offset = abs(y-d.site_xpos[tcp,1])>.025
                    # Center a displaced workpiece while the torch is raised.
                    # Keep the 25 mm abort threshold during active tracking.
                    aligning = (large_offset and control=='closed' and good>=2
                                and not z_ready
                                and (sign*d.site_xpos[tcp,0])<self.start_x and abs(y)<=.095)
                    if large_offset and not aligning:
                        reason = 'OFFSET'
                        break
                    d.ctrl[0] = d.qpos[0] if aligning else .2+sign*x
                    if self.warp_mm and heights:
                        z_cmd=height_command(x,z_cmd)
                    d.ctrl[2] = z_cmd if (sign*d.site_xpos[tcp,0])>=self.start_x else .195
                    if control=='closed':
                        last_delta = float(np.clip(.15+y-d.ctrl[1],-.03*dt,.03*dt))
                        d.ctrl[1] += last_delta
                    state = ('Căn ngang trước khi bám' if aligning else
                             'Quét trước · mỏ nâng' if (sign*d.site_xpos[tcp,0])<self.start_x else
                             'Đang hạ mỏ' if not z_ready else
                             'Đang bám' if control=='closed' else 'Không hiệu chỉnh Y')
                    if use_buffer:
                        if n:
                            buffer_steps += 1
                        state='Bám đoạn đã quét'
                else:
                    d.ctrl[:2] = d.qpos[:2]
                    last_target = float('nan')
                if decision:
                    last_ms = (clock()-stamp)*1000
                    timing_samples.append(((submitted-stamp)*1000,
                                           (inference_start-submitted)*1000,
                                           (inference_end-inference_start)*1000,
                                           last_ms-(inference_end-stamp)*1000))
                    if last_ms>=DEADLINE*1000 and decision in ('Hợp lệ','Đoạn đã quét'):
                        if decision=='Hợp lệ':
                            sources=old_sources
                            history=previous
                            xs=np.array(sorted(history))
                            ys=np.array([history[k] for k in xs])
                        good=0
                        last_good, cached_mode = previous_last_good, previous_cached_mode
                        state=decision='Ảnh trễ'
                        keys=[]
                        last_target=float('nan')
                        last_delta=0.0
                        if control=='closed':
                            d.ctrl[2]=d.qpos[2]
                            d.ctrl[:2]=d.qpos[:2]
                    if decision=='Hợp lệ':
                        if correction:
                            corrections.append(dict(capture_s=stamp-begin,shift_mm=correction*1000,
                                                    first_tcp_index=len(track)))
                        fresh_frames += 1
                        source_counts[measure.source]=source_counts.get(measure.source,0)+1
                        last_source=measure.source
                        last_fresh_stamp=stamp
                        for px,py in pts:
                            observations.append((stamp-begin,last_ms/1000,float(px)*1000,float(py)*1000))
                    accepted = decision=='Hợp lệ'
                    if not contrast:
                        if recovering is None:
                            recovering = dict(start_s=stamp-begin, blank_frames=0,
                                              signal_return_s=None, recovery_ms=None)
                            dropouts.append(recovering)
                        recovering['blank_frames'] += 1
                        recovering['signal_return_s'] = None
                    elif recovering is not None:
                        if recovering['signal_return_s'] is None:
                            recovering['signal_return_s'] = stamp-begin
                        if accepted and good >= 2:
                            recovering['recovery_ms'] = (clock()-begin-recovering['signal_return_s'])*1000
                            recovering = None
                    overlay_points=(pose.cam_xpos[0].copy(),pose.cam_xmat[0].copy(),(ref_x,ref_y),
                                    measured if accepted else None,pts if accepted else None)
                    latest_decision=decision
                    images.append((stamp-begin,decision,last_ms,bool(valid)))
                    decision_by_capture[stamp-begin] = last_ms
                    detections.append((stamp-begin,ref_x*1000,ref_y*1000,
                                       float(measured[0])*1000 if measured is not None else '',
                                       float(measured[1])*1000 if measured is not None else '',
                                       last_detection_error if measured is not None else '',decision))
                if n:
                    if last_delta and len(keys):
                        command_s = clock()-begin
                        for capture_s in {sources[k] for k in keys}:
                            if capture_s not in first_commands:
                                decision_ms = decision_by_capture[capture_s]
                                latency_ms = (command_s-capture_s)*1000
                                first_commands[capture_s] = (
                                    capture_s, command_s, decision_ms, latency_ms-decision_ms,
                                    latency_ms, target*1000, last_target*1000,
                                    (last_target-d.site_xpos[tcp,1])*1000,
                                    (d.ctrl[1]-.15)*1000, last_delta*1000,
                                )
                    mujoco.mj_step(m,d,nstep=n)
                    # The control loop reads current poses here. mj_step already
                    # computes dynamics, so refresh only the position-dependent state.
                    mujoco.mj_fwdPosition(m,d)
                    x,y,z = d.site_xpos[tcp]
                    x*=sign
                    if self.warp_mm and z_ready and self.start_x<=x<=self.end_x:
                        # Ground truth is used only to score tool clearance.
                        surface=PLANE+.001*self.warp_mm*np.sin(np.pi*sign*x/.125)*np.cos(.4*np.pi*sign*x/.125)
                        z_log.append((d.time,x*sign*1000,z*1000,(.4-z_cmd)*1000,(z-surface-.002)*1000))
                    ref = np.interp(x,xref,yref)
                    age_ms=(clock()-last_fresh_stamp)*1000 if last_fresh_stamp is not None else float('nan')
                    track.append((d.time,x*1000,y*1000,ref*1000,abs(y-ref)*1000,state,
                                  last_target*1000,(d.ctrl[1]-.15)*1000,last_delta*1000,
                                  age_ms,latest_decision,target*1000 if len(keys) else "",
                                  "|".join(f"{k*1000:.1f}@{sources[k]}" for k in keys)))
                if now>=next_capture and future is None:
                    skip = int((now-next_capture)/PERIOD)
                    # Capture as soon as the worker is free. Drop elapsed slots without
                    # queuing old images or waiting an extra full camera interval.
                    next_capture += (1+skip)*PERIOD
                    missed += skip
                    tcp_xyz = d.site_xpos[tcp].copy()
                    tcp_xyz[0]*=sign
                    arc_active = (case in ARC_CASES and self.start_x <= tcp_xyz[0] < self.end_x
                                  and z_ready and sign*d.qvel[0] > .001)
                    arc_frame = int(d.time*30)
                    if arc_active:
                        flicker = .55 + .45*(.5 + .5*np.sin(arc_frame*.73))**2
                        m.geom_rgba[arc_geom] = (1., .52, .12, float(flicker))
                    else:
                        m.geom_rgba[arc_geom, 3] = 0.
                    stamp = clock()
                    if self.request_blackout.is_set():
                        self.request_blackout.clear()
                        blackout_until=d.time+.5
                    progress_x=(tcp_xyz[0]-self.start_x)/(self.end_x-self.start_x)
                    if self.blackout_at_40 and blackout_until < 0 and progress_x>=.4:
                        blackout_until=d.time+.5
                    if (plates and shift_time is None and .05<=progress_x<=.55 and
                            (self.request_shift.is_set() or (self.shift_at_40 and progress_x>=.4))):
                        shift_time=d.time
                        m.geom_pos[plates,1]+=.003
                        d.geom_xpos[plates,1]+=.003
                        yref=original_y+.003
                        for deposited_point,_,_ in trace:
                            deposited_point[1]+=.003
                    rgb,pose = grab()
                    index = int(d.time*10)-50
                    sustained_outage = ((case=='loa-keo-dai' and index>=22) or
                                        (case==LATE_OUTAGE and tcp_xyz[0]>=self.end_x-.040))
                    if sustained_outage:
                        if outage_start_x is None:
                            outage_start_x = float(tcp_xyz[0])
                        rgb.fill(255)
                    elif arc_active:
                        rgb = arc_effect.apply(rgb, arc_frame)
                        near_white = (rgb[...,0]>=250) & (rgb[...,1]>=250) & (rgb[...,2]>=250)
                        clipped = 100*float(near_white.mean())
                        arc_captures.append((stamp-begin,d.time,arc_frame,*source_uv,clipped))
                    else:
                        rgb = disturb(rgb,case,index)
                    if d.time<blackout_until:
                        rgb.fill(0)
                    contrast = np.ptp(rgb)>12
                    submitted=clock()
                    future = pool.submit(timed_measure,rgb,pose,focal,case=='tre' and 22<=index<30)
                    captures += 1
                render_start=clock()
                camera_slack = future is None and next_capture-render_start>=view_cost+.002
                # Start an overview alongside inference only when the render is
                # short enough to finish before the next camera slot.
                overlap = (future is not None and not future.done()
                           and render_start-submitted < .002
                           and view_cost < PERIOD*.45)
                if render_start>=next_view and (camera_slack or overlap or render_start>=next_view+.12):
                    # Prefer camera slack, but continue updating the operator display
                    # when fresh images occupy every camera interval.
                    # Keep model display responsive while reserving CPU for fresh camera frames.
                    # Reserve CPU for vision as the machine load changes.
                    if inference_cost > .025:
                        view_period = .125
                    elif inference_cost > .016 or view_cost >= .010:
                        view_period = .065
                    else:
                        view_period = PERIOD*.95
                    next_view = render_start + view_period
                    view.azimuth,view.elevation,view.distance = self.angle
                    view.lookat[:] = [0,0,.23 if view.distance<.75 else .34]
                    overview.update_scene(d,camera=view)
                    if state in ('Đang bám','Bám đoạn đã quét'):
                        if cached_mode: state='Bám đoạn đã quét'
                        point = d.site_xpos[tcp].copy()
                        point[2] = .1704+(.228-z_cmd)
                        if not trace or sign*(point[0]-trace[-1][0][0])>.001:
                            trace.append((point,d.time,arc_active))
                    sc = overview.scene
                    if arc_active:
                        # Draw a luminous core and translucent blue halo at the TCP.
                        for radius,rgba in ((.0035,(1.,.98,.88,1.)),(.007,(.36,.78,1.,.42)),
                                            (.012,(.20,.48,1.,.16))):
                            if sc.ngeom>=sc.maxgeom: break
                            glow=sc.geoms[sc.ngeom]
                            mujoco.mjv_initGeom(glow,mujoco.mjtGeom.mjGEOM_SPHERE,
                                               np.full(3,radius*flicker),d.site_xpos[tcp].copy(),
                                               np.eye(3).ravel(),np.asarray(rgba,np.float32))
                            glow.emission=1.
                            sc.ngeom+=1
                        # Sparks belong to the spectator view only. The sensor
                        # receives its own optical disturbance from ArcEffect.
                        for i in range(10):
                            if sc.ngeom>=sc.maxgeom: break
                            age=(d.time+i*.017) % .17
                            angle=i*2.4
                            spark=d.site_xpos[tcp].copy()
                            spark += [age*.12*np.cos(angle),age*.12*np.sin(angle),
                                      age*(.32-1.9*age)]
                            mujoco.mjv_initGeom(sc.geoms[sc.ngeom],mujoco.mjtGeom.mjGEOM_SPHERE,
                                               np.full(3,.00065),spark,np.eye(3).ravel(),
                                               np.array([1,.78,.26,1-age/.17],np.float32))
                            sc.ngeom+=1
                    for point, deposited, welded in trace:
                        if sc.ngeom>=sc.maxgeom:
                            break
                        heat=max(0.,1-(d.time-deposited)/1.2)
                        color=(.46+.54*heat,.46-.12*heat,.49-.45*heat,1) if welded else (1,.36,.04,1)
                        mujoco.mjv_initGeom(sc.geoms[sc.ngeom],mujoco.mjtGeom.mjGEOM_SPHERE,
                                           np.full(3,.0014 if welded else .001),point,np.eye(3).ravel(),
                                           np.array(color,np.float32))
                        sc.ngeom+=1
                    # Two projected markers make the fixed look-ahead visible.
                    # They do not feed ground truth into the controller.
                    for point,color in ((d.site_xpos[tcp],[1,.35,.04,1]),
                                        (d.cam_xpos[cam],[.02,.95,.8,1])):
                        if arc_active and color[0]==1:
                            continue
                        if sc.ngeom>=sc.maxgeom:break
                        p=point.copy();p[2]=PLANE+.001
                        mujoco.mjv_initGeom(sc.geoms[sc.ngeom],mujoco.mjtGeom.mjGEOM_SPHERE,
                                           np.full(3,.003),p,np.eye(3).ravel(),
                                           np.asarray(color,np.float32))
                        sc.ngeom+=1
                    scene = overview.render().copy()
                    elapsed = clock()-begin
                    shown_panel=panel
                    if overlay_points is not None:
                        cam_pos,cam_rot,gt,estimate,accepted_points=overlay_points
                        geom=CameraGeometry(W,H,focal,focal,cam_pos,cam_rot.reshape(3,3))
                        display=Image.fromarray(panel)
                        pen=ImageDraw.Draw(display)
                        if accepted_points is not None:
                            xyz=np.column_stack((accepted_points,np.full(len(accepted_points),PLANE)))
                            for u,v in geom.world_to_pixel(xyz):
                                pen.ellipse((u-1,v-1,u+1,v+1),fill='#26dcac')
                        for point,color in ((gt,'#ffcc44'),(estimate,'#ff5353')):
                            if point is None:continue
                            u,v=geom.world_to_pixel([point[0],point[1],PLANE])
                            if 0<=u<W and 0<=v<H:
                                pen.ellipse((u-4,v-4,u+4,v+4),outline=color,width=2)
                        shown_panel=np.asarray(display)
                    self.frame = (scene,shown_panel,state,captures/elapsed,last_ms,d.time/elapsed,
                                  d.site_xpos[tcp].copy()*1000,elapsed,
                                  dict(target_y_mm=last_target*1000,tcp_y_mm=d.site_xpos[tcp,1]*1000,
                                       reference_y_mm=float(np.interp((sign*d.site_xpos[tcp,0]),xref,yref)*1000),
                                       command_y_mm=(d.ctrl[1]-.15)*1000,delta_command_mm=last_delta*1000,
                                       observation=latest_decision,age_ms=(clock()-last_fresh_stamp)*1000 if last_fresh_stamp else None,
                                       detection_error_mm=last_detection_error,control=control,last_source=last_source,
                                       buffering=use_buffer, recovering=recovering is not None,
                                       arc_active=arc_active,fresh_hz=fresh_frames/elapsed))
                    progress = ((sign*d.site_xpos[tcp,0])-self.start_x)/(self.end_x-self.start_x)
                    stage = ('quet_truoc' if progress<0 else 'bat_dau' if progress<.20 else
                             'dang_bam' if progress<.80 else 'gan_ket_thuc')
                    if stage not in snapshots:
                        snapshots[stage]=(scene.copy(),shown_panel.copy())
                    renders += 1
                    view_cost=max(.003,.8*view_cost+.2*(clock()-render_start))
                if (sign*d.site_xpos[tcp,0])>=self.end_x-(.0002 if self.full_course else .001):
                    reason='END'
                    break
                lost_observation = control=='closed' and now-last_good>(OBSERVATION_TIMEOUT if history else 6.0)
                if lost_observation or now-begin>max(45 if self.full_course else 35,.33/speed+10):
                    reason='TIMEOUT'
                    break
                sleep(.001)
            elapsed = clock()-begin
        folder = ROOT/'ket_qua_live'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        folder.mkdir(parents=True)
        self.folder = folder
        for name,head,rows in [('camera',['capture_s','decision','decision_ms','center_found'],images),
                               ('vision_points',['capture_s','processing_s','measured_x_mm','measured_y_mm'],observations),
                               ('detection_frames',['capture_s','ground_truth_x_mm','ground_truth_y_mm','predicted_x_mm',
                                                    'predicted_y_mm','detection_error_mm','decision'],detections),
                               ('tcp',['sim_s','x_mm','y_mm','ref_y_mm','error_mm','state','vision_target_y_mm',
                                       'command_y_mm','delta_command_mm','fresh_image_age_ms','last_camera_decision','target_x_mm','x_mm_at_capture_s'],track)]:
            with (folder/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
                writer=csv.writer(f)
                writer.writerow(head)
                writer.writerows(rows)
        with (folder/'first_y_commands.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['capture_s','first_y_command_s','image_to_decision_ms','decision_to_first_y_command_ms',
                             'capture_to_first_y_command_ms','target_x_mm','target_y_mm','lateral_error_mm',
                             'command_y_mm','delta_command_mm'])
            writer.writerows(first_commands.values())
        command_latencies = [row[4] for row in first_commands.values()]
        if arc_captures:
            with (folder/'arc_camera.csv').open('w',encoding='utf-8-sig',newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['capture_s','sim_s','effect_frame','arc_u_px',
                                 'arc_v_px','clipped_pct'])
                writer.writerows(arc_captures)
        errors = [r[4] for r in track if r[1]>=self.start_x*1000]
        self.result = dict(reason=reason,shape=shape,joint=joint,method=method,case=case,control=control,seed=seed,wall_s=elapsed,
                           sim_s=d.time,rtf=d.time/elapsed,camera_hz=captures/elapsed,
                           render_hz=renders/elapsed,missed=missed,processed=len(images),
                           rejected=sum(r[1] in ('Mất tâm','Ảnh trễ','Nhảy tâm') for r in images),cached=sum(r[1]=='Đoạn đã quét' for r in images),
                           no_center_pct=100*sum(not r[3] for r in images)/len(images) if images else None,
                           p95_ms=float(np.percentile([r[2] for r in images],95)) if images else None,
                           mae_mm=float(np.mean(errors)) if errors else None,
                           max_mm=max(errors,default=None))
        if outage_start_x is not None:
            self.result['outage_start_x_mm'] = outage_start_x*1000
            self.result['outage_travel_mm'] = (float((sign*d.site_xpos[tcp,0]))-outage_start_x)*1000
        self.result['simulated_dark_groove_support'] = simulated_groove and method in (
            'AI','AI_no_refinement','AI_anh_sang','AI_can_chinh')
        engaged_samples = [r for r in track if r[5] in ('Đang bám','Bám đoạn đã quét')]
        engaged = [r[1] for r in engaged_samples]
        coverage_mm = max(engaged)-min(engaged) if engaged else 0.
        seam_mm = float((xref[-1]-xref[0])*1000)
        seam_start_mm,seam_end_mm = float(xref[0]*1000),float(xref[-1]*1000)
        planned_start_mm,planned_end_mm = self.start_x*1000,self.end_x*1000
        first = engaged_samples[0] if engaged_samples else None
        last = engaged_samples[-1] if engaged_samples else None
        self.result.update(full_course=self.full_course, seam_x_span_mm=seam_mm,
                           seam_start_x_mm=seam_start_mm,seam_end_x_mm=seam_end_mm,
                           planned_start_x_mm=planned_start_mm,
                           planned_end_x_mm=planned_end_mm,
                           planned_x_span_mm=(self.end_x-self.start_x)*1000,
                           start_offset_from_plan_mm=first[1]-planned_start_mm if first else None,
                           end_offset_from_plan_mm=planned_end_mm-last[1] if last else None,
                           seam_start_untracked_mm=max(0.,first[1]-seam_start_mm) if first else None,
                           seam_end_untracked_mm=max(0.,seam_end_mm-last[1]) if last else None,
                           start_lateral_error_mm=first[4] if first else None,
                           end_lateral_error_mm=last[4] if last else None,
                           tracked_x_span_mm=coverage_mm,
                           tracked_x_pct=100*coverage_mm/seam_mm,
                           tracked_start_x_mm=min(engaged,default=None),
                           tracked_end_x_mm=max(engaged,default=None))
        self.result['inference_threads'] = worker_threads
        self.result.update(speed_mm_s=self.speed_mm_s,shift_time_s=shift_time,
                           observed_corrections=corrections)
        self.result['shift_recovery_ms']=None
        if shift_time is not None:
            stable_since=None
            for sample in track:
                if sample[0]<=shift_time:
                    continue
                if sample[4]>1:
                    stable_since=None
                elif stable_since is None:
                    stable_since=sample[0]
                elif sample[0]-stable_since>=.2:
                    self.result['shift_recovery_ms']=(stable_since-shift_time)*1000
                    break
        self.result['thread_changes'] = thread_changes
        self.result.update(dropout_events=dropouts, buffered_control_steps=buffer_steps,
                           recovered_events=sum(event['recovery_ms'] is not None for event in dropouts))
        self.result['command_source_frames'] = len(command_latencies)
        decision_to_command = [row[3] for row in first_commands.values()]
        self.result['image_to_decision_p95_ms'] = self.result['p95_ms']
        self.result['decision_to_first_y_command_p95_ms'] = (
            float(np.percentile(decision_to_command,95)) if decision_to_command else None
        )
        self.result['capture_to_first_y_command_p95_ms'] = (
            float(np.percentile(command_latencies,95)) if command_latencies else None
        )
        self.result['capture_to_first_y_command_max_ms'] = max(command_latencies,default=None)
        # Backward-compatible names for existing result consumers.
        self.result['capture_to_command_p95_ms'] = self.result['capture_to_first_y_command_p95_ms']
        self.result['capture_to_command_max_ms'] = self.result['capture_to_first_y_command_max_ms']
        self.result['camera_ahead_tcp_mm']=float(delta[0]*1000)
        self.result['camera_lateral_from_tcp_mm']=float(delta[1]*1000)
        self.result['scan_tcp_height_mm']=205.0
        self.result['tracking_tcp_height_mm']=172.0
        self.result['vision_points_logged']=len(observations)
        self.result['arc_capture_count'] = len(arc_captures)
        self.result['arc_clipped_pct_p95'] = (
            float(np.percentile([row[-1] for row in arc_captures], 95)) if arc_captures else None
        )
        image_errors=[float(row[5]) for row in detections if row[6]=='Hợp lệ' and row[5]!='']
        self.result['image_mae_mm']=float(np.mean(image_errors)) if image_errors else None
        self.result['image_max_mm']=max(image_errors,default=None)
        self.result['image_scored_frames']=len(image_errors)
        self.result['accepted_sources']=source_counts
        self.result['crossing_max_mm']=max((r[4] for r in engaged_samples if abs(r[1])<=4),default=None) if self.crossing else None
        self.result.update(direction_x=sign,auto_joint=self.auto_joint,detected_joint=self.detected_joint,
                           crossing=self.crossing,warp_mm=self.warp_mm,
                           z_source='MuJoCo depth' if self.warp_mm else 'flat',
                           x_coordinate='pass_x_mm = direction_x * world_x_mm',
                           z_max_mm=max((abs(r[-1]) for r in z_log),default=None),
                           z_mae_mm=float(np.mean([abs(r[-1]) for r in z_log])) if z_log else None)
        if z_log:
            with (folder/'height.csv').open('w',newline='') as stream:
                w=csv.writer(stream)
                w.writerow(['sim_s','world_x_mm','tcp_z_mm','command_z_mm','clearance_error_mm'])
                w.writerows(z_log)
        self.result['nonzero_lateral_commands']=sum(abs(row[8])>1e-9 for row in track)
        if path is not None:
            route_path = Path(path).resolve()
            self.result['route_sha256'] = hashlib.sha256(open(route_path,'rb').read()).hexdigest()
            self.result['reference_origin'] = 'Phôi MuJoCo dựng từ đường ảnh đã duyệt; sai số mm không xác minh đường thật'
            self.result['route_review'] = ('two_model_automatic_unverified_physical_scale' if (route_path.parent/'automatic_route.json').exists() else 'manual' if (route_path.parent/'nguon_duong.txt').exists() else 'proposal_provenance_unknown')
        else:
            self.result['reference_origin'] = 'Đường tâm phôi mô phỏng được tạo bằng công thức'
        accepted = sum(r[1] in ('Hợp lệ','Đoạn đã quét') and r[2]<50 for r in images)
        fresh_hz = fresh_frames/elapsed
        late = sum(r[2]>=50 for r in images)
        self.result.update(decision_hz=accepted/elapsed, fresh_hz=fresh_hz,
                           late=late, unfinished=captures-len(images),
                           max_ms=max((r[2] for r in images),default=None),
                           soft20=reason=='END' and fresh_hz>=20 and
                                  self.result['p95_ms'] is not None and
                                  self.result['p95_ms']<50 and .95<=d.time/elapsed<=1.05)
        live_frames = [r for r in images if r[1]!='Đoạn đã quét']
        self.result.update(live_frame_count=len(live_frames),
                           live_no_center_count=sum(not r[3] for r in live_frames),
                           blackout_at_40=self.blackout_at_40)
        self.result['live_no_center_pct'] = (
            100*sum(not r[3] for r in live_frames)/len(live_frames) if live_frames else None
        )
        self.result['lost_decision_pct'] = 100*self.result['rejected']/max(1,len(images))
        self.result['quality20'] = bool(self.result['soft20'] and
            self.result['live_no_center_pct'] is not None and self.result['live_no_center_pct'] <= 5 and
            self.result['lost_decision_pct'] <= 5)
        self.result['tracking_pass']=bool(control=='closed' and self.result['quality20']
            and (not self.auto_joint or self.detected_joint==joint)
            and (not self.crossing or self.result['crossing_max_mm'] is not None)
            and (not self.warp_mm or (z_log and self.result['z_mae_mm']<=.25 and self.result['z_max_mm']<=.5))
            and errors and max(errors)<=1.
            and (not self.full_course or self.result['tracked_x_pct']>=95)
            and (case not in ARC_CASES or bool(arc_captures)))
        self.result['tcp_over_1mm_pct']=100*sum(e>1 for e in errors)/len(errors) if errors else None
        self.result['camera_station_failure_pct']=100*sum(
            row[6]!='Hợp lệ' or row[5]=='' or row[5]>1 for row in detections)/len(detections) if detections else None
        self.result['cached_pct'] = 100*self.result['cached']/max(1,len(images))
        stages=('capture_prepare','worker_wait','inference','decision_after_inference')
        self.result['timing_stage_p95_ms'] = {
            name:float(value) for name,value in zip(stages,np.percentile(timing_samples,95,axis=0))
        } if timing_samples else {}
        self.result['metric_scope'] = ('Sai so mm theo tam khe MuJoCo, khong phai sai so tren phoi that. '
            'no_center_pct tinh ca pha quet; live_no_center_pct tinh tren khung moi, bo qua diem dung doan da quet. '
            'quality20 yeu cau soft20, live_no_center_pct va lost_decision_pct moi chi <=5%. '
            'cached = toa do da nhin thay truoc duoc dung cho bu khoang nhin truoc.')
        (folder/'summary.json').write_text(json.dumps(self.result,indent=2))
        try:
            from bao_cao_luot import create_report
            create_report(folder,self.result,track,images,detections,snapshots)
        except Exception as e:
            (folder/'report_error.txt').write_text(repr(e),encoding='utf-8')

if __name__ == '__main__':
    import argparse
    from nhieu_camera import CASES
    from phoi_gd3 import JOINTS
    parser = argparse.ArgumentParser()
    parser.add_argument('--method',choices=['AI','AI_no_refinement','AI_anh_sang','AI_can_chinh','B4','B4_mep','legacy'],default='AI')
    from phoi_gd3 import SHAPES
    parser.add_argument('--shape',choices=SHAPES,default='song')
    parser.add_argument('--case',choices=CASES+ARC_CASES+(LATE_OUTAGE,),default='sach')
    parser.add_argument('--control',choices=['closed','open'],default='closed')
    parser.add_argument('--seed',type=int,default=None)
    parser.add_argument('--joint',choices=JOINTS,default='giap-moi')
    parser.add_argument('--full-course',action='store_true')
    parser.add_argument('--speed',type=int,choices=(5,10,15,20,25),default=15)
    parser.add_argument('--shift',action='store_true')
    parser.add_argument('--blackout',action='store_true')
    parser.add_argument('--reverse',action='store_true')
    parser.add_argument('--crossing',action='store_true')
    parser.add_argument('--auto-joint',action='store_true')
    parser.add_argument('--warp-mm',type=float,default=0.)
    args = vars(parser.parse_args())
    s = Session(full_course=args.pop('full_course'))
    for flag in ('reverse','crossing','auto_joint','warp_mm'): setattr(s,flag,args.pop(flag))
    s.speed_mm_s=args.pop('speed')
    s.shift_at_40=args.pop('shift')
    s.blackout_at_40=args.pop('blackout')
    s.run(**args)
    print(s.error or json.dumps(s.result,indent=2))
    sys.exit(0 if s.result and s.result['reason']=='END' else 1)
