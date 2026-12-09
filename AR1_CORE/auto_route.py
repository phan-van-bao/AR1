"""Combine independent seam cues on a rectified planar photo."""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw
from anh_sang_phoi import ROOT, load_model, predict, torch
from so_sanh_nghien_cuu import load
from auto_image_preview import probability


class RouteRejected(ValueError):
    def __init__(self, stage, message):
        super().__init__(message)
        self.stage = stage


def mixed_mask(im, model):
    w,h=im.size
    scale=min(160/w,120/h)
    nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
    x,y=(160-nw)//2,(120-nh)//2
    canvas=Image.new('L',(160,120))
    canvas.paste(im.convert('L').resize((nw,nh),Image.Resampling.BILINEAR),(x,y))
    raw=np.asarray(canvas)
    p=probability(raw,*model)
    flipped=probability(raw[:,::-1],*model)[:,::-1]
    return ((p+flipped)*.5)[y:y+nh,x:x+nw]>=model[1]['threshold']


def route_with_auto_crop(file,width,height,out,model_tag='gd4_mix'):
    try:
        return _route_with_dark_crop(file,width,height,out,model_tag)
    except ValueError:
        from phoi_phang import plate_candidates, rectify
        with Image.open(file) as source:
            im=source.convert('RGB')
        plates=plate_candidates(im)
        if len(plates)>1:
            raise RouteRejected('workpiece_ambiguous','Có nhiều vùng phôi phù hợp. Chọn một vùng phôi để kiểm tra riêng.')
        if len(plates)!=1:
            raise
        accepted=[]
        attempts=[]
        for turn in (0,1):
            corners=np.roll(plates[0],-turn,axis=0)
            folder=Path(out)/f'tu_xoay_phoi_{turn}'
            folder.mkdir(exist_ok=True)
            corrected=folder/'anh_chinh.png'
            rectify(im,corners).save(corrected)
            try:
                path=route(corrected,width,height,folder,model_tag)
            except ValueError as error:
                attempts.append({'folder':folder.name,'status':'rejected',
                                 'stage':getattr(error,'stage','geometry'),'reason':str(error)})
            else:
                attempts.append({'folder':folder.name,'status':'accepted'})
                accepted.append((folder,path,corners))
        (Path(out)/'thu_huong_phoi.json').write_text(
            json.dumps(attempts,ensure_ascii=False,indent=2),encoding='utf-8')
        if len(accepted)>1:
            raise RouteRejected('workpiece_ambiguous','Cả hai hướng đều có đường ứng viên. Chưa xác định được một khe duy nhất.')
        if not accepted:
            raise
        folder,path,corners=accepted[0]
        for name in (path.name,'duong_de_xuat.jpg','agreement.json'):
            (folder/name).replace(Path(out)/name)
        (Path(out)/'tu_chinh_phoi_canh.json').write_text(
            json.dumps({'corners_px':corners.tolist()}),encoding='utf-8')
        return Path(out)/path.name


def _route_with_dark_crop(file,width,height,out,model_tag):
    """Retry a failed full-frame detection within the observed groove region."""
    try:
        return route(file,width,height,out,model_tag)
    except ValueError:
        from trough import dark_path
        with Image.open(file) as source:
            im=source.convert('RGB')
        points=dark_path(im,load(model_tag))
        if points is None:
            raise
        x,y=np.asarray(points).T
        span=y[-1]-y[0]
        margins=(.84*span-(x.max()-x.min()))/2
        if margins<.08*span:
            raise
        center=(x.min()+x.max())/2
        center=(center+np.mean(x))/2
        half_width=.42*span
        bounds=(max(0,round(center-half_width)),max(0,round(y[0]-2)),
                min(im.width,round(center+half_width)),min(im.height,round(y[-1]+3)))
        candidate=Path(out)/'tu_cat_vung_khe'
        candidate.mkdir(exist_ok=True)
        cropped=candidate/'anh_tu_cat.png'
        im.crop(bounds).save(cropped)
        path=route(cropped,width,height,candidate,model_tag)
        xy=np.loadtxt(path,delimiter=',',skiprows=1)
        rows=(xy[:,0]/height+.5)*(bounds[3]-bounds[1])+bounds[1]
        cols=(.5-xy[:,1]/width)*(bounds[2]-bounds[0])+bounds[0]
        visible=(rows>=y[0])&(rows<=y[-1])
        if (not np.any(visible)
                or np.mean(abs(cols[visible]-np.interp(rows[visible],y,x))<=6)<.90):
            raise RouteRejected('centre_conflict','Đường trong vùng tự cắt lệch khỏi khe quan sát trên ảnh gốc.')
        for name in ('duong_mm.csv','duong_de_xuat.jpg','agreement.json'):
            (candidate/name).replace(Path(out)/name)
        (Path(out)/'vung_tu_cat.json').write_text(json.dumps({'bounds_px':bounds}),encoding='utf-8')
        return Path(out)/'duong_mm.csv'


def route(file,width,height,out,model_tag='gd4_mix'):
    with Image.open(file) as f:
        im=f.convert('RGB')
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    holdout=ROOT/'AR1_TRAIN_V5/ket_qua/holdout'
    model,cfg,device=load_model(holdout/'best.pt')
    settings=json.loads((holdout/'settings_val.json').read_text(encoding='utf-8'))
    result=predict(im,model,cfg,device,'unet',settings)
    t=result['transform']
    legacy=result['mask'][t['pad_y']:t['pad_y']+t['resized_height'],
                          t['pad_x']:t['pad_x']+t['resized_width']]
    from trough import dark_path, supported_mask
    mixed_model=load(model_tag)
    mask=supported_mask(im,mixed_mask(im,mixed_model))
    h,w=mask.shape
    legacy=np.asarray(Image.fromarray(legacy.astype(bool)).resize((w,h),Image.Resampling.NEAREST))

    def candidates(line):
        edges=np.flatnonzero(np.diff(np.r_[False,line,False]))
        return [(a+b-1)/2 for a,b in zip(edges[::2],edges[1::2]) if 2<=b-a<=.12*w]

    gray=np.asarray(im.convert('L'))
    usable=min(im.size)>=80 and np.ptp(gray)>=20 and np.mean(gray>=253)<=.25
    dark=dark_path(im,mixed_model) if usable else None
    dark_centers={}
    if dark is not None:
        dark_u,dark_v=np.asarray(dark,dtype=float).T
        original_rows=(np.arange(h)+.5)*im.height/h-.5
        for i,v in enumerate(original_rows):
            j=np.searchsorted(dark_v,v)
            if 0<j<len(dark_v) and dark_v[j]-dark_v[j-1]<=3:
                u=np.interp(v,dark_v,dark_u)
                dark_centers[i]=((u+.5)*w/im.width-.5,)

    points=[]
    rescued=0
    ambiguous=0
    for i,(a,b) in enumerate(zip(legacy,mask)):
        primary,secondary=candidates(a),candidates(b)
        pairs=[(u,v) for u in primary for v in secondary if abs(u-v)*width/w<=4]
        if len(pairs)==1:
            points.append((i,float(np.mean(pairs[0]))))
        elif not pairs and dark_centers.get(i):
            u=dark_centers[i][0]
            votes=[v for v in (*primary,*secondary) if abs(u-v)*width/w<=4]
            conflicting=any(abs(u-v)*width/w>4 for v in (*primary,*secondary))
            if len(votes)==1 and not conflicting:
                points.append((i,(u+votes[0])/2))
                rescued+=1
        ambiguous+=int(len(pairs)>1)
    p=np.asarray(points,dtype=float).reshape(-1,2)
    jump=np.diff(p,axis=0)
    cuts=np.flatnonzero((jump[:,0]>3)|(abs(jump[:,1])>w*.06))+1
    segments=np.split(p,cuts)
    p=max(segments,key=len)
    x=((p[:,0]+.5)/h-.5)*height
    required=((np.arange(h)+.5)/h-.5)*height
    rows=int(np.count_nonzero((required>=-55)&(required<=65)))
    agree=np.count_nonzero((x>=-55)&(x<=65))/max(1,rows)
    route_points=p
    if len(p):
        # Outside the joint confirmation window only extend along contiguous,
        # unambiguous observations from the initial model.
        extensions=[]
        for end,step in ((p[0],-1),(p[-1],1)):
            tail=[]
            u=end[1]
            for v in range(int(end[0])+step,h if step>0 else -1,step):
                options=candidates(legacy[v])
                if len(options)!=1 or abs(options[0]-u)>w*.06:
                    break
                u=options[0]
                tail.append((v,u))
            extensions.append(np.asarray(tail,dtype=float).reshape(-1,2))
        route_points=np.vstack((extensions[0][::-1],p,extensions[1]))
    preview=im.copy()
    draw=ImageDraw.Draw(preview)
    for selection,color in ((legacy,'#21d5ff'),(mask,'#cf7cff')):
        for v,line in enumerate(selection):
            for u in candidates(line):
                px=(u+.5)*im.width/w
                py=(v+.5)*im.height/h
                draw.ellipse((px-2,py-2,px+2,py+2),fill=color)
    for v,(u,) in dark_centers.items():
        px,py=(u+.5)*im.width/w,(v+.5)*im.height/h
        draw.ellipse((px-2,py-2,px+2,py+2),outline='#55f783')
    pixels=[]
    partial_segments=[]
    for segment in segments:
        if len(segment)<2:
            continue
        segment_pixels=[((u+.5)*im.width/w,(v+.5)*im.height/h) for v,u in segment]
        partial_segments.append(segment_pixels)
        if segment is p:
            pixels=segment_pixels
        # Draw measured points individually so unobserved rows stay blank.
        for px,py in segment_pixels:
            draw.ellipse((px-2,py-2,px+2,py+2),fill='#ffb33b')
    if pixels:
        px,py=pixels[0]
        draw.ellipse((px-5,py-5,px+5,py+5),outline='white',width=2)
    check_rows=(required>=-55)&(required<=65)
    confirmed_rows=np.zeros(h,dtype=bool)
    confirmed_rows[p[:,0].astype(int)]=True
    missing_rows=np.flatnonzero(check_rows&~confirmed_rows)
    for v in missing_rows:
        top=v*im.height/h
        bottom=(v+1)*im.height/h
        draw.rectangle((0,top,max(4,im.width*.012),bottom),fill='#ff5358')
    preview.save(out/'duong_de_xuat.jpg')
    route_x=((route_points[:,0]+.5)/h-.5)*height
    if not usable:
        failure=RouteRejected('image_quality','Ảnh quá nhỏ, ít tương phản hoặc lóa.')
    elif rows<20 or agree<.90:
        failure=RouteRejected('centre_coverage',
            f'Độ phủ đồng thuận giữa ảnh: {agree:.0%}. Đường liên tục chưa đủ để dựng khe.')
    elif not len(route_x) or route_x[0]>-56 or route_x[-1]<100:
        failure=RouteRejected('route_endpoints','Đã tìm được tâm giữa ảnh nhưng chưa thấy đủ hai đầu khe.')
    else:
        failure=None
    report=dict(model_tag=model_tag,agreement_within_4mm=agree,rows=rows,ambiguous_rows=ambiguous,
                dark_path_rows=len(dark_centers),dark_rescued_rows=rescued,
                first_shared_center_px=list(pixels[0]) if pixels else None,
                observed_segments_px=partial_segments,
                missing_rows_in_check_window=int(len(missing_rows)),
                failure_stage=failure.stage if failure else None,
                route_x_span_mm=[float(route_x[0]),float(route_x[-1])] if len(route_x) else None,
                width_mm=width,height_mm=height,scope='fixed planar simulation')
    (out/'agreement.json').write_text(json.dumps(report,indent=2))
    if failure:
        raise failure
    path=out/'duong_mm.csv'
    np.savetxt(path,np.column_stack((route_x,(.5-(route_points[:,1]+.5)/w)*width)),
               delimiter=',',header='x_mm,y_mm',comments='')
    return path
