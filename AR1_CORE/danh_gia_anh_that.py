"""Compare offline MV, U-Net and agreement on the same manually annotated photos.
Only image-space horizontal errors at annotated rows, never calibrated mm.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from ar1_hybrid import analyze
from ar1_truc_tiep import find_source


def reference_errors(path, points, t):
    sx,sy,ox,oy=t
    p=np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=2 or len(p)<2 or not np.isfinite(p).all(): raise ValueError('Nhãn phải có >=2 điểm [x,y] hữu hạn')
    p=p[np.argsort(p[:,1])]
    if np.any(np.diff(p[:,1])<=0): raise ValueError('Nhãn phải là một đường đơn theo hàng ảnh; xoay ảnh trước khi gán nhãn')
    px=(p[:,0]+.5)*sx-.5+ox; py=(p[:,1]+.5)*sy-.5+oy
    rows=np.arange(max(0,int(np.ceil(py[0]))),min(179,int(np.floor(py[-1])))+1)
    ref=dict(zip(rows,np.interp(rows,py,px)))
    pred={} if path is None else {int(y):float(x) for x,y in path}
    err=[abs(pred[y]-x)/sx for y,x in ref.items() if y in pred]
    return len(ref),err


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--manifest',type=Path,required=True); p.add_argument('--source',type=Path); p.add_argument('--out',type=Path,default=Path('so_sanh_anh_that.csv')); a=p.parse_args()
    source=find_source(a.source)
    if not source: p.error('Không tìm thấy checkpoint đã train. Không có kết quả AI để so sánh.')
    import demo_nhan_dien_ar1 as D
    ai=D.load(source); records=json.loads(a.manifest.read_text(encoding='utf-8-sig'))
    if not isinstance(records,list) or not records: p.error('Manifest phải chứa danh sách ảnh có nhãn độc lập.')
    rows=[]
    for r in records:
        with Image.open(a.manifest.parent/r['image']) as image: im=ImageOps.exif_transpose(image).convert('RGB')
        roi=r.get('roi',[0,0,*im.size]); x0,y0,x1,y1=map(int,roi)
        if not (0<=x0<x1<=im.width and 0<=y0<y1<=im.height): raise ValueError('ROI không hợp lệ')
        pts=np.asarray(r['reference_xy'],float)-[x0,y0]
        if pts.ndim!=2 or pts.shape[1]!=2 or not ((pts>=0)&(pts<[x1-x0,y1-y0])).all(): raise ValueError('Nhãn nằm ngoài ROI')
        x,v,t,results,_=analyze(im.crop((x0,y0,x1,y1)),ai,r.get('polarity','Tối'))
        for name,res in results.items():
            n,e=reference_errors(res['path'],pts,t)
            rows.append(dict(image=r['image'],method=name,reference_rows=n,detected_rows=len(e),coverage_pct=100*len(e)/n if n else None,mae_horizontal_original_px=float(np.mean(e)) if e else None,max_horizontal_original_px=max(e) if e else None,decision=res['reason']))
    if a.out.exists(): raise FileExistsError(f'Không ghi đè {a.out}; chọn --out khác')
    with a.out.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
    print('RESULT:',a.out,'; đánh giá offline trên nhãn do người dùng cung cấp; MAE chỉ trên hàng nhận diện, xem cả coverage.')

if __name__=='__main__': main()
