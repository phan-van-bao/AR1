"""Offline label review. Records observations separately; no automatic approval or motion."""
import csv, json, hashlib, os, argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps
ROOT=Path(__file__).resolve().parent
V5=ROOT/'AR1_TRAIN_V5'
MAN=ROOT/'ra_soat_600/review_manifest.csv'
SAVE=ROOT/'ra_soat_600/review_decisions.json'
def rows():
    return list(csv.DictReader(MAN.open(encoding='utf-8-sig')))
def load(path=SAVE):
    if not path.exists(): return {}
    d=json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(d,dict): raise ValueError('Invalid decisions')
    return d
def save(d,path=SAVE):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8'); os.replace(tmp,path)
def images(r):
    p=V5/'nhan_da_ra'/f'AR1_{int(r["id"]):04d}.json'; b=p.read_bytes()
    if hashlib.sha256(b).hexdigest()!=r['label_sha256']: raise ValueError('Nhãn đã thay đổi, cần kiểm tra lại manifest')
    d=json.loads(b)
    with Image.open(V5/'data'/r['image']) as f: im=f.convert('RGB')
    if hashlib.sha256(im.tobytes()+str(im.size).encode()).hexdigest()!=r['pixel_sha256']: raise ValueError('Ảnh đã thay đổi, cần kiểm tra lại manifest')
    ov=im.copy(); dr=ImageDraw.Draw(ov)
    for poly in d.get('gap_mask_polygons',[]):
        if poly: dr.line([tuple(q) for q in poly+[poly[0]]],fill='#ffad43',width=2)
    for seg in d.get('centerline_segments',[]):
        if len(seg)>1: dr.line([tuple(q) for q in seg],fill='#22e66b',width=2)
    return im,ov

def priority_rows(rs):
    folder=ROOT/'ra_soat_600'/'priority'
    meta=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    if meta.get('review_manifest_sha256')!=hashlib.sha256(MAN.read_bytes()).hexdigest():
        raise ValueError('Danh sách ưu tiên không còn khớp manifest; dùng review-label.')
    if meta.get('priority_csv_sha256')!=hashlib.sha256((folder/'priority.csv').read_bytes()).hexdigest():
        raise ValueError('Danh sách ưu tiên đã thay đổi; dùng review-label.')
    with (folder/'priority.csv').open(encoding='utf-8-sig') as f:ids=[r['id'] for r in csv.DictReader(f)]
    lookup={r['id']:r for r in rs}
    if len(ids)!=len(rs) or len(set(ids))!=len(rs) or set(ids)!=set(lookup):raise ValueError('Danh sách ưu tiên không đủ ID')
    return [lookup[i] for i in ids]

def test_rows(rs, focus=False):
    manifest=ROOT/'thu_nghiem_anh_that/gd4_mix/manifest.csv'
    with manifest.open(encoding='utf-8-sig') as f:
        test_ids={r['id'] for r in csv.DictReader(f) if r['domain']=='real' and r['split']=='test'}
    selected=[r for r in rs if r['id'] in test_ids]
    if not selected or {r['id'] for r in selected}!=test_ids:
        raise ValueError('Không ghép được danh sách TEST với dữ liệu rà nhãn.')
    if not focus:
        return selected
    latest=max((ROOT/'photo_test').glob('*/photos.csv'),default=None)
    if latest is None:
        raise ValueError('Chạy AR1.py photo-test trước để có kết quả xếp ca cần rà.')
    with latest.open(encoding='utf-8-sig') as f:
        scores={r['id']:int(r['within5'])/int(r['rows']) for r in csv.DictReader(f)
                if r['method']=='AI' and int(r['rows'])>0}
    if not test_ids.issubset(scores):
        raise ValueError('Kết quả chấm ảnh không đủ 75 ảnh TEST. Hãy chạy lại photo-test.')
    focus_rows=[]
    for kind in ('straight','curve','wave'):
        group=sorted((r for r in selected if r['kind']==kind),
                     key=lambda r:(scores[r['id']],int(r['id'])))
        focus_rows.extend(group[:4]+group[-1:])
    return focus_rows


def review(priority=False, test_only=False, focus=False):
    import tkinter as tk
    from tkinter import ttk,messagebox
    from PIL import ImageTk
    rs = rows()
    if priority:
        rs = priority_rows(rs)
    if test_only or focus:
        rs=test_rows(rs,focus)
    decisions = load()
    i = next((j for j,r in enumerate(rs) if r['id'] not in decisions),0)
    win=tk.Tk(); win.title('AR1 | Rà soát nhãn ảnh thật' + (' theo thứ tự ưu tiên' if priority else '')); win.geometry('1200x800'); win.minsize(850,620)
    status=tk.StringVar(); ttk.Label(win,textvariable=status,wraplength=1100).pack(fill='x',padx=12,pady=8)
    body=ttk.Frame(win);body.pack(fill='both',expand=True); body.rowconfigure(1,weight=1)
    panels=[]
    show_label=tk.BooleanVar(value=not (test_only or focus))
    for j,t in enumerate(('Ảnh gốc','Nhãn lưu sẵn (xanh: tâm; cam: mask)')):
        body.columnconfigure(j,weight=1);ttk.Label(body,text=t).grid(row=0,column=j,pady=4); lab=ttk.Label(body,anchor='center');lab.grid(row=1,column=j,sticky='nsew');panels.append(lab)
    form=ttk.Frame(win);form.pack(fill='x',padx=12,pady=8)
    who=tk.StringVar(); group=tk.StringVar(); note=tk.StringVar(); jump=tk.StringVar()
    for col,(t,v) in enumerate((('Người rà soát',who),('Nhóm nguồn (nếu có bằng chứng)',group),('Ghi chú',note))):
        ttk.Label(form,text=t).grid(row=0,column=col,sticky='w');ttk.Entry(form,textvariable=v).grid(row=1,column=col,sticky='ew',padx=4);form.columnconfigure(col,weight=1)
    def show():
        r=rs[i]; d=decisions.get(r['id'],{});group.set(d.get('group',''));note.set(d.get('note',''));jump.set(r['id'])
        if d.get('reviewer'):who.set(d['reviewer'])
        try:
            original,overlay=images(r)
            for lab,im in zip(panels,(original,overlay if show_label.get() else original)):
                photo=ImageTk.PhotoImage(ImageOps.contain(im,(570,490)));lab.configure(image=photo);lab.photo=photo
            status.set(f"{i+1}/{len(rs)} | ID {r['id']} | {r['source']} / {r['kind']} | V5: {r['historical_split']} | {r['label_status']} | Đã ghi nhận {sum(row['id'] in decisions for row in rs)}/{len(rs)} | {d.get('decision','Chưa rà soát')}")
        except Exception as e: messagebox.showerror('Lỗi dữ liệu',str(e))
    def move(n):
        nonlocal i
        i=max(0,min(len(rs)-1,i+n));show()
    def record(kind):
        if not who.get().strip():messagebox.showwarning('Thiếu thông tin','Nhập tên người rà soát.');return
        r=rs[i]
        try: images(r)
        except Exception as e: messagebox.showerror('Không lưu',str(e));return
        decisions[r['id']]=dict(decision=kind,reviewer=who.get().strip(),group=group.get().strip(),note=note.get().strip(),label_sha256=r['label_sha256'],pixel_sha256=r['pixel_sha256'],training_approved=False)
        save(decisions);move(1)
    def go():
        nonlocal i
        for j,r in enumerate(rs):
            if r['id']==jump.get().strip():i=j;show();return
        messagebox.showwarning('ID','ID không tồn tại')
    buttons=ttk.Frame(win);buttons.pack(fill='x',padx=12,pady=5)
    ttk.Checkbutton(buttons,text='Hiện nhãn tâm đang lưu',variable=show_label,command=show).pack(side='left',padx=6)
    for t,cmd in [('← Trước',lambda:move(-1)),('Có vẻ đúng',lambda:record('REVIEW_OK')),('Cần sửa',lambda:record('NEEDS_EDIT')),('Loại',lambda:record('REJECT')),('Tiếp →',lambda:move(1))]:ttk.Button(buttons,text=t,command=cmd).pack(side='left',padx=3)
    ttk.Entry(buttons,textvariable=jump,width=7).pack(side='left',padx=5);ttk.Button(buttons,text='Đến ID',command=go).pack(side='left')
    ttk.Label(win,text='Ghi nhận rà soát không đồng nghĩa duyệt train. Không suy đoán nhóm phôi; để trống nếu chưa biết. Dữ liệu gốc không bị sửa.').pack(pady=8)
    show();win.mainloop()
def check():
    rs=rows(); decisions=load(); bad=[]
    for r in rs:
        images(r)
        d=decisions.get(r['id'])
        if d and (d.get('label_sha256')!=r['label_sha256'] or d.get('pixel_sha256')!=r['pixel_sha256'] or d.get('training_approved') is not False):bad.append(r['id'])
    if set(decisions)-{r['id'] for r in rs}:bad.append('unknown IDs')
    print(json.dumps(dict(images_checked=len(rs),recorded_decisions=len(decisions),invalid_decisions=bad,training_approved=0),ensure_ascii=False));return int(bool(bad))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true');p.add_argument('--priority',action='store_true');p.add_argument('--test-only',action='store_true');p.add_argument('--focus',action='store_true');a=p.parse_args()
    if a.check:raise SystemExit(check())
    review(a.priority,a.test_only,a.focus)
