"""Offline dataset review only. Never changes labels, trains, or operates hardware."""
import argparse, csv, json, hashlib, html, math, sys
from pathlib import Path
from collections import Counter
from PIL import Image, ImageDraw, ImageOps
import numpy as np
from scipy.fft import dctn
CORE=Path(__file__).resolve().parent
V5=CORE/'AR1_TRAIN_V5'
sys.path.insert(0,str(V5))
from ar1_common import check_label

def sha(b): return hashlib.sha256(b).hexdigest()
def write_csv(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,default=CORE/'ra_soat_600'); a=p.parse_args(); out=a.out
    if out.exists(): raise FileExistsError(f'Không ghi đè kết quả: {out}; chọn --out khác')
    out.mkdir(parents=True); (out/'thumbs').mkdir()
    records=list(csv.DictReader((V5/'data/danh_sach_600.csv').open(encoding='utf-8-sig')))
    historical={int(r['id']):r['split'] for r in json.loads((V5/'chia_tap/manifest.json').read_text(encoding='utf-8'))}
    rows=[]; hashes=[]; tiles=[]
    for r in records:
        i=int(r['id']); label=V5/'nhan_da_ra'/f'AR1_{i:04d}.json'; d=json.loads(label.read_text(encoding='utf-8'))
        errors,warnings=check_label(r,d)
        with Image.open(V5/'data'/r['image']) as f: im=f.convert('RGB')
        if im.size!=(int(r['width']),int(r['height'])): errors.append('image size mismatch')
        digest=sha(im.tobytes()+str(im.size).encode()); coeff=dctn(np.asarray(im.convert('L').resize((32,32)),dtype=float),norm='ortho')[:8,:8].ravel()[1:]; ph=int(''.join('1' if x else '0' for x in coeff>np.median(coeff)),2)
        hashes.append((i,digest,ph)); review=d.get('assistant_review',{})
        status=d['review_status']; group=str(d.get('group_id') or '').strip(); confirmed=bool(review.get('human_mask_confirmation_recorded',False))
        rows.append(dict(id=i,source=r['source'],kind=r['kind'],image=r['image'],label_status=status,mask_flag=bool(d.get('mask_confirmed')),human_mask_confirmed=confirmed,physical_group=group,historical_split=historical.get(i,'unknown'),structural_errors='; '.join(errors),warnings='; '.join(warnings),pixel_sha256=digest,label_sha256=sha(label.read_bytes()),new_training_approved=False,review_decision='',reviewer='',verified_group='',review_note=''))
        ov=im.copy(); dr=ImageDraw.Draw(ov)
        for poly in d.get('gap_mask_polygons',[]): dr.line([tuple(q) for q in poly+[poly[0]]],fill='#ffad43',width=2)
        for seg in d.get('centerline_segments',[]): dr.line([tuple(q) for q in seg],fill='#22e66b',width=2)
        for key,img in [('raw',im),('label',ov)]:
            img.thumbnail((320,240)); img.save(out/'thumbs'/f'{i:04d}_{key}.jpg',quality=82)
        tiles.append(f'<article><h3>{i:04d} · {html.escape(r["source"])} / {html.escape(r["kind"])}</h3><div class="pair"><img src="thumbs/{i:04d}_raw.jpg" alt="Ảnh gốc"><img src="thumbs/{i:04d}_label.jpg" alt="Nhãn hiện có"></div><p>{html.escape(status)} · Tập V5: {html.escape(historical.get(i,"unknown"))} · Nhóm phôi: {html.escape(group or "chưa có")} </p><p>{html.escape("; ".join(errors) or "Kiểm tra cấu trúc: không phát hiện lỗi")}</p></article>')
    pairs=[]
    for j,(i,s,h) in enumerate(hashes):
        for k,s2,h2 in hashes[:j]:
            dist=(h^h2).bit_count()
            if s==s2 or dist<=4: pairs.append(dict(id_a=k,id_b=i,exact_pixels=s==s2,phash_distance=dist))
    write_csv(out/'review_manifest.csv',rows)
    if pairs: write_csv(out/'near_pairs.csv',pairs)
    result=dict(scope='offline review, not training approval',images=len(rows),sources=dict(Counter(r['source'] for r in rows)),label_status=dict(Counter(r['label_status'] for r in rows)),historical_split=dict(Counter(r['historical_split'] for r in rows)),structural_invalid=sum(bool(r['structural_errors']) for r in rows),physical_group_missing=sum(not r['physical_group'] for r in rows),human_mask_confirmations=sum(r['human_mask_confirmed'] for r in rows),exact_pixel_pairs=sum(r['exact_pixels'] for r in pairs),near_hash_pairs=len(pairs),new_training_approved=0,limitations=['Existing labels are not newly verified ground truth.','pHash cannot establish independent physical workpieces.','Prior V5 test data has already been evaluated; no independent final test.','No physical device or robot output.'])
    (out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    css='body{font:16px system-ui;background:#f4f6f8;color:#17212b;max-width:1120px;margin:24px auto;padding:0 16px}article{background:white;border:1px solid #d6dde4;padding:12px;margin:12px 0;border-radius:8px}.pair{display:flex;gap:12px;flex-wrap:wrap}img{width:320px;max-width:100%;object-fit:contain}h3,p{margin:8px 0}a{color:#125ca0}nav{line-height:2}'
    pages=math.ceil(len(tiles)/30); nav='<nav>'+' · '.join(f'<a href="page_{j+1:02d}.html">{j*30+1}–{min(len(tiles),(j+1)*30)}</a>' for j in range(pages))+'</nav>'
    header='<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>AR1 · Rà soát dữ liệu</title><style>'+css+'</style><body><h1>AR1 · Rà soát 600 ảnh</h1><p>Trái: ảnh gốc. Phải: nhãn đang lưu, xanh là tâm và cam là biên mask. Chưa được xác nhận làm dữ liệu mới. Không tự duyệt nhãn từ ảnh thu nhỏ.</p>'+nav
    for j in range(pages): (out/f'page_{j+1:02d}.html').write_text(header+''.join(tiles[j*30:(j+1)*30])+nav+'</body></html>',encoding='utf-8')
    (out/'index.html').write_text(header+'<p><a href="review_manifest.csv">CSV rà soát từng ảnh</a> · <a href="summary.json">Tóm tắt kỹ thuật</a></p><pre>'+html.escape(json.dumps(result,ensure_ascii=False,indent=2))+'</pre></body></html>',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2)); print('AUDIT_COMPLETE_NOT_TRAINING_APPROVAL:',out)
if __name__=='__main__': main()
