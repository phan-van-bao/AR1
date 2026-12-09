"""Compare image recognition on fixed validation or test splits in pixels."""
from datetime import datetime
import argparse
from thu_nghiem_nhan_dien import ROOT,V5,read,rows,sha,sample,write,save,hashlib,np,Image
from so_sanh_nghien_cuu import load
from inference import baseline_mask,torch
from audit_pairs import photo_provenance, splits
from trough import supported_mask, enhanced_view
from nhieu_camera import disturb
from photo_consensus import consensus_mask
from photo_center_path import center_path_mask, supported_center_path
from time import perf_counter

def center(row):
    idx=np.flatnonzero(row)
    if len(idx) and idx[-1]-idx[0]+1==len(idx):
        return (idx[-1]+idx[0])/2

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',choices=('val','test'),default='test')
    parser.add_argument('--reviewed-only',action='store_true')
    parser.add_argument('--candidate',help='Checkpoint folder name under thu_nghiem_anh_that')
    args=parser.parse_args()
    split=args.split
    if args.reviewed_only and split!='test':
        parser.error('--reviewed-only requires the TEST split')
    splits()
    torch.set_num_threads(1)
    root=ROOT/'thu_nghiem_anh_that'
    mixed=rows(root/'gd4_mix/manifest.csv')
    model_rows=mixed
    keys=('id','split','pixel_sha256','label_sha256')
    def photo_records(manifest):
        return {tuple(r[key] for key in keys) for r in manifest if r['domain']=='real'}
    if photo_records(mixed)!=photo_records(rows(root/'extended_cpu/manifest.csv')):
        raise ValueError('The checkpoints do not share the same source-photo splits')
    if args.reviewed_only:
        from duyet_nhan_that import load as load_review_decisions
        reviews=load_review_decisions()
        selected=[]
        for row in mixed:
            if row['domain']!='real' or row['split']!=split:
                continue
            decision=reviews.get(row['id'],{})
            if decision.get('decision')!='REVIEW_OK':
                continue
            for key in ('pixel_sha256','label_sha256'):
                if decision.get(key)!=row[key]:
                    raise ValueError(f'Ảnh hoặc nhãn {row["id"]} đã đổi kể từ khi rà soát.')
            selected.append(row)
        if not selected:
            raise ValueError('Chưa có ảnh TEST nào có nhãn đã được xác nhận.')
        mixed=selected
    models={name:load(tag) for name,tag in [('AI','gd4_mix'),('AI_anh_nguon','extended_cpu')]}
    if args.candidate:
        if not args.candidate.startswith('visibility_') or not args.candidate.isidentifier():
            parser.error('--candidate must be a visibility checkpoint folder name')
        candidate_manifest=rows(root/args.candidate/'manifest.csv')
        if photo_records(candidate_manifest)!=photo_records(rows(root/'gd4_mix/manifest.csv')):
            raise ValueError('Candidate does not share the original source-photo splits')
        models['AI_nhieu']=load(args.candidate)
    settings=read(V5/'ket_qua/holdout/settings_val.json')['baseline']
    category='photo_test_reviewed' if args.reviewed_only else 'photo_validation' if split=='val' else 'photo_test'
    out=ROOT/category/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    records=[]
    stress=[]
    path_times=[]
    page=['<!doctype html><meta charset="utf-8"><title>TEST ảnh nguồn</title><style>body{font:18px system-ui;margin:4%;background:#132333;color:white}img{width:min(100%,960px)}</style><h1>TEST ảnh nguồn · nhãn tạm</h1><p>Ảnh gốc thu nhỏ | Tâm nhãn vàng | AI xanh | B4 đỏ. Đơn vị px trên ảnh 160 × 120. Chỉ so các hàng có một tâm nhãn. Hàng dự đoán trống hoặc nhiều dải tính mất.</p>']
    page.append('<p>Cột thứ năm (tím): AI chỉ huấn luyện bằng ảnh nguồn, dùng cùng các tập ảnh nguồn.</p>')
    if args.reviewed_only:
        page[0]=page[0].replace('nhãn tạm','nhãn đã rà')
        page.append('<p>Chỉ tính ảnh TEST có xác nhận nhãn. Nhóm được ưu tiên rà soát có thể tập trung vào ca khó.</p>')
    if args.reviewed_only:
        provenance, known_development, development_count = photo_provenance(model_rows, mixed)
        for record in provenance:
            decision = reviews[record['id']]
            record.update(review_decision=decision['decision'],
                          reviewed_label_sha256=decision['label_sha256'])
        known_test = sum(bool(r['physical_group']) for r in provenance)
        overlaps = sum(bool(r['exact_pixels_in_development'] or r['same_origin_in_development']
                            or r['near_ids_in_development'] or r['physical_group_in_development'])
                       for r in provenance)
        write(out/'photo_provenance.csv', provenance)
        save(out/'photo_provenance.json', dict(
            reviewed_test=len(provenance), known_physical_test=known_test,
            development_photos=development_count, known_physical_development=known_development,
            test_with_overlap_indicators=overlaps,
            physical_independence=('manifest_groups_disjoint' if
                                   known_test==len(provenance) and known_development==development_count and not overlaps
                                   else 'unverified'),
        ))
        page.append(f'<p>Physical workpiece recorded: {known_test}/{len(provenance)} TEST, '
                    f'{known_development}/{development_count} train/validation. '
                    f'Overlap indicators: {overlaps}. <a href="photo_provenance.csv">Sources (CSV)</a></p>')
    for r in mixed:
        if r['domain']!='real' or r['split']!=split:continue
        i=int(r['id'])
        lp=V5/'nhan_da_ra'/f'AR1_{i:04d}.json'
        with Image.open(V5/'data'/r['image']) as f: im=f.convert('RGB')
        if sha(lp)!=r['label_sha256'] or hashlib.sha256(im.tobytes()+str(im.size).encode()).hexdigest()!=r['pixel_sha256']:
            raise ValueError(f'Changed photo or label {i}')
        label=read(lp)
        # Reviewed evaluation must score the exact label revision verified above.
        if split=='test' and i==466 and not args.reviewed_only:
            from sua_nhan_466 import SAVED, read_correction
            if SAVED.is_file():
                label['centerline_segments']=read_correction(r,im.size)
        x,band,valid,gt=sample(im,label)
        gray=x.astype('float32')/255
        with torch.inference_mode():
            probabilities={name:net(torch.from_numpy(gray)[None,None]).sigmoid()[0,0].numpy()
                         for name,(net,cfg) in models.items()}
        predictions={name:p >= models[name][1]['threshold'] for name,p in probabilities.items()}
        threshold=models['AI'][1]['threshold']
        start=perf_counter()
        path_mask=center_path_mask(probabilities['AI'],x,threshold)
        path_times.append((perf_counter()-start)*1000)
        consensus=consensus_mask(x, models['AI_anh_nguon'], models['AI'])
        ai=predictions['AI']
        source_only=predictions['AI_anh_nguon']
        supported_path=supported_center_path(path_mask,ai,source_only)
        b4=baseline_mask(gray,**settings)
        base=np.repeat(x[:,:,None],3,axis=2)
        pics=[base]
        overlays=[(gt,[255,210,0]),(ai,[0,220,160]),(b4,[255,83,88]),(source_only,[195,132,255]),
                  (consensus,[93,207,255]),(path_mask,[255,160,62]),(supported_path,[250,250,250])]
        if args.candidate:
            candidate_threshold=models['AI_nhieu'][1]['threshold']
            candidate_path=center_path_mask(probabilities['AI_nhieu'],x,candidate_threshold)
            overlays.append((predictions['AI_nhieu'],[0,240,230]))
            overlays.append((candidate_path,[255,200,110]))
        for m,color in overlays:
            a=base.copy()
            a[m.astype(bool)&valid]=color
            if m is path_mask or m is supported_path or (args.candidate and m is candidate_path):
                observed=(m&valid).any(axis=1)
                rows_with_image=valid.any(axis=1)
                a[rows_with_image&~observed,:3]=[255,83,88]
            pics.append(a)
        Image.fromarray(np.hstack(pics)).save(out/f'{i}.png')
        clean_methods={'AI':ai,'AI_anh_nguon':source_only,'B4':b4,'AI_dong_thuan':consensus,
                       'AI_duong_tam':path_mask,'AI_duong_tam_loc':supported_path}
        if args.candidate:
            clean_methods['AI_nhieu']=predictions['AI_nhieu']
            clean_methods['AI_nhieu_duong_tam']=candidate_path
        for name,m in clean_methods.items():
            errors=[]
            total=0
            for truth,pred in zip(gt,m.astype(bool)&valid):
                t=center(truth)
                if t is None:continue
                total+=1
                p=center(pred)
                if p is not None: errors.append(abs(p-t))
            records.append(dict(id=i,method=name,kind=r['kind'],rows=total,found=len(errors),
                within5=sum(int(e<=5) for e in errors),sum_px=float(sum(errors)),max_px=max(errors,default=None)))
        counts={r['method']: f"{r['within5']}/{r['rows']}" for r in records[-len(clean_methods):]}
        page.append(f'<p>Quy hoach dong {counts["AI_duong_tam"]} · '
                    f'Quy hoach dong co loc {counts["AI_duong_tam_loc"]} · Vach do: hang khong co tam.</p>')
        if args.candidate:
            page.append(f'<p>Hai cot cuoi · Tinh chinh nhieu {counts["AI_nhieu"]} · '
                        f'Tinh chinh nhieu va tim duong {counts["AI_nhieu_duong_tam"]}</p>')
        page.append(f'<p>ID {i} · Số hàng trong ±5 px · GD4 mix {counts["AI"]} · B4 {counts["B4"]} · '
                    f'AI ảnh nguồn {counts["AI_anh_nguon"]} · AI đồng thuận {counts["AI_dong_thuan"]}</p>'
                    '<p>Gốc | Nhãn | GD4 mix | B4 | AI ảnh nguồn | AI đồng thuận</p>'
                    f'<img loading="lazy" src="{i}.png" alt="Đối chiếu dự đoán với nhãn ảnh {i}">')
        truth=[(j,t) for j,line in enumerate(gt) if (t:=center(line)) is not None]
        rgb=np.repeat(x[:,:,None],3,axis=2)
        for case in ('sach','local','toi','khoi','mo','tia','loa'):
            frame=Image.fromarray(disturb(rgb,case,25)[:,:,0])
            normal=enhanced_view(frame)
            def infer_probability(image,name):
                net,cfg=models[name]
                tensor=torch.from_numpy(np.asarray(image,dtype='float32')/255)[None,None]
                with torch.inference_mode():
                    return net(tensor).sigmoid()[0,0].numpy()
            mixed_prob=probabilities['AI'] if case=='sach' else infer_probability(frame,'AI')
            raw=mixed_prob>=threshold
            source=source_only if case=='sach' else infer_probability(frame,'AI_anh_nguon')>=models['AI_anh_nguon'][1]['threshold']
            decoded=path_mask if case=='sach' else center_path_mask(mixed_prob,np.asarray(frame),threshold)
            filtered=supported_path if case=='sach' else supported_center_path(decoded,raw,source)
            classic=b4 if case=='sach' else baseline_mask(np.asarray(frame,dtype='float32')/255,**settings)
            dark=supported_mask(frame,raw)
            normalized=supported_mask(normal,infer_probability(normal,'AI')>=threshold)
            methods={'AI':raw,'B4':classic,'AI_ranh_toi':dark,'AI_chuan_hoa':normalized,
                     'AI_hai_model':dark,'AI_B4':dark,'AI_phoi_hop_anh_sang':dark,
                     'AI_anh_nguon':source,
                     'AI_duong_tam':decoded,'AI_duong_tam_loc':filtered,
                     'AI_dong_thuan':consensus if case=='sach' else consensus_mask(
                         np.asarray(frame),models['AI_anh_nguon'],models['AI'])}
            if args.candidate:
                candidate_prob=probabilities['AI_nhieu'] if case=='sach' else infer_probability(frame,'AI_nhieu')
                methods['AI_nhieu']=candidate_prob>=candidate_threshold
                methods['AI_nhieu_duong_tam']=candidate_path if case=='sach' else center_path_mask(
                    candidate_prob,np.asarray(frame),candidate_threshold)
            for name,m in methods.items():
                errors=[]
                for j,t in truth:
                    p=center(m[j]&valid[j])
                    other={'AI_hai_model':source,'AI_B4':classic,'AI_phoi_hop_anh_sang':normalized}.get(name)
                    if other is not None:
                        q=center(other[j]&valid[j])
                        # Only fuse a unique matching centre. Illumination correction
                        # may recover a row where the original model returned nothing.
                        if name=='AI_phoi_hop_anh_sang':
                            p=q if p is None else p if q is None else (p+q)/2 if abs(p-q)<=3 else None
                        else:
                            p=(p+q)/2 if p is not None and q is not None and abs(p-q)<=3 else None
                    if p is not None:
                        errors.append(abs(p-t))
                stress.append(dict(case=case,method=name,id=i,total=len(truth),found=len(errors),
                                   within5=sum(e<=5 for e in errors),error_sum=sum(errors),
                                   max_px=max(errors,default=None)))
    summary={}
    for name in dict.fromkeys(r['method'] for r in records):
        a=[r for r in records if r['method']==name]
        n=sum(r['rows'] for r in a)
        k=sum(r['found'] for r in a)
        summary[name]=dict(images=len(a),unscorable=sum(not r['rows'] for r in a),rows=n,lost_pct=100*(n-k)/n if n else None,
            mae_px=sum(r['sum_px'] for r in a)/k if k else None,max_px=max((r['max_px'] for r in a if r['found']),default=None),
            within5_all_pct=100*sum(r['within5'] for r in a)/n if n else None)
    write(out/'photos.csv',records)
    save(out/'summary.json',summary)
    save(out/'path_latency.json',{'images':len(path_times),
         'p95_postprocess_ms':float(np.percentile(path_times,95))})
    stats=[]
    for case,method in dict.fromkeys((r['case'],r['method']) for r in stress):
        group=[r for r in stress if r['case']==case and r['method']==method]
        n=sum(r['total'] for r in group)
        found=sum(r['found'] for r in group)
        if not n:
            continue
        stats.append(dict(case=case,method=method,rows=n,lost_pct=100*(n-found)/n,
                          within5_pct=100*sum(r['within5'] for r in group)/n,
                          mae_px=sum(r['error_sum'] for r in group)/found if found else None,
                          max_px=max((r['max_px'] for r in group if r['found']),default=None)))
    write(out/'stress_by_image.csv',stress)
    write(out/'stress_summary.csv',stats)
    ranked=[]
    for method in dict.fromkeys(r['method'] for r in stats):
        visible=[r for r in stats if r['method']==method and r['case']!='loa']
        white=next(r for r in stats if r['method']==method and r['case']=='loa')
        ranked.append(dict(method=method,mean_within5_pct=float(np.mean([r['within5_pct'] for r in visible])),
                           mean_lost_pct=float(np.mean([r['lost_pct'] for r in visible])),
                           white_false_center_pct=100-white['lost_pct']))
    ranked.sort(key=lambda r:(r['white_false_center_pct'],-r['mean_within5_pct'],r['mean_lost_pct']))
    write(out/'ranking.csv',ranked)
    if split=='val':
        page[0]=page[0].replace('TEST','VALIDATION')
    page.insert(1,f'<p><a href="stress_summary.csv" style="color:white">CSV đối chứng 7 tổ hợp và 7 điều kiện</a> '
                  f'· <a href="ranking.csv" style="color:white">Xếp hạng</a> (nhiễu mô phỏng trên tập {split.upper()}).</p>')
    (out/'index.html').write_text(''.join(page),encoding='utf-8')
    print(out,summary)

if __name__=='__main__': main()
