import csv, json, statistics
from collections import defaultdict, Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)

def splits():
    rows=list(read(ROOT/'thu_nghiem_anh_that/gd4_mix/manifest.csv'))
    counts=Counter(r['domain']+'_'+r['split'] for r in rows)
    for name in ('val','test'):
        for r in read(ROOT/f'data_gd4_1200/{name}_candidates.csv'):
            if r['split']==name and r['candidate_for_mm']=='1':
                rows.append(dict(group='SIM_'+r['group_id'],pixel_sha256=r['pixel_sha256'],split=name))
    for key in ('group','pixel_sha256'):
        seen=defaultdict(set)
        for r in rows:
            seen[r[key]].add(r['split'])
        if '' in seen or any(len(v)>1 for v in seen.values()):
            raise ValueError('Missing or overlapping manifest '+key)
    return dict(counts)


def photo_provenance(model_rows, selected):
    """Trace the actual checkpoint split; similarity groups are not workpiece IDs."""
    source_manifest = json.loads((ROOT/'AR1_TRAIN_V5/chia_tap/manifest.json').read_text(encoding='utf-8-sig'))
    sources = {str(row['id']): row for row in source_manifest}
    photos = [row for row in model_rows if row['domain'] == 'real']
    development = [row for row in photos if row['split'] in ('train', 'val')]
    development_ids = {row['id'] for row in development}
    development_pixels = {row['pixel_sha256'] for row in development}
    development_origins = {(sources[row['id']]['source'], sources[row['id']]['origin'])
                           for row in development if row['id'] in sources and sources[row['id']]['origin']}
    known_groups = {row['physical_group_id'].strip() for row in source_manifest
                    if str(row['id']) in development_ids and row['physical_group_id'].strip()}
    near_development = defaultdict(set)
    for pair in read(ROOT/'ra_soat_600/near_pairs.csv'):
        a, b = pair['id_a'], pair['id_b']
        if a in development_ids:
            near_development[b].add(a)
        if b in development_ids:
            near_development[a].add(b)
    records = []
    for row in selected:
        source = sources.get(row['id'], {})
        group = source.get('physical_group_id', '').strip()
        origin = source.get('origin', '')
        records.append(dict(
            id=row['id'], split=row['split'], source=row['source'], origin=origin,
            archive_member=source.get('member', ''), source_archive=source.get('source_zip', ''),
            physical_group=group, similarity_group=row['group'],
            exact_pixels_in_development=row['pixel_sha256'] in development_pixels,
            same_origin_in_development=bool(origin and (row['source'], origin) in development_origins),
            near_ids_in_development='|'.join(sorted(near_development[row['id']])),
            physical_group_in_development=bool(group and group in known_groups),
        ))
    return records, sum(bool(sources.get(row['id'], {}).get('physical_group_id', '').strip())
                        for row in development), len(development)


def data_audit():
    counts = splits()
    review = ROOT/'ra_soat_600'
    manifest = list(read(review/'review_manifest.csv'))
    actual = {r['id']:r['split'] for r in read(ROOT/'thu_nghiem_anh_that/gd4_mix/manifest.csv')
              if r['domain']=='real'}
    pairs = list(read(review/'near_pairs.csv'))
    crossed = [r for r in pairs if r['id_a'] in actual and r['id_b'] in actual
               and actual[r['id_a']]!=actual[r['id_b']]]
    decisions_path = review/'review_decisions.json'
    decisions = json.loads(decisions_path.read_text(encoding='utf-8')) if decisions_path.exists() else {}
    test = [r for r in manifest if actual.get(r['id'])=='test']
    verified_test = [r for r in test if decisions.get(r['id'],{}).get('decision')=='REVIEW_OK'
                     and decisions[r['id']].get('label_sha256')==r['label_sha256']
                     and decisions[r['id']].get('pixel_sha256')==r['pixel_sha256']]
    simulation = list(read(ROOT/'data_gd4_1200/manifest_gd4.csv'))
    print(json.dumps(dict(
        gd4_mix_counts=counts,
        source_photos=len(manifest),
        source_labels=dict(Counter(r['label_status'] for r in manifest)),
        source_test_photos=len(test),
        source_test_reviewed_ok=len(verified_test),
        source_test_with_known_workpiece=sum(bool(r['physical_group'].strip()) for r in test),
        known_near_pairs_crossing_gd4_mix_split=len(crossed),
        simulation_frames=len(simulation),
        simulation_workpiece_groups=len({r['group_id'] for r in simulation}),
    ),indent=2))
    return int(bool(crossed))

def trace(folder):
    accepted={r['capture_s'] for r in read(folder/'camera.csv') if r['decision']=='Hợp lệ'}
    points={}
    for r in read(folder/'vision_points.csv'):
        if r['capture_s'] not in accepted:
            raise ValueError('Rejected source')
        points[round(float(r['measured_x_mm'])*10),r['capture_s']]=float(r['measured_y_mm'])
    checked=0
    summary=folder/'summary.json'
    shifts=json.loads(summary.read_text(encoding='utf-8-sig')).get('observed_corrections',[]) if summary.exists() else []
    for shift in shifts:
        if 'first_tcp_index' not in shift:
            raise ValueError('Legacy shift log lacks TCP timing. Repeat the shifted trial.')
        if str(shift['capture_s']) not in accepted:
            raise ValueError('Rejected shift source')
    for index,r in enumerate(read(folder/'tcp.csv')):
        if not r['x_mm_at_capture_s']:
            if float(r['delta_command_mm'])!=0: raise ValueError('Missing source')
            continue
        xy=[]
        for key in r['x_mm_at_capture_s'].split('|'):
            x,t=key.split('@')
            # The confirming image already measures the new position.
            offset=sum(s['shift_mm'] for s in shifts
                       if index>=s['first_tcp_index'] and float(t)<s['capture_s'])
            xy.append((float(x),points[round(float(x)*10),t]+offset))
        if len(xy)==2:
            (a,b),(c,d)=xy
            y=b+(d-b)*(float(r['target_x_mm'])-a)/(c-a)
        else:
            y=statistics.median(v for _,v in xy)
        if not abs(y-float(r['vision_target_y_mm']))<1e-6:
            raise ValueError('Target mismatch')
        checked+=1
    return checked

def audit(out):
    report={'manifest_counts':splits(),'targets_reconstructed':{}}
    for r in read(out/'ket_qua.csv'):
        if r.get('log_folder'):
            n=trace(ROOT.parent/r['log_folder'])
            if not n and r['status']=='END': raise ValueError('Empty completed run')
            report['targets_reconstructed'][r['log_folder']]=n
    (out/'audit.json').write_text(json.dumps(report,indent=2))
    render(out)
    print(report)

def render(out):
    from html import escape
    html=["""<!doctype html><meta charset="utf-8"><title>AR1 · Đối chứng</title>
    <style>body{font:16px system-ui;margin:4%;color:#17334a}td,th{padding:10px;text-align:right;border-bottom:1px solid #ddd}th{background:#16465a;color:white}a{color:#006779}tr:hover{background:#effafa}</style>
    <h1>Hai thuật toán trên cùng phôi MuJoCo</h1>
    <p>Mở từng lượt để xem đường TCP và ảnh. Các chỉ số sai số chỉ tính trên đoạn đã đi. Dừng sớm luôn trượt.</p>
    <table><tr>"""]
    for col in ['Phôi','Ánh sáng','Cách','Kết thúc','MAE mm','Max mm','Mất tâm %','Đo mới Hz','P95 ms','Nhịp đạt','Đạt chung','Log']:
        html.append(f'<th>{col}</th>')
    for r in read(out/'ket_qua.csv'):
        html.append('</tr><tr>')
        ok=r.get('quality20')=='True' and float(r.get('max_mm') or 'inf')<=1
        vals=[r['seed'],dict(loa='Trắng toàn ảnh',local='Lóa cục bộ',sach='Thường')[r['case']],r['method'],r['status']]
        vals += [format(float(r[k]),'.3f') if r.get(k) else '—' for k in ['mae_mm','max_mm','no_center_pct','fresh_hz','p95_ms']]
        vals += ['Có' if r.get('soft20')=='True' else 'Không','Có' if ok else 'Không']
        html.extend('<td>'+escape(v)+'</td>' for v in vals)
        if r.get('log_folder'):
            path=(ROOT.parent/r['log_folder']).name
            html.append(f'<td><a href="../../ket_qua_live/{escape(path)}/bang_chung.html">Xem</a></td>')
    html.append("""</tr></table><p>Nhịp đạt khi hoàn tất, ≥20 đo mới/s, P95 ảnh đến quyết định &lt;50 ms, tốc độ mô phỏng 0,95–1,05 lần đồng hồ thực.
    Đạt chung còn yêu cầu mất tâm và từ chối mỗi loại ≤5%, max TCP ≤1 mm. Đây là ngưỡng thử của dự án.
    tracking_pass xét cả max TCP. Camera có thể mất tâm khi mỏ còn dùng đoạn đã quét.
    Cùng phôi và chế độ nhiễu, ảnh từng lượt phụ thuộc quỹ đạo và lịch chụp. Không gồm hiển thị Tk.</p>
    <a href="audit.json">Kiểm tra nguồn mục tiêu</a> · <a href="ket_qua.csv">CSV</a>""")
    (out/'index.html').write_text(''.join(html),encoding='utf-8')

if __name__=='__main__':
    import sys
    if '--data' in sys.argv:
        raise SystemExit(data_audit())
    audit(max((ROOT/'paired').glob('*/ket_qua.csv')).parent)
