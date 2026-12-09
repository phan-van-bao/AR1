"""Paired GD4 evaluation using the same production image-to-world pipeline.

Synthetic ground truth is reserved for scoring; no prediction uses the label.
"""
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image
from live_engine import ROOT, detector, lateral_at_station

DATA = ROOT / 'data_gd4_1200'
METHODS = ('AI', 'B4', 'AI_no_refinement')


def read_split(name):
    with (DATA / f'{name}_candidates.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    return [row for row in rows if row['split'] == name and row['candidate_for_mm'] == '1']


def summarize(rows):
    errors = [float(r['error_mm']) for r in rows if r['error_mm'] is not None]
    times = [float(r['latency_ms']) for r in rows]
    n = len(rows)
    return {'total': n, 'found': len(errors), 'lost': n-len(errors),
            'lost_pct': 100*(n-len(errors))/n if n else None,
            'mae_found_mm': float(np.mean(errors)) if errors else None,
            'max_found_mm': max(errors, default=None),
            'within_1mm_all_pct': 100*sum(e<=1 for e in errors)/n if n else None,
            'latency_mean_ms': float(np.mean(times)) if times else None,
            'latency_p95_ms': float(np.percentile(times,95)) if times else None,
            'deadline_50ms_missed_pct': 100*sum(t>=50 for t in times)/n if n else None,
            'detector_fps_equivalent': 1000/float(np.mean(times)) if times else None}


def evaluate(rows, split, methods):
    result = []
    for entry in rows:
        label = json.loads((DATA / entry['label_path']).read_text(encoding='utf-8'))
        camera = label['camera']
        pose = SimpleNamespace(cam_xpos=np.asarray([camera['origin_m']]),
                               cam_xmat=np.asarray([np.asarray(camera['rotation']).reshape(-1)]))
        with Image.open(DATA / entry['image_path']) as img:
            rgb = np.asarray(img.convert('RGB'))
        target = label['geometry']['geometry_target_xyz_m']
        x, y = map(float, target[:2])
        for name, measure in methods.items():
            started = perf_counter()
            points, valid, _ = measure(rgb, pose, camera['fy'], False)
            latency = (perf_counter()-started)*1000
            # X is the scoring station, fixed by synthetic camera geometry.
            # The groove lateral coordinate Y is never used to choose a detection.
            station_y = lateral_at_station(points, x) if valid else None
            prediction = station_y*1000 if station_y is not None else None
            result.append({'split':split, 'sample_id':entry['sample_id'],
                           'group_id':entry['group_id'], 'shape':entry['shape'],
                           'effect':entry['active_effect'], 'method':name,
                           'station_x_mm':x*1000, 'gt_y_mm':y*1000, 'predicted_y_mm':prediction,
                           'lateral_error_mm':prediction-y*1000 if prediction is not None else None,
                           'error_mm':abs(prediction-y*1000) if prediction is not None else None,
                           'found':prediction is not None, 'latency_ms':latency})
    return result


def main():
    from audit_pairs import splits
    print(splits())
    groups = {}
    for split in ('train','val','test'):
        groups[split] = {r['group_id'] for r in read_split(split)}
    overlap = {f'{a}_{b}':sorted(groups[a]&groups[b]) for a,b in
               (('train','val'),('train','test'),('val','test'))}
    if any(overlap.values()):
        raise RuntimeError(f'Data leakage across candidate groups: {overlap}')
    methods = {'AI':detector('AI'), 'B4':detector('B4'),
               'AI_no_refinement':detector('AI', refine=False)}
    # Warm-up: excluded from timing, using one VAL image and no ground-truth coordinate.
    val = read_split('val')
    test = read_split('test')
    if not val or not test:
        raise RuntimeError('Missing VAL or TEST geometry candidates')
    entry = val[0]
    label = json.loads((DATA/entry['label_path']).read_text(encoding='utf-8'))
    cam = label['camera']
    pose = SimpleNamespace(cam_xpos=np.asarray([cam['origin_m']]),
                           cam_xmat=np.asarray([np.asarray(cam['rotation']).reshape(-1)]))
    with Image.open(DATA/entry['image_path']) as img:
        rgb = np.asarray(img.convert('RGB'))
    for measure in methods.values():
        measure(rgb,pose,cam['fy'],False)
    out = ROOT/'ket_qua_nghiem_thu_ai_b4'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    all_rows=[]
    for split, items in (('val',val),('test',test)):
        all_rows.extend(evaluate(items,split,methods))
    with (out/'tung_anh.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(all_rows[0]))
        writer.writeheader();writer.writerows(all_rows)
    summary={'scope':'GD4 synthetic VAL/TEST only; same live detector and geometry-only ground truth for all methods.',
             'timing':'Warm-up excluded; perf_counter around detector, not camera capture, GUI, MuJoCo or command output; FPS equivalent is not closed-loop FPS.',
             'scoring':'Interpolate predicted Y at the reference X between points less than 8 mm apart; no extrapolation. Missing/ambiguous path counts as lost; MAE and max are conditional on found; within_1mm_all includes lost.',
             'ablation':'AI_no_refinement disables only local dark-valley center refinement; same checkpoint and mask.',
             'group_overlap':overlap, 'by_split':{}}
    for split in ('val','test'):
        subset=[r for r in all_rows if r['split']==split]
        summary['by_split'][split]={}
        for method in METHODS:
            subset_method=[r for r in subset if r['method']==method]
            by_effect=defaultdict(list)
            by_shape=defaultdict(list)
            for row in subset_method:
                by_effect[row['effect']].append(row)
                by_shape[row['shape']].append(row)
            summary['by_split'][split][method]={
                'overall':summarize(subset_method),
                'by_effect':{k:summarize(v) for k,v in sorted(by_effect.items())},
                'by_shape':{k:summarize(v) for k,v in sorted(by_shape.items())}}
    (out/'ket_qua.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('OUTPUT',out,flush=True)
    for split in ('val','test'):
        for method in METHODS:
            print(split,method,summary['by_split'][split][method]['overall'],flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
