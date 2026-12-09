"""Reproducible simulated closed-loop comparison; never labels a real camera test."""
import argparse
from datetime import datetime
import csv
import json

if __name__=='__main__':
    from gl_start import prime
    prime()
from live_engine import OBSERVATION_TIMEOUT, ROOT, Session
from nhieu_camera import LATE_OUTAGE
from anh_sang_phoi import extract

CASES = [
    ('thang', 'AI', 'sach'),
    ('thang', 'B4', 'sach'),
    ('song', 'AI', 'sach'),
    ('song', 'B4', 'sach'),
    ('song', 'AI', 'loa'),
    ('song', 'AI', 'mat-anh'),
    ('photo', 'AI', 'sach'),
]

def official_failures(row):
    if row['lighting'] in ('loa-keo-dai', LATE_OUTAGE):
        stopped = row.get('reason') in ('TIMEOUT','GAP')
        travel = row.get('outage_travel_mm')
        # Older logs used a fixed 15 mm/s feed rate.
        limit = row.get('speed_mm_s',15)*OBSERVATION_TIMEOUT+1.5
        observed_outage = travel is not None and 0 <= travel <= limit
        was_tracking = row.get('nonzero_lateral_commands',0)>0
        return [] if stopped and observed_outage and was_tracking else ['expected_stop_after_observation_loss']
    checks = (
        ('course_not_completed', row.get('reason')=='END'),
        ('fresh_hz_below_20', row.get('fresh_hz',0)>=20),
        ('decision_p95_unavailable_or_at_least_50_ms',
         row.get('p95_ms') is not None and row['p95_ms']<50),
        ('rtf_outside_range', .95<=row.get('rtf',0)<=1.05),
        ('coverage_below_95_pct', row.get('tracked_x_pct',0)>=95),
        ('tcp_max_unavailable_or_above_1_mm',
         row.get('max_mm') is not None and row['max_mm']<=1),
        ('live_frame_quality_gate_failed', row.get('quality20') is True),
        ('arc_not_captured', not row['lighting'].startswith('ho-quang') or
         row.get('arc_capture_count',0)>0),
    )
    return [name for name, passed in checks if not passed]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--full-course',action='store_true')
    parser.add_argument('--strict',action='store_true')
    parser.add_argument('--arc-comparison',action='store_true')
    parser.add_argument('--refinement-comparison',action='store_true')
    parser.add_argument('--stability',action='store_true')
    parser.add_argument('--repeat',type=int,default=1)
    args=parser.parse_args()
    full_course=args.full_course or args.arc_comparison or args.refinement_comparison or args.stability
    if args.strict and not full_course:
        parser.error('--strict requires --full-course')
    experiments=sum((args.stability,args.arc_comparison,args.refinement_comparison))
    if args.repeat<1 or experiments>1:
        parser.error('Provide a positive repeat count and select one experiment')
    category = ('do_on_dinh' if args.stability else
                'doi_chung_tinh_chinh' if args.refinement_comparison else
                'doi_chung_ho_quang' if args.arc_comparison else
                'nghiem_thu_chinh_thuc' if full_course else 'nghiem_thu_he_thong')
    out=ROOT/category/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    path=None
    if not full_course:
        photo=ROOT/'AR1_TRAIN_V5/data/images/AR1_0004_KAGGLE_straight.png'
        try:
            path=extract(photo,210,250,out/'anh_mau')
        except Exception as exc:
            (out/'photo_error.txt').write_text(str(exc),encoding='utf-8')
    records=[]
    cases = CASES if not full_course else [
        ('thang','AI','sach'), ('song','AI','sach'), ('song','AI','ho-quang-loc'),
        ('song','AI','local'),
        ('song','AI','mat-anh'), ('song','AI','loa-keo-dai'), ('song','AI',LATE_OUTAGE),
    ]
    trials = [(shape,method,lighting,'closed') for shape,method,lighting in cases]
    if args.arc_comparison:
        trials = [('song','AI','sach','closed'), ('song','AI','ho-quang','closed'),
                  ('song','AI','ho-quang-loc','closed'), ('song','B4','ho-quang-loc','closed'),
                  ('song','AI','ho-quang-loc','open')]
    if args.refinement_comparison:
        trials = [('song',method,lighting,'closed')
                  for lighting in ('sach','ho-quang-loc')
                  for method in ('AI','AI_no_refinement')]
    trials = [(*trial,'giap-moi') for trial in trials]
    if args.stability:
        trials = [('song','AI','ho-quang-loc','closed','giap-moi'),
                  ('song','AI',LATE_OUTAGE,'closed','giap-moi'),
                  ('thang','AI','ho-quang-loc','closed','chu-v')]
    repeat_count = 3 if args.refinement_comparison else args.repeat
    schedule = ((trial, repeat+1) for repeat in range(repeat_count) for trial in trials)
    for (shape,method,lighting,control,joint), repeat in schedule:
        row=dict(shape=shape,method=method,lighting=lighting,control=control,joint=joint,repeat=repeat)
        if shape=='photo' and path is None:
            row.update(reason='PHOTO_EXTRACT_FAILED',error='Cannot reconstruct sample photo')
        else:
            s=Session(full_course=full_course)
            s.run(shape,method,lighting,path if shape=='photo' else None,control=control,
                  seed=repeat if args.refinement_comparison else None,joint=joint)
            if s.error:
                row.update(reason='ERROR',error=s.error)
            else:
                row.update(s.result)
                row['log_directory']=str(s.folder.relative_to(ROOT))
                for stage,delay in s.result.get('timing_stage_p95_ms',{}).items():
                    row[f'p95_{stage}_ms']=delay
        if full_course and control=='closed':
            failures=official_failures(row)
            row['acceptance_pass']=not failures
            row['acceptance_failures']=';'.join(failures)
        records.append(row)
        (out/'runs.json').write_text(json.dumps(records,ensure_ascii=False,indent=2,allow_nan=False,default=float),encoding='utf-8')
        print(f"#{repeat} {joint}/{shape}/{method}/{lighting}/{control}: {row['reason']}  MAE={row.get('mae_mm')}  fresh={row.get('fresh_hz')}  P95={row.get('p95_ms')}  {row.get('acceptance_failures','')}",flush=True)
    columns=['repeat','seed','joint','shape','method','lighting','control','reason',
             'outage_start_x_mm','outage_travel_mm','mae_mm','max_mm','no_center_pct',
             'live_no_center_pct','tracked_x_span_mm','tracked_x_pct',
             'start_offset_from_plan_mm','end_offset_from_plan_mm',
             'seam_start_untracked_mm','seam_end_untracked_mm',
             'start_lateral_error_mm','end_lateral_error_mm',
             'lost_decision_pct','cached_pct','p95_ms','max_ms','command_source_frames',
             'p95_capture_prepare_ms','p95_worker_wait_ms','p95_inference_ms','p95_decision_after_inference_ms',
             'capture_to_command_p95_ms','capture_to_command_max_ms','camera_hz','fresh_hz',
             'arc_capture_count','arc_clipped_pct_p95','render_hz','rtf',
             'soft20','quality20','acceptance_pass','acceptance_failures','log_directory','error']
    with (out/'so_sanh.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore')
        writer.writeheader();writer.writerows(records)
    if args.refinement_comparison:
        print('PAIRED_SEED_SUMMARY: same geometry seed for both methods; 3 geometry seeds per lighting',flush=True)
        for lighting in ('sach','ho-quang-loc'):
            for method in ('AI','AI_no_refinement'):
                group=[r for r in records if r['lighting']==lighting and r['method']==method]
                maes=[r['mae_mm'] for r in group if r.get('mae_mm') is not None]
                p95s=[r['p95_ms'] for r in group if r.get('p95_ms') is not None]
                maxes=[r['max_mm'] for r in group if r.get('max_mm') is not None]
                passed=sum(bool(r.get('acceptance_pass')) for r in group)
                print(f"SUMMARY {lighting}/{method}: n={len(group)}, completed={sum(r.get('reason')=='END' for r in group)}, "
                      f"mean_MAE_mm={sum(maes)/len(maes) if maes else None}, "
                      f"worst_max_mm={max(maxes) if maxes else None}, "
                      f"mean_P95_ms={sum(p95s)/len(p95s) if p95s else None}, "
                      f"acceptance={passed}/{len(group)}",flush=True)
        baseline=[r for r in records if r['method']=='AI']
        default_pass=all(r.get('acceptance_pass') for r in baseline)
        print('AI_DEFAULT_ACCEPTANCE:',default_pass,flush=True)
        print('REFINEMENT_COMPARISON_COMPLETED:',not any(r.get('reason')=='ERROR' for r in records),flush=True)
        print('REPORT:',out,flush=True)
        return int(any(r.get('reason')=='ERROR' for r in records))
    if args.arc_comparison:
        print('REPORT:',out,flush=True)
        return int(any(r['reason']=='ERROR' for r in records))
    if args.stability:
        print('REPORT:',out,flush=True)
        return int(not all(row['acceptance_pass'] for row in records))
    success=all(r['reason']=='END' for r in records if r['lighting']=='sach' and r['method']=='AI')
    if full_course:
        clean = [r for r in records if r['lighting']=='sach']
        sustained = [r for r in records if r['lighting'] in ('loa-keo-dai', LATE_OUTAGE)]
        success = (success and all(r.get('tracked_x_pct',0)>=95 and r.get('max_mm') is not None and r['max_mm']<=1
                                   for r in clean)
                   and all(r['acceptance_pass'] for r in sustained))
    print('REPORT:',out, 'CLEAN_AI_COMPLETED:',success,flush=True)
    if full_course:
        strict_pass=all(row['acceptance_pass'] for row in records)
        print('FULL_ACCEPTANCE:',strict_pass,flush=True)
        if args.strict:
            success=strict_pass
    print('Kết quả chỉ trên phôi MuJoCo; ảnh mẫu ngoài đời không được kiểm chứng độc lập.',flush=True)
    return 0 if success else 1


if __name__=='__main__':
    raise SystemExit(main())
