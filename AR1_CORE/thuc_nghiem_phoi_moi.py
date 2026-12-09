"""Reproducible unseen workpiece trials; geometry is hidden from the controller."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
if __name__=='__main__':
    from gl_start import prime
    prime()
from live_engine import ROOT, Session
from phoi_gd3 import SHAPES,JOINTS


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--reverse',action='store_true')
    p.add_argument('--crossing',action='store_true')
    p.add_argument('--auto-joint',action='store_true')
    p.add_argument('--warp-mm',type=float,default=0.)
    p.add_argument('--shapes',nargs='+',choices=SHAPES,default=['song'])
    p.add_argument('--joints',nargs='+',choices=JOINTS,default=['giap-moi'])
    p.add_argument('--seeds',nargs='+',type=int,default=[17,23,31])
    p.add_argument('--full-course', action='store_true')
    p.add_argument('--paired-glare', action='store_true')
    p.add_argument('--lighting-matrix', action='store_true')
    p.add_argument('--cases',nargs='+',choices=('sach','local','ho-quang-loc','loa-cuoi-duong','loa-keo-dai','mat-anh'))
    p.add_argument('--blackout',action='store_true',help='Block the camera for 500 ms at 40 percent of the weld')
    p.add_argument('--speeds',nargs='+',type=int,choices=(5,10,15,20,25),default=[15])
    p.add_argument('--repeat',type=int,default=1)
    args=p.parse_args()
    if not 0<=args.warp_mm<=1:p.error('warp-mm must be in [0,1]')
    if args.reverse or args.crossing or args.auto_joint or args.warp_mm:
        args.full_course=True
    if args.cases and (args.lighting_matrix or args.paired_glare):
        p.error('Select either explicit cases or a preset')
    if args.blackout and (not args.cases or set(args.cases)-{'sach','local','ho-quang-loc'}):
        p.error('Use --blackout with --cases sach, local or ho-quang-loc')
    if args.repeat<1 or len(set(args.speeds))!=len(args.speeds):
        p.error('Use positive repeat and distinct speeds')
    if args.lighting_matrix and args.paired_glare:
        p.error('Select one lighting experiment')
    if len(set(args.seeds))!=len(args.seeds):p.error('Seed trùng nhau')
    out=ROOT/'thu_phoi_moi'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    cases=('sach','loa','khoi','tia','mo','mat-anh')
    records=[]
    trials = [(seed, case) for i,seed in enumerate(args.seeds)
              for case in (('sach','loa') if args.paired_glare else (cases[i%len(cases)],))]
    if args.lighting_matrix:
        args.full_course=True
        trials=[(seed,case) for seed in args.seeds for case in ('sach','local','ho-quang-loc')]
    if args.cases:
        args.full_course=True
        trials=[(seed,case) for seed in args.seeds for case in args.cases]
    schedule=[(rep,seed,case,speed) for rep in range(1,args.repeat+1)
              for seed,case in trials for speed in (args.speeds if rep%2 else args.speeds[::-1])]
    for rep,seed,case,speed,shape,joint in [(*row,shape,joint) for row in schedule
                                           for shape in args.shapes for joint in args.joints]:
        s=Session(full_course=args.full_course)
        s.speed_mm_s=speed
        s.reverse,s.crossing,s.auto_joint,s.warp_mm=args.reverse,args.crossing,args.auto_joint,args.warp_mm
        s.blackout_at_40=args.blackout
        s.run(shape,'AI',case,None,'closed',seed,joint)
        if s.error:
            result=dict(seed=seed,case=case,status='ERROR',detail=s.error)
        else:
            r=s.result
            result=dict(seed=seed,case=case,status=r['reason'],mae_mm=r['mae_mm'],
                        max_mm=r['max_mm'],fresh_hz=r['fresh_hz'],p95_ms=r['p95_ms'],
                        no_center_pct=r['no_center_pct'],missed=r['missed'],
                        full_course=args.full_course, tracked_x_pct=r['tracked_x_pct'],
                        live_no_center_pct=r['live_no_center_pct'], lost_decision_pct=r['lost_decision_pct'],
                        blank_frames=sum(e['blank_frames'] for e in r['dropout_events']),
                        recovered_events=r['recovered_events'],
                        recovery_max_ms=max((e['recovery_ms'] for e in r['dropout_events']
                                             if e['recovery_ms'] is not None),default=None),
                        quality20=r['quality20'],log_folder=str(s.folder.relative_to(ROOT.parent)))
            if args.full_course:
                from nghiem_thu_he_thong import official_failures
                failures=official_failures(dict(r,lighting=case))
                if args.auto_joint and r['detected_joint']!=joint:failures.append('joint_mismatch')
                if r['reason']=='END' and args.crossing and r['crossing_max_mm'] is None:
                    failures.append('missing_crossing_samples')
                if r['reason']=='END' and args.warp_mm and (r['z_mae_mm'] is None or
                        r['z_mae_mm']>.25 or r['z_max_mm']>.5):
                    failures.append('height_error')
                if args.blackout and (not result['blank_frames'] or
                        result['recovered_events']!=len(r['dropout_events'])):
                    failures.append('blackout_recovery_not_verified')
                result.update(acceptance_pass=not failures,failures=';'.join(failures))
            result.update(command_p95_ms=r.get('capture_to_command_p95_ms'),
                          detected_joint=r['detected_joint'],crossing_max_mm=r['crossing_max_mm'],
                          z_mae_mm=r['z_mae_mm'],z_max_mm=r['z_max_mm'],
                          accepted_sources=r.get('accepted_sources',{}),
                          live_frames=r['live_frame_count'],missing_center_frames=r['live_no_center_count'],
                          outage_travel_mm=r.get('outage_travel_mm'),
                          inference_threads=r['inference_threads'],rtf=r['rtf'])
        result.update(speed_mm_s=speed,repeat=rep,blackout_at_40=args.blackout,shape=shape,joint=joint)
        result.update(reverse=args.reverse,crossing=args.crossing,auto_joint=args.auto_joint,warp_mm=args.warp_mm)
        records.append(result)
        (out/'runs.json').write_text(json.dumps(records,indent=2,default=float),encoding='utf-8')
        print(seed,case,result,flush=True)
    with (out/'ket_qua.csv').open('w',encoding='utf-8-sig',newline='') as f:
        columns=list(dict.fromkeys(k for row in records for k in row))
        writer=csv.DictWriter(f,fieldnames=columns)
        writer.writeheader();writer.writerows(records)
    report=dict(scope='New MuJoCo workpieces generated from fixed seeds after model training; GT is scoring-only. No physical validation.',
                cases=records,passed=sum(bool(r.get('acceptance_pass' if args.full_course else 'quality20')) for r in records),total=len(records),
                warning='An end-to-end performance claim is limited to the specified simulation seeds and conditions; each failed trial remains in the report.')
    (out/'ket_qua.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('THU_PHOI_MOI',out,flush=True)
    return int(args.full_course and report['passed'] != len(records))


if __name__=='__main__':raise SystemExit(main())
