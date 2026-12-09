"""Reproducible unseen workpiece trials; geometry is hidden from the controller."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from live_engine import ROOT, Session


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,default=[503,504])
    args=p.parse_args()
    if len(set(args.seeds))!=len(args.seeds):p.error('Seed trùng nhau')
    out=ROOT/'paired'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    cases=('sach','loa','khoi','tia','mo','mat-anh')
    records=[]
    for seed,case,method in ((s,c,m) for s in args.seeds for c in ('sach','local','loa')
                             for m in (('AI','B4') if s%2 else ('B4','AI'))):
        s=Session()
        s.run('song',method,case,None,'closed',seed)
        if s.error:
            result=dict(seed=seed,case=case,status='ERROR',detail=s.error)
        else:
            r=s.result
            result=dict(seed=seed,case=case,status=r['reason'],mae_mm=r['mae_mm'],
                        max_mm=r['max_mm'],fresh_hz=r['fresh_hz'],p95_ms=r['p95_ms'],
                        no_center_pct=r['no_center_pct'],missed=r['missed'],
                        quality20=r['quality20'],log_folder=str(s.folder.relative_to(ROOT.parent)))
        result['method']=method
        if not s.error:
            result.update(tracking_pass=r['tracking_pass'], tcp_over_1mm_pct=r['tcp_over_1mm_pct'], camera_station_failure_pct=r['camera_station_failure_pct'], soft20=r['soft20'], rejected_pct=r['lost_decision_pct'])
        records.append(result)
        print(seed,case,result,flush=True)
    with (out/'ket_qua.csv').open('w',encoding='utf-8-sig',newline='') as f:
        columns=list(dict.fromkeys(k for row in records for k in row))
        writer=csv.DictWriter(f,fieldnames=columns)
        writer.writeheader();writer.writerows(records)
    report=dict(scope='New MuJoCo workpieces generated from fixed seeds after model training; GT is scoring-only. No physical validation.',
                cases=records,passed=sum(bool(r.get('tracking_pass')) for r in records),total=len(records),
                warning='An end-to-end performance claim is limited to the specified simulation seeds and conditions; each failed trial remains in the report.')
    (out/'ket_qua.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('THU_PHOI_MOI',out,flush=True)
    from audit_pairs import audit
    audit(out)
    return int(any(r["status"]=="ERROR" for r in records))


if __name__=='__main__':raise SystemExit(main())
