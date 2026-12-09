"""Read-only historical simulation log audit. Not a control test."""
import csv,json,math,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def percentile(values,p):
    values=sorted(values);i=(len(values)-1)*p;lo=math.floor(i);hi=math.ceil(i)
    return values[lo]+(values[hi]-values[lo])*(i-lo)

def audit(root=ROOT/'ket_qua_live'):
    result=[]
    for path in sorted(root.glob('*/summary.json')):
        s=json.loads(path.read_text(encoding='utf-8-sig'))
        with (path.parent/'camera.csv').open(encoding='utf-8-sig',newline='') as f:r=list(csv.DictReader(f))
        t=[float(x['decision_ms']) for x in r]
        if not t or any(not math.isfinite(x) or x<0 for x in t):raise ValueError(f'Invalid times: {path}')
        result.append(dict(run=path.parent.name,shape=s['shape'],method=s['method'],case=s['case'],reason=s['reason'],camera_hz=s['camera_hz'],render_hz=s['render_hz'],n=len(t),processed=s['processed'],count_matches=len(t)==s['processed'],p95_ms=percentile(t,.95),p95_matches=abs(percentile(t,.95)-s['p95_ms'])<1e-5,over_50_ms=sum(x>50 for x in t),over_100_ms=sum(x>100 for x in t),camera_20hz_observed=s['camera_hz']>=20))
    return result

def main():
    r=audit();print(json.dumps({'scope':'Historical virtual simulation logs only; no rerun or acceptance','runs':r,'n_runs':len(r),'camera_mean_hz':statistics.mean(x['camera_hz'] for x in r),'render_mean_hz':statistics.mean(x['render_hz'] for x in r),'frames':sum(x['n'] for x in r),'over_50_ms':sum(x['over_50_ms'] for x in r),'over_100_ms':sum(x['over_100_ms'] for x in r)},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
