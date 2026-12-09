"""Benchmark including both MuJoCo renders, without desktop widgets."""
from live_engine import Session,ROOT,json,datetime
from auto_route import route

def main():
    out=ROOT/'bench20'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    tests=[('song','AI','sach')]*3+[('thang','AI','sach'),('thang','B4','sach'),
                                    ('song','AI','loa-keo-dai'),('photo','AI','sach')]
    records=[]
    for shape,method,case in tests:
        path=None
        if shape=='photo':
            path=route(ROOT/'AR1_TRAIN_V5/data/images/AR1_0004_KAGGLE_straight.png',210,250,out/'photo')
        s=Session()
        s.run(shape,method,case,path)
        if s.error:
            raise RuntimeError(s.error)
        records.append(dict(log=s.folder.name,**s.result))
        (out/'runs.json').write_text(json.dumps(records,indent=2))
        print(records[-1],flush=True)
    return all(r['soft20'] for r in records if r['case']=='sach' and r['method']=='AI') and records[5]['reason']=='TIMEOUT'

if __name__=='__main__':
    raise SystemExit(0 if main() else 1)
