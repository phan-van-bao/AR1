"""Generate and independently verify GD4, using existing technical GD3.3 audit only.
No source changes, label approval, or training. Python 3.11+.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=Path('.'))
    p.add_argument('--gd3-manifest',type=Path,required=True)
    p.add_argument('--render-report',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('data_gd4_1200'))
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--visual-review-pass',action='store_true')
    a=p.parse_args()
    root=a.project.resolve(); out=(root/a.out).resolve()
    manifest=(root/a.gd3_manifest).resolve(); render=(root/a.render_report).resolve()
    if not a.visual_review_pass:
        p.error('Inspect GD3.1 images and GIFs, then explicitly declare --visual-review-pass')
    if out.exists(): p.error('Output already exists; use a new --out (no overwrite)')
    for f in (manifest,manifest.parent/'summary.json',render,root/'sinh_du_lieu_gd4.py'):
        if not f.is_file(): p.error('Missing: '+str(f))
    env=os.environ.copy(); env.update(PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
    base=[sys.executable,str(root/'sinh_du_lieu_gd4.py'),'--project',str(root),'--out',str(out)]
    def run(args):
        return subprocess.run(base+args,cwd=root,env=env).returncode
    rc=run(['--mode','generate','--gd3-manifest',str(manifest),'--render-report',str(render),'--seed',str(a.seed),'--simulation-only','--visual-review-pass'])
    generation=read(out/'summary.json') if (out/'summary.json').is_file() else {}
    result={'scope':'GD4_SIMULATION_ONLY','generation_status':generation.get('status','BLOCKED'),'generation_exit_code':rc,'verification_status':'NOT_RUN','training_gate':'HOLD','old_data_training_approved':False,'status':'BLOCKED'}
    if rc==0 and generation.get('status')=='PASS':
        rc=run(['--mode','verify']); verified=read(out/'kiem_tra_gd4.json') if (out/'kiem_tra_gd4.json').is_file() else {}
        result.update(verification_status=verified.get('status','BLOCKED'),verification_exit_code=rc,pretrain_mm_coverage_ok=verified.get('pretrain_mm_coverage_ok',False),status='PASS' if rc==0 and verified.get('status')=='PASS' else 'FAIL')
    elif generation.get('status')=='FAIL': result['status']='FAIL'
    result['note']='PASS means generated dataset technical acceptance only; GD4 visual review and training adapter still required'
    if out.is_dir():
        (out/'nghiem_thu_tong_hop_gd4.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2)); print('RESULT:',result['status'],'OUTPUT:',out)
    return 0 if result['status']=='PASS' else 1

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8',errors='backslashreplace')
    raise SystemExit(main())
