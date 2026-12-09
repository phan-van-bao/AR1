"""AR1 launcher: preserve results, resume verified stages, never bypass HOLD."""
import argparse, hashlib, json, os, subprocess, sys
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent
TESTS={'gd4':'kiem_thu_tinh_gd4.py','train':'kiem_thu_ai_gd4_sim.py','gate':'kiem_thu_gate_ai_sim.py','gd6':'kiem_thu_gd6.py','gd6v3':'kiem_thu_gd6_v3.py','gd7':'kiem_thu_gd7_gd8.py','gd9':'kiem_thu_gd9.py','live':'kiem_thu_live.py','train_cu':'kiem_thu_ai_gd4.py','v6':'kiem_thu_v6.py'}
MODES={'live':('giao_dien_ar1_live.py',['--project',str(ROOT)]),'check-live':('giao_dien_ar1_live.py',['--project',str(ROOT),'--check-only']),'replay':('giao_dien_ar1_gd9.py',['--project',str(ROOT),'--mode','gui']),'demo':('demo_nhan_dien_ar1.py',['--project',str(ROOT)]),'gd6':('danh_gia_ai_gd6.py',['--project',str(ROOT),'--out','ket_qua_gd6']),'fresh':('gd7_gd8_mujoco.py',['--project',str(ROOT),'--mode','fresh','--out','ket_qua_gd7_fresh']),'loop':('gd7_gd8_mujoco.py',['--project',str(ROOT),'--mode','loop','--out','ket_qua_gd7_gd8']),'verify':('giao_dien_ar1_gd9.py',['--project',str(ROOT),'--mode','verify','--out','ket_qua_gd9'])}
STAGES={'gd6':('ket_qua_gd6','READY_FOR_FRESH_SIMULATION_TESTS'),'fresh':('ket_qua_gd7_fresh','READY_FOR_VIRTUAL_LOOP'),'loop':('ket_qua_gd7_gd8','READY_FOR_DEMO_REVIEW'),'verify':('ket_qua_gd9',None)}
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def report(stage): return ROOT/STAGES[stage][0]/'summary.json'
def ready(stage):
    try:
        r=read(report(stage)); gate=STAGES[stage][1]
        if r.get('status')!='PASS' or (gate and r.get('next_gate')!=gate): return False,f"{r.get('status')} / {r.get('next_gate','')}: {r.get('error','')}"
        ck=sha(ROOT/'ket_qua_ai_sim/best.pt'); tr=read(ROOT/'ket_qua_ai_sim/summary.json'); g=sha(ROOT/'danh_gia_ai_gd6.py'); m=sha(ROOT/'data_gd4_1200/manifest_gd4.csv')
        if tr.get('status')!='PASS' or ck!=tr['best_sha256'] or m!=tr['context']['gd4_sha256']: return False,'training evidence differs'
        if stage=='gd6': return (r.get('checkpoint_sha256')==ck and r.get('guard_code_sha256')==g,'checkpoint/guard source check')
        if not ready('gd6')[0]: return False,'GD6 not ready'
        if stage in ('fresh','loop'):
            e=r['evidence']; ok=e['checkpoint_sha256']==ck and e['gd6_sha256']==sha(report('gd6')) and e['guard_code_sha256']==g and e['script_sha256']==sha(ROOT/'gd7_gd8_mujoco.py') and e['gd4_manifest_sha256']==m
            if stage=='loop': ok=ok and ready('fresh')[0] and r['fresh_report_sha256']==sha(report('fresh'))
            return ok,'benchmark evidence check'
        if not ready('loop')[0]: return False,'loop not ready'
        h=r['files_sha256']; return all(h[k+'/summary.json']==sha(report(k)) for k in ('gd6','fresh','loop')) and h['train/summary.json']==sha(ROOT/'ket_qua_ai_sim/summary.json') and h['train/best.pt']==ck,'verify evidence check'
    except (OSError,ValueError,KeyError,TypeError) as e: return False,str(e)
def execute(file,args):
    if not file.is_file(): print('BLOCKED: Missing',file); return 1
    env=os.environ.copy(); env['PYTHONUTF8']='1'; env['PYTHONIOENCODING']='utf-8'; env['PYTHONPATH']=str(ROOT)+os.pathsep+env.get('PYTHONPATH','')
    return subprocess.run([sys.executable,str(file),*args],cwd=ROOT,env=env).returncode
def run_mode(mode,args=()):
    f,a=MODES[mode]; return execute(ROOT/f,a+list(args))
def archive(stage):
    d=ROOT/STAGES[stage][0]; new=d.with_name(d.name+'_backup_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')); d.rename(new); print('BACKUP:',new,flush=True)
def run_stage(stage,retry=False,extra=()):
    idx=list(STAGES).index(stage)
    for prior in list(STAGES)[:idx]:
        ok,msg=ready(prior)
        if not ok: print('HOLD:',prior,msg,flush=True); return 2
    ok,msg=ready(stage)
    if ok: print('SKIP VERIFIED:',stage,flush=True); return 0
    if (ROOT/STAGES[stage][0]).exists():
        if not retry: print('HOLD:',stage,msg,'| use --retry to archive old result and rerun',flush=True); return 2
        archive(stage)
    rc=run_mode(stage,extra); ok,msg=ready(stage)
    if rc or not ok: print('HOLD:',stage,msg,'| see',report(stage),flush=True); return rc or 2
    print('READY:',stage,flush=True); return 0
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('mode',choices=['test','all','status',*MODES]); p.add_argument('args',nargs=argparse.REMAINDER); a=p.parse_args(); args=a.args
    if a.mode=='test':
        if not args or args[0] not in TESTS: p.error('test: '+', '.join(TESTS))
        key,*extra=args; path=ROOT/'KIEM_THU'/TESTS[key]; path=path if path.is_file() else ROOT/TESTS[key]; return execute(path,(['--project',str(ROOT)] if key in ('train','train_cu','gd6','gd6v3','gd7') else [])+extra)
    if a.mode=='status':
        for stage in STAGES:
            ok,msg=ready(stage); print(stage, 'READY' if ok else 'HOLD',msg)
        return 0
    if a.mode=='all':
        if args: p.error('all takes no extra arguments')
        for path in ('ket_qua_ai_sim/best.pt','ket_qua_ai_sim/summary.json','data_gd4_1200/manifest_gd4.csv'):
            if not (ROOT/path).is_file(): print('BLOCKED: Missing',path); return 1
        for stage in STAGES:
            rc=run_stage(stage,retry=True)
            if rc: print('Offline image demo: python chay_ar1.py demo (not a passed live simulation)'); return rc
        rc=run_mode('check-live'); return rc or run_mode('live')
    if a.mode in STAGES:
        retry='--retry' in args; return run_stage(a.mode,retry,[x for x in args if x!='--retry'])
    return run_mode(a.mode,args)
if __name__=='__main__': raise SystemExit(main())
