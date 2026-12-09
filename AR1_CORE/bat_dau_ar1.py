"""AR1 one-command launcher. Simulation only. Never changes acceptance thresholds.
Reuse complete training evidence; recover missing pretraining stages with visual review.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime

HERE = Path(__file__).resolve().parent
class Hold(RuntimeError):
    pass

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def stamp():
    return datetime.now().strftime('%Y%m%d_%H%M%S_%f')

def require(ok, message):
    if not ok:
        raise Hold(message)

def report_pass(p, expected='PASS'):
    r = read(p)
    require(r.get('status') == expected, f'{p}: {r.get("status")} / {r.get("error", "") }')
    return r

def archive(p):
    p = Path(p)
    if p.exists():
        q = p.with_name(p.name + '_backup_' + stamp())
        p.rename(q)
        print('BACKUP:', q, flush=True)
        return q

def confirm(message):
    try:
        return input(message + ' [Y/YES = dat, N/NO = dung]: ').strip().casefold() in {'y','yes'}
    except EOFError:
        return False

def review(paths, prompt):
    for p in paths:
        require(p.exists(), 'Missing review artifact: ' + str(p))
        print('REVIEW:', p, flush=True)
        if os.name == 'nt':
            try:
                os.startfile(str(p))
            except OSError as e:
                print('Open manually:', e, flush=True)
    require(confirm(prompt), 'Visual review not confirmed. Existing outputs are preserved.')

def execute(root, script, *args):
    env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    env['PYTHONPATH'] = str(root) + os.pathsep + env.get('PYTHONPATH', '')
    cmd = [sys.executable, str(root / script), *map(str, args)]
    print('RUN:', script, *args, flush=True)
    rc = subprocess.run(cmd, cwd=root, env=env).returncode
    require(rc == 0, f'{script} exit={rc}. See its output/report. No later step was started.')

def training_state(root):
    """Lightweight prerequisite check; GD6 still replays the full dataset audit."""
    folder = root / 'ket_qua_ai_sim'
    if not folder.exists():
        return 'MISSING', 'No training folder'
    try:
        tr = report_pass(folder / 'summary.json')
        ctx = tr['context']
        g4 = root / 'data_gd4_1200'
        checks = [
            (folder / 'best.pt', tr['best_sha256']),
            (g4 / 'manifest_gd4.csv', ctx['gd4_sha256']),
            (g4 / 'kiem_tra_gd4.json', ctx['gd4_verify_sha256']),
            (Path(ctx['gd3_manifest']), ctx['gd3_sha256']),
        ]
        for p, h in checks:
            require(p.is_file() and sha(p) == h, 'Missing or changed evidence: ' + str(p))
        require(Path(ctx['gd4_manifest']).resolve() == (g4/'manifest_gd4.csv').resolve(), 'Original GD4 path changed')
        require(ctx.get('data_scope') == 'GD4_SIMULATION_ONLY', 'Unexpected training scope')
        require(all(tr['checks'].values()) and bool(tr['checks']), 'Training checks not accepted')
        for name, key in [('train_ai_gd4_sim.py','script_sha256'),('AR1_TRAIN_V5/model.py','model_sha256'),('hieu_chuan.py','calibration_sha256')]:
            require(sha(root/name)==ctx[key], 'Training source changed: '+name)
        return 'READY', 'Training PASS; checkpoint and linked hashes match'
    except (OSError, ValueError, KeyError, TypeError, Hold) as e:
        return 'INVALID', str(e)

def gd4_state(root):
    g4 = root / 'data_gd4_1200'
    if not g4.exists():
        return None, 'No GD4 folder'
    try:
        total = report_pass(g4/'nghiem_thu_tong_hop_gd4.json')
        v = report_pass(g4/'kiem_tra_gd4.json')
        s = report_pass(g4/'summary.json')
        c = read(g4/'context.json')['evidence']
        m = Path(c['manifest']).resolve()
        rr = Path(c['render_report']).resolve()
        require(total.get('pretrain_mm_coverage_ok') is True and v.get('pretrain_mm_coverage_ok') is True, 'GD4 coverage not accepted')
        require(c['scope']=='GD4_SIMULATION_ONLY', 'Unexpected GD4 scope')
        require(sha(g4/'manifest_gd4.csv') == s['manifest_sha256'] == v['manifest_sha256'], 'GD4 manifest changed')
        require(sha(g4/'context.json') == s['context_sha256'] == v['context_sha256'], 'GD4 context changed')
        require(sha(m)==c['manifest_sha256'] and sha(m.parent/'summary.json')==c['summary_sha256'] and sha(rr)==c['render_sha256'], 'GD3/render evidence changed')
        return m, 'Existing GD4 evidence found; full audit still required'
    except (OSError, ValueError, KeyError, TypeError, Hold) as e:
        return None, str(e)

def gd2_ready(folder):
    try:
        for n, count in [('kiem_tra_mujoco.json',4),('kiem_tra_render.json',5)]:
            r = report_pass(folder/n)
            require(len(r['checks'])==count and all(x['status']=='PASS' for x in r['checks'].values()), 'GD2 checks incomplete')
        return all((folder/n).is_file() for n in ('legacy_quarantine_view.csv','legacy_frame_checks.csv'))
    except (OSError, ValueError, KeyError, TypeError, Hold):
        return False

def latest_valid_render(root):
    for d in sorted(root.glob('nghiem_thu_render_*'),key=lambda x:x.name,reverse=True):
        try:
            r = report_pass(d/'nghiem_thu_tong_hop.json')
            if all(r['checks'][k]['status']=='PASS' for k in ('geometry','effects','demo')) and all((d/n).is_file() for n in ('effects/all_profiles.png','demo/preview.gif')):
                return d
        except (OSError,ValueError,KeyError,TypeError,Hold):
            continue
    return None

def check_deps():
    require(sys.version_info >= (3,11), 'Python 3.11+ required')
    missing = [m for m in ('numpy','PIL','torch','scipy','shapely','matplotlib','mujoco') if importlib.util.find_spec(m) is None]
    require(not missing, 'Missing Python modules: '+', '.join(missing)+'. Run python -m pip install -r requirements.txt in project (keep existing CUDA torch).')

def prepare(root, dataset):
    state, msg = training_state(root)
    print('TRAIN:', state, msg, flush=True)
    if state == 'READY':
        return
    g4 = root/'data_gd4_1200'
    trained = root/'ket_qua_ai_sim'
    audit = root/'audit_ai_sim'
    manifest, why = gd4_state(root)
    print('GD4:', why, flush=True)
    if manifest is None:
        if dataset is not None:
            require(dataset.is_dir(), 'Missing explicitly requested V3 dataset: '+str(dataset))
        else:
            require((root/'AR1_TRAIN_V5/data/danh_sach_600.csv').is_file(), 'Missing bundled V5 catalog')
            print('REFERENCE: bundled V5 only; no V3 comparison; old images excluded from training',flush=True)
        require((root/'thich_nghi/best.pt').is_file(), 'Missing initial checkpoint thich_nghi/best.pt')
    require((root/'thich_nghi/best.pt').is_file(), 'Missing initial checkpoint thich_nghi/best.pt')
    check_deps()
    # Never silently replace a trained checkpoint, even if its linked evidence is broken.
    if state == 'INVALID':
        require(confirm('Existing training evidence is incomplete/invalid. Archive it and train again?'), 'Training retained. Restore missing evidence or rerun and confirm archival.')
    if manifest is None and g4.exists():
        require(confirm('Existing GD4 is incomplete/invalid. Archive it and generate again?'), 'GD4 retained.')
    # All destructive-looking actions are reversible renames, never deletes.
    if trained.exists(): archive(trained)
    if manifest is None:
        if g4.exists(): archive(g4)
        gd2 = root/'ket_qua_nghiem_thu_gd2'
        if not gd2_ready(gd2):
            if gd2.exists(): archive(gd2)
            execute(root,'nghiem_thu_gd2.py','--project',root,'--mode','all','--out',gd2)
            require(gd2_ready(gd2),'GD2 report incomplete')
        else: print('SKIP: existing GD2 PASS; downstream audits still verify it',flush=True)
        render = latest_valid_render(root)
        if render is None:
            render = root/('nghiem_thu_render_'+stamp())
            execute(root,'nghiem_thu_render_gd3_1.py','--project',root,'--out',render)
            report_pass(render/'nghiem_thu_tong_hop.json')
        review([render/'effects/all_profiles.png',render/'demo/preview.gif'],'GD3.1: inspect actual render and GIF; confirm only if accepted')
        integration = root/('ket_qua_gd3_3_'+stamp())
        rr = render/'nghiem_thu_tong_hop.json'
        source_args=['--dataset',dataset] if dataset is not None else ['--bundled-reference-only']
        execute(root,'tich_hop_du_lieu_gd3_3.py','--project',root,*source_args,'--gd2',gd2,'--render-report',rr,'--visual-review-pass','--out',integration)
        report_pass(integration/'summary.json')
        manifest=integration/'manifest_gd3.csv'
        execute(root,'chay_gd4.py','--project',root,'--gd3-manifest',manifest,'--render-report',rr,'--visual-review-pass','--out',g4)
        manifest, why = gd4_state(root)
        require(manifest is not None,'GD4 not accepted: '+why)
    require((root/'thich_nghi/best.pt').is_file(),'Missing initial checkpoint')
    review([g4/'all_profiles.png',g4/'images',g4/'labels',g4/'centerline_masks'], 'GD4: inspect actual images, masks and labels; confirm only if accepted')
    if audit.exists(): archive(audit)
    base=['--project',root,'--gd3-manifest',manifest,'--gd4-dir',g4,'--visual-review-pass']
    execute(root,'train_ai_gd4_sim.py',*base,'--mode','audit','--out',audit)
    report_pass(audit/'summary.json','AUDIT_PASS')
    execute(root,'train_ai_gd4_sim.py',*base,'--mode','train','--init',root/'thich_nghi/best.pt','--epochs','25','--batch','8','--device','auto','--out',trained)
    state,msg=training_state(root)
    require(state=='READY','Training not accepted: '+msg)
    print('TRAIN READY: existing and new outputs retained. Back up project before replacing any files.',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,help='Optional external V3; default uses bundled V5 reference only')
    p.add_argument('--status',action='store_true')
    p.add_argument('--prepare-only',action='store_true',help='Stop after training prerequisites are ready')
    a=p.parse_args()
    root=HERE
    try:
        require((root/'chay_ar1.py').is_file(),'Put this file in the existing AR1 project')
        if a.status:
            print('TRAIN:',*training_state(root)); print('GD4:',gd4_state(root)[1]); execute(root,'chay_ar1.py','status'); return 0
        prepare(root,a.dataset.resolve() if a.dataset else None)
        if not a.prepare_only:
            check_deps()
            execute(root,'chay_ar1.py','all')
        return 0
    except (Hold,OSError,ValueError,KeyError,TypeError,KeyboardInterrupt) as e:
        print('HOLD:',e,flush=True)
        print('No result was deleted or marked PASS by this launcher. See the failing stage report.',flush=True)
        print('Tu thu muc ngoai: python AR1.py demo (can checkpoint da dat)',flush=True)
        return 2

if __name__=='__main__':
    raise SystemExit(main())
