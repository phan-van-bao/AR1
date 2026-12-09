"""AR1: run existing GD3.1 acceptance tests in a new folder, simulation only."""
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def load_report(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--out', type=Path, default=None)
    a = p.parse_args()
    root = a.project.resolve()
    out = (a.out or Path('nghiem_thu_render_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
    out = (root / out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    required = ['cartesian.xml', 'hieu_chuan.py', 'phoi_gd3.py', 'anh_sang_gd3.py',
                'nhieu_gd3.py', 'mo_phong_gd3.py', 'kiem_tra_gd3.py',
                'kiem_tra_nhieu_render_gd3.py']
    missing = [name for name in required if not (root / name).is_file()]
    report = {'status': 'BLOCKED', 'project': str(root), 'missing_files': missing,
              'scope': 'Simulation render acceptance only; no training or closed-loop control',
              'checks': {}, 'visual_review': 'PENDING', 'training_approved': False}

    def run(name, script, args, report_file, artifacts, validate):
        cmd = [sys.executable, str(root / script), '--project', str(root), *map(str, args)]
        log = out / (name + '.log')
        print('\nRUN:', name, flush=True)
        with log.open('w', encoding='utf-8') as f:
            ret = subprocess.run(cmd, cwd=root, stdout=f, stderr=subprocess.STDOUT)
        print(log.read_text(encoding='utf-8', errors='replace'), flush=True)
        result = {'exit_code': ret.returncode, 'log': log.name, 'status': 'FAIL'}
        try:
            data = load_report(report_file)
            result['report'] = str(report_file.relative_to(out))
            if data.get('status') == 'BLOCKED':
                result['status'] = 'BLOCKED'
            elif ret.returncode == 0 and validate(data) and all(x.is_file() and x.stat().st_size > 0 for x in artifacts):
                result['status'] = 'PASS'
            else:
                result['error'] = 'Report, exit code or required artifacts did not meet acceptance criteria'
        except Exception as e:
            result['error'] = str(e)
        report['checks'][name] = result
        return result['status']

    if not missing:
        base, effects, demo = out/'geometry', out/'effects', out/'demo'
        def valid_geometry(d):
            names = ('mesh_geometry', 'noise_profiles', 'gd2_config_unchanged', 'mujoco_render')
            c = d['checks']
            return (d['status']=='PASS' and all(c[n]['status']=='PASS' for n in names)
                    and c['mesh_geometry']['details']['meshes_checked']==180
                    and len(c['noise_profiles']['details']['cases'])==15
                    and c['mujoco_render']['details']['frames']==60)
        first = run('geometry', 'kiem_tra_gd3.py', ['--mode','all','--out',base],
                    base/'kiem_tra_gd3_1.json', [base/'noise_static.png',base/'thang_giap-moi_clean.png'], valid_geometry)
        if first == 'PASS':
            second = run('effects','kiem_tra_nhieu_render_gd3.py',['--out',effects],
                         effects/'kiem_tra_nhieu_render.json', [effects/'all_profiles.png',effects/'sequence_fixed_camera.gif',effects/'camera_clean.png'],
                         lambda d: d['status']=='PASS' and d['details']['profiles_checked']==15 and d['details']['sequence_frames']==45)
            if second == 'PASS':
                run('demo','mo_phong_gd3.py',['--shape','song','--joint','giap-moi','--light','lech','--case','chuoi','--frames','45','--variable-gap','--out',demo],
                    demo/'summary.json',[demo/'preview.gif',demo/'frames.csv',*[demo/f'frame_{i:03d}.png' for i in range(45)]],
                    lambda d: d['frames']==45 and d['mode']=='POSE_SWEEP_NOT_CONTROL' and d['command_latency_ms'] is None)
        states = [v['status'] for v in report['checks'].values()]
        report['status'] = 'FAIL' if 'FAIL' in states else 'BLOCKED' if 'BLOCKED' in states else 'PASS' if len(states)==3 and all(s=='PASS' for s in states) else 'BLOCKED'
    (out/'nghiem_thu_tong_hop.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print('RESULT:',report['status'],'OUTPUT:',out,flush=True)
    if missing: print('MISSING:',', '.join(missing))
    print('Visual review remains pending; no training approval.')
    return 0 if report['status']=='PASS' else 1


if __name__=='__main__':
    raise SystemExit(main())
