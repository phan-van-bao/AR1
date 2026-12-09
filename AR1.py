"""AR1 standalone - simulation only, no updater or external project needed."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
CORE=Path(__file__).resolve().parent/'AR1_CORE'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',nargs='?',default='station',choices=['advanced-test','recovery-test','sample','photo-test','photo-test-reviewed','photo-route-audit','photo-val','paired','station','show-demo','official','photo-demo','official-test','official-test-strict','refinement-test','data-audit','course-eval','proof','evidence-test','realism-test','calibration-sensitivity','acceptance','studio','observe','start','all','prepare','status','demo','live','replay','test','legacy-test','view3d','check-log','gui-test','audit-real','compare-real','review-real','review-label','review-test','review-15','check-label','inspect-image','review-priority','audit-priority','priority-report','plan-real','train-real-research','train-mixed-research','research-report','compare-research','extended-report','image-lab','live-report','merge-check','auto-image','auto-image-report','mixed-legacy-report','train-legacy-research'])
    p.add_argument('--dataset',type=Path,help='Optional original V3 folder for comparison; default bundled V5')
    p.add_argument('--source',type=Path,help='Optional read-only trained project for studio or view3d')
    p.add_argument('--gd4',type=Path,help='Existing GD4 dataset for offline mixed image research')
    p.add_argument('--epochs',type=int,default=25,help='Epochs for offline image research only')
    p.add_argument('--candidate',help='Visibility checkpoint to include in photo evaluation')
    p.add_argument('--visibility',action='store_true',help='Fine-tune GD4 mix on synthetic visibility disturbances')
    p.add_argument('--arc', action='store_true', help='Hồ quang trong demo hoặc thí nghiệm đối chứng')
    p.add_argument('--stability',action='store_true',help='Kiểm tra hồ quang, mất ảnh cuối đường và rãnh chữ V')
    p.add_argument('--repeat',type=int,default=1,help='Số lượt lặp mỗi cấu hình nghiệm thu nghiêm ngặt')
    a=p.parse_args()
    if a.arc and a.mode not in ('show-demo','official-test'):
        p.error('--arc is only supported with show-demo or official-test')
    if a.repeat<1 or ((a.stability or a.repeat!=1) and a.mode!='official-test-strict'):
        p.error('--stability and positive --repeat are supported with official-test-strict')
    if a.visibility and a.mode!='train-mixed-research':
        p.error('--visibility is only for train-mixed-research')
    if a.candidate and a.mode not in ('photo-test','photo-test-reviewed','photo-val'):
        p.error('--candidate is only for photo-test, photo-test-reviewed or photo-val')
    candidate_args=['--candidate',a.candidate] if a.candidate else []
    if a.source and a.mode=='station': a.mode='studio'
    if a.gd4 and a.mode!='train-mixed-research': p.error('--gd4 is only for train-mixed-research')
    if a.source and a.mode not in ('studio','observe','view3d'): p.error('--source is only for studio, observe or view3d')
    env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
    env['PYTHONPATH']=str(CORE)+os.pathsep+env.get('PYTHONPATH','')
    def run(script,*args):
        path=CORE/script
        if not path.is_file():
            print('BLOCKED: incomplete extraction:',path,flush=True); return 2
        cmd=[sys.executable,'-X','faulthandler','-u',str(path),*map(str,args)]
        if os.name=='nt' and script in ('station.py','nghiem_thu_he_thong.py','thuc_nghiem_phoi_moi.py'):
            import tempfile
            with tempfile.TemporaryDirectory() as tmp:
                ready=Path(tmp)/'ready'
                for attempt in range(3):
                    rc=subprocess.run(cmd,cwd=CORE,env=dict(env,AR1_GL_READY=str(ready))).returncode
                    if (rc & 0xffffffff)!=0xc0000008 or ready.exists() or attempt==2:
                        return rc
                    print('GLFW startup failed (0xc0000008), retrying before simulation',flush=True)
        return subprocess.run(cmd,cwd=CORE,env=env).returncode
    if not CORE.is_dir():
        print('BLOCKED: AR1_CORE missing; extract entire ZIP into a new folder'); return 2
    print('PROJECT:',CORE,flush=True)
    if a.mode=='auto-image': return run('auto_image_preview.py')
    if a.mode=='auto-image-report':
        print((CORE/'thu_nghiem_anh_that/auto_image_benchmark/summary.json').read_text(encoding='utf-8'));return 0
    if a.mode=='mixed-legacy-report':
        for tag in ('mixed_legacy','mixed_legacy_6'):
            print(tag);print((CORE/'thu_nghiem_anh_that'/tag/'summary.json').read_text(encoding='utf-8'))
        return 0
    if a.mode=='train-legacy-research':
        from datetime import datetime
        return run('mixed_legacy.py','--out',CORE/'thu_nghiem_anh_that'/('legacy_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')),'--epochs',a.epochs)
    if a.mode=='compare-research': return run('so_sanh_nghien_cuu.py')
    if a.mode=='image-lab': return run('image_lab.py')
    if a.mode=='live-report': return run('audit_live_logs.py')
    if a.mode=='merge-check': return run('check_merge.py')
    if a.mode in ('research-report','extended-report'):
        path=CORE/'thu_nghiem_anh_that'/('pilot_cpu' if a.mode=='research-report' else 'extended_cpu')/'summary.json'
        print(path.read_text(encoding='utf-8'));return 0
    if a.mode in ('plan-real','train-real-research','train-mixed-research'):
        from datetime import datetime
        prefix='visibility' if a.visibility else a.mode
        target=CORE/'thu_nghiem_anh_that'/(prefix+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        args=['--mode','plan' if a.mode=='plan-real' else 'train','--out',target,'--epochs',a.epochs]
        if a.mode=='train-mixed-research':
            gd4=a.gd4.resolve() if a.gd4 else CORE/'data_gd4_1200'
            required=('manifest_gd4.csv','summary.json','kiem_tra_gd4.json')
            if not all((gd4/f).is_file() for f in required):
                print('BLOCKED: no existing verified GD4 dataset at',gd4,flush=True)
                print('Do not delete or retrain existing project. Supply existing data folder using --gd4.',flush=True);return 2
            args.extend(['--gd4',gd4])
        if a.visibility:
            args.append('--visibility')
        print('OFFLINE IMAGE RESEARCH ONLY: provisional labels, no deployment approval.',flush=True)
        return run('thu_nghiem_nhan_dien.py',*args)
    if a.mode in ('review-label','review-test','review-15','check-label','review-priority'):
        flags = {'check-label':'--check','review-priority':'--priority','review-test':'--test-only','review-15':'--focus'}
        args = [flags[a.mode]] if a.mode in flags else []
        return run('duyet_nhan_that.py',*args)
    if a.mode=='priority-report':
        import webbrowser
        path=CORE/'ra_soat_600'/'priority'/'index.html'
        if not path.is_file(): print('Missing report'); return 2
        webbrowser.open(path.as_uri());print(path);return 0
    if a.mode=='audit-priority':
        from datetime import datetime
        target=CORE/'ra_soat_600'/('priority_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        return run('uu_tien_ra_soat.py','--out',target)
    if a.mode=='inspect-image':
        return run('kiem_dinh_anh_tinh.py')
    if a.mode=='review-real':
        import webbrowser
        path=CORE/'ra_soat_600'/'index.html'
        if not path.is_file(): print('Chua co ket qua: python AR1.py audit-real'); return 2
        webbrowser.open(path.as_uri()); print(path); return 0
    if a.mode in ('audit-real','compare-real'):
        from datetime import datetime
        tag=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        name='ra_soat_600' if a.mode=='audit-real' else 'ra_soat_600/diagnostic_v5'
        target=CORE/name
        if target.exists(): target=CORE/(a.mode+'_'+tag)
        return run('ra_soat_600.py' if a.mode=='audit-real' else 'so_sanh_v5_offline.py','--out',target)
    if a.mode=='advanced-test':
        return run('thuc_nghiem_phoi_moi.py','--cases','ho-quang-loc','--speeds',20,
                   '--reverse','--crossing','--auto-joint','--warp-mm',1,
                   '--joints','giap-moi','chu-v','han-chong','--seeds',827,953)
    if a.mode=='recovery-test':
        return run('thuc_nghiem_phoi_moi.py','--cases','ho-quang-loc','--blackout',
                   '--seeds',41,57,83,'--speeds',15,25)
    if a.mode=='station': return run('station.py')
    if a.mode=='show-demo':
        return run('station.py','--auto-demo',*(['--full-course','--arc-demo'] if a.arc else []))
    if a.mode=='photo-demo': return run('station.py','--full-course','--photo-demo')
    if a.mode=='official': return run('station.py','--full-course','--auto-demo')
    if a.mode=='official-test-strict':
        return run('nghiem_thu_he_thong.py','--full-course','--strict',
                   '--repeat',a.repeat,*(['--stability'] if a.stability else []))
    if a.mode=='refinement-test':
        return run('nghiem_thu_he_thong.py','--refinement-comparison','--strict')
    if a.mode=='official-test':
        return run('nghiem_thu_he_thong.py','--full-course',*(['--arc-comparison'] if a.arc else []))
    if a.mode=='data-audit': return run('audit_pairs.py','--data')
    if a.mode=='photo-test': return run('photo_test.py',*candidate_args)
    if a.mode=='photo-route-audit': return run('kiem_thu_dung_khe.py')
    if a.mode=='photo-test-reviewed': return run('photo_test.py','--reviewed-only',*candidate_args)
    if a.mode=='photo-val': return run('photo_test.py','--split','val',*candidate_args)
    if a.mode=='sample': return run('demo_photo.py')
    if a.mode=='paired': return run('paired.py')
    if a.mode=='course-eval': return run('nghiem_thu_ai_b4.py')
    if a.mode=='proof': return run('chung_minh_vong_bam.py')
    if a.mode=='evidence-test': return run('cham_tam_test.py')
    if a.mode=='realism-test': return run('thuc_nghiem_phoi_moi.py')
    if a.mode=='calibration-sensitivity': return run('do_nhay_hieu_chuan.py')
    if a.mode=='acceptance': return run('nghiem_thu_he_thong.py')
    if a.mode in ('prepare','status'): return run('kiem_tra_goi.py')
    if a.mode=='gui-test':
        return run('ar1_tu_dong.py','--gui-test')
    if a.mode=='studio':
        return run('ar1_tu_dong.py',*(['--source',str(a.source.resolve())] if a.source else []))
    if a.mode=='observe':
        return run('ar1_tu_dong.py',*(['--source',str(a.source.resolve())] if a.source else []))
    if a.mode in ('view3d','check-log'):
        args=['--check-only'] if a.mode=='check-log' else []
        latest=CORE/'ket_qua_gd7_gd8'
        if (latest/'all_frames.csv').is_file() and (latest/'plan.json').is_file(): args.extend(['--log',str(latest)])
        if a.source: args.extend(['--source',str(a.source.resolve())])
        return run('xem_3d_chan_doan.py',*args)
    if a.mode=='test':
        rc=run('kiem_tra_goi.py')
        return rc if rc else run('nghiem_thu_he_thong.py')
    if a.mode=='legacy-test':
        rc=run('ar1_robot_goc.py')
        if rc: return rc
        rc=run('ar1_tu_dong.py','--self-test')
        if rc: return rc
        rc=run('ar1_goi_y_roi.py','--self-test')
        if rc: return rc
        rc=run('ar1_truc_tiep.py','--self-test')
        if rc: return rc
        rc=run('ar1_studio.py','--self-test')
        if rc: return rc
        for test in ('gd4','gate','gd6','gd6v3','gd7','gd9','live'):
            rc=run('chay_ar1.py','test',test)
            if rc: return rc
        rc=run('KIEM_THU/kiem_thu_bat_dau_ar1.py')
        if not rc: print('STANDALONE_FIXTURES_PASS (not actual project acceptance)')
        return rc
    if a.mode in ('start','all','prepare','status'):
        args=[]
        if a.mode=='prepare': args.append('--prepare-only')
        if a.mode=='status': args.append('--status')
        if a.dataset: args.extend(['--dataset',str(a.dataset.resolve())])
        return run('bat_dau_ar1.py',*args)
    return run('chay_ar1.py',a.mode)
if __name__=='__main__': raise SystemExit(main())
