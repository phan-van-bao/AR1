"""Read-only audit of AR1 GD3.3 integration. Never approve or edit source data.
Outputs technical findings, candidate label overlays and a manual review queue.
"""
import argparse
import hashlib
import itertools
import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np
from kiem_tra_600_gd3 import fingerprint, json_label_errors
from tich_hop_du_lieu_gd3_3 import (read_csv, write_csv, load, save, sha, compact, index,
    require, legacy_gate, ACTIVE, GEOM, REVIEW_FIELDS, FIELDS)


def finite(s):
    x=float(s)
    require(math.isfinite(x),'Nonfinite numeric label')
    return x


def close(a,b,tol=1e-6):
    return abs(finite(a)-finite(b)) <= tol


def draw_panel(im,d,title):
    # Coordinates remain native pixels; resizing is display only.
    im=im.copy().convert('RGB'); draw=ImageDraw.Draw(im)
    width=max(2,round(max(im.size)/320))
    for key,color in [('gap_mask_polygons',(255,190,0)),('ignore_polygons',(255,75,75))]:
        for pts in d[key]:
            draw.line([tuple(p) for p in pts+[pts[0]]],fill=color,width=width)
    for pts in d['centerline_segments']:
        draw.line([tuple(p) for p in pts],fill=(0,255,70),width=width)
    im.thumbnail((400,280),Image.Resampling.LANCZOS)
    panel=Image.new('RGB',(420,315),(30,35,42)); panel.paste(im,((420-im.width)//2,28+(280-im.height)//2))
    ImageDraw.Draw(panel).text((8,8),title,fill='white')
    return panel


def timing(values):
    if not values:
        return {'count': 0, 'mean_ms': None, 'p95_ms': None, 'max_ms': None}
    return {'count': len(values), 'mean_ms': float(np.mean(values)),
            'p95_ms': float(np.percentile(values,95)), 'max_ms': float(max(values))}


def check_legacy_projection(raw, label, legacy_pose, plane):
    # Recompute using original camera pose, not the new 70 mm optical target.
    q=np.asarray(json.loads(raw['pose_xyz_joint_m']),dtype=float)
    require(q.shape==(3,) and np.isfinite(q).all() and np.all(q>=0) and np.all(q<=np.array([.4,.3,.25])), 'Invalid legacy joint pose')
    tcp, cam=legacy_pose(q)
    uv=np.array([finite(label['target_u_px']),finite(label['target_v_px'])])
    require(0<=uv[0]<=239 and 0<=uv[1]<=179,'Legacy geometry pixel outside image')
    xyz=np.asarray(cam.pixel_to_world(uv,plane),dtype=float)
    require(xyz.shape==(3,) and np.isfinite(xyz).all(),'Invalid inverse projection')
    expected=np.array([finite(label['target_x_mm']),finite(label['seam_y_gt_mm']),plane*1000])
    err=float(np.max(np.abs(xyz*1000-expected)))
    offset=float((xyz[1]-tcp[1])*1000)
    look=float((xyz[0]-tcp[0])*1000)
    require(err<=1e-6 and close(offset,label['offset_y_gt_mm']) and close(look,label['lookahead_mm']), 'Legacy pixel->mm mismatch')
    require(np.allclose(tcp*1000,[finite(label[k]) for k in ('tcp_x_mm','tcp_y_mm','tcp_z_mm')],atol=1e-6,rtol=0),'Legacy TCP mismatch')
    require(np.allclose((cam.origin-tcp)*1000,[70,0,90],atol=1e-6,rtol=0),'Legacy physical camera mounting mismatch')
    if label['target_mask_support']=='1':
        require(close(offset,label['offset_y_mm']),'Supported legacy offset mismatch')
    else:
        require(label['target_mask_support']=='0' and not label['offset_y_mm'],'Unobservable legacy label must not have control offset')
    return err,offset,look


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=Path('.'))
    p.add_argument('--integration',type=Path,required=True,help='Existing ket_qua_gd3_3_* folder')
    p.add_argument('--gd2',type=Path,required=True)
    p.add_argument('--render-report',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--overlays',action='store_true',help='Export V5/V3 paired label JPGs')
    a=p.parse_args(); root=a.project.resolve(); src=a.integration.resolve(); gd2=a.gd2.resolve()
    out=(root/(a.out or Path('xac_minh_gd3_3_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')))).resolve()
    require(not out.is_relative_to(src) and not out.is_relative_to(root/'AR1_TRAIN_V5') and not out.is_relative_to(root/'data_mo_phong') and not out.is_relative_to(gd2),'Output must not be in inputs')
    out.mkdir(parents=True,exist_ok=False)
    issues=[]; candidates=[]; queue=[]; samples=[]; groups=[]; conflicts=[]; distribution=[]; rows=[]; projection=[]
    start=time.perf_counter(); pair_ms=None
    report={'status':'BLOCKED','verification_gate':'HOLD','scope':'Read-only technical audit; no new approval','integration':str(src),'gd2':str(gd2)}
    def issue(level,sid,code,detail=''):
        issues.append(dict(level=level,sample_id=sid,code=code,detail=str(detail)))
    def finish():
        write_csv(out/'issues.csv',issues,['level','sample_id','code','detail'])
        write_csv(out/'label_checks.csv',candidates,['sample_id','version','id','label_sha256','unit','review_status','center_count','mask_count','technical_status','detail','candidate_check_ms'])
        write_csv(out/'sample_checks.csv',samples,['sample_id','source_type','split','group_id','label_unit','offset_y_mm','lookahead_mm','technical_status','detail','read_hash_decode_ms','sample_check_ms','overlay_ms'])
        write_csv(out/'legacy_projection_checks.csv',projection,['sample_id','status','projection_max_error_mm','recomputed_offset_mm','optical_lookahead_mm','detail'])
        write_csv(out/'group_checks.csv',groups,['source_type','group_id','splits','total','active','evidence','status'])
        write_csv(out/'split_conflicts.csv',conflicts,['a','b','kind','split_a','split_b','distance'])
        write_csv(out/'distribution.csv',distribution,['source_type','source','kind','effect','split','count'])
        write_csv(out/'review_queue.csv',queue,['sample_id','source','kind','geometry_equal','priority','v5_id','v3_id','v5_sha256','v3_sha256','v5_status','v3_status','origin_v5','origin_v3','member_v5','member_v3','source_zip_v5','source_zip_v3','claimed_group_v5','claimed_group_v3','overlay','reason'])
        report['timing']={'canonical_read_hash_decode':timing([r['read_hash_decode_ms'] for r in samples if 'read_hash_decode_ms' in r]),'canonical_check_excluding_overlay':timing([r['sample_check_ms'] for r in samples]),'candidate_check_cached_image':timing([r['candidate_check_ms'] for r in candidates]),'overlay_export':timing([r['overlay_ms'] for r in samples if 'overlay_ms' in r]),'duplicate_pair_scan_ms':pair_ms,'elapsed_before_summary_ms':(time.perf_counter()-start)*1000,'note':'Canonical reads bypass application cache; OS disk cache may be warm. Includes hash/decode/pHash, not live camera or AI inference. Candidate checks can reuse cached fingerprints. Pair scan and overlay export measured separately.'}
        report['legacy_projection']={'checked':len(projection),'passed':sum(r['status']=='PASS' for r in projection),'max_error_mm':max((r['projection_max_error_mm'] for r in projection if r['status']=='PASS'),default=None),'tolerance_mm':1e-6}
        report['issue_counts']=dict(Counter(i['level'] for i in issues)); report['issue_codes']=dict(Counter(i['code'] for i in issues))
        report['verification_gate']='HOLD' if report['status']!='PASS' or report.get('integration_training_gate')!='READY_FOR_OFFLINE_DATA_ONLY' or not report.get('gd2_actual_pass') or not report.get('render_automatic_pass') else 'EXISTING_APPROVAL_CONSISTENT_TECHNICALLY'
        save(out/'summary.json',report)
        print(json.dumps(report,indent=2,ensure_ascii=True)); print('RESULT:',report['status'],'GATE:',report['verification_gate'],'OUTPUT:',out)
        return 0 if report['status']=='PASS' else 1
    try:
        sys.path.insert(0,str(root))
        from chuan_hoa_nhan_mm_v6 import legacy_pose, PLANE
        old=load(src/'summary.json'); mf=src/'manifest_gd3.csv'; rows=read_csv(mf)
        require(old['status']=='PASS' and sha(mf)==old['manifest_sha256'],'Integration report/manifest mismatch')
        require(len(rows)==744 and len(rows)==old['manifest_rows'],'Expected 744 canonical records')
        byid=index(rows,'sample_id'); require(all(set(FIELDS)<=set(r) for r in rows),'Manifest schema mismatch')
        pub={k for k,r in byid.items() if r['source_type']=='PUBLIC_IMAGE'}; sim={k for k,r in byid.items() if r['source_type']=='SIMULATION_LEGACY'}
        require(len(pub)==600 and len(sim)==144,'Source counts must be 600 + 144')
        report.update(manifest_sha256=sha(mf),manifest_rows=len(rows),integration_training_gate=old['training_gate'])
        crows=read_csv(src/'label_candidates.csv'); cm=index(read_csv(src/'label_comparison.csv'),'sample_id'); tm=index(read_csv(src/'review_template.csv'),'sample_id')
        require(len(crows)==1200 and set(cm)==set(tm)==pub,'Candidate/comparison/template counts mismatch')
        review=index(read_csv(src/'review_input.csv'),'sample_id') if (src/'review_input.csv').is_file() else {}
        if review: require(sha(src/'review_input.csv')==old.get('review_csv_sha256'),'Review input hash mismatch')
        # Compare reports to current files, without asserting physical origin from hashes.
        for path,digest in old.get('evidence_sha256',{}).items():
            require(Path(path).is_file() and sha(Path(path))==digest,'Prior evidence changed or missing: '+path)
        lg=legacy_gate(gd2); report['gd2_actual_pass']=lg
        if not lg: issue('HOLD','ALL','GD2_REPORT_MISSING_OR_NOT_PASS')
        rr=load(a.render_report) if a.render_report and a.render_report.is_file() else {}
        rg=rr.get('status')=='PASS' and all(rr.get('checks',{}).get(k,{}).get('status')=='PASS' for k in ('geometry','effects','demo'))
        report['render_automatic_pass']=rg; report['render_visual_approval_in_integration']=bool(old.get('gd31_gate'))
        if old.get('gd31_gate'):
            require(rg and sha(a.render_report) in old.get('evidence_sha256',{}).values(),'Approved integration render evidence does not match supplied report')
        if old.get('gd2_gate'):
            require(lg and all(sha(gd2/f) in old.get('evidence_sha256',{}).values() for f in ('kiem_tra_mujoco.json','kiem_tra_render.json','legacy_quarantine_view.csv','legacy_frame_checks.csv')),'Approved integration GD2 evidence differs')
        if not rg: issue('HOLD','ALL','RENDER_REPORT_MISSING_OR_NOT_PASS')
        if not old.get('gd31_gate'): issue('HOLD','ALL','RENDER_VISUAL_REVIEW_NOT_BOUND_TO_INTEGRATION')
        mm=index(read_csv(root/'ket_qua_gd2/manifest_v6_mm.csv'),'image'); raw=index(read_csv(root/'data_mo_phong/manifest.csv'),'image')
        require(len(mm)==len(raw)==144 and set(mm)==set(raw),'Legacy manifest mismatch')
        checks=index(read_csv(gd2/'legacy_frame_checks.csv'),'image') if lg else {}
        quarantine=index(read_csv(gd2/'legacy_quarantine_view.csv'),'image') if lg else {}
        if lg: require(set(checks)==set(quarantine)==set(raw),'Actual GD2 tables differ')
        bycandidate=defaultdict(dict); cache={}
        def fp(path):
            path=Path(path)
            if path not in cache: cache[path]=fingerprint(path)[1:]
            return cache[path]
        for c in crows:
            tick=time.perf_counter()
            sid=c['sample_id']; version=c['version']; record={k:c[k] for k in ('sample_id','version','id','label_sha256','review_status','center_count','mask_count')}; record['unit']='px'
            try:
                require(sid in pub and version in ('V3','V5') and version not in bycandidate[sid],'Duplicate/unknown candidate')
                path=Path(c['image_path']); lp=Path(c['label_path']); d=load(lp)
                require(sha(lp)==c['label_sha256'],'Label hash mismatch')
                rawhash,pix,ph,_=fp(path); require(rawhash==c['sha256_file'] and pix==c['pixel_sha256']==byid[sid]['pixel_sha256'] and f'{ph:016x}'==c['phash'],'Candidate image hash mismatch')
                with Image.open(path) as im: w,h=im.size
                require((w,h)==(int(c['width']),int(c['height'])),'Candidate dimension mismatch')
                rel=str(d['image']).replace('\\','/'); require(path.as_posix().endswith('/'+rel) or path.name==rel,'Label image path mismatch')
                errors=json_label_errors(d,{'id':c['id'],'image':rel if rel==d['image'] else d['image']},w,h); require(not errors,'; '.join(errors))
                require(d.get('schema_version')==1,'Label schema mismatch')
                require(str(d.get('unit',d.get('label_unit',''))).lower().strip() in ('','px','pixel','pixels','pixel_coordinates'),'Public label unit not pixel')
                require(d['review_status']==c['review_status'] and len(d[GEOM[0]])==int(c['center_count']) and len(d[GEOM[1]])==int(c['mask_count']),'Candidate metadata mismatch')
                require(hashlib.sha256(compact([d[k] for k in GEOM]).encode()).hexdigest()==c['geometry_sha256'],'Geometry hash mismatch')
                bycandidate[sid][version]=(c,d); record['technical_status']='PASS'
            except Exception as e:
                record.update(technical_status='FAIL',detail=str(e)); issue('ERROR',sid,'CANDIDATE_INVALID',e)
            record['candidate_check_ms']=(time.perf_counter()-tick)*1000
            candidates.append(record)
        if a.overlays: (out/'overlays').mkdir()
        for r in rows:
            tick=time.perf_counter(); overlay_ms=0.0
            sid=r['sample_id']; rec={k:r[k] for k in ('sample_id','source_type','split','group_id','label_unit','offset_y_mm','lookahead_mm')}
            try:
                require(r['split'] in ACTIVE|{'excluded'},'Invalid split')
                for flag in ('center_approved','mask_approved','use_for_training','use_for_evaluation','use_for_mm','independent_test','use_for_70mm_control'): require(r[flag] in ('0','1'),'Invalid flag '+flag)
                require(r['independent_test']==r['use_for_70mm_control']=='0','Legacy/public independent or control flag invalid')
                read_start=time.perf_counter()
                _,rh,pix,ph,std=fingerprint(Path(r['image_path']))
                rec['read_hash_decode_ms']=(time.perf_counter()-read_start)*1000
                require((rh,pix,f'{ph:016x}')==(r['sha256_file'],r['pixel_sha256'],r['phash']),'Canonical image hash mismatch')
                with Image.open(r['image_path']) as im: w,h=im.size
                require((w,h)==(int(r['width']),int(r['height'])),'Canonical dimensions mismatch')
                active=r['split'] in ACTIVE
                if active: require(r['group_id'].strip() and r['group_evidence'].strip(),'Active group/evidence missing')
                if not active: require(all(r[k]=='0' for k in ('use_for_training','use_for_evaluation','use_for_mm')),'Excluded row approved')
                if r['use_for_training']=='1': require(r['split']=='train','Training split invalid')
                if r['use_for_evaluation']=='1': require(r['split'] in ('val','test'),'Evaluation split invalid')
                if sid in pub:
                    require(r['label_unit']=='px' and all(not r[k] for k in ('offset_y_mm','calibration_id','lookahead_mm')) and r['use_for_mm']=='0','Public mm not allowed')
                    require(set(bycandidate[sid])=={'V3','V5'},'Missing valid candidate version')
                    c5,d5=bycandidate[sid]['V5']; c3,d3=bycandidate[sid]['V3']; equal=int(all(d5[k]==d3[k] for k in GEOM))
                    require(equal==int(cm[sid]['geometry_equal']) and tm[sid]['pixel_sha256']==pix,'Comparison/template mismatch')
                    require(sid=='PUB_'+pix,'Public sample ID mismatch')
                    if r['center_approved']=='1' or r['mask_approved']=='1' or active:
                        rv=review[sid]; c,d=bycandidate[sid][r['label_version']]
                        require(rv['pixel_sha256']==pix and rv['label_version']==r['label_version'] and rv['label_sha256']==c['label_sha256']==r['label_sha256'] and str(Path(r['label_path']))==str(Path(c['label_path'])),'Approval label binding mismatch')
                        require(r['group_id']=='PUBLIC:'+rv['group_id'].strip() and r['group_evidence']==rv['group_evidence'] and r['reviewer']==rv['reviewer'] and all(rv[k].strip() for k in ('group_id','group_evidence','reviewer')),'Approval group binding mismatch')
                        require(all(r[k]==rv[k] for k in ('center_approved','mask_approved')),'Approval flags mismatch')
                        require(d['review_status']==r['review_status'],'Selected status mismatch')
                        for key,flag in ((GEOM[0],'center_approved'),(GEOM[1],'mask_approved')):
                            require((json.loads(r[key])==d[key] if r[flag]=='1' else not r[key]),'Selected geometry mismatch')
                        require(json.loads(r[GEOM[2]])==d[GEOM[2]],'Ignore geometry mismatch')
                    if not active: issue('HOLD',sid,'PUBLIC_LABEL_OR_GROUP_NOT_APPROVED',r['reason'])
                    q=dict(sample_id=sid,source=r['source'],kind=r['kind'],geometry_equal=equal,priority='HIGH' if not equal else 'NORMAL',v5_id=c5['id'],v3_id=c3['id'],v5_sha256=c5['label_sha256'],v3_sha256=c3['label_sha256'],v5_status=d5['review_status'],v3_status=d3['review_status'],reason=r['reason'])
                    for key in ('origin','member','source_zip','claimed_group'):
                        q[key+'_v5']=c5[key]; q[key+'_v3']=c3[key]
                    if a.overlays:
                        overlay_start=time.perf_counter()
                        name=f"V5_{int(c5['id']):04d}_V3_{int(c3['id']):04d}.jpg"
                        with Image.open(r['image_path']) as im:
                            canvas=Image.new('RGB',(840,340),(30,35,42)); canvas.paste(draw_panel(im,d5,'V5 '+c5['id']+' '+d5['review_status']),(0,0)); canvas.paste(draw_panel(im,d3,'V3 '+c3['id']+' '+d3['review_status']),(420,0))
                        ImageDraw.Draw(canvas).text((8,318),'Green=center | Amber=gap | Red=ignore | '+('SAME geometry' if equal else 'DIFFERENT geometry'),fill='white')
                        canvas.save(out/'overlays'/name,quality=87); q['overlay']='overlays/'+name
                        overlay_ms=(time.perf_counter()-overlay_start)*1000
                        rec['overlay_ms']=overlay_ms
                    queue.append(q)
                else:
                    name=sid.removeprefix('SIM_V6:'); s=raw[name]; m=mm[name]
                    pr={'sample_id':sid,'status':'FAIL'}
                    try:
                        err,off,look=check_legacy_projection(s,m,legacy_pose,PLANE)
                        pr.update(status='PASS',projection_max_error_mm=err,recomputed_offset_mm=off,optical_lookahead_mm=look)
                    except Exception as e:
                        pr['detail']=str(e); raise
                    finally:
                        projection.append(pr)
                    # Excluded rows may retain no command label; reject any nonfinite stored value.
                    for key in ('u_gt_px','v_gt_px','offset_y_mm','lookahead_mm'):
                        if r[key]: finite(r[key])
                    require(m['target_mask_support']=='1' or not r['offset_y_mm'],'Unobservable row contains offset')
                    require(r['group_id']=='SIM_V6:'+s['group_id'] and r['original_split']==s['split'] and r['effect']==s['effect'],'Legacy group/split/effect mismatch')
                    require(r['calibration_id']==m['calibration_id']=='V6_LEGACY_TILTED' and r['label_unit']=='px_and_mm_legacy','Legacy calibration/unit mismatch')
                    require(sha(Path(r['label_path']))==r['label_sha256'] and Path(r['label_path']).resolve()==(root/'ket_qua_gd2/manifest_v6_mm.csv').resolve(),'Legacy label file mismatch')
                    if r['mask_path']:
                        require(sha(Path(r['mask_path']))==r['mask_sha256'],'Mask hash mismatch')
                        with Image.open(r['mask_path']) as mask: require(mask.size==(w,h),'Mask dimensions mismatch')
                    if active:
                        require(lg and r['split']==s['split'],'Legacy active without actual GD2 or changed split')
                        c=checks[name]; v=quarantine[name]; eligible=v['eligible_for_new_training' if r['split']=='train' else 'eligible_for_new_evaluation']=='1'
                        require(eligible and c['status']=='PASS' and m['target_mask_support']=='1','Legacy not eligible')
                        require(0<=finite(r['u_gt_px'])<w and 0<=finite(r['v_gt_px'])<h,'Legacy target outside image')
                        require(close(r['u_gt_px'],m['target_u_px']) and close(r['v_gt_px'],m['target_v_px']),'Legacy pixel mismatch')
                        require(close(r['offset_y_mm'],m['offset_y_mm']) and close(r['offset_y_mm'],finite(m['seam_y_gt_mm'])-finite(m['tcp_y_mm'])) and close(r['offset_y_mm'],c['offset_gt_mm']),'Legacy mm mismatch')
                        require(close(r['lookahead_mm'],m['lookahead_mm']) and close(r['lookahead_mm'],finite(m['target_x_mm'])-finite(m['tcp_x_mm'])) and close(r['lookahead_mm'],c['lookahead_mm']) and finite(c['mask_nearest_error_mm'])<=1.5,'Legacy lookahead/mask mismatch')
                    else: issue('HOLD',sid,'LEGACY_EXCLUDED',r['reason'])
                rec['technical_status']='PASS'
            except Exception as e:
                rec.update(technical_status='FAIL',detail=str(e)); issue('ERROR',sid,'SAMPLE_INVALID',e)
            rec['sample_check_ms']=max(0.0,(time.perf_counter()-tick)*1000-overlay_ms)
            samples.append(rec)
        queue.sort(key=lambda q:(q['geometry_equal'],q['source'],int(q['v5_id'])))
        g=defaultdict(list)
        for r in rows: g[(r['source_type'],r['group_id'] or 'UNVERIFIED')].append(r)
        for (source,gid),items in sorted(g.items()):
            splits={r['split'] for r in items if r['split'] in ACTIVE}; bad=len(splits)>1
            if bad: issue('ERROR',gid,'GROUP_LEAK',','.join(sorted(splits)))
            groups.append(dict(source_type=source,group_id=gid,splits='|'.join(sorted(splits)),total=len(items),active=sum(r['split'] in ACTIVE for r in items),evidence=' | '.join(sorted({r['group_evidence'] for r in items if r['group_evidence']})),status='FAIL' if bad else 'UNVERIFIED' if gid=='UNVERIFIED' else 'CONSISTENT_ID_ONLY'))
        active=[r for r in rows if r['split'] in ACTIVE]
        pair_start=time.perf_counter()
        for x,y in itertools.combinations(active,2):
            dist=(int(x['phash'],16)^int(y['phash'],16)).bit_count()
            exact=x['sha256_file']==y['sha256_file'] or x['pixel_sha256']==y['pixel_sha256']
            if exact or (x['split']!=y['split'] and dist<=4):
                conflicts.append(dict(a=x['sample_id'],b=y['sample_id'],kind='EXACT' if exact else 'CROSS_SPLIT_NEAR',split_a=x['split'],split_b=y['split'],distance=dist)); issue('ERROR',x['sample_id'],'ACTIVE_DUPLICATE_CONFLICT',y['sample_id'])
        pair_ms=(time.perf_counter()-pair_start)*1000
        require(len(projection)==144 and all(r['status']=='PASS' for r in projection),'Legacy projection checks incomplete or failed')
        for split in sorted(ACTIVE):
            f=src/(split+'.csv'); require(sha(f)==old['split_file_sha256'][split],'Split CSV hash mismatch '+split)
            expected=[r for r in rows if r['split']==split and r['disposition']=='ELIGIBLE_OFFLINE']; require(read_csv(f)==expected,'Split CSV contents mismatch '+split)
        if old['training_gate']=='HOLD': require(not any(r['use_for_training']=='1' or r['use_for_evaluation']=='1' or r['use_for_mm']=='1' for r in rows),'HOLD has approved rows')
        for field,flag in [('training_approved','use_for_training'),('evaluation_approved','use_for_evaluation'),('mm_approved','use_for_mm')]:
            require(sum(r[flag]=='1' for r in rows)==old[field],'Approval count mismatch '+field)
        if old['training_gate']=='READY_FOR_OFFLINE_DATA_ONLY':
            require({r['split'] for r in active if r['source_type']=='PUBLIC_IMAGE'}==ACTIVE and any(r['source_type']=='SIMULATION_LEGACY' for r in active),'Ready gate lacks required source splits')
        counts=Counter((r['source_type'],r['source'],r['kind'],r['effect'],r['split']) for r in rows)
        distribution=[dict(zip(('source_type','source','kind','effect','split','count'),(*k,v))) for k,v in sorted(counts.items())]
        report.update(status='FAIL' if any(i['level']=='ERROR' for i in issues) else 'PASS',candidate_labels=len(candidates),candidate_labels_technical_pass=sum(c['technical_status']=='PASS' for c in candidates),public_geometry_equal=sum(q['geometry_equal'] for q in queue),public_geometry_different=sum(not q['geometry_equal'] for q in queue),public_group_unknown=sum(not byid[k]['group_id'] for k in pub),public_active=sum(r['source_type']=='PUBLIC_IMAGE' for r in active),legacy_active=sum(r['source_type']=='SIMULATION_LEGACY' for r in active),active_split_counts=dict(Counter(r['split'] for r in active)),active_group_leaks=sum(g['status']=='FAIL' for g in groups),active_duplicate_conflicts=len(conflicts),training_approved=sum(r['use_for_training']=='1' for r in rows),limitations=['Technical PASS does not validate visual correctness or physical group identity.','No new approvals created. Public images have no physical mm labels.','Legacy calibration is tilted, not 70 mm. Existing test data are not certified independent of old checkpoints.','pHash detects only some near duplicates.'])
        # Preserve the existing template, not a fabricated review. Use original approved input if present.
        (out/'reviews_gd3_to_complete.csv').write_bytes((src/('review_input.csv' if review else 'review_template.csv')).read_bytes())
    except Exception as e:
        issue('ERROR','ALL','AUDIT_ABORTED',e); report['status']='BLOCKED' if isinstance(e,(OSError,ImportError)) else 'FAIL'; report['error']=str(e)
    return finish()

if __name__=='__main__': raise SystemExit(main())
