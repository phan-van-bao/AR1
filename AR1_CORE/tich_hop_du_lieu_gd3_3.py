"""AR1 GD3.3: read-only input integration, simulation / offline image data only.
Requires existing kiem_tra_600_gd3.py, numpy, scipy, Pillow. No training.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
from PIL import Image
from kiem_tra_600_gd3 import fingerprint, safe_path, find_one, json_label_errors

ACTIVE = {'train', 'val', 'test'}
GEOM = ('centerline_segments', 'gap_mask_polygons', 'ignore_polygons')
REVIEW_FIELDS = ['sample_id','pixel_sha256','label_version','label_sha256','group_id',
                 'group_evidence','reviewer','center_approved','mask_approved','note']
FIELDS = ['sample_id','source_type','source','source_versions','image_path','width','height',
          'kind','joint_type','effect','group_id','group_evidence','original_split','split',
          'label_path','label_sha256','label_version','label_unit','review_status','reviewer','visibility',
          'centerline_segments','gap_mask_polygons','ignore_polygons','mask_path','mask_sha256','u_gt_px','v_gt_px',
          'offset_y_mm','calibration_id','lookahead_mm','sha256_file','pixel_sha256','phash',
          'center_approved','mask_approved','use_for_training','use_for_evaluation','use_for_mm',
          'independent_test','use_for_70mm_control','disposition','reason']


def read_csv(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        rd=csv.DictReader(f); rows=list(rd)
        if not rd.fieldnames or len(set(rd.fieldnames)) != len(rd.fieldnames) or any(None in r or None in r.values() for r in rows):
            raise ValueError(f'Invalid CSV: {p}')
        return rows


def write_csv(p, rows, fields):
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)


def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def save(p,d):
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compact(v):
    return json.dumps(v,ensure_ascii=False,separators=(',',':'),allow_nan=False)


def require(ok, msg):
    if not ok: raise ValueError(msg)


def index(rows,key):
    result={}
    for r in rows:
        k=r[key]; require(k not in result,f'Duplicate {key}: {k}'); result[k]=r
    return result


def public_catalog(root, version, catalog=None, labels=None):
    cat = catalog or find_one(root,'danh_sach_600.csv')
    require(cat.resolve().is_relative_to(root),'Catalog outside dataset')
    if labels is None:
        dirs=list(dict.fromkeys(p.resolve() for p in [root/'nhan_da_ra',cat.parent/'nhan_da_ra',cat.parent.parent/'nhan_da_ra'] if p.is_dir() and p.resolve().is_relative_to(root)))
        require(len(dirs)==1,'Ambiguous label directory; specify --v3-labels')
        labels=dirs[0]
    require(labels.resolve().is_relative_to(root),'Labels outside dataset')
    rows=read_csv(cat); require(len(rows)==600,f'{version}: expected 600 rows')
    ids=set(); result=[]
    for r in rows:
        rid=int(r['id']); require(rid not in ids,f'{version} repeated ID {rid}'); ids.add(rid)
        p=safe_path(cat.parent,r['image']); im,raw,pixel,ph,std=fingerprint(p)
        w,h=im.size; require((w,h)==(int(r['width']),int(r['height'])),f'{version} dimensions {rid}')
        lp=safe_path(labels,f'AR1_{rid:04d}.json'); d=load(lp)
        errors=json_label_errors(d,r,w,h)
        require(not errors and d.get('schema_version')==1,f'{version} invalid label {rid}: {errors}')
        unit=str(d.get('unit',d.get('label_unit',''))).lower().strip()
        require(unit in ('','px','pixel','pixels','pixel_coordinates'),f'{version} unit {rid}')
        require(r['source'].strip() and r['kind'].strip(),f'{version} missing metadata {rid}')
        result.append(dict(version=version,id=rid,image_path=str(p),label_path=str(lp),label_sha256=sha(lp),
                           sha256_file=raw,pixel_sha256=pixel,phash=f'{ph:016x}',std=std,width=w,height=h,
                           source=r['source'],kind=r['kind'],origin=r.get('origin',''),member=r.get('member',''),
                           source_zip=r.get('source_zip',''),claimed_group=d.get('group_id') or r.get('group_id',''),label=d))
    return result


def render_gate(report, visual):
    if report is None or not report.is_file(): return False,'Missing actual GD3.1 report'
    d=load(report); checks=d.get('checks',{})
    ok=d.get('status')=='PASS' and all(checks.get(n,{}).get('status')=='PASS' for n in ('geometry','effects','demo'))
    return bool(ok and visual), 'PASS + visual review declared by operator' if ok and visual else 'GD3.1 automatic PASS and visual review required'


def legacy_gate(folder):
    if not folder.is_dir() or not all((folder/f).is_file() for f in ('legacy_quarantine_view.csv','legacy_frame_checks.csv')): return False
    names={'kiem_tra_mujoco.json':('static_geometry','compiled_model','assembled_scenes','physics_smoke_test'),
           'kiem_tra_render.json':('independent_render_markers','new_scene_render','legacy_144_labels','legacy_split_audit','legacy_mask_rerender')}
    for fn,keys in names.items():
        if not (folder/fn).is_file(): return False
        d=load(folder/fn)
        if d.get('status')!='PASS' or not all(d.get('checks',{}).get(k,{}).get('status')=='PASS' for k in keys): return False
    return True


def group_splits(groups, seed):
    # Stable deterministic group ordering, no per-frame random split.
    gs=sorted(groups,key=lambda g:(hashlib.sha256(f'{seed}:{g}'.encode()).hexdigest(),g))
    n=len(gs)
    if n<3: return {g:'train' for g in gs}
    nv=max(1,round(.15*n)); nt=max(1,round(.15*n)); ntr=n-nv-nt
    return {g:'train' if i<ntr else 'val' if i<ntr+nv else 'test' for i,g in enumerate(gs)}


def hold(r, reason):
    r['reason']=';'.join(filter(None,[r.get('reason',''),reason])); r['split']='excluded'; r['disposition']='HOLD'
    for k in ('use_for_training','use_for_evaluation','use_for_mm','independent_test'): r[k]=0


def base():
    return dict.fromkeys(FIELDS,'') | dict(center_approved=0,mask_approved=0,use_for_training=0,use_for_evaluation=0,use_for_mm=0,independent_test=0,use_for_70mm_control=0,split='excluded',disposition='HOLD')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=Path('.')); g=p.add_mutually_exclusive_group(required=True); g.add_argument('--dataset',type=Path); g.add_argument('--bundled-reference-only',action='store_true',help='V5 only, no V3 comparison, all old images held out')
    p.add_argument('--v3-csv',type=Path); p.add_argument('--v3-labels',type=Path)
    p.add_argument('--gd2',type=Path,required=True,help='Actual GD2 output folder, not sample')
    p.add_argument('--render-report',type=Path); p.add_argument('--visual-review-pass',action='store_true')
    p.add_argument('--reviews',type=Path); p.add_argument('--out',type=Path)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args(); root=a.project.resolve(); v3=a.dataset.resolve() if a.dataset else root/'AR1_TRAIN_V5'; gd2=a.gd2.resolve()
    out=(root/(a.out or Path('ket_qua_gd3_3_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')))).resolve()
    require(not out.is_relative_to(v3) and not out.is_relative_to(root/'AR1_TRAIN_V5') and not out.is_relative_to(root/'data_mo_phong'),'Output must not be inside input data')
    out.mkdir(parents=True,exist_ok=False)
    rows=[]; pairs=[]; compare=[]; candidates=[]; template=[]; errors=[]; warnings=[]
    summary=dict(status='BLOCKED',training_gate='HOLD',scope='Offline integration; no source changes or training',seed=a.seed,phash_distance=4,independent_test_approved=False,control_70mm_approved=0)
    try:
        rg,why=render_gate(a.render_report,a.visual_review_pass); lg=legacy_gate(gd2)
        summary.update(gd31_gate=rg,gd31_note=why,gd2_gate=lg)
        summary['evidence_sha256']={str(p):sha(p) for p in [a.render_report,gd2/'kiem_tra_mujoco.json',gd2/'kiem_tra_render.json',gd2/'legacy_quarantine_view.csv',gd2/'legacy_frame_checks.csv'] if p is not None and p.is_file()}
        if not rg: warnings.append(why)
        warnings.append('Prior reports are operator-supplied evidence, not cryptographically bound to input image versions; verify unchanged source files.')
        if not lg: warnings.append('Actual full GD2 PASS reports missing or not PASS; legacy samples held')
        v5=public_catalog(root/'AR1_TRAIN_V5','V5',root/'AR1_TRAIN_V5/data/danh_sach_600.csv',root/'AR1_TRAIN_V5/nhan_da_ra')
        if a.bundled_reference_only:
            require(not a.reviews and not a.v3_csv and not a.v3_labels, 'Reference-only mode does not accept public label approvals')
            new=[]
            warnings.append('Bundled V5 only: external V3 was not compared; old data excluded from new training')
        else:
            new=public_catalog(v3,'V3',a.v3_csv,a.v3_labels)
        bypixel=defaultdict(list)
        for x in v5+new: bypixel[x['pixel_sha256']].append(x)
        known5={x['pixel_sha256'] for x in v5}; matches=sum(x['pixel_sha256'] in known5 for x in new)
        summary.update(v5_rows=len(v5),v3_rows=len(new),v3_matching_v5=matches,public_unique=len(bypixel),public_duplicate_records=len(v5)+len(new)-len(bypixel))
        summary['reference_mode']='BUNDLED_V5_ONLY' if a.bundled_reference_only else 'V5_V3_COMPARISON'
        if not a.bundled_reference_only:
            require(matches==600,'V3 differs from audited V5 set; rerun GD3.2 before approving integration')
        else:
            require(len(bypixel)==600,'Bundled V5 unique image count differs')
        reviews=index(read_csv(a.reviews),'sample_id') if a.reviews else {}
        if a.reviews:
            summary['review_csv_sha256']=sha(a.reviews)
            (out/'review_input.csv').write_bytes(a.reviews.read_bytes())
        used_reviews=set(); approved=[]
        for pixel,items in sorted(bypixel.items()):
            sid='PUB_'+pixel; first=next((x for x in items if x['version']=='V5'),items[0]); r=base(); rows.append(r)
            versions=sorted({x['version'] for x in items}); sources=sorted({x['source'] for x in items}); kinds=sorted({x['kind'] for x in items})
            r.update({k:first[k] for k in ('image_path','width','height','sha256_file','pixel_sha256','phash')})
            r.update(sample_id=sid,source_type='PUBLIC_IMAGE',source='|'.join(sources),source_versions='|'.join(versions),kind='|'.join(kinds),label_unit='px',visibility='UNKNOWN')
            for x in items:
                d=x['label']; candidates.append(dict(sample_id=sid,**{k:v for k,v in x.items() if k!='label'},review_status=d['review_status'],center_count=len(d[GEOM[0]]),mask_count=len(d[GEOM[1]]),geometry_sha256=hashlib.sha256(compact([d[k] for k in GEOM]).encode()).hexdigest()))
            v5items=[x for x in items if x['version']=='V5']; v3items=[x for x in items if x['version']=='V3']
            same=len({compact([x['label'][k] for k in GEOM]) for x in items})==1
            compare.append(dict(sample_id=sid,v5_ids='|'.join(str(x['id']) for x in v5items),v3_ids='|'.join(str(x['id']) for x in v3items),geometry_equal='' if a.bundled_reference_only else int(same),statuses='|'.join(sorted({x['label']['review_status'] for x in items})),source_conflict=int(len(sources)>1 or len(kinds)>1)))
            template.append(dict(sample_id=sid,pixel_sha256=pixel,label_version='',label_sha256='',group_id='',group_evidence='',reviewer='',center_approved=0,mask_approved=0,note=''))
            rv=reviews.get(sid)
            if not rv: hold(r,'MANUAL_LABEL_AND_GROUP_REVIEW_REQUIRED'); continue
            used_reviews.add(sid)
            if rv.get('center_approved')!='1' and rv.get('mask_approved')!='1': hold(r,'NOT_APPROVED'); continue
            require(rv['pixel_sha256']==pixel,f'Stale image review {sid}')
            choices=[x for x in items if x['version']==rv['label_version'] and x['label_sha256']==rv['label_sha256']]
            require(bool(choices),f'Stale or unknown label review {sid}'); chosen=choices[0]; d=chosen['label']
            require(all(rv.get(k,'').strip() for k in ('group_id','group_evidence','reviewer')),f'Missing review provenance {sid}')
            require(rv['group_id'].strip().lower() not in {'unknown','none','na','n/a','chua_ro','?','0'},f'Unknown group {sid}')
            require(len(sources)==1 and len(kinds)==1,f'Conflicting source/kind {sid}; resolve upstream')
            require(d['review_status'] in ('CO_RANH','KHONG_CO_RANH'),f'Unusable reviewed label {sid}')
            ca=rv['center_approved']=='1'; ma=rv['mask_approved']=='1'
            if d['review_status']=='CO_RANH':
                require(not ca or bool(d[GEOM[0]]),f'Empty center {sid}')
                require(not ma or bool(d[GEOM[1]]),f'Empty mask {sid}')
            else:
                require(not ca,'Negative image cannot be center regression target')
            r.update(label_path=chosen['label_path'],label_version=chosen['version'],label_sha256=chosen['label_sha256'],group_id='PUBLIC:'+rv['group_id'].strip(),group_evidence=rv['group_evidence'],reviewer=rv['reviewer'],review_status=d['review_status'],visibility='VISIBLE' if d['review_status']=='CO_RANH' else 'NO_SEAM',center_approved=int(ca),mask_approved=int(ma),centerline_segments=compact(d[GEOM[0]]) if ca else '',gap_mask_polygons=compact(d[GEOM[1]]) if ma else '',ignore_polygons=compact(d[GEOM[2]]),disposition='CANDIDATE')
            if r['kind']=='gap_auxiliary': hold(r,'GAP_AUXILIARY_SEPARATE_TASK'); continue
            if chosen['std']<1: hold(r,'NEARLY_UNIFORM_IMAGE'); continue
            approved.append(r)
        require(set(reviews)==used_reviews,'Review CSV contains unknown sample IDs')
        splitmap=group_splits({r['group_id'] for r in approved},a.seed)
        for r in approved: r['split']=splitmap[r['group_id']]
        # Legacy records are kept in original split; no reassignment of previously used data.
        sim=root/'data_mo_phong'; raw=read_csv(sim/'manifest.csv'); require(len(raw)==144,'Expected 144 legacy frames')
        mm=index(read_csv(root/'ket_qua_gd2/manifest_v6_mm.csv'),'image')
        # Use actual quarantine view when present; packaged sample is inventory only.
        qp=gd2/'legacy_quarantine_view.csv'; fp=gd2/'legacy_frame_checks.csv'
        if not qp.is_file(): qp=root/'ket_qua_mau/legacy_quarantine_view.csv'
        if not fp.is_file(): fp=root/'ket_qua_mau/legacy_frame_checks.csv'
        q=index(read_csv(qp),'image'); checks=index(read_csv(fp),'image')
        require(set(index(raw,'image'))==set(mm)==set(q)==set(checks),'Legacy manifests disagree')
        for s in raw:
            name=s['image']; m=mm[name]; v=q[name]; c=checks[name]
            for k in ('image','mask','group_id','split','effect','status','pose_xyz_joint_m'):
                require(s[k]==m[k]==v[k],f'Legacy metadata mismatch {name} {k}')
            require(c['split']==s['split'] and s['split'] in ACTIVE and s['group_id'],f'Legacy split/group mismatch {name}')
            im,rawsha,pixel,ph,std=fingerprint(safe_path(sim,name)); mp=safe_path(sim,s['mask']) if s['mask'] else None
            mask=None
            if mp is not None:
                with Image.open(mp) as mi:
                    mi.load(); mask=np.asarray(mi.convert('L'))
                require(mask.shape==(im.height,im.width),'Legacy mask shape mismatch '+name)
            else:
                require(s['status']=='UNOBSERVABLE','Unexpected missing mask '+name)
            r=base(); rows.append(r)
            r.update(sample_id='SIM_V6:'+name,source_type='SIMULATION_LEGACY',source='MUJOCO',source_versions='V6',image_path=str(safe_path(sim,name)),width=im.width,height=im.height,effect=s['effect'],group_id='SIM_V6:'+s['group_id'],group_evidence='Original generator manifest',original_split=s['split'],label_unit='px_and_mm_legacy',calibration_id=m['calibration_id'],sha256_file=rawsha,pixel_sha256=pixel,phash=f'{ph:016x}',mask_path=str(mp) if mp else '',mask_sha256=sha(mp) if mp else '',label_path=str(root/'ket_qua_gd2/manifest_v6_mm.csv'),label_sha256=sha(root/'ket_qua_gd2/manifest_v6_mm.csv'),review_status='RECONSTRUCTED_GEOMETRY_NOT_MEASURED',visibility='UNKNOWN')
            require(m['calibration_id']=='V6_LEGACY_TILTED','Unexpected legacy calibration')
            eligible=v['eligible_for_new_training']=='1' if s['split']=='train' else v['eligible_for_new_evaluation']=='1'
            if not lg or not eligible or c['status']!='PASS' or m['target_mask_support']!='1' or std<1 or mask is None or not np.any(mask):
                hold(r,'LEGACY_UNAPPROVED_OR_QUARANTINED:'+v.get('quarantine_reason','')); continue
            u,y,off,look=map(float,(m['target_u_px'],m['target_v_px'],m['offset_y_mm'],m['lookahead_mm']))
            require(all(math.isfinite(x) for x in (u,y,off,look)) and 0<=u<im.width and 0<=y<im.height,f'Legacy target invalid {name}')
            require(abs(off-(float(m['seam_y_gt_mm'])-float(m['tcp_y_mm'])))<1e-6 and abs(look-(float(m['target_x_mm'])-float(m['tcp_x_mm'])))<1e-6,f'Legacy geometry mismatch {name}')
            require(abs(off-float(c['offset_gt_mm']))<1e-6 and abs(look-float(c['lookahead_mm']))<1e-6 and float(c['mask_nearest_error_mm'])<=1.5,f'Legacy checks mismatch {name}')
            r.update(u_gt_px=u,v_gt_px=y,offset_y_mm=off,lookahead_mm=look,visibility='VISIBLE',center_approved=1,mask_approved=1,split=s['split'],disposition='CANDIDATE')
        # All canonical rows are compared, including held samples. pHash is a screening signal only.
        conflict=set()
        for x,y in itertools.combinations(rows,2):
            dist=(int(x['phash'],16)^int(y['phash'],16)).bit_count()
            typ='EXACT_FILE' if x['sha256_file']==y['sha256_file'] else 'EXACT_PIXELS' if x['pixel_sha256']==y['pixel_sha256'] else 'NEAR_PHASH' if dist<=4 else ''
            if not typ: continue
            both=x['split'] in ACTIVE and y['split'] in ACTIVE
            cross=both and x['split']!=y['split']
            exact=typ!='NEAR_PHASH'
            # Exclude both active ends of exact duplicates or cross-split near matches.
            if exact or cross:
                conflict.update(r['sample_id'] for r in (x,y) if r['split'] in ACTIVE)
            pairs.append(dict(a=x['sample_id'],b=y['sample_id'],type=typ,hamming=dist,split_a=x['split'],split_b=y['split'],cross_candidate_split=int(cross),action='HOLD_ACTIVE_ENDPOINTS' if exact or cross else 'REVIEW_OR_SAME_SPLIT'))
        for r in rows:
            if r['sample_id'] in conflict: hold(r,'EXACT_OR_CROSS_SPLIT_NEAR_DUPLICATE')
        active=[r for r in rows if r['split'] in ACTIVE]
        groupmap=defaultdict(set)
        for r in active:
            require(bool(r['group_id']),'Active row lacks group'); groupmap[r['group_id']].add(r['split'])
            if len(groupmap[r['group_id']])>1: raise ValueError('Group leakage '+r['group_id'])
            if r['source_type']=='PUBLIC_IMAGE': require(r['offset_y_mm']=='' and r['calibration_id']=='','Public mm must be empty')
        require(len({r['pixel_sha256'] for r in active})==len(active),'Active exact duplicate')
        for x,y in itertools.combinations(active,2):
            require(x['split']==y['split'] or (int(x['phash'],16)^int(y['phash'],16)).bit_count()>4,'Active cross-split near duplicate')
        # New test independence cannot be claimed for previously used datasets/checkpoints.
        counts=Counter((r['source_type'],r['split']) for r in rows)
        public_active=sum(r['source_type']=='PUBLIC_IMAGE' for r in active)
        public_splits={r['split'] for r in active if r['source_type']=='PUBLIC_IMAGE'}
        ready=rg and lg and public_splits==ACTIVE and len(active)>public_active
        for r in active:
            r['disposition']='ELIGIBLE_OFFLINE' if ready else 'PROVISIONAL'
            r['use_for_training']=int(ready and r['split']=='train')
            r['use_for_evaluation']=int(ready and r['split'] in ('val','test'))
            r['use_for_mm']=int(ready and r['source_type']=='SIMULATION_LEGACY')
        summary.update(status='PASS',manifest_rows=len(rows),split_counts={':'.join(k):v for k,v in sorted(counts.items())},
                       public_active=public_active,legacy_active=len(active)-public_active,reviewed_public_candidates=len(approved),
                       label_geometry_equal=None if a.bundled_reference_only else sum(r['geometry_equal'] for r in compare),pairs=dict(Counter(r['type'] for r in pairs)),
                       active_exact_duplicates=0,active_cross_split_near_pairs=0,active_group_leaks=0,
                       training_approved=sum(r['use_for_training'] for r in rows),evaluation_approved=sum(r['use_for_evaluation'] for r in rows),mm_approved=sum(r['use_for_mm'] for r in rows),
                       training_gate='READY_FOR_OFFLINE_DATA_ONLY' if ready else 'HOLD',
                       limitations=['pHash cannot establish physical independence','All existing data may have been exposed to previous checkpoints; no independent final test certified','Legacy mm is reconstructed and uses tilted camera, not GD2/GD3 70 mm look-ahead','GD3.3 does not approve the future 1200-frame dataset'])
    except (ValueError,KeyError,TypeError,OSError,ImportError) as e:
        errors.append(str(e)); summary['status']='FAIL' if isinstance(e,ValueError) else 'BLOCKED'
        for r in rows: hold(r,'AUDIT_ABORTED')
    summary['errors']=errors; summary['warnings']=warnings
    write_csv(out/'manifest_gd3.csv',rows,FIELDS)
    write_csv(out/'label_candidates.csv',candidates,['sample_id','version','id','image_path','label_path','label_sha256','sha256_file','pixel_sha256','phash','width','height','source','kind','origin','member','source_zip','claimed_group','review_status','center_count','mask_count','geometry_sha256'])
    write_csv(out/'label_comparison.csv',compare,['sample_id','v5_ids','v3_ids','geometry_equal','statuses','source_conflict'])
    write_csv(out/'review_template.csv',template,REVIEW_FIELDS)
    write_csv(out/'duplicate_pairs.csv',pairs,['a','b','type','hamming','split_a','split_b','cross_candidate_split','action'])
    write_csv(out/'quarantine.csv',[r for r in rows if r['split']=='excluded'],FIELDS)
    for s in sorted(ACTIVE): write_csv(out/(s+'.csv'),[r for r in rows if r['split']==s and r['disposition']=='ELIGIBLE_OFFLINE'],FIELDS)
    summary['manifest_sha256']=sha(out/'manifest_gd3.csv')
    summary['split_file_sha256']={s:sha(out/(s+'.csv')) for s in sorted(ACTIVE)}
    save(out/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2)); print('OUTPUT:',out)
    return 0 if summary['status']=='PASS' else 1


if __name__=='__main__': raise SystemExit(main())
