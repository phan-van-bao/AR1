"""AR1 V6 - audit read-only. Python 3.11+, numpy, Pillow, scipy.
Run: python kiem_tra_du_lieu_ar1.py --project .
Only writes reports, never changes images, labels or splits.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.fft import dctn

ACTIVE = {'train', 'val', 'test'}


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def fingerprint(im):
    rgb = im.convert('RGB')
    sha = hashlib.sha256(rgb.tobytes() + str(rgb.size).encode()).hexdigest()
    a = np.asarray(rgb.convert('L').resize((32, 32)), dtype=float)
    c = dctn(a, norm='ortho')[:8, :8].ravel()[1:]
    bits = ''.join('1' if b else '0' for b in c > np.median(c))
    return sha, bits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--out', type=Path, default=Path('ket_qua_kiem_tra_data'))
    parser.add_argument('--phash-distance', type=int, default=4)
    args = parser.parse_args()
    if not 0 <= args.phash_distance <= 63:
        parser.error('--phash-distance must be 0..63')
    root = args.project.resolve()
    v5 = root / 'AR1_TRAIN_V5'
    sim = root / 'data_mo_phong'
    out = root / args.out
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(v5))
    from ar1_common import check_label

    issues, records, hashes, near = [], [], [], []
    def issue(level, domain, key, code, detail):
        issues.append(dict(level=level, domain=domain, sample=key, code=code, detail=str(detail)))

    manifest = json.loads((v5/'chia_tap/manifest.json').read_text(encoding='utf-8-sig'))
    catalog = read_csv(v5/'data/danh_sach_600.csv')
    ids = [str(r['id']) for r in manifest]
    catalog_ids = [str(r['id']) for r in catalog]
    for name, keys in [('manifest', ids), ('catalog', catalog_ids)]:
        for key, n in Counter(keys).items():
            if n > 1: issue('ERROR','real',key,'duplicate_id',name)
    if set(ids) != set(catalog_ids):
        issue('ERROR','real','all','catalog_mismatch',sorted(set(ids)^set(catalog_ids)))
    expected = {str(r['id']):r for r in manifest}
    catalog_map = {str(r['id']):r for r in catalog}
    for key in set(expected)&set(catalog_map):
        for field in ('image','width','height','source','kind'):
            if str(expected[key].get(field)) != str(catalog_map[key].get(field)):
                issue('ERROR','real',key,'catalog_field_mismatch',field)
    seen = []
    for split in ('train','val','test','excluded'):
        for r in read_csv(v5/'chia_tap'/f'{split}.csv'):
            key = str(r['id']); seen.append(key)
            other = expected.get(key)
            if other is None or other['split'] != split or r['split'] != split:
                issue('ERROR','real',key,'split_manifest_mismatch',split)
            elif any(str(r.get(f,'')) != str(other.get(f,'')) for f in ('image','width','height','source','kind','physical_group_id','pixel_sha256','phash_bits')):
                issue('ERROR','real',key,'split_metadata_mismatch',split)
    if Counter(seen) != Counter(ids):
        issue('ERROR','real','all','split_membership_mismatch','CSV vs manifest counts')
    real_paths = {f'AR1_{int(key):04d}.json' for key in ids}
    for p in (v5/'nhan_da_ra').glob('*.json'):
        if p.name not in real_paths: issue('WARN','real',p.name,'orphan_label','not in manifest')

    def add_hash(im, domain, key, split, group):
        sha, ph = fingerprint(im)
        hashes.append(dict(domain=domain,sample=key,split=split,group=group,sha=sha,phash=ph))
        return sha, ph

    for r in manifest:
        key, split = str(r['id']), r['split']
        rec = dict(domain='real',sample=key,split=split,source=r.get('source',''),kind=r.get('kind',''),effect='UNKNOWN',status='UNKNOWN',group='',valid=False,mask_present=False,mask_confirmed=False,human_confirmed=False,ignore=False,multiple_centers=False,mm_label=False)
        records.append(rec)
        start = len(issues)
        try:
            if split not in ACTIVE|{'excluded'}: raise ValueError('invalid split')
            d = json.loads((v5/'nhan_da_ra'/f'AR1_{int(key):04d}.json').read_text(encoding='utf-8-sig'))
            rec.update(status=d['review_status'],group=str(d.get('group_id') or '').strip(),mask_present=bool(d.get('gap_mask_polygons')),mask_confirmed=bool(d.get('mask_confirmed')),human_confirmed=bool(d.get('assistant_review',{}).get('human_mask_confirmation_recorded')),ignore=bool(d.get('ignore_polygons')),multiple_centers=len(d.get('centerline_segments',[]))>1)
            if str(d.get('id')) != key: issue('ERROR','real',key,'label_id','ID mismatch')
            if rec['group'] != str(r.get('physical_group_id') or '').strip(): issue('ERROR','real',key,'group_mismatch','label vs manifest')
            errs, warns = check_label(r,d)
            for e in errs: issue('ERROR','real',key,'label_geometry',e)
            for w in warns: issue('WARN','real',key,'label_review',w)
            with Image.open(v5/'data'/r['image']) as im:
                if im.size != (int(r['width']),int(r['height'])): issue('ERROR','real',key,'image_size',im.size)
                sha, ph = add_hash(im,'real',key,split,rec['group'])
                if r.get('pixel_sha256') != sha or r.get('phash_bits') != ph: issue('ERROR','real',key,'hash_mismatch','recomputed vs manifest')
            if split in ACTIVE and rec['status'] not in {'CO_RANH','KHONG_CO_RANH'}: issue('ERROR','real',key,'invalid_active_status',rec['status'])
            if rec['status']=='CO_RANH':
                if not rec['mask_present']: issue('ERROR','real',key,'missing_positive_mask','no polygons')
                if rec['mask_present'] and not errs:
                    mask=Image.new('L',(d['width'],d['height']),0); draw=ImageDraw.Draw(mask)
                    for poly in d['gap_mask_polygons']: draw.polygon([tuple(p) for p in poly],fill=255)
                    center=Image.new('L',mask.size,0); draw=ImageDraw.Draw(center)
                    for seg in d['centerline_segments']: draw.line([tuple(p) for p in seg],fill=255,width=1)
                    m,c=np.asarray(mask)>0,np.asarray(center)>0
                    if not m.any(): issue('ERROR','real',key,'empty_mask','raster empty')
                    if c.any() and (c & m).sum()/c.sum() < .95: issue('WARN','real',key,'center_mask_agreement','less than 95% raster center inside mask')
        except Exception as e: issue('ERROR','real',key,'read_failure',repr(e))
        rec['valid'] = not any(i['level']=='ERROR' for i in issues[start:])

    sim_rows = read_csv(sim/'manifest.csv')
    for key,n in Counter(r['image'] for r in sim_rows).items():
        if n>1: issue('ERROR','sim',key,'duplicate_image_id',n)
    for r in sim_rows:
        key, split, status = r['image'],r['split'],r['status']
        rec=dict(domain='sim',sample=key,split=split,source='MUJOCO',kind=r.get('kind') or 'UNKNOWN',effect=r.get('effect') or 'UNKNOWN',status=status,group=r.get('group_id','').strip(),valid=False,mask_present=bool(r.get('mask')),mask_confirmed=False,human_confirmed=False,ignore=False,multiple_centers=False,mm_label=False)
        records.append(rec); start=len(issues)
        try:
            if split not in ACTIVE: raise ValueError('invalid simulation split')
            if not rec['group']: issue('ERROR','sim',key,'missing_group','group_id empty')
            if status not in {'SIM_GEOMETRY','UNOBSERVABLE'}: raise ValueError('unknown status')
            pose=np.asarray(json.loads(r['pose_xyz_joint_m']),dtype=float)
            if pose.shape!=(3,) or not np.isfinite(pose).all() or np.any(pose<0) or np.any(pose>np.array([.4,.3,.25])): issue('ERROR','sim',key,'invalid_pose',pose)
            with Image.open(sim/key) as im:
                size=im.size; add_hash(im,'sim',key,split,rec['group'])
            if status=='SIM_GEOMETRY' and not rec['mask_present']: issue('ERROR','sim',key,'missing_mask','positive frame')
            if rec['mask_present']:
                with Image.open(sim/r['mask']) as im:
                    a=np.asarray(im)
                    if im.size!=size: issue('ERROR','sim',key,'mask_size',im.size)
                    if a.ndim!=2 or not np.isin(a,[0,255]).all(): issue('ERROR','sim',key,'nonbinary_mask','expected 0/255 grayscale')
                    if status=='SIM_GEOMETRY' and not (a>0).any(): issue('ERROR','sim',key,'empty_mask','positive frame')
                if status=='UNOBSERVABLE': issue('WARN','sim',key,'unobservable_has_mask','verify intended ignore policy')
            fields=('target_x_mm','seam_y_mm','tcp_y_mm','offset_y_mm')
            if all(r.get(f,'')!='' for f in fields):
                tx,sy,ty,off=[float(r[f]) for f in fields]
                rec['mm_label']=all(math.isfinite(v) for v in (tx,sy,ty,off)) and abs(sy-ty-off)<=.001
                if not rec['mm_label']: issue('ERROR','sim',key,'inconsistent_mm_label','offset != seam_y - tcp_y')
        except Exception as e: issue('ERROR','sim',key,'read_failure',repr(e))
        rec['valid']=not any(i['level']=='ERROR' for i in issues[start:])

    active=[h for h in hashes if h['split'] in ACTIVE]
    groups=defaultdict(set)
    for r in records:
        if r['split'] in ACTIVE and r['group']: groups[(r['domain'],r['group'])].add(r['split'])
    for (domain,group),splits in groups.items():
        if len(splits)>1: issue('ERROR',domain,group,'group_cross_split',sorted(splits))
    exact=defaultdict(list)
    for h in hashes: exact[h['sha']].append(h)
    exact_rows=[]
    for sha, items in exact.items():
        if len(items)<2: continue
        used=[h for h in items if h['split'] in ACTIVE]
        cross=len({h['split'] for h in used})>1
        # Identical fully saturated frames are a data redundancy, not proof of a shared workpiece.
        exact_rows.append(dict(sha=sha,cross_split=cross,items=[{k:h[k] for k in ('domain','sample','split')} for h in items]))
        if cross: issue('WARN','all',sha[:12],'exact_cross_split','identical pixels; inspect saturation and provenance')
    for a,b in itertools.combinations(active,2):
        if a['split']==b['split'] or a['sha']==b['sha']: continue
        dist=(int(a['phash'],2)^int(b['phash'],2)).bit_count()
        if dist<=args.phash_distance:
            near.append(dict(domain_a=a['domain'],sample_a=a['sample'],split_a=a['split'],domain_b=b['domain'],sample_b=b['sample'],split_b=b['split'],hamming=dist))
    counts=[]
    for domain in ('real','sim'):
        for split in ('train','val','test','excluded'):
            rr=[r for r in records if r['domain']==domain and r['split']==split]
            if not rr: continue
            counts.append(dict(domain=domain,split=split,total=len(rr),valid=sum(r['valid'] for r in rr),usable_mask=sum(r['valid'] and r['status'] in ('CO_RANH','SIM_GEOMETRY') and r['mask_present'] for r in rr),negative=sum(r['valid'] and r['status']=='KHONG_CO_RANH' for r in rr),unobservable=sum(r['status']=='UNOBSERVABLE' for r in rr),groups=len({r['group'] for r in rr if r['group']}),missing_group=sum(not r['group'] for r in rr),mm_labels=sum(r['mm_label'] for r in rr)))
    distribution=[]
    for domain in ('real','sim'):
        for split in ('train','val','test','excluded'):
            rr=[r for r in records if r['domain']==domain and r['split']==split]
            for field in ('source','kind','effect','status','mask_confirmed','human_confirmed','ignore','multiple_centers'):
                for value,n in sorted(Counter(str(r[field]) for r in rr).items()):
                    distribution.append(dict(domain=domain,split=split,field=field,value=value,count=n))
    def write_csv(name,rows,fields):
        with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    write_csv('samples.csv',records,list(records[0]))
    write_csv('counts.csv',counts,list(counts[0]))
    write_csv('distribution.csv',distribution,['domain','split','field','value','count'])
    write_csv('issues.csv',issues,['level','domain','sample','code','detail'])
    write_csv('near_duplicates.csv',near,['domain_a','sample_a','split_a','domain_b','sample_b','split_b','hamming'])
    summary=dict(counts=counts,issue_counts=dict(Counter(i['level'] for i in issues)),issue_codes=dict(Counter(i['code'] for i in issues)),exact_duplicate_groups=exact_rows,near_cross_split_pairs=len(near),phash_threshold=args.phash_distance,notes=['valid means structural checks only; excluded is not a training sample','UNKNOWN is unrecorded, not absent','pHash is screening, not proof of physical independence','unobservable is not a true negative','mask usability does not certify expert annotation','mm check tests arithmetic only, not geometric accuracy'])
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='exact_duplicate_groups'},ensure_ascii=False,indent=2))
    print('Exact duplicate groups:',len(exact_rows),'cross split:',sum(g['cross_split'] for g in exact_rows))
    print('Reports:',out)
    return 1 if any(i['level']=='ERROR' for i in issues) else 0


if __name__=='__main__':
    raise SystemExit(main())
