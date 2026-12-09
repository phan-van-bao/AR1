"""Read-only audit. Python 3.11+, Pillow, numpy, scipy. No training or conversion to mm."""
import argparse, csv, hashlib, json, math, itertools
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.fft import dctn

ACTIVE = {'train', 'val', 'test'}
STATUSES = {'CHUA_DUYET','CO_RANH','KHONG_CO_RANH','KHONG_RO','LOAI'}

def csv_read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        return list(reader), reader.fieldnames or []

def csv_write(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)

def safe_path(base, name):
    p = (base / str(name).replace('\\','/')).resolve()
    if not p.is_relative_to(base.resolve()):
        raise ValueError('Path outside data directory: '+str(name))
    return p

def fingerprint(p):
    raw = hashlib.sha256(p.read_bytes()).hexdigest()
    with Image.open(p) as im: im.verify()
    with Image.open(p) as im:
        im.load(); rgb=im.convert('RGB')
    pixel=hashlib.sha256(rgb.tobytes()+str(rgb.size).encode()).hexdigest()
    gray=np.asarray(rgb.convert('L').resize((32,32)), dtype=float)
    coeff=dctn(gray,norm='ortho')[:8,:8].ravel()[1:]
    ph=int(''.join('1' if x>np.median(coeff) else '0' for x in coeff),2)
    return rgb,raw,pixel,ph,float(gray.std())

def find_one(root, name):
    paths=sorted(root.rglob(name))
    if len(paths)!=1: raise ValueError(f'{name}: found {len(paths)}; specify path explicitly')
    return paths[0]

def json_label_errors(d,r,w,h):
    errors=[]
    if str(d.get('id')) != str(int(r['id'])): errors.append('label id mismatch')
    if d.get('image') != r['image']: errors.append('label image mismatch')
    if (d.get('width'),d.get('height')) != (w,h): errors.append('label dimensions mismatch')
    if d.get('review_status') not in STATUSES: errors.append('unknown review_status')
    for key,n in [('centerline_segments',2),('gap_mask_polygons',3),('ignore_polygons',3)]:
        shapes=d.get(key)
        if not isinstance(shapes,list): errors.append(key+' missing/not list'); continue
        for pts in shapes:
            if not isinstance(pts,list) or len(pts)<n: errors.append(key+' too few points'); continue
            valid=all(isinstance(p,(list,tuple)) and len(p)==2 and all(type(v) in (int,float) and math.isfinite(v) for v in p) and 0<=p[0]<=w-1 and 0<=p[1]<=h-1 for p in pts)
            if not valid: errors.append(key+' invalid pixel coordinates'); continue
            if n==2 and sum(math.dist(a,b) for a,b in zip(pts,pts[1:]))<1: errors.append(key+' degenerate')
            if n==3:
                area=abs(sum(a[0]*b[1]-a[1]*b[0] for a,b in zip(pts,pts[1:]+pts[:1])))/2
                if area<1: errors.append(key+' zero area')
                def side(a,b,c): return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
                for i,(a,b) in enumerate(zip(pts,pts[1:]+pts[:1])):
                    for j in range(i+2,len(pts)):
                        if i==0 and j==len(pts)-1: continue
                        c,e=pts[j],pts[(j+1)%len(pts)]
                        if side(a,b,c)*side(a,b,e)<0 and side(c,e,a)*side(c,e,b)<0: errors.append(key+' proper self intersection')
    if d.get('review_status')=='CO_RANH' and not d.get('centerline_segments'): errors.append('positive without centerline')
    if d.get('review_status')=='KHONG_CO_RANH' and (d.get('centerline_segments') or d.get('gap_mask_polygons')): errors.append('negative with positive geometry')
    if d.get('mask_confirmed') and d.get('review_status')=='CO_RANH' and not d.get('gap_mask_polygons'): errors.append('confirmed empty mask')
    return errors

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--project',type=Path,required=True)
    p.add_argument('--csv',type=Path); p.add_argument('--labels',type=Path)
    p.add_argument('--out',type=Path,default=Path('ket_qua_600_gd3'))
    p.add_argument('--expected',type=int,default=600); p.add_argument('--distance',type=int,default=4)
    a=p.parse_args()
    if not 0<=a.distance<=63 or a.expected<1: p.error('invalid distance/expected')
    root=a.dataset.resolve(); project=a.project.resolve(); out=a.out.resolve()
    if not root.is_dir(): p.error('dataset folder not found: '+str(root))
    if out.is_relative_to(root): p.error('output must be outside input dataset')
    out.mkdir(parents=True,exist_ok=False)
    issues=[]; records=[]; hashes=[]; pairs=[]; groups=defaultdict(set); schema={}; reference_counts=Counter(); bad=set(); duplicate=set(); cross=set(); label_keys=Counter()
    def issue(level, sample, code, detail=''):
        issues.append(dict(level=level,sample=sample,code=code,detail=str(detail)))
        if level=='ERROR': bad.add(sample)
    def finish(status):
        fields=['sample','id','image','source','kind','width','height','split','group_id','review_status','mask_confirmed_flag','label_path','label_format','label_unit','sha256_file','sha256_pixels','phash','disposition','reason','use_for_training','use_for_mm']
        csv_write(out/'samples.csv',records,fields)
        csv_write(out/'issues.csv',issues,['level','sample','code','detail'])
        csv_write(out/'duplicate_pairs.csv',pairs,['a','b','domain_a','domain_b','split_a','split_b','type','hamming','cross_active_split'])
        counts=Counter((r['source'],r['kind'],r['width'],r['height']) for r in records)
        csv_write(out/'distribution.csv',[dict(source=k[0],kind=k[1],width=k[2],height=k[3],count=v) for k,v in sorted(counts.items(),key=lambda x:str(x[0]))],['source','kind','width','height','count'])
        summary=dict(status=status,scope='technical audit only; no data admitted to training',dataset=str(root),rows=len(records),expected=a.expected,readable_images=sum(bool(r['sha256_pixels']) for r in records),sources=dict(Counter(r['source'] for r in records)),kinds=dict(Counter(r['kind'] for r in records)),label_formats=dict(Counter(r['label_format'] for r in records)),label_units=dict(Counter(r['label_unit'] for r in records)),review_statuses=dict(Counter(r['review_status'] for r in records)),issue_counts=dict(Counter(i['level'] for i in issues)),issue_codes=dict(Counter(i['code'] for i in issues)),reference_counts=dict(reference_counts),duplicate_pairs=dict(Counter(x['type'] for x in pairs)),cross_active_split_pairs=sum(x['cross_active_split'] for x in pairs),candidate_rows_flagged_duplicate=len(duplicate),candidate_rows_matching_existing=len(cross),training_approved=0,mm_approved=0,group_split_approved=False,training_gate='HOLD',phash_distance=a.distance)
        (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        schema['label_keys']=dict(label_keys); (out/'schema.json').write_text(json.dumps(schema,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(summary,ensure_ascii=False,indent=2)); print('OUTPUT:',out)
        return 0 if status=='PASS' else 1 if status=='FAIL' else 2
    try:
        catalog=a.csv.resolve() if a.csv else find_one(root,'danh_sach_600.csv')
        if not catalog.is_relative_to(root): raise ValueError('CSV outside dataset')
        rows,columns=csv_read(catalog); schema.update(csv=str(catalog),columns=columns,first_rows=rows[:3],source_files={n:[str(x.relative_to(root)) for x in sorted(root.rglob(n))] for n in ['ar1_common.py','danh_nhan.py']},json_parent_counts=dict(Counter(str(x.parent.relative_to(root)) for x in root.rglob('AR1_*.json'))))
        if len(columns)!=len(set(columns)) or not {'id','image','source','kind','width','height'}<=set(columns): raise ValueError('CSV schema not supported; inspect schema.json')
        if len(rows)!=a.expected: issue('ERROR','ALL','unexpected_count',len(rows))
    except Exception as e:
        issue('ERROR','ALL','csv_schema_blocked',e); return finish('BLOCKED')
    # Exact known naming from V5; unknown V3 layout is reported, never silently guessed.
    label_dir=a.labels.resolve() if a.labels else None
    if not label_dir:
        candidates=[d for d in [root/'nhan_da_ra',catalog.parent/'nhan_da_ra',catalog.parent.parent/'nhan_da_ra'] if d.is_dir() and d.is_relative_to(root)]
        candidates=list(dict.fromkeys(candidates))
        if len(candidates)==1: label_dir=candidates[0]
    if label_dir and (not label_dir.is_dir() or not label_dir.is_relative_to(root)): p.error('invalid label directory')
    schema['selected_label_dir']=str(label_dir) if label_dir else None
    seen_ids=set(); seen_paths=set()
    for i,r in enumerate(rows,1):
        key=f'new:{i}'; rec=dict(sample=key,id=r.get('id',''),image=r.get('image',''),source=r.get('source',''),kind=r.get('kind',''),width='',height='',split=(r.get('split') or '').lower(),group_id=r.get('group_id') or '',review_status='UNKNOWN',mask_confirmed_flag=False,label_path='',label_format='UNKNOWN',label_unit='UNKNOWN',sha256_file='',sha256_pixels='',phash='',disposition='HOLD',reason='',use_for_training=0,use_for_mm=0); records.append(rec)
        try:
            if None in r or any(r.get(k) is None for k in ('id','image','source','kind','width','height')): raise ValueError('malformed CSV row')
            rid=int(r['id']); w,h=int(r['width']),int(r['height'])
            if rid in seen_ids: issue('ERROR',key,'duplicate_id',rid)
            seen_ids.add(rid)
            if not r['source'].strip() or not r['kind'].strip(): issue('ERROR',key,'missing_source_kind')
            if r['kind'].lower() not in {'straight','curve','wave'}: issue('WARN',key,'other_kind',r['kind'])
            path=safe_path(catalog.parent,r['image'])
            if path in seen_paths: issue('ERROR',key,'repeated_image_path',path)
            seen_paths.add(path)
            rgb,raw,pixel,ph,std=fingerprint(path); rec.update(width=rgb.width,height=rgb.height,sha256_file=raw,sha256_pixels=pixel,phash=f'{ph:016x}')
            if rgb.size!=(w,h): issue('ERROR',key,'dimension_mismatch',f'{rgb.size} vs {w,h}')
            if std<1: issue('WARN',key,'nearly_uniform_image')
            if r.get('sha256') and r['sha256'].lower() not in {raw,pixel}: issue('WARN',key,'catalog_hash_unverified','not file SHA256 or RGB+size SHA256; confirm algorithm')
            d=None
            if label_dir:
                lp=label_dir/f'AR1_{rid:04d}.json'
                rec['label_path']=str(lp)
                if lp.exists():
                    d=json.loads(lp.read_text(encoding='utf-8-sig'))
                    if not isinstance(d,dict): raise ValueError('label not object')
                    label_keys.update(d.keys())
                    if all(k in d for k in ('centerline_segments','gap_mask_polygons','ignore_polygons')):
                        rec.update(label_format='V5_COMPATIBLE_JSON',label_unit='PIXEL_COORDINATES',review_status=d.get('review_status','UNKNOWN'),mask_confirmed_flag=bool(d.get('mask_confirmed')),group_id=d.get('group_id') or rec['group_id'])
                        for err in json_label_errors(d,r,w,h): issue('ERROR',key,'invalid_label',err)
                        declared=str(d.get('unit',d.get('label_unit',''))).strip().lower()
                        if declared and declared not in {'px','pixel','pixels','pixel_coordinates'}:
                            rec['label_unit']='UNKNOWN'; issue('WARN',key,'unit_conflict',declared)
                        if d.get('schema_version') != 1:
                            rec['label_unit']='UNKNOWN'; issue('WARN',key,'schema_version_unverified',d.get('schema_version'))
                    else: issue('WARN',key,'unknown_label_schema')
                else: issue('WARN',key,'label_missing',lp.name)
            else: issue('WARN',key,'label_directory_unresolved')
            if d and r.get('group_id') and d.get('group_id') and r['group_id']!=d['group_id']: issue('ERROR',key,'group_metadata_conflict')
            if not rec['group_id']: issue('WARN',key,'physical_group_unknown')
            if rec['group_id'] and rec['split'] in ACTIVE: groups[(rec['source'],rec['group_id'])].add(rec['split'])
            hashes.append(dict(key=key,domain='new',path=path,split=rec['split'],raw=raw,pixel=pixel,ph=ph))
        except Exception as e: issue('ERROR',key,'read_or_schema_error',e)
    for g,s in groups.items():
        if len(s)>1: issue('ERROR','ALL','group_cross_split',f'{g}: {sorted(s)}')
    # Compare to all existing V5 public images and old simulation, using actual manifests.
    refs=[('existing_public',project/'AR1_TRAIN_V5/data/danh_sach_600.csv',project/'AR1_TRAIN_V5/chia_tap/manifest.json'),('existing_sim',project/'data_mo_phong/manifest.csv',None)]
    for domain,cat,manifest in refs:
        try:
            rr,_=csv_read(cat)
            splits={str(x['id']):x['split'] for x in json.loads(manifest.read_text(encoding='utf-8-sig'))} if manifest else {}
            for j,r in enumerate(rr,1):
                try:
                    path=safe_path(cat.parent,r['image']); rgb,raw,pixel,ph,_=fingerprint(path)
                    reference_counts[domain]+=1
                    if path in seen_paths: continue # already scanned as candidate, avoid counting same pair twice
                    hashes.append(dict(key=f'{domain}:{r.get("id",j)}',domain=domain,path=path,split=str(splits.get(str(r.get('id')),r.get('split',''))).lower(),raw=raw,pixel=pixel,ph=ph))
                except Exception as e: issue('WARN','ALL','reference_image_unreadable',f'{domain}:{j}: {e}')
        except Exception as e: issue('WARN','ALL','reference_unavailable',f'{domain}: {e}')
    for x,y in itertools.combinations(hashes,2):
        if x['domain']!='new' and y['domain']!='new': continue
        if x['path']==y['path'] and x['domain']!=y['domain']: continue # same original file, not additional copy
        dist=(x['ph']^y['ph']).bit_count()
        typ='EXACT_FILE' if x['raw']==y['raw'] else 'EXACT_PIXELS' if x['pixel']==y['pixel'] else 'NEAR_PHASH' if dist<=a.distance else None
        if not typ: continue
        leak=x['split'] in ACTIVE and y['split'] in ACTIVE and x['split']!=y['split']
        pairs.append(dict(a=x['key'],b=y['key'],domain_a=x['domain'],domain_b=y['domain'],split_a=x['split'],split_b=y['split'],type=typ,hamming=dist,cross_active_split=leak))
        for h in (x,y):
            if h['domain']=='new':
                duplicate.add(h['key'])
                if x['domain']!=y['domain']: cross.add(h['key'])
        if leak: issue('ERROR','ALL','suspect_cross_split_pair',f'{x["key"]} {y["key"]} {typ}')
    for r in records:
        k=r['sample']; r['reason']=';'.join(t for t,yes in [('INVALID',k in bad),('DUPLICATE_REVIEW',k in duplicate),('EXISTING_MATCH',k in cross),('UNKNOWN_SCHEMA',r['label_unit']=='UNKNOWN'),('GROUP_UNKNOWN',not r['group_id']),('MANUAL_REVIEW_REQUIRED',True),('MM_NOT_VERIFIED',True)] if yes)
    # Actual overlay only, not validation of semantic correctness. First 4 each source/kind, max 24.
    selected=[]; quota=Counter()
    for r in records:
        k=(r['source'],r['kind'])
        if r['sha256_pixels'] and quota[k]<4 and len(selected)<24: selected.append(r); quota[k]+=1
    if selected:
        sheet=Image.new('RGB',(4*240,math.ceil(len(selected)/4)*205),'white'); draw=ImageDraw.Draw(sheet)
        for i,r in enumerate(selected):
            with Image.open(safe_path(catalog.parent,r['image'])) as im: view=im.convert('RGB')
            if r['label_format']=='V5_COMPATIBLE_JSON' and r['label_unit']=='PIXEL_COORDINATES' and r['sample'] not in bad:
                d=json.loads(Path(r['label_path']).read_text(encoding='utf-8-sig')); painter=ImageDraw.Draw(view)
                for poly in d['gap_mask_polygons']: painter.line([tuple(x) for x in poly+[poly[0]]],fill='orange',width=2)
                for line in d['centerline_segments']: painter.line([tuple(x) for x in line],fill='lime',width=2)
            view.thumbnail((236,176)); x=(i%4)*240; y=(i//4)*205; sheet.paste(view,(x,y)); draw.text((x+2,y+177),f'{r["id"]} {r["source"]} {r["kind"]}'[:38],fill='black'); draw.text((x+2,y+190),'PROPOSAL / NOT VERIFIED',fill='black')
        sheet.save(out/'label_preview.jpg',quality=90)
    # PASS means technical check complete, not training approval; duplicates/unknown groups require review.
    blocked=any(r['label_unit']=='UNKNOWN' for r in records) or any(reference_counts[k]!=n for k,n in [('existing_public',600),('existing_sim',144)])
    return finish('FAIL' if bad else 'BLOCKED' if blocked else 'PASS')

if __name__=='__main__': raise SystemExit(main())
