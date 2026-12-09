"""AR1: offline evaluation and validation-only rejection screening. Simulation only."""
import argparse
import csv
import json
import math
import sys
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import train_ai_gd4_sim as T

ROW = 89.5
NEGATIVE = {'MISSING', 'EFFECT_OCCLUDED', 'GEOMETRY_OCCLUDED'}
LIMITS = dict(mae=3., maximum=8., lost=10., p95=40., false_accept=5., min_mm=10, min_negative=10, min_groups=3)


def visibility_features(x, prob, valid):
    """Image/probability features only; no visibility label or GT at inference."""
    if x.shape != (180,240) or prob.shape != x.shape or valid.shape != x.shape:
        raise ValueError('feature shape')
    if not np.isfinite(x).all() or not np.isfinite(prob).all():
        raise ValueError('nonfinite features')
    rr=np.arange(61,120,4); pp=prob[rr]*valid[rr]; peaks=pp.max(1)
    cc=pp.argmax(1); ii=np.arange(len(rr))
    shifts=np.arange(-12,13); idx=np.clip(cc[:,None]+shifts,0,239)
    profile=x[rr[:,None],idx]; grad=np.abs(np.diff(profile,axis=1))
    central=profile[:,10:15].mean(1)
    sides=(profile[:,:5].mean(1)+profile[:,-5:].mean(1))/2
    # features summarize optical row neighborhood, confidence, and image evidence
    def agg(z): return [float(np.min(z)),float(np.median(z)),float(np.mean(z)),float(np.std(z))]
    near=x[60:120]; u0=int((prob[89]+prob[90]).argmax())
    local=near[:,max(0,u0-16):min(240,u0+17)]
    resid=cc-np.polyval(np.polyfit(rr,cc,1),rr)
    feats=agg(peaks)+agg(grad.max(1))+agg(np.ptp(profile,axis=1))+agg(np.abs(central-sides))
    feats += [float(np.mean(peaks>=t)) for t in (.25,.5,.75,.9)]
    feats += [float(np.mean(np.abs(np.diff(cc)))),float(np.max(np.abs(np.diff(cc)))),float(np.std(resid)),float(np.mean(pp>=.5)),float(np.mean(pp>=.8)),float(np.mean(near)),float(np.std(near)),float(np.mean(local)),float(np.std(local)),float(np.mean(local>=.97)),float(np.mean(local<=.03)),float(np.ptp(x)),float((prob[89]+prob[90]).max()/2)]
    return np.asarray(feats,dtype=np.float64)


def visibility_score(x,prob,valid,model):
    f=visibility_features(x,prob,valid)
    mu=np.asarray(model['mean']); scale=np.asarray(model['scale']); w=np.asarray(model['weights'])
    if f.shape!=mu.shape or f.shape!=scale.shape or w.shape!=(len(f)+1,) or np.any(scale<=0):
        raise ValueError('invalid visibility model')
    z=np.clip((f-mu)/scale,-8,8)
    return float(1/(1+np.exp(-np.clip(z@w[:-1]+w[-1],-40,40))))


def fit_visibility(pos,neg):
    """Fit small class/group-balanced regularized logistic verifier on TRAIN only."""
    if any(s['row']['planned_split']!='train' for s,*_ in pos+neg):
        raise ValueError('visibility fit accepts train groups only')
    if len(pos)<10 or len(neg)<10 or min(len({s['row']['group_id'] for s,*_ in q}) for q in (pos,neg))<3:
        return None
    f=np.stack([visibility_features(s['x'],pr,s['valid']) for s,pr,*_ in pos+neg]); y=np.r_[np.ones(len(pos)),np.zeros(len(neg))]
    weights=[]
    for q in (pos,neg):
        counts=Counter(s['row']['group_id'] for s,*_ in q)
        weights.extend(.5/(len(counts)*counts[s['row']['group_id']]) for s,*_ in q)
    weights=np.asarray(weights); mu=np.average(f,axis=0,weights=weights); scale=np.maximum(np.sqrt(np.average((f-mu)**2,axis=0,weights=weights)),1e-4)
    z=np.c_[np.clip((f-mu)/scale,-8,8),np.ones(len(f))]; w=np.zeros(z.shape[1]); lam=.03
    # Conservative fixed step bounded by Hessian, no test tuning.
    step=1/(.25*np.sum(weights*np.sum(z*z,axis=1))+lam+1e-9)
    for _ in range(700):
        pr=1/(1+np.exp(-np.clip(z@w,-40,40))); reg=lam*w.copy(); reg[-1]=0
        w-=step*(z.T@(weights*(pr-y))+reg)
    return dict(schema='TRAIN_VISIBILITY_V1',mean=mu.tolist(),scale=scale.tolist(),weights=w.tolist(),train_positive=len(pos),train_negative=len(neg),train_positive_groups=len({s['row']['group_id'] for s,*_ in pos}),train_negative_groups=len({s['row']['group_id'] for s,*_ in neg}))


def safe_train_negatives(manifest,gd4,cam):
    # Exclude exact/near matches in other planned splits, and uniform images already handled by decode.
    other=[r for r in manifest if r['planned_split']!='train']; hashes={r[k] for r in other for k in ('pixel_sha256','clean_pixel_sha256')}; ph=[int(r[k],16) for r in other for k in ('phash','clean_phash') if r.get(k)]
    result=[]; seen=set()
    for r in manifest:
        if r['planned_split']!='train' or r['split']!='excluded' or r['visibility'] not in NEGATIVE: continue
        if r['pixel_sha256'] in hashes or r['clean_pixel_sha256'] in hashes or r['pixel_sha256'] in seen: continue
        if any((int(r['phash'],16)^h).bit_count()<=4 for h in ph) or any((int(r['clean_phash'],16)^h).bit_count()<=4 for h in ph): continue
        s=T.make_sample(r,gd4,cam)
        if np.ptp(s['x'])<1/255: continue
        seen.add(r['pixel_sha256']); result.append(s)
    return result


def decode(x, prob, valid, policy):
    """Only image and probability map; no annotation or simulation state."""
    if x.shape != (180,240) or prob.shape != x.shape or valid.shape != x.shape:
        return None, 0., 'BAD_SHAPE'
    if not np.isfinite(x).all() or not np.isfinite(prob).all():
        return None, 0., 'NONFINITE'
    if np.ptp(x) < 1/255:
        return None, 0., 'UNIFORM'
    th = policy['threshold']
    u, conf = T.row_center(prob, ROW, valid, th)
    if u is None:
        return None, conf, 'NO_UNIQUE_CENTER'
    if policy['continuity']:
        for delta in (4,8):
            left, _ = T.row_center(prob, ROW-delta, valid, th)
            right, _ = T.row_center(prob, ROW+delta, valid, th)
            if left is None or right is None:
                return None, conf, 'NEIGHBOR_MISSING'
            if abs((left+right)/2-u) > 2.0:
                return None, conf, 'LOCAL_DISCONTINUITY'
    # Optional V2 image-evidence and wider support checks; default V1 behavior unchanged.
    radius = int(policy.get('support_radius', 0))
    min_contrast = float(policy.get('min_contrast', 0.0))
    if radius:
        for delta in range(4, radius+1, 4):
            a, _ = T.row_center(prob, ROW-delta, valid, th)
            b, _ = T.row_center(prob, ROW+delta, valid, th)
            if a is None or b is None:
                return None, conf, 'WIDE_SUPPORT_MISSING'
            if abs((a+b)/2-u) > max(2.0, 0.03*delta*delta):
                return None, conf, 'WIDE_DISCONTINUITY'
    if min_contrast:
        # A local grayscale gradient is evidence, not a guarantee of visibility.
        # Check the predicted location at the optical row and nearby rows.
        evidence = []
        for y in (ROW-4, ROW, ROW+4):
            c, _ = T.row_center(prob, y, valid, th)
            if c is None:
                evidence.append(0.0); continue
            lo, hi = max(0, int(round(c))-8), min(x.shape[1], int(round(c))+9)
            i = int(round(y))
            patch = x[max(0,i-1):i+2,lo:hi]
            mask = valid[max(0,i-1):i+2,lo:hi] > 0
            if patch.size == 0 or not mask.all() or hi-lo < 9:
                evidence.append(0.0); continue
            profile = np.median(patch, axis=0)
            # Max-min over median rows preserves narrow grooves and step edges.
            evidence.append(float(np.ptp(profile)))
        if evidence[1] < min_contrast or np.median(evidence) < min_contrast:
            return None, conf, 'WEAK_IMAGE_EVIDENCE'
    if 'visibility_model' in policy:
        if visibility_score(x,prob,valid,policy['visibility_model']) < float(policy['visibility_threshold']):
            return None, conf, 'VISIBILITY_REJECT'
    return u, conf, 'ACCEPT'


def score_rows(cache, policy, diagnostic=False):
    rows=[]
    for s,prob,ms,pipe in cache:
        r=s['row']; t0=time.perf_counter()
        u,confidence,reason=decode(s['x'],prob,s['valid'],policy)
        # This conversion/scoring is offline; annotations never enter decode.
        pred=None
        if u is not None and s['mm'] is not None:
            pred=float(s['cam'].offset_y_mm((u,ROW),s['tcp'],.17))
            if not math.isfinite(pred):
                u=None; pred=None; reason='NONFINITE_PROJECTION'
        elapsed=pipe+(time.perf_counter()-t0)*1000
        ref=s['refs']
        err=abs(pred-s['mm']) if pred is not None else None
        rows.append(dict(sample_id=r['sample_id'],group_id=r['group_id'],split=r['planned_split'],source_type=r['source_type'],source=r['source'],effect=r['effect'],active_effect=r['active_effect'],arc_effect=r['arc_effect'],visibility=r['visibility'],diagnostic=int(diagnostic),inference_ms=ms,inference_decode_ms=elapsed,expected_points=len(ref),detected_points=int(bool(ref) and u is not None),abs_pixel_errors=[abs(u-ref[0][0])] if ref and u is not None else [],gt_mm=s['mm'],pred_mm=pred,abs_error_mm=err,confidence=confidence,false_accept=int(u is not None) if diagnostic else None,pred_u_px=u,decision=reason))
    return rows


def report_metrics(positive, negative):
    m=T.metrics(positive); n=T.metrics(negative)
    mm_groups=len({r['group_id'] for r in positive if r['gt_mm'] is not None})
    checks=dict(mm_support=m['mm_expected']>=LIMITS['min_mm'] and mm_groups>=LIMITS['min_groups'],
                mae=m['MAE_mm'] is not None and m['MAE_mm']<=LIMITS['mae'],
                maximum=m['Max_Error_mm'] is not None and m['Max_Error_mm']<=LIMITS['maximum'],
                lost=m['mm_lost_pct'] is not None and m['mm_lost_pct']<=LIMITS['lost'],
                negative_support=n['negative_frames']>=LIMITS['min_negative'] and n['groups']>=LIMITS['min_groups'],
                false_accept=n['false_accept_pct'] is not None and n['false_accept_pct']<=LIMITS['false_accept'],
                latency=m['p95_inference_decode_ms'] is not None and m['p95_inference_decode_ms']<=LIMITS['p95'] and (not negative or n['p95_inference_decode_ms']<=LIMITS['p95']))
    return dict(positive=m,negative=n,mm_groups=mm_groups,checks=checks)


def select_policy(pos,neg,original,visibility_model=None):
    # Original is a float or V1 policy dict, not a hashable dictionary key.
    original = float(original['threshold'] if isinstance(original,dict) else original)
    trials=[]
    # Fixed grid, selected exclusively on validation, never test.
    variants=[(False,0,0.),(True,0,0.),(True,16,0.),(True,24,0.),
              (True,0,.02),(True,0,.04),(True,0,.08),
              (True,16,.02),(True,16,.04),(True,16,.08)]
    for th in sorted(set([original,.25,.35,.45,.55,.65,.75,.85,.90])):
        for continuity,radius,contrast in variants:
            p=dict(threshold=float(th),continuity=continuity)
            if radius: p['support_radius']=radius
            if contrast: p['min_contrast']=contrast
            result=report_metrics(score_rows(pos,p),score_rows(neg,p,True)); m=result['positive']; n=result['negative']; c=result['checks']
            quality=all(v for k,v in c.items() if k!='latency')
            accuracy=all(c[k] for k in ('mm_support','mae','maximum','lost'))
            score=((m['MAE_mm'] or 0)*m['mm_detected']+20*(m['mm_expected']-m['mm_detected']))/max(1,m['mm_expected'])
            fa=n['false_accept_pct'] if n['false_accept_pct'] is not None else 101.
            rank=(not quality,not accuracy,fa,score,continuity,radius,contrast,th)
            trials.append((rank,p,result,score))
    trials.sort(key=lambda a:a[0])
    if visibility_model is not None:
        # Retain all V2 trials; compare a fixed small set of learned guard candidates.
        bases=[p for _,p,_,_ in trials[:3]]
        for p0 in bases:
            for vt in (.25,.4,.5,.6,.7,.8,.9):
                p=dict(p0,visibility_model=visibility_model,visibility_threshold=vt)
                result=report_metrics(score_rows(pos,p),score_rows(neg,p,True)); m=result['positive']; n=result['negative']; c=result['checks']
                quality=all(v for k,v in c.items() if k!='latency'); accuracy=all(c[k] for k in ('mm_support','mae','maximum','lost'))
                score=((m['MAE_mm'] or 0)*m['mm_detected']+20*(m['mm_expected']-m['mm_detected']))/max(1,m['mm_expected'])
                fa=n['false_accept_pct'] if n['false_accept_pct'] is not None else 101.
                rank=(not quality,not accuracy,fa,score,p['continuity'],p.get('support_radius',0),p.get('min_contrast',0.),p['threshold'],vt)
                trials.append((rank,p,result,score))
        trials.sort(key=lambda a:a[0])
    chosen=trials[0]
    return chosen[1], [dict(policy=p,**r,penalized_mm=s) for _,p,r,s in trials]


def compact(result):
    m=result['positive']; n=result['negative']
    return {**{k:m[k] for k in ('frames','mm_expected','mm_detected','MAE_mm','RMSE_mm','Max_Error_mm','mm_lost_pct','p95_inference_decode_ms','inference_decode_fps')},'negative_frames':n['negative_frames'],'false_accept_pct':n['false_accept_pct'],'checks':result['checks']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=Path('.')); p.add_argument('--training-dir',type=Path,default=Path('ket_qua_ai_sim')); p.add_argument('--gd4-dir',type=Path,default=Path('data_gd4_1200')); p.add_argument('--out',type=Path); p.add_argument('--device',choices=('auto','cuda','cpu'),default='auto')
    a=p.parse_args(); root=a.project.resolve(); train=(root/a.training_dir).resolve(); gd4=(root/a.gd4_dir).resolve(); out=(root/(a.out or Path('ket_qua_gd6_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')))).resolve(); out.mkdir(parents=True,exist_ok=False)
    result={'status':'BLOCKED','scope':'offline simulation-only regression; no robot commands'}
    try:
        old=T.read(train/'summary.json'); ctx=old['context']; ckpath=train/'best.pt'
        T.need(old['status']=='PASS' and all(old['checks'].values()),'Original training did not pass')
        T.need(ctx['data_scope']=='GD4_SIMULATION_ONLY' and ctx['old_data_training_approved'] is False,'Unexpected training scope')
        T.checked(ckpath,old['best_sha256']); T.checked(root/'train_ai_gd4_sim.py',ctx['script_sha256']); T.checked(root/'AR1_TRAIN_V5/model.py',ctx['model_sha256']); T.checked(root/'hieu_chuan.py',ctx['calibration_sha256'])
        g3=Path(ctx['gd3_manifest']).resolve(); T.checked(g3,ctx['gd3_sha256']); T.checked(gd4/'manifest_gd4.csv',ctx['gd4_sha256']); T.checked(gd4/'kiem_tra_gd4.json',ctx['gd4_verify_sha256'])
        ck=torch.load(ckpath,map_location='cpu',weights_only=True); cfg=ck['config']; T.need(cfg['context']==ctx and cfg['epoch']==old['selected_epoch'] and cfg['threshold']==old['threshold'] and cfg['mask_semantics']=='CENTERLINE_BAND' and (cfg['width'],cfg['height'])==T.SIZE,'Checkpoint metadata mismatch')
        T.need(0<float(cfg['threshold'])<=1,'Invalid threshold')
        torch.set_num_threads(4); cls,cam,fp=T.setup(root)
        print('CHECK: replay GD4 audit (no training)',flush=True)
        audit_args=SimpleNamespace(gd3_manifest=str(g3),gd4_dir=str(gd4),visual_review_pass=True,min_mm=10)
        used,diag,actual=T.audit_inputs(audit_args,root,fp,cam,out)
        for k in ('counts','mm_counts','gd3_sha256','gd4_sha256','gd4_verify_sha256'):
            T.need(actual[k]==ctx[k],'Training data differs: '+k)
        original_rows=T.csvread(train/'training_manifest.csv'); replay_rows=T.csvread(out/'training_manifest.csv'); T.need(original_rows==replay_rows,'Training membership differs')
        val=[s for s in used if s['row']['split']=='val']; test=[s for s in used if s['row']['split']=='test']
        valneg=[T.make_sample(r,gd4,cam) for r in T.csvread(gd4/'manifest_gd4.csv') if r['planned_split']=='val' and r['split']=='excluded' and r['visibility'] in NEGATIVE]
        device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
        net=cls(cfg['base']).to(device); net.load_state_dict(ck['state_dict'],strict=True)
        orig=dict(threshold=float(cfg['threshold']),continuity=False)
        print('CHECK: fit visibility verifier on TRAIN only (U-Net frozen)',flush=True)
        tr=[s for s in used if s['row']['split']=='train']
        trneg=safe_train_negatives(T.csvread(gd4/'manifest_gd4.csv'),gd4,cam)
        model=fit_visibility(T.forward_rows(net,tr,device),T.forward_rows(net,trneg,device)) if len(trneg)>=10 else None
        result['visibility_fit']=dict(status='FITTED' if model else 'SKIPPED_INSUFFICIENT_TRAIN_NEGATIVES',train_positive=len(tr),train_negative=len(trneg),train_negative_groups=len({s['row']['group_id'] for s in trneg}))
        print(result['visibility_fit'],flush=True)
        print('CHECK: validation-only policy selection',flush=True)
        vc=T.forward_rows(net,val,device); vn=T.forward_rows(net,valneg,device)
        chosen,trials=select_policy(vc,vn,orig,model); T.save(out/'validation_trials.json',trials)
        T.save(out/'policy_candidate.json',dict(policy=chosen,selection='validation only',checkpoint_sha256=T.sha(ckpath),scope='offline candidate only; not controller approval'))
        vp=score_rows(vc,chosen); vneg=score_rows(vn,chosen,True); vres=report_metrics(vp,vneg)
        # Test is read for replay only after selection has been persisted.
        print('CHECK: frozen TEST replay',flush=True)
        tc=T.forward_rows(net,test,device); tn=T.forward_rows(net,diag,device)
        bp=score_rows(tc,orig); bn=score_rows(tn,orig,True); base=report_metrics(bp,bn)
        tp=score_rows(tc,chosen); tneg=score_rows(tn,chosen,True); tres=report_metrics(tp,tneg)
        for fn,rows in [('val_guard.csv',vp),('val_negative.csv',vneg),('test_original.csv',bp),('test_original_negative.csv',bn),('test_guard.csv',tp),('test_guard_negative.csv',tneg)]: T.csvsave(out/fn,rows)
        stored=old['test']['all']; origm=base['positive']; consistency={k:stored[k]==origm[k] for k in ('frames','mm_expected','mm_detected')}
        # Tiny differences across devices are possible; do not silently change old metrics.
        for k in ('MAE_mm','RMSE_mm','Max_Error_mm','mm_lost_pct'):
            consistency[k]=stored[k] is not None and origm[k] is not None and abs(stored[k]-origm[k])<=.02
        result.update(status='PASS' if all(consistency.values()) else 'FAIL',original_training_status=old['status'],original_epoch=cfg['epoch'],original_threshold=orig['threshold'],selected_guard=chosen,device=str(device),checkpoint_sha256=T.sha(ckpath),original_stored_test=stored,original_replay_test=compact(base),validation_guard=compact(vres),test_guard_regression=compact(tres),original_metric_consistency=consistency,limits=LIMITS,by_effect_original=T.grouped(bp),by_effect_guard=T.grouped(tp),negative_by_effect_original=T.grouped(bn),negative_by_effect_guard=T.grouped(tneg),validation_negative_by_effect=T.grouped(vneg))
        passed=all(consistency.values()) and all(vres['checks'].values()) and all(tres['checks'].values())
        result['next_gate']='READY_FOR_FRESH_SIMULATION_TESTS' if passed else 'HOLD'
        result['limitations']=['Original GD4 TEST was already evaluated; this is regression, not a fresh independent benchmark for the guard.', 'Excluded negative frames can be near duplicates; counts are descriptive. Zero false accepts is not proof of reliability.', 'V3 optional visibility verifier fitted only on train groups; thresholds and V2/V3 candidate chosen only on validation. TEST is regression, not independent confirmation. Image evidence is heuristic; fresh fixed-policy benchmark required.', 'Timing sums RAM preprocessing/transfer/inference and measured decode/projection; excludes render, disk and robot control.', 'No physical deployment or closed-loop certification.']
        result['guard_code_sha256']=T.sha(__file__)
        print(json.dumps({k:result[k] for k in ('original_epoch','original_threshold','original_replay_test','validation_guard','test_guard_regression','next_gate')},indent=2),flush=True)
    except (FileNotFoundError,ModuleNotFoundError,T.Blocked) as e:
        result.update(status='BLOCKED',next_gate='HOLD',error=str(e),traceback=traceback.format_exc())
    except Exception as e:
        result.update(status='FAIL',next_gate='HOLD',error=str(e),traceback=traceback.format_exc())
    T.save(out/'summary.json',result); print('RESULT:',result['status'],'NEXT:',result['next_gate'],'OUTPUT:',out,flush=True)
    return 0 if result['status']=='PASS' else 1

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8',errors='backslashreplace')
    raise SystemExit(main())
