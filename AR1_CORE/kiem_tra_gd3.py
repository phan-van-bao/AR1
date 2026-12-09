"""Nghiệm thu GD3.1: hình học mesh, nhiễu, bảo toàn hiệu chuẩn và render thực."""
import argparse, json, time, traceback
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from PIL import Image
from phoi_gd3 import SHAPES,JOINTS,PLANE,make_seam,meshes,add_workpieces
from anh_sang_gd3 import LIGHTS,configure_lighting
from nhieu_gd3 import CASES,apply_effect
from mo_phong_gd3 import build_scene, reference, W,H


def require(condition,message):
    if not condition: raise ValueError(message)


def mesh_check():
    n=0; largest=0
    for shape in SHAPES:
        for joint in JOINTS:
            for warp in (0,1):
                for seed in (0,1,13):
                    s=make_seam(shape,joint,seed,True,warp)
                    require(s.point(-.13) is None and s.point(.13) is None,'Extrapolation forbidden')
                    require(np.all(np.diff(s.x)>0) and np.max(abs(s.y))<.09,'Invalid seam')
                    for name,(v,f) in meshes(s).items():
                        require(np.isfinite(v).all(),'Invalid vertices')
                        a,b,c=v[f[:,0]],v[f[:,1]],v[f[:,2]]
                        require(np.min(np.linalg.norm(np.cross(b-a,c-a),axis=1))>1e-12,'Degenerate triangle')
                        edges=Counter(tuple(sorted((int(u),int(w)))) for tri in f for u,w in zip(tri,np.roll(tri,-1)))
                        directed=Counter((int(u),int(w)) for tri in f for u,w in zip(tri,np.roll(tri,-1)))
                        require(all(count==2 for count in edges.values()),'Mesh not closed')
                        require(all(directed[(w,u)]==count for (u,w),count in directed.items()),'Inconsistent mesh winding')
                        vol=float(np.sum(a*np.cross(b,c))/6); require(vol>0,'Nonpositive mesh volume'); largest=max(largest,len(f)); n+=1
    return dict(meshes_checked=n,max_triangles=largest,shapes=list(SHAPES),joints=list(JOINTS))


def noise_check(out):
    rgb=np.full((H,W,3),125,np.uint8); rgb[:,118:122]=30; original=rgb.copy(); rows={}; images=[]
    for case in CASES:
        a,m,d=apply_effect(rgb,case,6,13); b,n,e=apply_effect(rgb,case,6,13)
        require(a.shape==rgb.shape and a.dtype==np.uint8 and m.shape==rgb.shape[:2] and m.dtype==bool,'Invalid output')
        require(np.array_equal(a,b) and np.array_equal(m,n) and d==e and np.array_equal(rgb,original),'Not repeatable or input modified')
        if case!='sach': require(not np.array_equal(a,rgb),'Effect no change: '+case)
        if case=='mat-anh': require(m.all() and not a.any(),'Missing frame not rejected')
        if case=='loa': require(0<m.sum()<m.size,'Glare must be local')
        rows[case]=dict(hidden_fraction=d['hidden_fraction'],changed_fraction=float(np.any(a!=rgb,axis=2).mean()))
        images.append((case,a))
    states=[apply_effect(rgb,'chuoi',i,13)[2]['case'] for i in range(45)]
    require(states[0]=='sach' and states[-1]=='sach' and 'mat-anh' in states,'No recovery transition')
    require(not np.array_equal(apply_effect(rgb,'nhap-nhay',0,13)[0],apply_effect(rgb,'nhap-nhay',1,13)[0]),'Flicker constant')
    from PIL import ImageDraw
    canvas=Image.new('RGB',(W*3,(H+22)*5),'white'); draw=ImageDraw.Draw(canvas)
    for i,(case,a) in enumerate(images):
        x=i%3*W; y=i//3*(H+22); canvas.paste(Image.fromarray(a),(x,y+22)); draw.text((x+4,y+4),case,fill='black')
    canvas.save(out/'noise_static.png')
    return dict(cases=rows,sequence=states,notes='Test on synthetic input, not MuJoCo render')


def xml_check(root):
    original=ET.parse(root/'cartesian.xml').getroot(); modified=ET.fromstring(ET.tostring(original)); add_workpieces(modified,make_seam()); configure_lighting(modified,'lech')
    def snapshot(xml):
        return [ET.tostring(n) for n in xml.findall('.//joint')+xml.findall('.//camera')+xml.findall('.//site')+xml.findall('./actuator')+xml.findall('./keyframe')]
    require(snapshot(original)==snapshot(modified),'GD2 coordinate/actuator configuration changed')
    for key,expected in [('x_slide',.4),('y_slide',.3),('z_slide',.25)]:
        j=original.find(f".//joint[@name='{key}']"); require(j is not None,'Missing joint'); limits=np.fromstring(j.get('range'),sep=' '); require(np.allclose(limits,[0,expected]),'Joint travel changed')
    return dict(protected_joint_camera_site_actuator_keyframe_unchanged=True)


def render_check(root,out):
    import mujoco
    from hieu_chuan import CameraGeometry
    rows=[]; timings=[]
    for shape in SHAPES:
        for joint in JOINTS:
            for warp in (0,1):
                light=LIGHTS[(SHAPES.index(shape)+JOINTS.index(joint))%len(LIGHTS)]
                model,seam=build_scene(shape,joint,13,light,True,warp,root); data=mujoco.MjData(model)
                ids=tuple(model.geom(n).id for n in ('plate_left','plate_right','backing'))
                with mujoco.Renderer(model,H,W) as renderer:
                    for x in (-.04,.04):
                        p=seam.point(x); data.qpos[:]=[x+.13,.15+p[1],.225]; data.ctrl[:]=data.qpos; mujoco.mj_forward(model,data)
                        tcp=data.site('torch_tcp').xpos.copy(); cam=CameraGeometry.from_mujoco(model,data,W,H)
                        require(np.allclose((cam.origin-tcp)*1000,[70,0,90],atol=.01),'Camera offset changed')
                        require(abs((cam.optical_target(PLANE)[0]-tcp[0])*1000-70)<.01,'Lookahead changed')
                        t=time.perf_counter(); renderer.update_scene(data,camera='seam_camera'); rgb=renderer.render().copy(); noisy,hidden,_=apply_effect(rgb,'loa',3,13); timings.append((time.perf_counter()-t)*1000)
                        require(rgb.shape==(H,W,3) and np.ptp(rgb)>12,'Empty or uniform rendered scene')
                        renderer.enable_segmentation_rendering()
                        try: renderer.update_scene(data,camera='seam_camera'); seg=renderer.render().copy()
                        finally: renderer.disable_segmentation_rendering()
                        # Require both plate IDs to actually be visible in camera frame.
                        geom_seg=np.where(seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM),seg[:,:,0],-1)
                        seg=seg.copy(); seg[:,:,0]=geom_seg
                        require(all(np.any(geom_seg==k) for k in ids[:2]),'Both plates not visible')
                        ref=reference(cam,seam,tcp,np.zeros((H,W),bool),seg,ids)
                        require(ref['reference_status']==('NONPLANAR_RESEARCH_ONLY' if warp else 'REFERENCE_IN_VIEW'),'GT out of view/occluded: '+str(ref))
                        if not warp: require(abs(ref['plane_offset_error_mm'])<1e-6,'Flat calibration inconsistency')
                        require(ref['command_allowed'] is False,'Preview must not issue control')
                        rows.append(dict(shape=shape,joint=joint,light=light,warp_mm=warp,**ref))
                        if x<0 and warp==0:
                            Image.fromarray(rgb).save(out/f'{shape}_{joint}_clean.png'); Image.fromarray(noisy).save(out/f'{shape}_{joint}_glare.png')
    # Compare all three actual lighting profiles on one identical scene.
    light_images={}
    for light in LIGHTS:
        model,seam=build_scene('thang','giap-moi',13,light,False,0,root); data=mujoco.MjData(model); data.qpos[:]=[.13,.15+seam.y[50],.225]; mujoco.mj_forward(model,data)
        with mujoco.Renderer(model,H,W) as renderer:
            renderer.update_scene(data,camera='seam_camera'); light_images[light]=renderer.render().copy()
        Image.fromarray(light_images[light]).save(out/f'light_{light}.png')
    light_diffs={light:float(np.abs(light_images[light].astype(float)-light_images['deu']).mean()) for light in LIGHTS if light!='deu'}
    require(all(v>.1 for v in light_diffs.values()),'Lighting profiles do not produce different images')
    return dict(frames=len(rows),details=rows,light_mean_pixel_difference=light_diffs,render_effect_p95_ms=float(np.percentile(timings,95)),cycles_over_100ms=int((np.asarray(timings)>100).sum()),note='Not closed-loop latency; flat check analytical, GD2 marker test independent')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--project',type=Path,default=Path(__file__).resolve().parent); p.add_argument('--mode',choices=('static','render','all'),default='all'); p.add_argument('--out',type=Path,default=Path('ket_qua_gd3_1')); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    results={}
    def run(name,fn):
        try: results[name]={'status':'PASS','details':fn()}
        except ModuleNotFoundError as e: results[name]={'status':'BLOCKED','error':str(e)}
        except Exception as e: results[name]={'status':'FAIL','error':str(e),'traceback':traceback.format_exc()}
        print(name+': '+results[name]['status'],flush=True)
    run('mesh_geometry',mesh_check); run('noise_profiles',lambda:noise_check(a.out)); run('gd2_config_unchanged',lambda:xml_check(a.project))
    if a.mode!='static': run('mujoco_render',lambda:render_check(a.project,a.out))
    else: results['mujoco_render']={'status':'BLOCKED','error':'Static mode only'}
    statuses=[r['status'] for r in results.values()]; status='FAIL' if 'FAIL' in statuses else 'BLOCKED' if 'BLOCKED' in statuses else 'PASS'; report=dict(status=status,checks=results)
    (a.out/'kiem_tra_gd3_1.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8'); print('RESULT:',status,'OUTPUT:',a.out.resolve()); return 0 if status=='PASS' else 1

if __name__=='__main__': raise SystemExit(main())
