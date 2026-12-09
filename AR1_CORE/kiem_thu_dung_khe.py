"""Re-run automatic photo-to-MuJoCo geometry checks on the difficult AR1 set."""

from datetime import datetime
import csv
import json
from pathlib import Path

from auto_route import ROOT, route_with_auto_crop
from mo_phong import build


def main():
    source=ROOT.parent/'DO_AN/AR1_ROBOFLOW_TEST'
    output=ROOT/'phoi_tu_anh'/datetime.now().strftime('kiem_thu_dung_khe_%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True)
    with (source/'danh_sach.csv').open(encoding='utf-8-sig') as file:
        cases=[(r['file'],source/r['file'],'Roboflow',int(r['id'])) for r in csv.DictReader(file)]
    for name in ('duong_cong.png','anh_phan_xa.jpg'):
        cases.append((name,ROOT/'vi_du_ngoai_data'/name,'Ngoài tập',None))
    columns=['image','source','result','stage','reason','label_tracks',
             'label_review_status','best_attempt_coverage_pct']
    with (output/'doi_chieu.csv').open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=columns)
        writer.writeheader()
        for name,image,group,image_id in cases:
            folder=output/Path(name).stem
            stage='geometry'
            result,reason='REJECT',''
            try:
                path=route_with_auto_crop(image,210,250,folder)
                build('photo',path=path)
                result,stage,reason='READY','',''
            except ValueError as error:
                stage=getattr(error,'stage',stage)
                result,reason='REJECT',str(error)
            label_tracks=''
            label_status=''
            if image_id is not None:
                label_file=ROOT/'AR1_TRAIN_V5'/'nhan_da_ra'/f'AR1_{image_id:04d}.json'
                if label_file.is_file():
                    label=json.loads(label_file.read_text(encoding='utf-8'))
                    label_tracks=len(label.get('centerline_segments',[]))
                    label_status=label.get('review_status','')
                    if result=='READY' and label_tracks>1:
                        result='REVIEW'
                        stage='multiple_labeled_tracks'
                        reason=(f'Nhãn lưu trữ có {label_tracks} đường tâm riêng; ảnh không xác định duy nhất '
                                'đường nào cần bám. Khoanh riêng một khe rồi kiểm tra lại.')
            metadata=[json.loads(p.read_text(encoding='utf-8')) for p in folder.rglob('agreement.json')]
            covered=max((m['agreement_within_4mm'] for m in metadata),default=0)
            writer.writerow(dict(image=name,source=group,result=result,stage=stage,reason=reason,
                                 label_tracks=label_tracks,label_review_status=label_status,
                                 best_attempt_coverage_pct=round(100*covered,2)))
            print(name,result,stage,flush=True)
    print(output,flush=True)


if __name__=='__main__':
    main()
