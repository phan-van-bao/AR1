"""Portable, read-only check of the bundled demonstration, not research approval."""
import csv
import json
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT=Path(__file__).resolve().parent


def inspect_manifest(path, columns, expected_count, errors):
    if not path.is_file():
        errors.append(f'Missing manifest: {path.name}')
        return 0
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        missing_columns = set(columns)-set(reader.fieldnames or ())
        if missing_columns:
            errors.append(f'{path.name}: missing columns {sorted(missing_columns)}')
            return 0
        rows = list(reader)
    if len(rows)!=expected_count:
        errors.append(f'{path.name}: {len(rows)}/{expected_count} rows')
    missing = [row[column] for row in rows for column in columns
               if not row[column] or not (path.parent/row[column]).is_file()]
    if missing:
        errors.append(f'{path.name}: {len(missing)} missing files, first: {missing[:3]}')
    return len(rows)


def main():
    errors=[]
    xml=ET.parse(ROOT/'cartesian.xml')
    travel={}
    for name,axis in [('x_slide','X'),('y_slide','Y'),('z_slide','Z')]:
        joint=xml.find(f".//joint[@name='{name}']")
        if joint is None:
            errors.append('Khong co khop '+name);continue
        lo,hi=map(float,joint.attrib['range'].split())
        travel[axis]=round((hi-lo)*1000,3)
    if travel!={'X':400.0,'Y':300.0,'Z':250.0}:
        errors.append('Hanh trinh ba truc khong dung')
    photos=ROOT/'AR1_TRAIN_V5/data/danh_sach_600.csv'
    real=inspect_manifest(photos, ('image',), 600, errors)
    gd4file=ROOT/'data_gd4_1200/manifest_gd4.csv'
    synthetic=inspect_manifest(gd4file, ('image_path','mask_path','ignore_path','label_path'),
                               1200, errors)
    model='missing'
    try:
        from so_sanh_nghien_cuu import load
        load('gd4_mix')
        model='gd4_mix loaded and hash verified'
    except Exception as e:
        errors.append(f'Khong nap duoc AI: {e}')
    camera_offset=None
    try:
        import mujoco
        robot=mujoco.MjModel.from_xml_path(str(ROOT/'cartesian.xml'))
        simulator=mujoco.__version__
        data=mujoco.MjData(robot)
        mujoco.mj_forward(robot,data)
        delta=(data.camera('seam_camera').xpos-data.site('torch_tcp').xpos)*1000
        camera_offset=[round(float(value),3) for value in delta]
        if camera_offset != [70.,0.,90.]:
            errors.append(f'Camera-to-TCP offset: {camera_offset} mm')
    except Exception as e:
        simulator='unavailable';errors.append(f'MuJoCo: {e}')
    result=dict(status='FILES_OK' if not errors else 'HOLD',errors=errors,
        travel_mm=travel,camera_to_tcp_xyz_mm=camera_offset,
        photo_manifest=real,gd4_manifest=synthetic,
        ai_checkpoint=model,mujoco=simulator,
        scope='Integrity + model loading; not a performance or real-world welding certificate')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if not errors else 2

if __name__=='__main__':raise SystemExit(main())
