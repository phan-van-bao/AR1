"""Đối chiếu log với hành vi mong đợi và kiểm tra dữ liệu đã đóng gói."""
import csv
import json
from pathlib import Path
import unittest
import numpy as np
from hieu_chuan import fit,project
from nhieu_camera import disturb
from chi_so import tracking_metrics

ROOT=Path(__file__).resolve().parent
class TestV6(unittest.TestCase):
    def test_calibration(self):
        p=np.array([[0,0],[80,0],[10,90],[90,90],[40,40]],float)
        h=np.array([[.24,-.13,13],[.08,.3,35],[.0002,.0003,1]])
        target=project(h,p)
        np.testing.assert_allclose(project(fit(p[:4],target[:4]),p[4:]),target[4:])
        with self.assertRaises(ValueError):
            fit(np.ones((4,2)),target[:4])
    def test_groups(self):
        rows=list(csv.DictReader((ROOT/'data_mo_phong/manifest.csv').read_text().splitlines()))
        self.assertEqual(len(rows),144)
        for group in {r['group_id'] for r in rows}:
            self.assertEqual(len({r['split'] for r in rows if r['group_id']==group}),1)
        for r in rows:
            self.assertEqual(bool(r['mask']),r['status']!='UNOBSERVABLE')
            for k in ['image','mask']:
                if r[k]:self.assertTrue((ROOT/'data_mo_phong'/r[k]).is_file())
    def test_fault(self):
        a=np.ones((180,240,3),dtype='uint8')
        np.testing.assert_equal(disturb(a,'loa',25),255)
        np.testing.assert_equal(disturb(a,'loa',31),a)
    def test_actual_runs(self):
        tested=set()
        for f in (ROOT/'ket_qua_v6').glob('*/summary.json'):
            s=json.loads(f.read_text())
            rows=list(csv.DictReader((f.parent/'frames.csv').read_text().splitlines()))
            self.assertEqual(s['frames'],len(rows))
            self.assertEqual(s['mean_y_mm'],tracking_metrics(rows)['mean_y_mm'])
            if s['case'] in ('tre','loa','mat-anh','loa-keo-dai'):
                bad=[r for r in rows if 22<=int(r['frame'])<30]
                self.assertEqual(len(bad),8)
                self.assertTrue(all(r['visible']=='0' for r in bad))
                self.assertEqual(s['reached_end'],s['case']!='loa-keo-dai')
                tested.add(s['case'])
        self.assertEqual(tested,{'tre','loa','mat-anh','loa-keo-dai'})
if __name__=='__main__':
    unittest.main()
