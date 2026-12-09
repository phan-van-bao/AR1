"""Plot the first wave run of the most recent benchmark."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from thu_nghiem_nhan_dien import ROOT,read,rows
bench=sorted((ROOT/'bench20').glob('*/runs.json'))[-1]
run=read(bench)[0]
out=ROOT/'ket_qua_live'/run['log']
track=[r for r in rows(out/'tcp.csv') if float(r['x_mm'])>=-55]
frames=rows(out/'camera.csv')
fig,(a,b)=plt.subplots(2,1,figsize=(10,6),constrained_layout=True)
a.set_title('AR1  /  Rãnh lượn sóng · MuJoCo · U-Net')
for key,title,style in [('ref_y_mm','Tâm rãnh','-'),('y_mm','Mỏ','--')]:
    a.plot([float(r['x_mm']) for r in track],[float(r[key]) for r in track],style,label=title)
a.set(xlabel='X (mm)',ylabel='Y (mm)')
a.legend()
b.scatter([float(r['capture_s']) for r in frames],[float(r['decision_ms']) for r in frames],s=9,color='#008576')
b.axhline(50,color='#bf4230',label='Hạn 50 ms')
b.set(xlabel='Thời gian thực (s)',ylabel='Ảnh → quyết định (ms)')
b.legend()
fig.savefig(bench.parent/'wave.png',dpi=160)
