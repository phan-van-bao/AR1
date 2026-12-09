"""Dựng phôi minh họa từ ảnh phẳng đã chỉnh phối cảnh. Hướng tiến dọc xuống ảnh."""
from pathlib import Path
import sys
import argparse
import json
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'AR1_TRAIN_V5'))
from inference import predict,load_model
import torch

def extract(image,width,height,output):
    if not 0<width<=210 or not 0<height<=250:
        raise ValueError('Kích thước vùng chụp phải nằm trong phôi mô phỏng 250 × 210 mm.')
    torch.set_num_threads(2)
    run=ROOT/'AR1_TRAIN_V5/ket_qua/holdout'
    model,cfg,device=load_model(run/'best.pt')
    settings=json.loads((run/'settings_val.json').read_text())
    im=Image.open(image).convert('RGB')
    pred=predict(im,model,cfg,device,'unet',settings)
    t=pred['transform']
    mask=pred['mask'][t['pad_y']:t['pad_y']+t['resized_height'],t['pad_x']:t['pad_x']+t['resized_width']]
    h,w=mask.shape
    track=[]
    for row in range(h):
        edges=np.flatnonzero(np.diff(np.r_[False,mask[row],False]))
        runs=[(a,b) for a,b in zip(edges[::2],edges[1::2]) if b-a>=2]
        if len(runs)>1:
            raise ValueError('Có nhiều dải rãnh trên cùng một hàng. Cần xác định lại vùng ảnh.')
        if runs:
            a,b=runs[0]
            track.append((row,(a+b-1)/2))
    p=np.array(track)
    if len(p)<12 or np.diff(p[:,0]).max()>3 or np.max(abs(np.diff(p[:,1])))>w*.06:
        raise ValueError('Đường tâm bị đứt, quá ngắn hoặc nhảy ngang.')
    xy=np.column_stack((((p[:,0]+.5)/h-.5)*height,(.5-(p[:,1]+.5)/w)*width))
    if xy[0,0]>-56 or xy[-1,0]<100:
        raise ValueError('Đường nhìn thấy chưa phủ hành trình demo từ −55 tới +65 mm và vùng camera nhìn trước.')
    out=Path(output)
    out.mkdir(parents=True,exist_ok=True)
    d=ImageDraw.Draw(im)
    d.line([(float((u+.5)*im.width/w-.5),float((v+.5)*im.height/h-.5)) for v,u in p],fill='orange',width=3)
    im.save(out/'duong_de_xuat.jpg')
    np.savetxt(out/'duong_mm.csv',xy,delimiter=',',header='x_mm,y_mm',comments='')
    return out/'duong_mm.csv'

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('image')
    parser.add_argument('--width-mm',type=float,required=True)
    parser.add_argument('--height-mm',type=float,required=True)
    parser.add_argument('--out',required=True)
    a=parser.parse_args()
    print(extract(a.image,a.width_mm,a.height_mm,a.out))
