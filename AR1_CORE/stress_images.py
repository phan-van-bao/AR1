"""Independent procedural images. The exact seam is known in original pixels."""
from auto_route import load,mixed_mask
from thu_nghiem_nhan_dien import ROOT,write,save
from PIL import Image,ImageDraw
import torch
import numpy as np

def main():
    torch.set_num_threads(1)
    models={tag:load(tag) for tag in ('gd4_mix','extended_cpu','mixed_legacy_6')}
    from trough import supported_mask
    models['gd4_checked']=models['gd4_mix']
    folder=ROOT/'thu_nghiem_anh_that/gd4_mix'
    rng=np.random.default_rng(48393)
    y,x=np.indices((240,320))
    records=[]
    sheet=Image.new('RGB',(960,960))
    for i in range(24):
        path=(rng.uniform(90,230)+rng.uniform(-.25,.25)*(y-120)
              +rng.uniform(5,34)*np.sin(y/rng.uniform(32,120)+rng.uniform(0,6)))
        surface=140+20*np.sin(x/65)+rng.normal(0,5,x.shape)
        line=90*np.exp(-((x-path)/rng.uniform(2,5))**2)
        for j,condition in enumerate(('clean','shadow','glare','absent')):
            raw=surface.copy()
            if condition!='absent':
                raw-=line
            if condition=='shadow':
                raw*=.35+.65*y/240
            if condition=='glare':
                raw+=205*np.exp(-((x-path[120,0])/45)**2-((y-120)/35)**2)
            image=Image.fromarray(raw.clip(0,255).astype('uint8')).convert('RGB')
            for tag,net in models.items():
                mask=mixed_mask(image,net)
                if tag=='gd4_checked': mask=supported_mask(image,mask)
                overlay=image.copy()
                draw=ImageDraw.Draw(overlay)
                errors=[]
                for index,row in enumerate(mask):
                    v=2*index+1
                    if condition!='absent':
                        draw.point((int(path[v,0]),v),fill='lime')
                    edges=np.flatnonzero(np.diff(np.r_[False,row,False]))
                    if len(edges)!=2:continue
                    u=2*edges.mean()-.5
                    errors.append(abs(u-path[v,0]))
                    draw.point((int(u),v-1),fill='red')
                if tag=='gd4_checked' and i<3:
                    sheet.paste(overlay,(320*i,240*j))
                records.append(dict(id=i,condition=condition,model=tag,returned=len(errors),
                    within_5px=sum(int(e<=5) for e in errors) if condition!='absent' else 0,
                    total=120))
    sheet.save(folder/'stress.png')
    write(folder/'stress.csv',records)
    summary={}
    for tag in models:
        summary[tag]={}
        for condition in ('clean','shadow','glare','absent'):
            sample=[r for r in records if r['model']==tag and r['condition']==condition]
            key='returned' if condition=='absent' else 'within_5px'
            summary[tag][condition]=round(100*sum(r[key] for r in sample)/sum(r['total'] for r in sample),2)
    save(folder/'stress.json',summary)
    print(summary)

if __name__=='__main__':
    main()
