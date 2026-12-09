from live_engine import Session,ROOT
from auto_route import route
from datetime import datetime
import threading,time
from PIL import Image,ImageDraw,ImageFont
import sys
out=ROOT/'phoi_tu_anh'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
out.mkdir(parents=True)
photo=ROOT/'AR1_TRAIN_V5/data/images/AR1_0004_KAGGLE_straight.png'
path=route(photo,210,250,out)
s=Session()
worker=threading.Thread(target=s.run,args=('photo','AI','sach',path))
worker.start()
frames=[]
while worker.is_alive():
    if s.frame and '--video' in sys.argv:
        frames.append((time.perf_counter(),s.frame))
    time.sleep(.08)
worker.join()
if s.error:raise RuntimeError(s.error)
print(s.folder,s.result,flush=True)
if frames:
    import subprocess
    pipe=subprocess.Popen(['ffmpeg','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','960x440','-r','12','-i','-','-c:v','libx264','-pix_fmt','yuv420p',str(out/'demo.mp4')],stdin=subprocess.PIPE)
    font=ImageFont.truetype('arial.ttf' if sys.platform=='win32' else 'DejaVuSans.ttf',19)
    j=0
    for i in range(int((frames[-1][0]-frames[0][0])*12)+1):
        while j+1<len(frames) and frames[j+1][0]<=frames[0][0]+i/12:j+=1
        scene,panel,state,hz,ms,*_=frames[j][1]
        pic=Image.new('RGB',(960,440),'#122332')
        for k,a in enumerate([scene,panel]):
            if a is None:continue
            im=a if isinstance(a,Image.Image) else Image.fromarray(a)
            pic.paste(im.resize((480,360)),(480*k,40))
        draw=ImageDraw.Draw(pic)
        draw.text((12,7),'AR1   /   MuJoCo từ ảnh mẫu 004',font=font)
        draw.text((492,7),'Camera trước mỏ 70 mm   /   U-Net',font=font)
        draw.text((12,405),f'{i/12:.1f} s     {state}      |      Ảnh đến quyết định gần nhất {ms:.1f} ms      |      Kích thước giả định',font=font)
        pipe.stdin.write(pic.tobytes())
    pipe.stdin.close()
    if pipe.wait():raise RuntimeError('Video encoding failed')
if s.result['reason']!='END':raise SystemExit(1)
