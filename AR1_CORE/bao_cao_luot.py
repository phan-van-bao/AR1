"""Per-run visual evidence created after the control loop finishes."""
from collections import Counter
from html import escape
from pathlib import Path
import json
import math
from PIL import Image,ImageDraw


def create_report(folder, result, track, images, detections, snapshots):
    folder=Path(folder)
    width,height=1150,400
    plot=Image.new('RGB',(width,height),'#f6f8fb')
    pen=ImageDraw.Draw(plot)
    left,right,top,bottom=65,width-35,35,height-55
    lo=result.get('planned_start_x_mm',-55)
    hi=result.get('planned_end_x_mm',55)
    pen.rectangle((left,top,right,bottom),outline='#8594a3',width=2)
    def xy(x,y):
        return (left+(x-lo)/(hi-lo)*(right-left), bottom-(y+30)/60*(bottom-top))
    for val in (-20,0,20):
        yy=xy(0,val)[1]
        pen.line((left,yy,right,yy),fill='#dbe4ed',width=1)
        pen.text((10,yy-7),f'{val:+d} mm',fill='#34495e')
    segment=[r for r in track if lo<=r[1]<=hi and math.isfinite(r[2]) and math.isfinite(r[3])]
    if segment:
        step=max(1,len(segment)//600)
        for idx,color in ((3,'#a47518'),(2,'#e25d32')):
            pts=[xy(float(r[1]),float(r[idx])) for r in segment[::step]]
            if len(pts)>1:pen.line(pts,fill=color,width=3,joint='curve')
        for r in segment[::max(1,len(segment)//22)]:
            cx,cy=xy(float(r[1]),float(r[3]))
            pen.ellipse((cx-3,cy-3,cx+3,cy+3),fill='#ffd553',outline='#5a4c20')
    pen.text((left,8),'Cham vang: ranh chuan MuJoCo (chi cham diem)  |  Duong cam: mo TCP',fill='#243749')
    pen.text((left,bottom+15),f'X {lo:+.0f} mm',fill='#34495e')
    pen.text((right-55,bottom+15),f'X {hi:+.0f} mm',fill='#34495e')
    plot.save(folder/'quy_dao_doi_chieu.png')
    titles={'quet_truoc':'Camera quet truoc - mo duoc nang',
            'bat_dau':'Mo den doan da do',
            'dang_bam':'Camera nhan dien lien tuc - mo bam ranh',
            'gan_ket_thuc':'Gan ket thuc doan bam'}
    cards=[]
    for name in titles:
        if name not in snapshots:continue
        scene,panel=snapshots[name]
        im=Image.new('RGB',(720,390),'#111d29')
        im.paste(Image.fromarray(scene).resize((480,360)),(0,25))
        im.paste(Image.fromarray(panel).resize((240,180)),(480,25))
        ImageDraw.Draw(im).text((8,5),titles[name],fill='white')
        im.save(folder/f'{name}.png')
        cards.append(f'<figure><img src="{name}.png"><figcaption>{escape(titles[name])}</figcaption></figure>')
    counts=Counter(row[1] for row in images)
    state=', '.join(f'{escape(str(key))}: {value}' for key,value in counts.items())
    scope=escape(str(result.get('reference_origin','Chưa rõ')))
    p95=result.get('p95_ms')
    decision_delay=f'{p95:.2f} ms' if p95 is not None else 'Không có'
    command_delay=result.get('capture_to_first_y_command_p95_ms')
    decision_command_delay=result.get('decision_to_first_y_command_p95_ms')
    command_detail = (f'<p>P95 capture → quyết định AI: {p95:.2f} ms; quyết định → lệnh Y đầu tiên dùng điểm ảnh: '
                      f'{decision_command_delay:.2f} ms; tổng capture → lệnh Y đầu tiên: {command_delay:.2f} ms. '
                      f'Khoảng quyết định → lệnh Y bao gồm thời gian quan sát được giữ trong bộ đệm/look-ahead trước '
                      f'khi điểm ảnh đóng góp vào hiệu chỉnh Y; đây không phải độ trễ suy luận riêng của AI.</p>'
                      if command_delay is not None and decision_command_delay is not None and p95 is not None else '')
    clip=result.get('arc_clipped_pct_p95')
    arc_detail = (f'<p>Hồ quang xuất hiện trong {result["arc_capture_count"]} ảnh. P95 tỷ lệ pixel gần bão hòa '
                  f'là {clip:.3f}%. <a href="arc_camera.csv">Dữ liệu hồ quang theo ảnh</a>.</p>'
                  if clip is not None else '')
    def distance(key):
        value=result.get(key)
        return f'{value:.2f} mm' if value is not None else 'Chưa đo'
    text=f'''<!doctype html><html lang="vi"><meta charset="utf-8"><title>AR1 - Bằng chứng lượt chạy</title>
<style>body{{font:16px system-ui;max-width:1160px;margin:24px auto;color:#172735;background:#f6f8fb}}
figure{{display:inline-block;margin:12px 0}}img{{max-width:100%;height:auto}}figcaption{{padding:8px}}
.note{{background:#fff3d6;padding:16px;border-left:5px solid #bd8032}}
table{{border-collapse:collapse;background:white}}td,th{{border:1px solid #b9c6d0;padding:9px}}</style>
<h1>AR1 · Ảnh → tâm rãnh → lệnh → mỏ</h1>
<p class="note">{scope}. Tâm chuẩn chỉ dùng chấm điểm, không đưa vào điều khiển. Ảnh tĩnh ngoài được dựng thành phôi MuJoCo rồi camera MuJoCo chụp tiếp; không phải luồng camera thật.</p>
<p>Phạm vi TCP bám theo X: {result.get('tracked_x_span_mm',0):.1f}/{result.get('seam_x_span_mm',0):.1f} mm ({result.get('tracked_x_pct',0):.1f}%).</p>
<p>Khoảng chưa bám tính từ mép khe theo X: đầu {distance('seam_start_untracked_mm')}, cuối {distance('seam_end_untracked_mm')}.
Sai số ngang Y lúc vào bám: {distance('start_lateral_error_mm')}. Sai số ngang Y tại điểm bám cuối: {distance('end_lateral_error_mm')}.</p>
<table><tr><th>Kết thúc</th><th>Ảnh mới hợp lệ/giây</th><th>P95 ảnh → quyết định</th><th>MAE mỏ (mô phỏng)</th><th>Lỗi lớn nhất</th></tr>
<tr><td>{escape(str(result.get('reason')))}</td><td>{result.get('fresh_hz',0):.2f}</td><td>{decision_delay}</td>
<td>{result.get('mae_mm') if result.get('mae_mm') is not None else 'Không có'} mm</td>
<td>{result.get('max_mm') if result.get('max_mm') is not None else 'Không có'} mm</td></tr></table>
<p><strong>Tiêu chí bám liên tục · {'Đạt' if result.get('tracking_pass') else 'Chưa đạt' if result.get('control')=='closed' else 'Không áp dụng'}</strong>
 · Tốc độ đặt {result.get('speed_mm_s',15)} mm/s
 · Mất tâm {result.get('live_no_center_count','?')}/{result.get('live_frame_count','?')} ảnh quan sát trực tiếp
 · Quyết định bị loại {result.get('lost_decision_pct',0):.2f}%.</p>
<p>Khôi phục sau khi ảnh trở lại · {result.get('recovered_events',0)}/{len(result.get('dropout_events',[]))} lần.
Thời gian lâu nhất {max((round(e['recovery_ms'],1) for e in result.get('dropout_events',[]) if e.get('recovery_ms') is not None),default='—')} ms.</p>
{command_detail}{arc_detail}
<p>Chiều chạy {'−X' if result.get('direction_x')==-1 else '+X'} · Trục ngang đồ thị tăng theo chiều chạy.
Phôi {escape(str(result.get('joint')))} · Nhận từ ảnh {escape(str(result.get('detected_joint') or 'chọn tay'))}.
Sai số Y lớn nhất trong vùng giao ±4 mm · {distance('crossing_max_mm')}.</p>
<p>Nguồn Z · {escape(str(result.get('z_source','flat')))} · Sai số khoảng cách đến mặt phôi
trung bình {distance('z_mae_mm')}, lớn nhất {distance('z_max_mm')}.</p>
<p>Nguồn điểm đo được chấp nhận · {escape(str(result.get('accepted_sources',{})))}.
profile_only dùng biên ảnh, unet_guided_profile dùng U-Net giới hạn vùng đo biên.</p>
<p>Sai số tâm ảnh so với hình học MuJoCo: MAE {result.get('image_mae_mm') if result.get('image_mae_mm') is not None else 'Không có'} mm,
max {result.get('image_max_mm') if result.get('image_max_mm') is not None else 'Không có'} mm,
trên {result.get('image_scored_frames',0)} ảnh được chấp nhận. Ảnh không tìm được tâm hoặc bị từ chối phải xem riêng trong camera.csv.</p>
<h2>Chuyển động so với khe chuẩn</h2><img src="quy_dao_doi_chieu.png">
<h2>Bốn giai đoạn nhìn từ robot và camera</h2>{''.join(cards)}
<h2>Quyết định của camera</h2><p>{state}</p>
<p>Kiểm tra dữ liệu thô: <a href="detection_frames.csv">từng ảnh/tâm</a> ·
<a href="vision_points.csv">điểm dùng điều khiển</a> · <a href="tcp.csv">lệnh và quỹ đạo</a> ·
<a href="first_y_commands.csv">ảnh đến lệnh Y</a> ·
<a href="summary.json">tổng kết</a>.</p>
<p>Đây là bằng chứng trên MuJoCo. Ảnh thật độc lập phải được gán tâm và hiệu chuẩn mm trước khi báo cáo sai số thực.</p></html>'''
    (folder/'bang_chung.html').write_text(text,encoding='utf-8')
