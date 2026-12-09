"""Convert an explicitly reviewed image centerline into a planar MuJoCo joint."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def save_route(source, clicks, display_size, width_mm, height_mm, output):
    if not (0 < width_mm <= 210 and 0 < height_mm <= 250):
        raise ValueError('Cần đo vùng ảnh trên phôi; tối đa 210 × 250 mm.')
    w, h = display_size
    p = np.asarray(clicks, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3:
        raise ValueError('Hãy nhấp ít nhất ba điểm từ trên xuống dưới trên tâm khe.')
    if not np.isfinite(p).all() or np.any(np.diff(p[:, 1]) <= 1):
        raise ValueError('Các điểm phải đi từ mép trên xuống mép dưới, không lùi lại.')
    if p[0, 1] > .06*h or p[-1, 1] < .94*h:
        raise ValueError('Đường cần bắt đầu sát mép trên và kết thúc sát mép dưới ảnh phôi.')
    if np.any(p[:, 0] < 2) or np.any(p[:, 0] > w-3):
        raise ValueError('Tâm khe phải nằm bên trong vùng ảnh.')
    # Demo workpiece is 250 mm long. An image shorter than that cannot establish
    # its complete metric trajectory; require a measured full-size rectified ROI.
    if abs(height_mm-250) > 1:
        raise ValueError('Mô phỏng hiện dùng phôi dài 250 mm. Hãy chụp/chỉnh phối cảnh đủ chiều dài 250 mm.')
    row = np.arange(h, dtype=float)
    col = np.interp(row, p[:, 1], p[:, 0])
    col[:int(np.ceil(p[0, 1]))] = p[0, 0]
    col[int(np.floor(p[-1, 1]))+1:] = p[-1, 0]
    x = ((row+.5)/h-.5)*height_mm
    y = (.5-(col+.5)/w)*width_mm
    if np.max(abs(y)) >= 95:
        raise ValueError('Đường ra ngoài vùng kẹp của phôi; hãy chỉnh ảnh hoặc điểm vẽ.')
    if np.max(abs(np.diff(y))) > 4:
        raise ValueError('Đường tâm có góc gấp vượt khả năng bám; thêm điểm và kiểm tra khe.')
    out = Path(output)
    out.mkdir(parents=True,exist_ok=True)
    path = out/'duong_mm.csv'
    np.savetxt(path,np.column_stack((x,y)),delimiter=',',header='x_mm,y_mm',comments='')
    image=Image.open(source).convert('RGB')
    scale_x,scale_y=image.width/w,image.height/h
    line=[(round(float(u*scale_x)),round(float(v*scale_y))) for u,v in zip(col,row)]
    ImageDraw.Draw(image).line(line,fill='#ff9e2c',width=max(2,image.width//320))
    image.save(out/'duong_de_xuat.jpg')
    (out/'nguon_duong.txt').write_text('Người dùng vẽ và xác nhận tâm khe trên ảnh tĩnh; kích thước ảnh do người dùng nhập. Không phải AI tự nhận diện hoặc hiệu chuẩn camera thật.\n',encoding='utf-8')
    return path
