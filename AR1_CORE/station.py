"""AR1 live station. Tk owns widgets; a worker owns MuJoCo and OpenGL."""
from gl_start import prime
prime()
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import ttk,filedialog,messagebox,simpledialog
from PIL import Image,ImageDraw,ImageOps,ImageTk
from live_engine import Session, ROOT
from nhieu_camera import CASES, LATE_OUTAGE

win=tk.Tk()
def paired_report(event=None):
    import webbrowser
    latest=max((ROOT/'paired').glob('*/index.html'),default=None)
    if latest is None:
        messagebox.showinfo('Đối chứng','Chạy python AR1.py paired để tạo bảng.')
    else:
        webbrowser.open(latest.as_uri())
win.bind('<F8>',paired_report)
def photos(event=None):
    import webbrowser
    page=max((ROOT/'photo_test').glob('*/index.html'),default=None)
    if page:
        webbrowser.open(page.as_uri())
    else:
        messagebox.showinfo('Ảnh nguồn','Chạy python AR1.py photo-test trước.')
win.bind('<F9>',photos)
win.title('AR1 / MuJoCo - Mô phỏng · F8 đối chứng robot · F9 đối chiếu ảnh TEST')
win.geometry(f'{min(1280,win.winfo_screenwidth()-50)}x{min(800,win.winfo_screenheight()-100)}')
bg,fg='#101c2a','#edf4fa'
win.configure(bg=bg)
style=ttk.Style()
style.theme_use('clam')
style.configure('TButton',padding=7,font=('Segoe UI',10))
style.configure('Go.TButton',background='#50dab5')
def row():
    bar=tk.Frame(win,bg=bg)
    bar.pack(fill='x',padx=16,pady=6)
    return bar
def label(parent,value,size=11,color=fg):
    item=tk.Label(parent,text=value,bg=bg,fg=color,font=('Segoe UI',size),anchor='w')
    item.pack(side='left',padx=4)
    return item
header=row()
label(header,'AR1   /   Hai phôi · camera tự bám khe',18)
state=label(header,'Sẵn sàng · bấm Chạy mô phỏng',12,'#52e5c1')
bar=row()
def choice(caption, values, width=18):
    field=tk.Frame(bar,bg=bg)
    field.pack(side='left',padx=4)
    tk.Label(field,text=caption,bg=bg,fg=fg,font=('Segoe UI',9)).pack(anchor='w')
    box=ttk.Combobox(field,values=values,state='readonly',width=width)
    box.current(0)
    box.pack()
    return box
shape=choice('Dạng rãnh',['Hai phôi · khe cong','Hai phôi · khe thẳng','Hai phôi · rãnh ngẫu nhiên'],23)
shape.configure(values=(*shape.cget('values'),'Khe nghiêng','Cung parabol','Đổi bán kính'))
shape.current(1)
method=choice('Thuật toán',['U-Net GD4 mix','Đối chứng B4','AI · tắt hiệu chỉnh Y','AI + chuẩn hóa sáng'])
case=choice('Điều kiện camera',['Ánh sáng thường','Trắng toàn ảnh','Mất ảnh','Lóa cục bộ','Trắng kéo dài'])
case.configure(values=(*case.cget('values'), 'Hồ quang hàn', 'Hồ quang có lọc',
                       'Mất ảnh cuối đường'))
method.configure(values=(*method.cget('values'), 'B4 dò mép tấm'))
joint=choice('Mối ghép',['Giáp mối', 'Rãnh chữ V', 'Hàn chồng','Ẩn loại · tự nhận'],15)
speed_box=choice('Tốc độ',[f'{v} mm/s' for v in (5,10,15,20,25)],9)
speed_box.current(2)
reverse_mode=tk.BooleanVar()
warp_mode=tk.BooleanVar()
cross_mode=tk.BooleanVar()
auto_mode=tk.BooleanVar()
advanced=ttk.Menubutton(bar,text='Phôi nâng cao')
advanced_menu=tk.Menu(advanced,tearoff=False)
for title,flag in [('Tự nhận dạng mối ghép từ ảnh',auto_mode),
                   ('Giao ngang · theo nhánh dọc X',cross_mode),
                   ('Cong Z · đo độ sâu mô phỏng',warp_mode),
                   ('Chạy −X · đổi phía gá camera',reverse_mode)]:
    advanced_menu.add_checkbutton(label=title,variable=flag)
advanced.configure(menu=advanced_menu)
advanced.pack(side='left',padx=4)
last_seed=None
def repeat_workpiece():
    if last_seed is not None:
        shape.current(2)
        start(seed=last_seed)

controls=row()
repeat_btn=ttk.Button(controls,text='Chạy lại phôi',command=repeat_workpiece)
FULL_COURSE = '--short-course' not in sys.argv
session=Session(full_course=FULL_COURSE)
worker=None
closing=False
seen=None
shown=0
plot_history=[]
last_plot_time=0.

def enable(running):
    advanced.configure(state='disabled' if running else 'normal')
    repeat_btn.configure(state='disabled' if running or last_seed is None else 'normal')
    disturbances.configure(state='normal' if running else 'disabled')
    for box in (shape,method,case,joint,speed_box):
        box.configure(state='disabled' if running else 'readonly')
    for btn in (start_btn,custom_btn):
        btn.configure(state='disabled' if running else 'normal')
    for btn in (pause_btn,stop_btn):
        btn.configure(state='normal' if running else 'disabled')
    pause_btn.configure(text='Tạm dừng')

def from_photo(file=None,corners=None,auto_run=False,crop_box=None,model_tag='gd4_mix',
               width_mm=210,length_mm=250,scale_calibrated=False):
    from datetime import datetime
    import json
    # Fixed dimensions of the two MuJoCo plates in phoi_giap_moi.BOUNDS:
    # X=-125..125 mm, Y=-105..105 mm. These are simulation coordinates,
    # never an inferred physical measurement from a single photograph.
    width,height=float(width_mm),float(length_mm)
    if file is None:
        file=filedialog.askopenfilename(title='Chọn ảnh phôi có khe cần nhận diện',filetypes=[('Ảnh','*.png *.jpg *.jpeg')])
        if not file:return
    original_file=file
    try:
        with Image.open(file) as source:
            image=source.convert('RGB')
        if crop_box is not None:
            image=image.crop(crop_box)
        if corners is not None:
            from phoi_phang import rectify
            corrected=rectify(image,corners)
    except (OSError,ValueError) as error:
        messagebox.showwarning('Không mở được ảnh phôi',str(error))
        return
    out=ROOT/'phoi_tu_anh'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=True)
    if crop_box is not None:
        (out/'vung_nguoi_dung_chon.json').write_text(
            json.dumps({'source':str(file),'bounds_px':crop_box}),encoding='utf-8')
        file=out/'anh_da_khoanh.png'
        image.save(file)
    if corners is not None:
        (out/'bon_goc_phoi.json').write_text(json.dumps({'source':str(file),'corners_px':corners}),encoding='utf-8')
        file=out/'anh_chinh_phoi_canh.png'
        corrected.save(file)
        image=corrected
    (out/'kich_thuoc_gia_dinh.json').write_text(json.dumps({
        'width_mm':width,'length_mm':height,
        'source':'user_measured_rectified_plate' if scale_calibrated else 'phoi_giap_moi.BOUNDS; nominal MuJoCo plate geometry',
        'physical_image_calibrated':bool(scale_calibrated),
        'camera_robot_transform_calibrated':False,
        'calibration_level':'image_scale_only' if scale_calibrated else 'nominal_simulation_scale',
        'assumption':('Scale ảnh dùng kích thước phôi người dùng đã đo; chưa hiệu chuẩn phép biến đổi camera-to-robot.'
                      if scale_calibrated else
                      'Ảnh phôi bao trọn một phôi nhìn từ trên và đã chỉnh phối cảnh; kích thước chỉ là giả định mô phỏng.')
    },ensure_ascii=False,indent=2),encoding='utf-8')
    enable(True)
    pause_btn.configure(state='disabled')
    stop_btn.configure(state='disabled')
    state.configure(text='Đang trích tâm từ ảnh…')
    input_view=None
    if auto_run:
        input_view=tk.Toplevel(win)
        input_view.title('AR1 · Ảnh đầu vào')
        image=ImageOps.contain(image,(640,480))
        picture=ttk.Label(input_view)
        picture.photo=ImageTk.PhotoImage(image)
        picture.configure(image=picture.photo)
        picture.pack(padx=12,pady=8)
        ttk.Label(input_view,text='Đang tìm tâm khe trên ảnh đầu vào…').pack(pady=(0,10))
        input_view.update_idletasks()
    failure=[]
    def extract_path():
        stage='Nhận diện khe'
        code='recognition'
        try:
            from auto_route import route_with_auto_crop
            path=route_with_auto_crop(file,width,height,out,model_tag=model_tag)
            stage='Dựng hình khe'
            code='geometry'
            from mo_phong import build
            build('photo',path=path)
            (out/'automatic_route.json').write_text(json.dumps({
                'decision':'ACCEPTED_AUTOMATICALLY',
                'model_tag':model_tag,
                'methods':'two-model agreement + continuous line + two-piece geometry',
                'camera':'MuJoCo camera runs a new inference on each capture',
                'physical_scale_verified':False
            },ensure_ascii=False,indent=2),encoding='utf-8')
        except Exception as e:
            failure.append(f'{stage}: {e}')
            (out/'ly_do_khong_chay.txt').write_text(failure[0],encoding='utf-8')
            (out/'trang_thai_nhan_dien.json').write_text(json.dumps({
                'decision':'REJECTED','stage':getattr(e,'stage',code),'reason':str(e)
            },ensure_ascii=False,indent=2),encoding='utf-8')
    task=threading.Thread(target=extract_path)
    task.start()
    def check():
        if task.is_alive():
            win.after(80,check)
            return
        if input_view is not None:
            if not input_view.winfo_exists():
                enable(False)
                state.configure(text='Đã đóng ảnh đầu vào')
                return
            input_view.destroy()
        enable(False)
        if failure:
            state.configure(text='Ảnh chưa đủ điều kiện dựng mô phỏng')
            if (out/'duong_de_xuat.jpg').exists() and (out/'agreement.json').exists():
                preview_photo(out,failure[0],retry_file=file if corners is None else None,
                              try_source_model=model_tag=='gd4_mix')
            elif corners is None and crop_box is None:
                if messagebox.askyesno('Chưa xác định được đường hàn',
                                       f'{failure[0]}\n\nBạn muốn khoanh vùng một phôi để thử lại?'):
                    choose_photo_region(file)
            else:
                messagebox.showwarning('Ảnh chưa đủ rõ để dựng khe',failure[0])
            return
        state.configure(text='Đã tìm đường tâm · xem ảnh trước khi chạy')
        preview_photo(out,auto_run=auto_run,original_file=original_file,
                      input_crop=crop_box,input_corners=corners)
    win.after(80,check)


def choose_skewed_photo(file,calibrate=False):
    with Image.open(file) as source:
        w,h=source.size
        resized=ImageOps.contain(source.convert('RGB'),(700,480))
    dialog=tk.Toplevel(win)
    dialog.title('Chỉnh phối cảnh phôi phẳng')
    dialog.transient(win)
    dialog.grab_set()
    instruction=('Chọn bốn góc ngoài của phôi đã biết kích thước, theo thứ tự: trên trái → trên phải → dưới phải → dưới trái.'
                 if calibrate else
                 'Chọn bốn góc theo thứ tự: trên trái → trên phải → dưới phải → dưới trái.')
    ttk.Label(dialog,text=instruction,
              wraplength=690).pack(pady=6)
    canvas=tk.Canvas(dialog,width=resized.width,height=resized.height,highlightthickness=0)
    canvas.pack(padx=8)
    canvas.photo=ImageTk.PhotoImage(resized)
    canvas.create_image(0,0,anchor='nw',image=canvas.photo)
    points=[]

    def mark(event):
        if len(points)==4:
            return
        points.append((event.x*w/resized.width,event.y*h/resized.height))
        canvas.create_oval(event.x-4,event.y-4,event.x+4,event.y+4,fill='orange',tags='corner')
        canvas.create_text(event.x+10,event.y, text=str(len(points)),fill='orange',tags='corner')
        confirm.configure(state='normal' if len(points)==4 else 'disabled')

    def reset():
        points.clear()
        canvas.delete('corner')
        confirm.configure(state='disabled')

    def submit():
        dimensions=None
        if calibrate:
            width_mm=simpledialog.askfloat('Kích thước phôi đã đo',
                'Nhập bề rộng phôi (mm), đo giữa hai góc trên:',parent=dialog,
                minvalue=10,maxvalue=400)
            if width_mm is None:
                return
            length_mm=simpledialog.askfloat('Kích thước phôi đã đo',
                'Nhập chiều dài phôi (mm), đo giữa cạnh trên và cạnh dưới:',parent=dialog,
                minvalue=10,maxvalue=400)
            if length_mm is None:
                return
            dimensions=(width_mm,length_mm)
        dialog.destroy()
        if dimensions is None:
            from_photo(file,points)
        else:
            from_photo(file,points,width_mm=dimensions[0],length_mm=dimensions[1],
                       scale_calibrated=True)

    canvas.bind('<Button-1>',mark)
    bar=ttk.Frame(dialog)
    bar.pack(pady=8)
    ttk.Button(bar,text='Chọn lại',command=reset).pack(side='left',padx=5)
    confirm=ttk.Button(bar,text='Chỉnh ảnh và tìm khe',command=submit,state='disabled')
    confirm.pack(side='left',padx=5)


def choose_photo_region(file):
    with Image.open(file) as source:
        width,height=source.size
        image=ImageOps.contain(source.convert('RGB'),(750,500))
    dialog=tk.Toplevel(win)
    dialog.title('Khoanh một cụm phôi')
    dialog.transient(win)
    dialog.grab_set()
    ttk.Label(dialog,text='Kéo khung quanh đúng một cụm phôi và bao trọn khe cần bám.').pack(pady=8)
    canvas=tk.Canvas(dialog,width=image.width,height=image.height,highlightthickness=0)
    canvas.pack(padx=8)
    canvas.photo=ImageTk.PhotoImage(image)
    canvas.create_image(0,0,anchor='nw',image=canvas.photo)
    origin=None
    bounds=None

    def begin(event):
        nonlocal origin
        origin=(event.x,event.y)
        drag(event)

    def drag(event):
        nonlocal bounds
        if origin is None:
            return
        left,right=sorted(max(0,min(image.width,x)) for x in (origin[0],event.x))
        top,bottom=sorted(max(0,min(image.height,y)) for y in (origin[1],event.y))
        bounds=(round(left*width/image.width),round(top*height/image.height),
                round(right*width/image.width),round(bottom*height/image.height))
        canvas.delete('crop')
        canvas.create_rectangle(left,top,right,bottom,outline='orange',width=2,tags='crop')
        confirm.configure(state='normal' if min(bounds[2]-bounds[0],bounds[3]-bounds[1])>=80 else 'disabled')

    def submit():
        dialog.destroy()
        from_photo(file,crop_box=bounds)

    canvas.bind('<Button-1>',begin)
    canvas.bind('<B1-Motion>',drag)
    canvas.bind('<ButtonRelease-1>',drag)
    confirm=ttk.Button(dialog,text='Nhận diện trong vùng đã khoanh',command=submit,state='disabled')
    confirm.pack(pady=8)


def choose_photo_and_region():
    """Require a user-selected single-joint region before routing a photo."""
    file=filedialog.askopenfilename(
        title='Chọn ảnh phôi cần xem',
        filetypes=[('Ảnh','*.png *.jpg *.jpeg')])
    if file:
        choose_photo_region(file)


def choose_calibrated_photo():
    """Rectify a known planar plate and use its measured dimensions for scale."""
    file=filedialog.askopenfilename(
        title='Chọn ảnh phôi phẳng có kích thước đã đo',
        filetypes=[('Ảnh','*.png *.jpg *.jpeg')])
    if file:
        choose_skewed_photo(file,calibrate=True)


def draw_manual_seam():
    from datetime import datetime
    from photo_manual import save_route
    resized=Image.new('RGB',(403,480),'#b7bec6')
    dialog=tk.Toplevel(win)
    dialog.title('Tự vẽ rãnh')
    dialog.transient(win)
    dialog.grab_set()
    ttk.Label(dialog,text='Kéo chuột hoặc chấm điểm để vẽ rãnh từ sát mép trên xuống sát mép dưới.',
              wraplength=690).pack(pady=6)
    canvas=tk.Canvas(dialog,width=resized.width,height=resized.height,highlightthickness=0)
    canvas.pack(padx=8)
    canvas.photo=ImageTk.PhotoImage(resized)
    canvas.create_image(0,0,anchor='nw',image=canvas.photo)
    points=[]

    def redraw():
        canvas.delete('seam')
        if len(points)>1:
            canvas.create_line(*points,fill='#202831',width=4,tags='seam')
        confirm.configure(state='normal' if len(points)>=3 else 'disabled')

    def mark(event):
        if not (0<=event.x<resized.width and 0<=event.y<resized.height):
            return
        if points and event.y<=points[-1][1]+1:
            return
        points.append((event.x,event.y))
        redraw()

    def submit():
        out=ROOT/'phoi_tu_anh'/datetime.now().strftime('ve_ranh_%Y%m%d_%H%M%S_%f')
        try:
            out.mkdir(parents=True)
            saved_image=out/'ranh_tu_ve.png'
            drawing=resized.copy()
            ImageDraw.Draw(drawing).line(points,fill='#202831',width=4)
            drawing.save(saved_image)
            path=save_route(saved_image,points,resized.size,210,250,out)
            drawing.save(out/'duong_de_xuat.jpg')
            (out/'nguon_duong.txt').write_text(
                'Rãnh do người dùng tạo trên nền trống. Phôi MuJoCo 210 × 250 mm.\n',encoding='utf-8')
            from mo_phong import build
            build('photo',path=path)
        except (OSError,ValueError) as error:
            messagebox.showwarning('Đường tâm',str(error),parent=dialog)
            return
        dialog.destroy()
        preview_photo(out,manual=True)

    canvas.bind('<Button-1>',mark)
    canvas.bind('<B1-Motion>',mark)
    bar=ttk.Frame(dialog)
    bar.pack(pady=8)
    ttk.Button(bar,text='Bỏ điểm cuối',command=lambda:(points.pop(),redraw()) if points else None).pack(side='left',padx=5)
    ttk.Button(bar,text='Vẽ lại',command=lambda:(points.clear(),redraw())).pack(side='left',padx=5)
    confirm=ttk.Button(bar,text='Xem rãnh đã vẽ',command=submit,state='disabled')
    confirm.pack(side='left',padx=5)


def preview_photo(out,error=None,manual=False,auto_run=False,retry_file=None,try_source_model=False,
                  original_file=None,input_crop=None,input_corners=None):
    import json
    preview = tk.Toplevel(win)
    preview.title('AR1 · Rãnh tự vẽ' if manual else 'AR1 · Đường tâm trên ảnh đầu vào')
    with Image.open(out/'duong_de_xuat.jpg') as source:
        image = ImageOps.contain(source.convert('RGB'), (360, 360) if original_file else (640, 480))
    if original_file:
        with Image.open(original_file) as source:
            original=source.convert('RGB')
        pen=ImageDraw.Draw(original)
        corrected=out/'tu_chinh_phoi_canh.json'
        cropped=out/'vung_tu_cat.json'
        offset=input_crop[:2] if input_crop is not None else (0,0)
        if corrected.is_file():
            corners=json.loads(corrected.read_text(encoding='utf-8'))['corners_px']
            outline=[(x+offset[0],y+offset[1]) for x,y in corners]
        elif input_corners is not None:
            outline=[tuple(p) for p in input_corners]
        elif cropped.is_file():
            x0,y0,x1,y1=json.loads(cropped.read_text(encoding='utf-8'))['bounds_px']
            outline=[(x+offset[0],y+offset[1]) for x,y in ((x0,y0),(x1,y0),(x1,y1),(x0,y1))]
        elif input_crop is not None:
            x0,y0,x1,y1=input_crop
            outline=[(x0,y0),(x1,y0),(x1,y1),(x0,y1)]
        else:
            outline=[]
        if outline:
            pen.line(outline+[outline[0]],fill='#00e7ff',width=4)
        original=ImageOps.contain(original,(360,360))
        comparison=Image.new('RGB',(original.width+image.width+12,max(original.height,image.height)),'#101c2a')
        comparison.paste(original,(0,0))
        comparison.paste(image,(original.width+12,0))
        image=comparison
        ttk.Label(preview,text='Ảnh gốc và vùng đã chọn ở trái. Đường dự đoán ở phải.').pack(pady=(6,0))
    photo = ImageTk.PhotoImage(image)
    picture = ttk.Label(preview,image=photo)
    picture.photo = photo
    picture.pack(padx=12,pady=8)
    if manual:
        caption='Rãnh bạn vẽ sẽ được dựng thành khe giữa hai phôi trong MuJoCo.'
    else:
        agreement=json.loads((out/'agreement.json').read_text(encoding='utf-8'))
        model='AI ảnh nguồn' if agreement.get('model_tag')=='extended_cpu' else 'GD4 mix'
        caption=(f"Xanh dương: AI ban đầu · tím: {model} · xanh lá: đường rãnh tối · chấm cam: điểm có đồng thuận. "
                 "Vòng trắng: đầu đoạn đồng thuận dài nhất. Khoảng trống chưa có điểm xác nhận. "
                 f"Độ phủ trong vùng kiểm tra: {agreement['agreement_within_4mm']:.0%}.")
        if agreement.get('missing_rows_in_check_window'):
            caption += ' Vạch đỏ bên trái: các hàng chưa xác nhận tâm trong vùng kiểm tra.'
    ttk.Label(preview,text=caption,wraplength=630).pack(padx=12)
    if error:
        ttk.Label(preview,text=f'Không chạy mô phỏng. {error}',wraplength=630).pack(padx=12,pady=8)
        status_file=out/'trang_thai_nhan_dien.json'
        if status_file.is_file():
            stage=json.loads(status_file.read_text(encoding='utf-8')).get('stage')
            guidance={
                'workpiece_ambiguous':'Khoanh riêng một cụm phôi, giữ cả hai đầu khe trong vùng chọn.',
                'centre_coverage':'Thử ảnh rõ hơn của cùng phôi nếu đoạn khe bị che hoặc phản xạ.',
                'route_endpoints':'Thử ảnh bao trọn cả hai đầu khe.',
                'image_quality':'Thử ảnh độ phân giải cao hơn hoặc ít bị lóa.',
            }.get(stage)
            if guidance:
                ttk.Label(preview,text=guidance,wraplength=630).pack(padx=12,pady=4)
        if retry_file is not None:
            if try_source_model:
                ttk.Button(preview,text='Thử AI ảnh nguồn',
                           command=lambda:(preview.destroy(),from_photo(
                               retry_file,model_tag='extended_cpu'))).pack(pady=4)
            ttk.Button(preview,text='Khoanh vùng phôi',
                       command=lambda:(preview.destroy(),choose_photo_region(retry_file))).pack(pady=4)
            ttk.Button(preview,text='Thử chỉnh phối cảnh',
                       command=lambda:(preview.destroy(),choose_skewed_photo(retry_file))).pack(pady=4)
        ttk.Button(preview,text='Đóng',command=preview.destroy).pack(pady=10)
        return
    ttk.Label(preview,text='Khi chạy, camera MuJoCo sẽ nhận diện trên các khung hình mới.',
              wraplength=630).pack(padx=12,pady=4)
    if original_file and not auto_run:
        dimensions=json.loads((out/'kich_thuoc_gia_dinh.json').read_text(encoding='utf-8'))
        if dimensions.get('physical_image_calibrated'):
            scale_note=(f"Tỷ lệ ảnh dùng kích thước phôi bạn nhập: {dimensions['width_mm']:g} × "
                        f"{dimensions['length_mm']:g} mm. Cần hiệu chuẩn camera–robot riêng để dùng tọa độ tuyệt đối.")
        else:
            scale_note=('Ảnh dùng tỷ lệ giả định 210 × 250 mm của phôi MuJoCo; chưa phải phép đo mm từ ảnh thật.')
        ttk.Label(preview,
                  text=(f'Ảnh này chỉ tạo hình học để chạy mô phỏng. {scale_note} '
                        'Hãy kiểm tra đường màu cam có đúng khe cần theo dõi; nếu có nhiều khe, '
                        'bấm “Khoanh lại vùng phôi” và chỉ chọn một khe.'),
                  wraplength=630,justify='left').pack(padx=12,pady=6)
    enable(True)
    pause_btn.configure(state='disabled')
    stop_btn.configure(state='disabled')

    auto_timer=None

    def cancel():
        if auto_timer is not None:
            preview.after_cancel(auto_timer)
        preview.destroy()
        enable(False)
        state.configure(text='Sẵn sàng · chọn ảnh hoặc đặt hai phôi')

    def run():
        if auto_timer is not None:
            preview.after_cancel(auto_timer)
        preview.destroy()
        start(out/'duong_mm.csv')
        win.lift()

    run_button = ttk.Button(preview,text='Dùng đường đang xem → chạy mô phỏng',command=run)
    run_button.pack(pady=10)
    preview.protocol('WM_DELETE_WINDOW',cancel)
    if original_file and not auto_run:
        def select_other_region():
            cancel()
            choose_photo_region(original_file)
        ttk.Button(preview,text='Khoanh lại vùng phôi',command=select_other_region).pack(pady=(0,6))
    if auto_run:
        ttk.Label(preview,text='Tự chạy mô phỏng sau 5 giây.').pack(pady=(0,5))
        ttk.Button(preview,text='Hủy tự chạy',command=cancel).pack(pady=(0,10))
        auto_timer=preview.after(5000,run)

def start(path=None,seed=None):
    global last_seed
    global session,worker,seen,shown,plot_history,last_plot_time
    if path is not None and (warp_mode.get() or cross_mode.get()):
        messagebox.showinfo('Phôi riêng','Hãy tắt giao ngang và cong Z khi dùng ảnh hoặc rãnh tự vẽ.')
        return
    angle=session.angle
    session=Session(full_course=FULL_COURSE)
    session.angle=angle
    session.reverse=reverse_mode.get()
    session.auto_joint=auto_mode.get()
    session.warp_mm=float(warp_mode.get())
    session.crossing=cross_mode.get()
    session.speed_mm_s=int(speed_box.get().split()[0])
    seen=None
    shown=0
    plot_history=[]
    plot_title.configure(text=plot_legend)
    last_plot_time=0.
    for canvas in screens:
        canvas.delete('all')
        canvas.frame_item=None
    draw_plot()
    enable(True)
    state.configure(text='Đang nạp mô hình và camera…')
    stats.configure(text='')
    detail.configure(text='')
    import secrets
    chosen_seed=seed
    if shape.current()==2 and path is None:
        if chosen_seed is None:
            chosen_seed=secrets.randbelow(1_000_000)
        last_seed=chosen_seed
        repeat_btn.configure(text=f'Chạy lại phôi {chosen_seed}')
        if not repeat_btn.winfo_manager():
            repeat_btn.pack(side='left',padx=4)
    if chosen_seed is not None: state.configure(text=f'Phôi mới · seed {chosen_seed} · đang nhận diện')
    if path is None and joint.current()==3:
        session.auto_joint=True
        selected_joint=secrets.choice(('giap-moi','chu-v','han-chong'))
    else:
        selected_joint = ('giap-moi','chu-v','han-chong')[joint.current()] if path is None else 'giap-moi'
    scene_case = ('sach','loa','mat-anh','local','loa-keo-dai','ho-quang','ho-quang-loc',LATE_OUTAGE)[case.current()]
    worker=threading.Thread(target=session.run,args=(('song','thang','song','nghieng','cong','doi-ban-kinh')[shape.current()] if path is None else 'photo',
                            ('AI','B4','AI','AI_anh_sang','B4_mep')[method.current()],scene_case,path,
                            'open' if method.current()==2 else 'closed',chosen_seed,selected_joint))
    worker.start()
    win.after(20,poll)

def pause():
    if session.pause.is_set():
        session.pause.clear()
        pause_btn.configure(text='Tạm dừng')
    else:
        session.pause.set()
        state.configure(text='Tạm dừng')
        pause_btn.configure(text='Tiếp tục')

def button(title,fn,style='TButton'):
    btn=ttk.Button(controls,text=title,command=fn,style=style)
    btn.pack(side='left',padx=4)
    return btn
start_btn=button('Chạy mô phỏng',start,'Go.TButton')
pause_btn=button('Tạm dừng',pause)
stop_btn=button('Dừng',lambda:session.stop.set())
def show_results():
    import os
    if session.folder and session.folder.is_dir():
        report=session.folder/'bang_chung.html'
        if report.is_file():
            import webbrowser
            webbrowser.open(report.as_uri())
        else:
            os.startfile(str(session.folder)) if sys.platform=='win32' else subprocess.Popen(['xdg-open',str(session.folder)])
    else:
        messagebox.showinfo('Kết quả','Hãy chạy một lượt mô phỏng trước.')
button('Xem kết quả',show_results)

def toolbar_menu(title, actions):
    widget=ttk.Menubutton(controls,text=title)
    menu=tk.Menu(widget,tearoff=False)
    for caption, action in actions:
        menu.add_command(label=caption,command=action)
    widget.configure(menu=menu)
    widget.pack(side='left',padx=4)
    return widget

toolbar_menu('Góc nhìn',[
    ('Mỏ và phôi',lambda:setattr(session,'angle',(105,-26,.48))),
    ('Toàn máy',lambda:setattr(session,'angle',(125,-23,1.12))),
])
custom_btn=toolbar_menu('Tạo phôi riêng',[
    ('Chọn ảnh → khoanh một khe hàn',choose_photo_and_region),
    ('Hiệu chuẩn ảnh 4 góc + mm',choose_calibrated_photo),
    ('Tự vẽ rãnh',draw_manual_seam),
])
def trigger_shift():
    if (session.detected_joint or ('giap-moi' if joint.current()==0 else None))!='giap-moi':
        state.configure(text='Dịch phôi chỉ dùng với giáp mối')
        return
    session.request_shift.set()

disturbances=toolbar_menu('Thử nhiễu',[
    ('Che camera 0,5 giây',lambda:session.request_blackout.set()),
    ('Dịch phôi +3 mm một lần (5–55% đường)',trigger_shift),
])
enable(False)
body=tk.Frame(win,bg=bg)
body.pack(fill='both',expand=True,padx=16)
body.rowconfigure(0,weight=1)
screens=[]
for i,title in enumerate(['Robot 3D · chấm cam: TCP · chấm xanh ngọc: camera nhìn trước 70 mm','Camera MuJoCo · xanh: điểm được nhận · đỏ: tâm đo · vàng: tâm chuẩn để chấm']):
    body.columnconfigure(i,weight=3-i,uniform='screen')
    col=tk.Frame(body,bg=bg)
    col.grid(row=0,column=i,sticky='nsew',padx=4)
    tk.Label(col,text=title,bg=bg,fg=fg,font=('Segoe UI',11)).pack(anchor='w',pady=6)
    c=tk.Canvas(col,bg='#07101b',width=1,height=1,highlightthickness=0)
    c.pack(fill='both',expand=True)
    screens.append(c)
stats=label(row(),'Đầu lượt: mỏ nâng và camera quét trước 70 mm. Mỏ hạ khi đến đoạn đã đo.')
detail=label(row(),'Hai phôi được dựng trong MuJoCo; dữ liệu huấn luyện đã nạp trong AI. Không cần nhập ảnh hay vẽ đường.')
for readout in (stats,detail):
    readout.configure(justify='left')
    readout.master.bind('<Configure>',lambda event, item=readout:
                        item.configure(wraplength=max(1,event.width-8)))
plot_legend='Mỏ TCP (cam)   •   Lệnh Y (xanh lam)   •   Tâm chuẩn để chấm (vàng)'
plot_title=label(row(),plot_legend,10)
error_view=tk.BooleanVar(value=False)
ttk.Checkbutton(plot_title.master,text='Phóng đại sai lệch Y',variable=error_view,
                command=lambda:draw_plot()).pack(side='right',padx=6)
plot=tk.Canvas(win,bg='#07101b',height=130,highlightthickness=0)
plot.pack(fill='x',padx=20,pady=(0,8))

def draw_plot():
    w=max(200,plot.winfo_width());h=max(80,plot.winfo_height());plot.delete('all')
    margin=22
    lo,hi=session.start_x*1000,session.end_x*1000
    points=plot_history
    if error_view.get():
        points=[(x,tcp-ref,0.,cmd-ref) for x,tcp,ref,cmd in plot_history]
    peak=max((abs(v) for p in points for v in p[1:]),default=0)
    limit=max(.25,peak*1.1) if error_view.get() else max(35,peak+3)
    axis='Y − tâm chuẩn' if error_view.get() else 'Vị trí Y'
    plot.create_text(8,9,anchor='w',text=f'{axis} (mm)   ±{limit:.2f}',fill='#b7c8d8')
    if points:
        _,tcp_y,ref_y,cmd_y=points[-1]
        plot.create_text(w-8,9,anchor='e',fill='#dcefff',
                         text=f'Mỏ {tcp_y:+.3f}   ·   Lệnh {cmd_y:+.3f}   ·   Chuẩn {ref_y:+.3f} mm')
    def xy(x,y):
        return (margin+(x-lo)/(hi-lo)*(w-2*margin),h-margin-(y+limit)/(2*limit)*(h-2*margin))
    if plot_history:
        current=plot_history[-1][0]
        cursor=xy(current,0)[0]
        plot.create_line(cursor,margin,cursor,h-margin,fill='#52e5c1',dash=(3,3))
        plot.create_text(w//2,h-9,text=f'Tiến độ theo X  {100*(current-lo)/(hi-lo):.1f}%',fill='#52e5c1')
    plot.create_line(*xy(lo,0),*xy(hi,0),fill='#385469')
    for name,color,index in [('Khe chuẩn','#f8ca54',2),('Mỏ TCP','#f07439',1),('Lệnh Y','#65bcff',3)]:
        pts=[xy(p[0],p[index]) for p in points if lo<=p[0]<=hi]
        if len(pts)>=2:
            plot.create_line(*(v for pt in pts for v in pt),fill=color,width={2:6,1:3,3:2}[index],
                             dash=(5,5) if index==3 else ())
    direction=-1 if session.reverse else 1
    plot.create_text(8,h-9,anchor='w',text=f'X {direction*lo:+.0f} mm',fill='#b7c8d8')
    plot.create_text(w-8,h-9,anchor='e',text=f'X {direction*hi:+.0f} mm',fill='#b7c8d8')
plot.bind('<Configure>',lambda e:draw_plot())
def press(e):
    global anchor
    anchor=e.x,e.y,session.angle
def drag(e):
    x,y,(a,b,d)=anchor
    session.angle=(a-(e.x-x)*.45,max(-89,min(-3,b+(e.y-y)*.35)),d)
def zoom(e):
    a,b,d=session.angle
    session.angle=(a,b,max(.27,min(1.6,d*(.9 if e.delta>0 else 1.11))))
screens[0].bind('<Button-1>',press)
screens[0].bind('<B1-Motion>',drag)
screens[0].bind('<MouseWheel>',zoom)

def draw(c,array):
    w,h=c.winfo_width(),c.winfo_height()
    im=Image.fromarray(array)
    k=min(w/im.width,h/im.height)
    size = max(1,int(im.width*k)), max(1,int(im.height*k))
    resized = im.resize(size, Image.Resampling.BILINEAR)
    item=getattr(c,'frame_item',None)
    if item is not None and getattr(c,'frame_size',None) == size:
        c.img.paste(resized)
        c.coords(item,w//2,h//2)
        return
    c.img=ImageTk.PhotoImage(resized)
    c.frame_size=size
    if item is None:
        c.frame_item=c.create_image(w//2,h//2,image=c.img)
    else:
        c.itemconfigure(item,image=c.img)
        c.coords(item,w//2,h//2)
for i,c in enumerate(screens):
    c.bind('<Configure>',lambda e,i=i:draw(e.widget,seen[i]) if seen else None)

def poll():
    global seen,shown,last_plot_time
    alive=worker.is_alive()
    frame=session.frame
    if frame and frame is not seen:
        seen=frame
        shown+=1
        scene,panel,msg,hz,ms,rtf,pos,t,proof=frame
        draw(screens[0],scene)
        draw(screens[1],panel)
        if session.reverse:
            pos=pos.copy()
            pos[0]*=-1
        if session.start_x*1000<=pos[0]<=session.end_x*1000 and proof['reference_y_mm']==proof['reference_y_mm']:
            if not plot_history or pos[0]-plot_history[-1][0]>.3:
                plot_history.append((pos[0],pos[1],proof['reference_y_mm'],proof['command_y_mm']))
                if t-last_plot_time>=.2:
                    draw_plot()
                    last_plot_time=t
        if not session.pause.is_set():
            if proof.get('buffering'):
                state.configure(text='Dùng đoạn đã quét · chờ ảnh ổn định',fg='#ffbc68')
            elif proof.get('recovering'):
                state.configure(text='Đang tìm lại rãnh',fg='#ffbc68')
            else:
                state.configure(text=f'{msg} · Hồ quang đang bật' if proof.get('arc_active') else msg,
                                fg='#52e5c1')
        if t>.5:
            stats.configure(text=f'Ảnh hợp lệ {proof["fresh_hz"]:.1f}/s    ·    Camera {hz:.1f} Hz    ·    Hiển thị {shown/t:.1f} FPS    ·    Quyết định {ms:.1f} ms    ·    RTF {rtf:.2f}',
                            fg='#ffbc68' if ms>=50 or rtf<.95 else fg)
        target=proof['target_y_mm']
        target_text=f'{target:+.2f}' if target==target else 'chưa có'
        source=proof.get('last_source')
        source_label={'profile_only':'Biên ảnh','unet_guided_profile':'U-Net + biên',
                      'dark_groove':'Khe tối','AI':'U-Net'}.get(source,source or 'Chờ ảnh')
        if session.detected_joint:
            source_label={'giap-moi':'Giáp mối','chu-v':'Chữ V','han-chong':'Hàn chồng'}[session.detected_joint]+' · '+source_label
        age=proof['age_ms']
        age_text=f'{age:.0f} ms' if age is not None else 'chưa có'
        err=proof['detection_error_mm']
        err_text=f'{err:.2f} mm' if err is not None else 'mất tâm'
        offset=f"{target-proof['tcp_y_mm']:+.2f}" if target==target else '—'
        detail.configure(text=f"{source_label} · Tâm {target_text}   →   Lệch Y {offset}   →   Lệnh Y {proof['command_y_mm']:+.2f}   →   Mỏ Y {proof['tcp_y_mm']:+.2f} mm    |    {proof['observation']} · Tuổi ảnh {age_text}")
    if alive:
        win.after(16,poll)
    elif closing:
        win.destroy()
    else:
        enable(False)
        draw_plot()
        if session.error:
            state.configure(text='Lỗi khởi chạy')
            messagebox.showerror('AR1',session.error)
            return
        r=session.result
        if r.get('detected_joint'):
            label_joint={'giap-moi':'Giáp mối','chu-v':'Chữ V','han-chong':'Hàn chồng'}
            label_text=f"Ảnh nhận {label_joint[r['detected_joint']]} · Phôi {label_joint[r['joint']]}"
            if r.get('z_mae_mm') is not None:
                label_text+=f" · MAE khoảng cách Z {r['z_mae_mm']:.3f} mm"
            if r.get('crossing_max_mm') is not None:
                label_text+=f" · Đỉnh lệch tại giao điểm {r['crossing_max_mm']:.2f} mm"
        events=r.get('dropout_events',[])
        if r.get('shift_time_s') is not None:
            estimates=r['observed_corrections']
            estimate=f"{sum(e['shift_mm'] for e in estimates):+.2f} mm" if estimates else 'chưa xác nhận'
            delay=r.get('shift_recovery_ms')
            recovery=f'{delay:.0f} ms' if delay is not None else 'chưa ổn định'
            plot_title.configure(text=f'{plot_legend} | Dịch ước lượng {estimate} · Về ±1 mm sau {recovery}')
        elif events:
            times=[e['recovery_ms'] for e in events if e['recovery_ms'] is not None]
            recovery=f'Nhận lại rãnh {len(times)}/{len(events)} lần'
            if times:
                recovery+=f' · lâu nhất {max(times):.0f} ms sau khi ảnh trở lại'
            plot_title.configure(text=f'{plot_legend}   |   {recovery}')
        else:
            plot_title.configure(text=label_text if r.get('detected_joint') else plot_legend)
        state.configure(fg='#52e5c1' if r['reason']=='END' else '#ffbc68')
        state.configure(text=dict(END='Hết đoạn bám',STOP='Đã dừng',TIMEOUT='Dừng · mất bám hoặc quá giờ',
                                  GAP='Dừng · thiếu đoạn đo',OFFSET='Dừng · lệch quá 25 mm')[r['reason']])
        display_fps=shown/r['wall_s']
        control_on_time=r['soft20']
        import json
        (session.folder/"display.json").write_text(json.dumps(dict(
            display_fps=display_fps, soft20=control_on_time and display_fps>=20,
            control_realtime_pass=control_on_time,display_20fps_pass=display_fps>=20)))
        tcp_pass = r['tracking_pass']
        if r['reason']=='END' and r['control']=='closed' and not tcp_pass:
            state.configure(text='Đã chạy hết đường · chưa đạt kiểm thử',fg='#ffbc68')
        p95=r['p95_ms']
        delay=f'{p95:.1f} ms' if p95 is not None else 'chưa có'
        stats.configure(text=f"Vòng bám thời gian thực {'đạt' if control_on_time else 'chưa đạt'}"
                        f"   ·   Đo mới {r['fresh_hz']:.1f} Hz   ·   P95 ảnh → quyết định {delay}"
                        f"   ·   Hiển thị {display_fps:.1f} FPS   ·   Bám TCP {'đạt' if tcp_pass else 'chưa đạt'}")
        capture_command_p95 = r.get('capture_to_first_y_command_p95_ms')
        decision_command_p95 = r.get('decision_to_first_y_command_p95_ms')
        if capture_command_p95 is not None:
            stats.configure(text=stats.cget('text') +
                            (f"    |    P95 ảnh đến lệnh Y đầu tiên {capture_command_p95:.0f} ms"
                             f" (sau quyết định {decision_command_p95:.0f} ms)"
                             if decision_command_p95 is not None else
                             f"    |    P95 ảnh đến lệnh Y đầu tiên {capture_command_p95:.0f} ms"))
        errors='' if r['mae_mm'] is None else f"MAE {r['mae_mm']:.2f} mm   ·   Max {r['max_mm']:.2f} mm   ·   "
        coverage = f"Bám {r['tracked_x_span_mm']:.0f}/{r['seam_x_span_mm']:.0f} mm theo X ({r['tracked_x_pct']:.1f}%)"
        live_loss = r.get('live_no_center_pct')
        lost = f"{live_loss:.1f}%" if live_loss is not None else 'chưa có ảnh'
        detail.configure(text=errors+f"{coverage}   ·   Mất tâm {lost}   ·   Loại {r['lost_decision_pct']:.1f}%   ·   Đã quét {r['cached_pct']:.1f}%")
def close():
    global closing
    if worker and worker.is_alive():
        closing=True
        session.stop.set()
    else:win.destroy()
win.protocol('WM_DELETE_WINDOW',close)
if '--photo-demo' in sys.argv:
    win.after(600,lambda:from_photo(ROOT/'vi_du_ngoai_data/duong_cong.png',auto_run=True))
elif '--auto-demo' in sys.argv:
    shape.current(0)
    if '--arc-demo' in sys.argv:
        case.current(6)
    if '--glare-demo' in sys.argv:
        method.set('AI + chuẩn hóa sáng')
        case.set('Lóa cục bộ')
    win.after(600,start)
win.mainloop()
