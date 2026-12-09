"""Khởi chạy từ thư mục giải nén, dùng đúng Python của môi trường đang chạy."""
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import ttk,filedialog,messagebox,simpledialog
from datetime import datetime
import webbrowser
from nhieu_camera import CASES

root=Path(__file__).resolve().parent
gui=tk.Tk()
gui.title('AR1 · Camera và robot bám rãnh')
gui.geometry('620x450')
pane=ttk.Frame(gui,padding=18)
pane.pack(fill='both',expand=True)
def choice(title,values):
    row=ttk.Frame(pane)
    row.pack(fill='x',pady=3)
    ttk.Label(row,text=title,width=24).pack(side='left')
    box=ttk.Combobox(row,values=values,state='readonly')
    box.current(0)
    box.pack(side='left')
    return box
shape=choice('Mối ghép hai phôi',('song','thang'))
method=choice('Nhận diện',('unet','unet-moi','khe-toi'))
case=choice('Điều kiện camera',CASES)
status=tk.StringVar(value='Sẵn sàng')
child=None
def launch(arguments,done=None):
    global child
    if child and child.poll() is None:
        messagebox.showinfo('AR1','Một tác vụ đang chạy.')
        return
    child=subprocess.Popen([sys.executable,*map(str,arguments)],cwd=root)
    status.set('Đang chạy…')
    def poll():
        code=child.poll()
        if code is None:
            gui.after(200,poll)
        elif code:
            status.set('Có lỗi. Xem thông báo trong PowerShell.')
        else:
            status.set('Đã hoàn thành.')
            if done: done()
    gui.after(200,poll)
def view(path):
    webbrowser.open(path.resolve().as_uri())
def sim():
    launch(['mo_phong.py','--view','--shape',shape.get(),'--method',method.get(),'--case',case.get()])
def photo():
    p=filedialog.askopenfilename(filetypes=[('Ảnh','*.jpg *.jpeg *.png *.bmp')])
    if p:
        launch(['AR1_TRAIN_V5/inference.py','--image',p],lambda:view(root/'AR1_TRAIN_V5/ket_qua/anh_moi/du_doan.jpg'))
def workpiece():
    p=filedialog.askopenfilename(filetypes=[('Đường tâm đã duyệt (mm)','*.csv')])
    if p: launch(['mo_phong.py','--path',p,'--method',method.get(),'--case',case.get(),'--view'])
def from_photo():
    p=filedialog.askopenfilename(title='Ảnh phôi phẳng đã chỉnh phối cảnh, rãnh hướng dọc ảnh',
                                 filetypes=[('Ảnh','*.jpg *.jpeg *.png *.bmp')])
    if not p: return
    width=simpledialog.askfloat('Kích thước vùng ảnh','Chiều ngang vùng ảnh trên mặt phôi (mm)',minvalue=.1,maxvalue=210)
    if width is None: return
    height=simpledialog.askfloat('Kích thước vùng ảnh','Chiều dọc vùng ảnh trên mặt phôi (mm)',minvalue=.1,maxvalue=250)
    if height is None: return
    folder=root/'phoi_tu_anh'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    def verify():
        view(folder/'duong_de_xuat.jpg')
        if messagebox.askyesno('Duyệt đường đề xuất','Đường cam có nằm đúng giữa khe trên đoạn cần chạy? Chọn Yes để dựng hai phôi mô phỏng.'):
            launch(['mo_phong.py','--path',folder/'duong_mm.csv','--method',method.get(),'--case',case.get(),'--view'])
    launch(['anh_sang_phoi.py',p,'--width-mm',width,'--height-mm',height,'--out',folder],verify)
for label,cmd in [('Chạy robot và xem camera trực tiếp',sim),('Chọn ảnh thật để xem mask và tâm U-Net V5',photo),('Dựng phôi từ ảnh phẳng và kích thước vùng đã biết',from_photo),('Mở đường tâm CSV đã duyệt để dựng hai phôi',workpiece),('Xem bảng kiểm thử và hướng dẫn',lambda:view(root/'BAT_DAU.html'))]:
    ttk.Button(pane,text=label,command=cmd).pack(fill='x',pady=4)
ttk.Label(pane,textvariable=status).pack(anchor='w',pady=8)
gui.mainloop()
