"""Edit the test-only reference for image 466."""
import json
from pathlib import Path

from duyet_nhan_that import ROOT, images, rows

SAVED = ROOT/'ra_soat_600/test60_visual/AR1_0466_nhan_sua.json'


def read_correction(record, size):
    correction = json.loads(SAVED.read_text(encoding='utf-8'))
    lines = correction['centerline_segments']
    if (correction['id'] != '466' or correction['pixel_sha256'] != record['pixel_sha256']
            or not lines or any(len(line) < 2 for line in lines)
            or any(len(p) != 2 or any(type(v) is not int or not 0 <= v < limit
                                      for v, limit in zip(p, size)) for line in lines for p in line)):
        raise ValueError('Invalid correction for image 466')
    return lines


def main():
    import tkinter as tk
    from tkinter import messagebox
    from PIL import ImageTk

    record = next(r for r in rows() if r['id'] == '466')
    original, _ = images(record)
    lines = read_correction(record, original.size) if SAVED.exists() else [[]]
    window = tk.Tk()
    window.title('AR1 — Sửa trực tiếp ảnh 466')
    picture = ImageTk.PhotoImage(original)
    canvas = tk.Canvas(window, width=original.width, height=original.height, highlightthickness=0)
    canvas.pack()
    canvas.create_image(0, 0, anchor='nw', image=picture)

    def draw():
        canvas.delete('mark')
        for line in lines:
            if len(line) >= 2:
                canvas.create_line(*(v for p in line for v in p), fill='#ffca43', width=2, tags='mark')
            for x, y in line:
                canvas.create_oval(x-3, y-3, x+3, y+3, fill='#ffca43', tags='mark')

    def click(event):
        lines[-1].append([event.x, event.y])
        draw()

    def undo():
        if len(lines) > 1 and not lines[-1]:
            lines.pop()
        if lines[-1]:
            lines[-1].pop()
        draw()

    def save():
        segments = [line for line in lines if line]
        if not segments or any(len(line) < 2 for line in segments):
            messagebox.showwarning('Thiếu điểm', 'Mỗi đoạn cần ít nhất hai điểm.')
            return
        data = dict(id='466', pixel_sha256=record['pixel_sha256'], centerline_segments=segments)
        temp = SAVED.with_suffix('.tmp')
        temp.write_text(json.dumps(data, indent=2), encoding='utf-8')
        temp.replace(SAVED)
        messagebox.showinfo('Đã lưu', 'Đã lưu nhãn TEST ảnh 466.')

    canvas.bind('<Button-1>', click)
    for label, command in (
        ('Hoàn tác', undo),
        ('Ngắt đoạn', lambda: lines.append([]) if len(lines[-1]) >= 2 else None),
        ('Vẽ lại', lambda: (lines.__setitem__(slice(None), [[]]), draw())),
        ('Lưu trực tiếp', save),
    ):
        tk.Button(window, text=label, command=command).pack(side='left', padx=5, pady=8)
    draw()
    window.mainloop()


if __name__ == '__main__':
    main()
