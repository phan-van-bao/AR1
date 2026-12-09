"""AR1 Hybrid: automatic/manual image analysis and virtual preview only.
Place beside AR1.py in AR1_HYBRID. Does not modify the existing project.
No physical device interface; no GD8 acceptance changes.
"""
import argparse
import sys
from pathlib import Path

CORE = Path(__file__).resolve().parent
ROOT = CORE.parent
sys.path.insert(0, str(CORE))
import numpy as np
from PIL import Image, ImageDraw
from ar1_truc_tiep import App, find_source, W, H
from ar1_hybrid import analyze, combine, overlay
from ar1_goi_y_roi import proposals, preview


def auto_analyze(im, ai=None):
    """Compare dark/bright hypotheses on the same input, reject ambiguity.
    AI, if available, must agree with MV. No claim of ground-truth accuracy.
    """
    x, v, t, dark, _ = analyze(im, ai, 'Tối')
    _, _, _, bright, _ = analyze(im, None, 'Sáng')
    method = 'Kết hợp (ảnh)' if ai is not None else 'MV (ảnh)'
    if ai is not None:
        bright['AI'] = dark['AI']
        bright['Kết hợp (ảnh)'], _ = combine(bright['MV (ảnh)'], dark['AI'], v)
    candidates = [(p, r) for p, r in [('Tối', dark), ('Sáng', bright)] if r[method]['path'] is not None]
    if not candidates:
        return None, 'Không tìm được đường đủ tin cậy; thử chọn ROI hoặc dùng Thủ công.'
    if len(candidates) == 2:
        same, _ = combine(candidates[0][1][method], candidates[1][1][method], v)
        if same['path'] is None:
            return None, 'Hai giả thuyết sáng/tối cho đường khác nhau; cần chọn ROI hoặc dùng Thủ công.'
    polarity, results = max(candidates, key=lambda item: item[1][method]['coverage'])
    agreement = None
    if ai is not None:
        _, agreement = combine(results['MV (ảnh)'], results['AI'], v)
    return (polarity, method, (x, v, t, results, agreement)), 'Đồng thuận MV / U-Net (chưa có nhãn chuẩn)' if ai is not None else 'MV tự động (chưa có AI; kết quả cần kiểm tra)'


class AutoApp(App):
    def __init__(self, win, source):
        super().__init__(win, source)
        self.operation = self.tk.StringVar(value='Tự động')
        self._photo_cache = None
        self._auto_note = ''
        bar = self.ttk.Frame(win, padding=(12, 4))
        children = win.winfo_children()
        bar.pack(fill='x', before=children[1])
        self.ttk.Label(bar, text='Cách sử dụng:').pack(side='left', padx=(0, 8))
        for name in ('Tự động', 'Thủ công'):
            self.ttk.Radiobutton(bar, text=name, variable=self.operation, value=name, command=self.change_operation).pack(side='left', padx=6)
        self.ttk.Label(bar, text='Tự động đề xuất ROI / sáng-tối; xác nhận ảnh tĩnh trước khi mô phỏng.').pack(side='left', padx=12)
        win.title('AR1 Descartes gốc | Tự động / Thủ công – mô phỏng ảo')
        self.status.set('Tự động: chọn ảnh hoặc camera ảo, bấm Bắt đầu. Ảnh tĩnh có bước xác nhận đường.')

    def change_operation(self):
        self.stop()
        self._photo_cache = None
        self.status.set('Tự động: chọn ảnh/video hoặc dạng đường camera ảo rồi bấm Bắt đầu.' if self.operation.get() == 'Tự động' else 'Thủ công: chọn phương pháp, sáng/tối và ROI nếu cần.')

    def automatic_ai(self):
        if self.ai is None and self.source is None:
            self.source = find_source()
        return self.load_ai() if self.source is not None or self.ai is not None else None

    def analyze_photo(self, require_ai=False):
        if self._photo_cache is not None:
            return self._photo_cache
        return super().analyze_photo(require_ai)

    def start(self):
        self._photo_cache = None
        self._auto_note = ''
        if self.operation.get() == 'Thủ công':
            return super().start()
        self.stop()
        self.rows = []
        self.frames.pop(self.right, None)
        self.redraw(self.right)
        self.plot.delete('all')
        self.stats.set('Chưa chạy lượt mới')
        try:
            mode = self.mode.get()
            if mode == 'Ảnh thật (offline)':
                if self.photo is None:
                    raise ValueError('Chọn ảnh trước.')
                # Static image proposals only; a human selects the intended line.
                # Do not silently accept a crop or resolve conflicting methods.
                photo = self.photo
                candidates = proposals(photo)
                if not candidates:
                    self.show(self.left, photo)
                    raise ValueError('Không có đoạn rõ trong các ROI thử. Chọn ROI thủ công hoặc đổi ảnh.')
                selected = self.choose_candidate(photo, candidates)
                if selected is None:
                    self.status.set('Đã hủy chọn đường.'); return
                polarity, box = selected['polarity'], selected['box']
                crop = photo.crop(box)
                ai = None
                if self.source is not None or self.ai is not None:
                    try: ai = self.automatic_ai()
                    except Exception as e: self.src_label.set('Không nạp AI: '+str(e))
                result = analyze(crop, ai, polarity)
                method = self.choose_method(result, ai is not None)
                if method is None:
                    self.status.set('Đã hủy lựa chọn phương pháp.'); return
                self.polarity.set(polarity)
                self.method.set(method)
                self._photo_cache = result
                self._auto_note = 'ROI đề xuất đã xác nhận | '+method+' | '+polarity
                try:
                    super().start()
                    if self.session is not None:
                        self.status.set(self._auto_note + ' | Phát lại hình học chuẩn hóa.')
                finally:
                    self._photo_cache = None
                return
            if mode == 'Video (nhận diện)':
                ai = self.automatic_ai()
                self.method.set('Kết hợp (ảnh)' if ai is not None else 'MV (ảnh)')
                self._auto_note = 'Tự động sáng/tối theo từng frame; chỉ nhận diện video.'
            else:
                # Original camera scene, never a controller. Choose hybrid only if AI loads.
                ai = self.automatic_ai()
                self.method.set('Kết hợp (ảnh)' if ai is not None else 'MV (ảnh)')
                self.polarity.set('Tối')
                self._auto_note = 'Camera robot gốc: nhận diện ảnh mới liên tục, quét vị trí ảo định trước; không phải nghiệm thu GĐ8.'
            super().start()
            if self.session is not None:
                self.status.set(self._auto_note)
        except Exception as e:
            self.fail(e)

    def choose_candidate(self, photo, candidates):
        from PIL import ImageTk, ImageOps
        top=self.tk.Toplevel(self.win); top.title('Chọn đường đề xuất trên ảnh gốc'); top.transient(self.win)
        self.ttk.Label(top,text='Gợi ý tự động (MV), không phải nhãn chuẩn. Chọn đúng đường cần quan sát hoặc Hủy.',wraplength=950).pack(padx=10,pady=8)
        panel=self.ttk.Frame(top); panel.pack(padx=8,pady=8)
        answer=[]; refs=[]
        def select(item): answer.append(item); top.destroy()
        for i,item in enumerate(candidates[:3]):
            col=self.ttk.Frame(panel); col.grid(row=0,column=i,padx=4)
            im=ImageTk.PhotoImage(ImageOps.contain(preview(photo,item),(300,270))); refs.append(im)
            self.ttk.Label(col,image=im).pack()
            self.ttk.Label(col,text=f"{item['polarity']} | phủ ROI {item['coverage']:.1%}\nChiều cao ảnh gốc {item['span']:.1%}",justify='center').pack()
            self.ttk.Button(col,text=f'Chọn đề xuất {i+1}',command=lambda item=item:select(item)).pack(pady=4)
        self.ttk.Button(top,text='Hủy / chọn ROI thủ công',command=top.destroy).pack(pady=8)
        top.grab_set(); self.win.wait_window(top)
        return answer[0] if answer else None

    def choose_method(self, analysis, has_ai):
        from PIL import ImageTk
        x,v,t,results,agreement=analysis
        top=self.tk.Toplevel(self.win); top.title('So sánh kết quả cùng ROI'); top.transient(self.win)
        self.ttk.Label(top,text='Chọn kết quả đúng về mặt hình ảnh. MV có thể sai; không coi sự đồng thuận là độ chính xác. Không dùng mm.',wraplength=900).pack(padx=8,pady=8)
        panel=self.ttk.Frame(top); panel.pack(); refs=[]; answer=[]
        def select(name): answer.append(name); top.destroy()
        for i,(name,r) in enumerate(results.items()):
            col=self.ttk.Frame(panel); col.grid(row=0,column=i,padx=5)
            self.ttk.Label(col,text=name).pack()
            im=ImageTk.PhotoImage(overlay(x,r).resize((280,210))); refs.append(im); self.ttk.Label(col,image=im).pack()
            self.ttk.Label(col,text=f"{r['reason']} | phủ {r['coverage']:.1%}",wraplength=270).pack()
            self.ttk.Button(col,text='Dùng '+name,command=lambda name=name:select(name),state='normal' if r['path'] is not None else 'disabled').pack(pady=5)
        self.ttk.Label(top,text='Nếu AI và MV không đồng thuận, không có kết quả Hybrid hợp lệ. Chỉ chọn MV/AI riêng khi đã xem đường.',wraplength=850).pack(pady=8)
        self.ttk.Button(top,text='Hủy',command=top.destroy).pack(pady=8)
        top.grab_set(); self.win.wait_window(top)
        return answer[0] if answer else None

    def infer(self, im):
        if self.operation.get() != 'Tự động' or self.mode.get() != 'Video (nhận diện)':
            return super().infer(im)
        choice, why = auto_analyze(im, self.automatic_ai())
        if choice is None:
            return im.resize((W, H)).convert('RGB'), None, why
        polarity, method, (x, v, t, results, agreement) = choice
        result = results[method]
        p = result['path']
        rows = p[p[:, 1] == H//2]
        u = float(rows[0, 0]) if len(rows) == 1 else None
        return overlay(x, result), u, f'{method} / {polarity}: ' + ('Có tâm hàng giữa' if u is not None else 'Thiếu tâm hàng giữa')


def self_test():
    dark = Image.new('L', (240,180),190)
    ImageDraw.Draw(dark).line([(100+y//12,y) for y in range(180)],fill=20,width=5)
    choice, why = auto_analyze(dark)
    assert choice is not None and choice[0] == 'Tối', why
    from PIL import ImageOps
    choice, why = auto_analyze(ImageOps.invert(dark))
    assert choice is not None and choice[0] == 'Sáng', why
    assert auto_analyze(Image.new('L',(240,180),180))[0] is None
    # Two equally strong dark lines should not be accepted as a unique result.
    ImageDraw.Draw(dark).line([(35,y) for y in range(180)],fill=20,width=5)
    assert auto_analyze(dark)[0] is None
    print('AUTO_IMAGE_FIXTURES_PASS (synthetic images, MV only; not AI accuracy or GD8)')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--gui-test', action='store_true')
    a=p.parse_args()
    if a.self_test:
        self_test(); return 0
    import tkinter as tk
    win=tk.Tk()
    app=AutoApp(win,find_source(a.source))
    if a.gui_test:
        win.update_idletasks(); win.update()
        assert app.operation.get()=='Tự động'
        app.operation.set('Thủ công'); app.change_operation(); win.update()
        assert app.operation.get()=='Thủ công'
        app.close(); print('AUTO_MANUAL_GUI_INIT_PASS (no MuJoCo render or AI inference)'); return 0
    win.mainloop(); return 0

if __name__=='__main__':
    raise SystemExit(main())
