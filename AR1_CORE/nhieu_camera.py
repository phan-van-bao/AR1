"""Nhiễu ảnh tổng hợp, có thể lặp lại. Không phải mô hình quang phổ hồ quang."""
import numpy as np
from PIL import Image, ImageFilter

CASES = ('sach','loa','toi','khoi','tia','mo','tre','mat-anh','loa-keo-dai','local')
LATE_OUTAGE = 'loa-cuoi-duong'
ARC_CASES = ('ho-quang', 'ho-quang-loc')


class ArcEffect:
    """Precompute image effects for a rigid TCP and camera mount."""

    def __init__(self, width, height, source_uv, filtered=False):
        self.width, self.height = width, height
        x = np.arange(width, dtype=np.float32)
        y = np.arange(height, dtype=np.float32)
        cx, cy = source_uv
        x_distance = ((x-cx)/(.33*width))**2
        y_distance = ((y-cy)/(.42*height))**2
        self.bloom = (
            390*np.outer(np.exp(-2.2*y_distance), np.exp(-2.2*x_distance)) +
            40*np.outer(np.exp(-.55*y_distance), np.exp(-.55*x_distance))
        )
        self.gain = .30 if filtered else 1.
        self.arc_color = np.array([1., .87, .68], dtype=np.float32)
        self.spark_color = self.gain * np.array([200,150,85])
        self.spark_center = (cx, cy-.22*height)
        self.spark_spread = (.16*width, .14*height)
        smoke_alpha = .20 * np.outer(np.exp(-((y-cy+.45*height)/(.32*height))**2),
                                    np.exp(-((x-cx-.04*width)/(.24*width))**2))
        self.transmission = 1-smoke_alpha[..., None]
        self.smoke = np.array([125,132,140], dtype=np.float32)*smoke_alpha[..., None]
        self.bloom_rgb = np.ascontiguousarray(self.bloom[..., None]*self.arc_color,dtype=np.float32)
        self.transmission_rgb = np.repeat(self.transmission,3,axis=2).astype(np.float32,copy=False)

    def apply(self, rgb, frame):
        flicker = .62 + .38 * (.5 + .5*np.sin(frame * .73))**2
        out = self.bloom_rgb * np.float32(self.gain * flicker)
        np.add(out,rgb,out=out)

        rng = np.random.default_rng(7300 + frame)
        sparks = np.rint(rng.normal(self.spark_center, self.spark_spread, (8,2))).astype(int)
        for sx, sy in sparks:
            if 1 <= sx < self.width-1 and 1 <= sy < self.height-1:
                out[sy-1:sy+2, sx-1:sx+2] += self.spark_color
        out *= self.transmission_rgb
        out += self.smoke
        np.clip(out,0,255,out=out)
        return out.astype(np.uint8)

def disturb(rgb, case, frame):
    if frame < 22 or (frame >= 30 and case != 'loa-keo-dai'):
        return rgb
    if case in ('loa','loa-keo-dai'):
        return np.full_like(rgb,255)
    if case == 'local':
        h,w=rgb.shape[:2]
        v,u=np.ogrid[:h,:w]
        spot=np.exp(-0.5*(((u/w-(.38+.034*(frame-22)))/.16)**2+
                            ((v/h-.48)/.12)**2))
        return np.clip(rgb+(240+50*np.cos(frame))*spot[:,:,None],0,255).astype(np.uint8)
    if case == 'mat-anh':
        return np.zeros_like(rgb)
    if case == 'toi':
        return (rgb*.12).astype('uint8')
    if case == 'mo':
        return np.asarray(Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(3)))
    if case == 'tia':
        out = rgb.copy()
        rng = np.random.default_rng(frame)
        for x,y in rng.integers([2,2],[rgb.shape[1]-3,rgb.shape[0]-3],(40,2)):
            out[y-1:y+2,x-1:x+2] = 255
        return out
    if case == 'khoi':
        y,x = np.indices(rgb.shape[:2])
        alpha = .88*np.exp(-((x-110-frame%8)/65)**2-((y-72)/52)**2)
        return (rgb*(1-alpha[:,:,None])+215*alpha[:,:,None]).astype('uint8')
    return rgb
