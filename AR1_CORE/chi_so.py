"""Cùng một đoạn đánh giá cố định cho mọi phương pháp; ghi cả phần tiếp cận."""
import numpy as np

def tracking_metrics(rows):
    errors=[float(r['error_y_mm']) for r in rows]
    track=[e for r,e in zip(rows,errors) if float(r['x_mm'])>=-30]
    return dict(mean_y_mm=float(np.mean(track)) if track else None,max_y_mm=max(track,default=None),
                evaluated_frames=len(track),whole_run_mean_mm=float(np.mean(errors)),whole_run_max_mm=max(errors))
