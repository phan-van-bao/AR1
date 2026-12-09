"""Offline measurements for the physical AR1. Inputs use a shared robot frame."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from hieu_chuan import fit, project


def measurements(path, columns, text_column=None):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        required = set(columns) | ({text_column} if text_column else set())
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f'{path.name}: required columns: {", ".join(sorted(required))}')
        rows = list(reader)
    if not rows:
        raise ValueError(f'{path.name}: no measurements')
    values = np.array([[float(row[key]) for key in columns] for row in rows])
    if not np.isfinite(values).all():
        raise ValueError(f'{path.name}: measurements must be finite')
    return values, [row[text_column] for row in rows] if text_column else None


def positive(value):
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('Enter a finite number greater than zero')
    return number


def file_record(path):
    return dict(file=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def calibration(args):
    if not np.isfinite(args.plane_z_mm):
        raise ValueError('Enter a finite workpiece plane Z')
    coordinates, roles = measurements(
        args.points, ('u', 'v', 'x_mm', 'y_mm', 'stage_x_mm', 'stage_y_mm', 'stage_z_mm'), 'role')
    if set(roles) != {'fit', 'check'}:
        raise ValueError('Use fit and check roles')
    is_fit = np.array(roles) == 'fit'
    training, checks = coordinates[is_fit], coordinates[~is_fit]
    uv, xy, pose_xy = slice(0, 2), slice(2, 4), slice(4, 6)
    size = [args.image_width, args.image_height]
    if any(value is not None for value in size):
        if any(value is None or value < 2 for value in size):
            raise ValueError('Provide both image dimensions in pixels')
        if np.any(coordinates[:, uv] > np.array(size) - 1):
            raise ValueError('Calibration point outside the specified image')
    else:
        size = None
    if len(training) < 4 or len(checks) < 2:
        raise ValueError('Provide at least four fit points and two independent check points')
    if ((np.ptp(coordinates[:, 6]) > args.z_tolerance_mm) or
            not np.allclose(training[:, pose_xy], training[0, pose_xy], atol=1e-6, rtol=0)):
        raise ValueError('Fit at one stage pose and keep stage Z fixed throughout this planar calibration')
    if np.any(coordinates[:, uv] < 0):
        raise ValueError('Use original nonnegative pixels from the undistorted image')
    if len(np.unique(coordinates[:, xy], axis=0)) != len(coordinates):
        raise ValueError('Use distinct physical target points for fit and check')
    if np.allclose(checks[:, pose_xy], training[0, pose_xy], atol=1e-6, rtol=0):
        raise ValueError('At least one check point must be observed from a different XY stage position')
    matrix = fit(training[:, uv], training[:, xy] - training[:, pose_xy])
    prediction = project(matrix, checks[:, uv]) + checks[:, pose_xy]
    delta = prediction - checks[:, xy]
    error = np.linalg.norm(delta, axis=1)
    if not np.isfinite(error).all():
        raise ValueError('Invalid calibration projection')
    passed = bool(error.max() <= args.max_check_mm)
    return dict(
        scope='planar_camera_to_robot_fixed_z', input=file_record(args.points), passed=passed,
        coordinates='robot_xy_mm = project(pixel_to_stage_relative_xy_mm, uv) + measured_stage_xy_mm',
        pixel_to_stage_relative_xy_mm=matrix.tolist(), plane_z_mm=args.plane_z_mm,
        image_size_px=size, fit_pixels=training[:, uv].tolist(),
        reference_stage_z_mm=float(training[0, 6]), stage_z_tolerance_mm=args.z_tolerance_mm,
        stage_z_range_mm=[float(coordinates[:, 6].min()), float(coordinates[:, 6].max())],
        fit_points=len(training), check_points=len(checks), max_allowed_check_mm=args.max_check_mm,
        check_mae_xy_mm=float(error.mean()), check_max_xy_mm=float(error.max()),
        check_max_y_mm=float(np.abs(delta[:, 1]).max()),
        checks=[dict(observed_uv=row[uv].tolist(), stage_xyz_mm=row[4:].tolist(),
                     reference_xy_mm=row[xy].tolist(), estimated_xy_mm=estimate.tolist(),
                     error_xy_mm=float(distance)) for row, estimate, distance in zip(checks, prediction, error)],
    )


def seam_reference(path):
    reference, _ = measurements(path, ('x_mm', 'y_mm'))
    if len(reference) < 2 or np.any(np.diff(reference[:, 0]) <= 0):
        raise ValueError('Provide at least two seam reference points with strictly increasing X')
    return reference


def seam_y(reference, x, max_gap):
    x_ref = reference[:, 0]
    j = np.searchsorted(x_ref, x)
    if j < len(x_ref) and np.isclose(x_ref[j], x, rtol=0, atol=1e-9):
        return 'scored', reference[j, 1]
    if j == 0 or j == len(x_ref):
        return 'outside_reference', None
    if x_ref[j] - x_ref[j-1] > max_gap:
        return 'reference_gap', None
    return 'scored', np.interp(x, x_ref[j-1:j+1], reference[j-1:j+1, 1])


def tcp(args):
    reference = seam_reference(args.seam)
    samples, _ = measurements(args.track, ('time_s', 'x_mm', 'y_mm'))
    if len(samples) < 2 or np.any(np.diff(samples[:, 0]) <= 0):
        raise ValueError('Provide at least two measured TCP samples with strictly increasing time')
    if not args.instrument.strip() or not args.seam_method.strip() or args.track.resolve() == args.seam.resolve():
        raise ValueError('Provide the measurement methods and separate TCP and seam files')
    details = []
    for t, x, y in samples:
        status, y_ref = seam_y(reference, x, args.max_ref_gap_mm)
        row = dict(time_s=t, tcp_x_mm=x, tcp_y_mm=y, status=status)
        if status == 'scored':
            row.update(reference_y_mm=y_ref, lateral_error_mm=y-y_ref)
        details.append(row)
    errors = np.array([row['lateral_error_mm'] for row in details if row['status']=='scored'])
    return dict(
        scope='measured_tcp_lateral_y_against_independent_seam_reference',
        tcp_input=file_record(args.track), seam_input=file_record(args.seam),
        tcp_instrument=args.instrument, seam_measurement=args.seam_method,
        max_ref_gap_mm=args.max_ref_gap_mm, samples=len(details), scored_samples=len(errors),
        outside_reference=sum(row['status']=='outside_reference' for row in details),
        reference_gap=sum(row['status']=='reference_gap' for row in details),
        mae_y_mm=float(np.abs(errors).mean()) if len(errors) else None,
        max_abs_y_mm=float(np.abs(errors).max()) if len(errors) else None,
        samples_detail=details,
    )


def full_image_centers(centers, size):
    width, height = size
    scale = min(160 / width, 120 / height)
    resized_w, resized_h = max(1, round(width * scale)), max(1, round(height * scale))
    pad_x, pad_y = (160 - resized_w) // 2, (120 - resized_h) // 2
    return [[(u - pad_x + .5) * width / resized_w - .5,
             (v - pad_y + .5) * height / resized_h - .5, v]
            for v, u in enumerate(centers) if u is not None]


def vision(args):
    from photo_test import center
    from so_sanh_nghien_cuu import load
    from inference import baseline_mask, torch
    from thu_nghiem_nhan_dien import Image, ROOT, V5, read, rows, sample

    manifest = rows(args.frames)
    fields = ('image', 'label', 'condition', 'run_id', 'source', 'reviewed_by')
    if not manifest or any(not str(row.get(key) or '').strip() for row in manifest for key in fields):
        raise ValueError(f'Provide nonempty CSV columns: {", ".join(fields)}')
    existing = {row['pixel_sha256'] for row in rows(ROOT/'thu_nghiem_anh_that/gd4_mix/manifest.csv')
                if row['domain'] == 'real'}
    seen_pixels = set()
    seen_files = set()
    torch.set_num_threads(1)
    net, config = load('gd4_mix')
    settings = read(V5/'ket_qua/holdout/settings_val.json')['baseline']
    results = []
    grouped = defaultdict(list)
    for row in manifest:
        if row['condition'] not in ('arc_off', 'arc_on', 'arc_on_filtered'):
            raise ValueError('condition must be arc_off, arc_on or arc_on_filtered')
        image_path = args.frames.parent / row['image']
        label_path = args.frames.parent / row['label']
        with Image.open(image_path) as opened:
            image = opened.convert('RGB')
        pixel_hash = hashlib.sha256(image.tobytes() + str(image.size).encode()).hexdigest()
        resolved = image_path.resolve()
        if pixel_hash in existing or resolved in seen_files:
            raise ValueError(f'{image_path.name}: checkpoint data match or repeated manifest file')
        repeated_pixels = pixel_hash in seen_pixels
        seen_pixels.add(pixel_hash)
        seen_files.add(resolved)
        label = read(label_path)
        segments = label['centerline_segments']
        visibility = label.get('visibility')
        if visibility not in ('visible', 'unobservable') or bool(segments) != (visibility == 'visible'):
            raise ValueError(f'{label_path.name}: assign visibility and provide centerline only when visible')
        for segment in segments:
            coordinates = np.asarray(segment, dtype=float)
            if (coordinates.ndim != 2 or coordinates.shape[1] != 2 or len(coordinates) < 2 or
                    not np.isfinite(coordinates).all() or
                    np.any((coordinates < 0) | (coordinates >= image.size))):
                raise ValueError(f'{label_path.name}: invalid centerline coordinates')
        pixels, _, valid, ground_truth = sample(image, label)
        _, _, camera_region, _ = sample(image, {'centerline_segments': []})
        normalized = pixels.astype('float32') / 255
        with torch.inference_mode():
            probabilities = net(torch.from_numpy(normalized)[None, None]).sigmoid()[0, 0].numpy()
        predictions = {'AI': probabilities >= config['threshold'], 'B4': baseline_mask(normalized, **settings)}
        reference = [center(line) for line in ground_truth]
        reference_count = sum(value is not None for value in reference)
        if visibility == 'visible' and not reference_count:
            raise ValueError(f'{label_path.name}: no scorable center on the 160x120 evaluation image')
        for method, prediction in predictions.items():
            centers = [center(line) for line in prediction.astype(bool) & valid]
            camera_centers = [center(line) for line in prediction.astype(bool) & camera_region]
            errors = [abs(p - r) for p, r in zip(centers, reference) if p is not None and r is not None]
            result = dict({key: row[key] for key in fields}, method=method, pixel_sha256=pixel_hash,
                          image_size_px=list(image.size),
                          centers_uv_row=full_image_centers(camera_centers, image.size),
                          repeated_frame_pixels=repeated_pixels,
                          label_sha256=file_record(label_path)['sha256'], visibility=visibility,
                          reference_rows=reference_count, matched_rows=len(errors),
                          any_center=any(p is not None for p in centers),
                          sum_error_px=float(sum(errors)), max_error_px=max(errors, default=None))
            grouped[row['condition'], method].append(result)
            results.append(result)
    summary = []
    for (condition, method), group in sorted(grouped.items()):
        visible = [row for row in group if row['visibility'] == 'visible']
        hidden = [row for row in group if row['visibility'] == 'unobservable']
        matched = sum(row['matched_rows'] for row in visible)
        reference = sum(row['reference_rows'] for row in visible)
        summary.append(dict(
            condition=condition, method=method, runs=len({row['run_id'] for row in group}),
            visible_frames=len(visible), unobservable_frames=len(hidden),
            visible_frames_without_match=sum(not row['matched_rows'] for row in visible),
            unobservable_frames_with_output=sum(row['any_center'] for row in hidden),
            rows_missing_pct=100 * (reference - matched) / reference if reference else None,
            mae_px=sum(row['sum_error_px'] for row in visible) / matched if matched else None,
            max_px=max((row['max_error_px'] for row in visible if row['max_error_px'] is not None),
                       default=None)))
    return dict(scope='offline_recorded_frames_160x120_px', manifest=file_record(args.frames),
                source_independence='reported_source_and_exact_pixel_check', summary=summary, frames=results)


def target_at_x(points, query_x, max_gap):
    """Interpolate within contiguous observations; refuse ambiguous crossings."""
    hits = [float(y) for x, y, _ in points if abs(x - query_x) <= 1e-9]
    for (ax, ay, arow), (bx, by, brow) in zip(points, points[1:]):
        if (brow - arow == 1 and np.hypot(bx - ax, by - ay) <= max_gap and
                min(ax, bx) + 1e-9 < query_x < max(ax, bx) - 1e-9):
            hits.append(float(ay + (by - ay) * (query_x - ax) / (bx - ax)))
    if not hits:
        return 'no_observed_target', None
    if np.ptp(hits) > 1e-6:
        return 'ambiguous_target', None
    return 'observed', hits[0]


def replay(args):
    from scipy.spatial import ConvexHull, QhullError
    from collections import Counter

    calibration_data = json.loads(args.calibration.read_text(encoding='utf-8-sig'))
    if (calibration_data.get('scope') != 'planar_camera_to_robot_fixed_z' or
            calibration_data.get('passed') is not True or not calibration_data.get('image_size_px')):
        raise ValueError('Use an accepted planar calibration with recorded image dimensions')
    matrix = np.asarray(calibration_data['pixel_to_stage_relative_xy_mm'], dtype=float)
    z_reference = calibration_data['reference_stage_z_mm']
    z_tolerance = calibration_data['stage_z_tolerance_mm']
    fit_pixels = np.asarray(calibration_data['fit_pixels'], dtype=float)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all() or
            not np.isfinite([z_reference, z_tolerance]).all() or z_tolerance <= 0):
        raise ValueError('Invalid calibration data')
    try:
        hull = ConvexHull(fit_pixels).equations
    except QhullError as exc:
        raise ValueError('Invalid calibration pixel coverage') from exc
    frames = json.loads(args.vision.read_text(encoding='utf-8-sig'))
    if frames.get('scope') != 'offline_recorded_frames_160x120_px':
        raise ValueError('Use JSON produced by vision')
    by_key = {(f['run_id'], f['image']): f for f in frames['frames'] if f['method'] == args.method}
    if not by_key or any(f['image_size_px'] != calibration_data['image_size_px'] for f in by_key.values()):
        raise ValueError('All selected frames must match the calibration image size')
    reference = seam_reference(args.seam)
    fields = ('run_id', 'image', 'capture_s', 'command_s', 'stage_x_mm', 'stage_y_mm',
              'stage_z_mm', 'tcp_y_mm', 'query_x_mm')
    with args.log.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not set(fields).issubset(reader.fieldnames or ()):
            raise ValueError(f'Provide log columns: {", ".join(fields)}')
        log = list(reader)
    keys = [(row['run_id'], row['image']) for row in log]
    if set(keys) != by_key.keys() or len(set(keys)) != len(keys):
        raise ValueError('The log must contain exactly one row for each evaluated frame')

    details = []
    capture_by_run = {}
    for row in log:
        run_id, image = row['run_id'], row['image']
        capture, stage_x, stage_y, stage_z, tcp_y, query_x = (
            float(row[key]) for key in fields[2:] if key != 'command_s')
        command = float(row['command_s']) if row['command_s'] else None
        if (not np.isfinite([capture, stage_x, stage_y, stage_z, tcp_y, query_x]).all() or
                capture <= capture_by_run.get(run_id, -np.inf) or
                (command is not None and (not np.isfinite(command) or command < capture))):
            raise ValueError(f'{image}: invalid timestamps or pose')
        capture_by_run[run_id] = capture
        frame = by_key[run_id, image]
        result = dict(run_id=run_id, image=image, condition=frame['condition'],
                      visibility=frame['visibility'], query_x_mm=query_x,
                      capture_to_command_ms=(command - capture) * 1000 if command is not None else None)
        observed = np.asarray(frame['centers_uv_row'], dtype=float).reshape(-1, 3)
        if abs(stage_z - z_reference) > z_tolerance + 1e-6:
            result['status'] = 'stage_z_outside_calibration'
        else:
            inside = np.all(observed[:, :2] @ hull[:, :2].T + hull[:, 2] <= 1e-7, axis=1)
            trusted = observed[inside]
            xy = project(matrix, trusted[:, :2]) + [stage_x, stage_y]
            status, found_y = target_at_x(np.column_stack((xy, trusted[:, 2])), query_x, args.max_observed_gap_mm)
            result['status'] = status
            if found_y is not None:
                result.update(observed_y_mm=found_y, estimated_y_offset_mm=found_y - tcp_y)
                if frame['visibility'] == 'visible':
                    reference_status, actual_y = seam_y(reference, query_x, args.max_ref_gap_mm)
                    result.update(reference_status=reference_status, reference_y_mm=actual_y)
                    if actual_y is not None:
                        result['vision_error_y_mm'] = found_y - actual_y
        details.append(result)
    summary = {}
    for condition in sorted({row['condition'] for row in details}):
        group = [row for row in details if row['condition'] == condition]
        visible = [row for row in group if row['visibility'] == 'visible']
        errors = [abs(row['vision_error_y_mm']) for row in visible if 'vision_error_y_mm' in row]
        delays = [row['capture_to_command_ms'] for row in group if row['capture_to_command_ms'] is not None]
        summary[condition] = dict(
            frames=len(group), status_counts=dict(Counter(row['status'] for row in group)),
            visible_frames=len(visible), visible_without_target=sum('observed_y_mm' not in row for row in visible),
            frames_with_reference_error=len(errors), mae_y_mm=float(np.mean(errors)) if errors else None,
            max_abs_y_mm=max(errors, default=None), frames_with_command=len(delays),
            capture_to_command_p95_ms=float(np.percentile(delays, 95)) if delays else None,
            capture_to_command_max_ms=max(delays, default=None))
    return dict(scope='offline_calibrated_vision_vs_measured_seam', method=args.method,
                inputs=[file_record(path) for path in (args.calibration, args.vision, args.seam, args.log)],
                summary=summary, frames=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    calibrate = commands.add_parser('calibration')
    calibrate.add_argument('points', type=Path)
    calibrate.add_argument('--plane-z-mm', type=float, required=True)
    calibrate.add_argument('--z-tolerance-mm', type=positive, required=True)
    calibrate.add_argument('--max-check-mm', type=positive, required=True)
    calibrate.add_argument('--image-width', type=int)
    calibrate.add_argument('--image-height', type=int)
    calibrate.set_defaults(analyze=calibration)
    track = commands.add_parser('tcp')
    track.add_argument('seam', type=Path)
    track.add_argument('track', type=Path)
    track.add_argument('--max-ref-gap-mm', type=positive, required=True)
    track.add_argument('--instrument', required=True)
    track.add_argument('--seam-method', required=True)
    track.set_defaults(analyze=tcp)
    camera = commands.add_parser('vision')
    camera.add_argument('frames', type=Path)
    camera.set_defaults(analyze=vision)
    recorded = commands.add_parser('replay')
    for name in ('calibration', 'vision', 'seam', 'log'):
        recorded.add_argument(name, type=Path)
    recorded.add_argument('--method', choices=('AI', 'B4'), default='AI')
    recorded.add_argument('--max-ref-gap-mm', type=positive, required=True)
    recorded.add_argument('--max-observed-gap-mm', type=positive, required=True)
    recorded.set_defaults(analyze=replay)
    for command in (calibrate, track, camera, recorded):
        command.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        result = args.analyze(args)
        with args.out.open('x', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
    except (ValueError, TypeError, KeyError, OSError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))
    print(args.out)
    return int(result.get('passed') is False or result.get('scored_samples') == 0)


if __name__ == '__main__':
    raise SystemExit(main())
