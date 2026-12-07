import cv2
import numpy as np


def _estimate_field(prev_bgr, curr_bgr, scale, farneback):
    h0, w0 = curr_bgr.shape[:2]
    scale = float(np.clip(scale, 0.1, 1.0))

    if scale != 1.0:
        ws = max(32, int(round(w0 * scale)))
        hs = max(32, int(round(h0 * scale)))
        prev = cv2.resize(prev_bgr, (ws, hs), interpolation=cv2.INTER_AREA)
        curr = cv2.resize(curr_bgr, (ws, hs), interpolation=cv2.INTER_AREA)
    else:
        prev, curr = prev_bgr, curr_bgr

    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)

    return cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, **farneback)


def displacement_field(prev_bgr, curr_bgr, scale, farneback):
    field = _estimate_field(prev_bgr, curr_bgr, scale, farneback)
    height, width = curr_bgr.shape[:2]
    rows, cols = field.shape[:2]
    if (rows, cols) != (height, width):
        field = cv2.resize(field, (width, height), interpolation=cv2.INTER_LINEAR)
        field[..., 0] *= width / cols
        field[..., 1] *= height / rows
    return field


def _box_region(image, xyxy):
    height, width = image.shape[:2]
    x1, y1 = np.floor(xyxy[:2]).astype(int)
    x2, y2 = np.ceil(xyxy[2:]).astype(int)
    return image[max(0, y1):max(0, min(height, y2)), max(0, x1):max(0, min(width, x2))]


def mean_motion_support(boxes, field):
    magnitude = np.hypot(field[..., 0], field[..., 1])
    peak = magnitude.max()
    if peak > 0:
        magnitude /= peak
    return np.array([_box_region(magnitude, box).mean() for box in boxes], dtype=np.float32)


def predict_flow_center(track, field):
    xyxy = track.to_tlbr()
    if track.time_since_update or not np.isfinite(xyxy).all():
        return None
    size = xyxy[2:] - xyxy[:2]
    region = _box_region(field, xyxy)
    if np.any(size <= 0) or not region.size or not np.isfinite(region).all():
        return None
    displacement = region.mean(axis=(0, 1), dtype=np.float64)
    return (xyxy[:2] + xyxy[2:]) / 2 + displacement, np.sqrt(size.prod()) + 1e-6


def compute_flow(prev_bgr, curr_bgr, scale, mag_thresh, compensate_global, morph_kernel, farneback):
    h0, w0 = curr_bgr.shape[:2]
    scale = float(np.clip(scale, 0.1, 1.0))
    flow = _estimate_field(prev_bgr, curr_bgr, scale, farneback)

    if compensate_global:
        flow[..., 0] -= np.median(flow[..., 0])
        flow[..., 1] -= np.median(flow[..., 1])

    magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    motion_mask = (magnitude >= float(mag_thresh)).astype(np.uint8) * 255

    k = max(1, int(morph_kernel))
    if k % 2 == 0:
        k += 1
    if k > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, kernel)
        motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_CLOSE, kernel)

    if scale != 1.0:
        magnitude = magnitude / max(scale, 1e-6)
        magnitude = cv2.resize(magnitude, (w0, h0), interpolation=cv2.INTER_LINEAR)
        motion_mask = cv2.resize(motion_mask, (w0, h0), interpolation=cv2.INTER_NEAREST)

    return magnitude.astype(np.float32), motion_mask.astype(np.uint8)


def box_motion_support(boxes, magnitude, motion_mask, w, h, inner_ratio):
    if boxes is None or len(boxes) == 0:
        return np.empty((0,), dtype=np.float32)

    r = float(np.clip(inner_ratio, 0.2, 1.0))
    supports = []

    for box in boxes:
        x1, y1, x2, y2 = map(float, box)
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        bw, bh = max(1.0, x2 - x1) * r, max(1.0, y2 - y1) * r

        ix1 = max(0, min(int(np.floor(cx - bw / 2.0)), w - 1))
        iy1 = max(0, min(int(np.floor(cy - bh / 2.0)), h - 1))
        ix2 = max(ix1 + 1, min(int(np.ceil(cx + bw / 2.0)), w))
        iy2 = max(iy1 + 1, min(int(np.ceil(cy + bh / 2.0)), h))

        crop = motion_mask[iy1:iy2, ix1:ix2]
        if crop.size == 0:
            supports.append(0.0)
        else:
            supports.append(float(np.count_nonzero(crop)) / float(crop.size))

    return np.asarray(supports, dtype=np.float32)


def apply_flow_prior(xyxy, confs, classes, support, static_keep_conf, min_motion_support,
                     flow_conf_boost, saturation, disable_gate):
    if len(xyxy) == 0:
        return xyxy, confs, classes, np.empty((0,), dtype=bool)

    confs = np.asarray(confs, dtype=np.float32)
    support = np.asarray(support, dtype=np.float32)

    if disable_gate:
        keep = np.ones(len(confs), dtype=bool)
    else:
        keep = (confs >= float(static_keep_conf)) | (support >= float(min_motion_support))

    motion_score = np.clip(support / max(float(saturation), 1e-6), 0.0, 1.0)
    boost = max(0.0, float(flow_conf_boost))
    adjusted_conf = confs + boost * motion_score * (1.0 - confs)
    adjusted_conf = np.clip(adjusted_conf, 0.0, 1.0).astype(np.float32)

    return xyxy[keep], adjusted_conf[keep], classes[keep], keep
