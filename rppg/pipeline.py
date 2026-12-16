"""Video file -> heart rate (plus quality metrics for the trust check).

    from rppg import process_video
    result = process_video("clip.mp4")
    print(result["hr_bpm"])
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from . import methods
from .face import FaceTracker, roi_rects, roi_stats

TARGET_FS = 30.0      # every video is resampled to this rate
SKIP_START_S = 1.0    # ignore the first second (camera auto-exposure settling)
MAIN_METHOD = "pos"

_ROTATIONS = {
    0: None,
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def _open(path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video: {path}")
    # Respect the phone's rotation flag (portrait videos are stored sideways).
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return cap


def _rotate(frame, rot):
    code = _ROTATIONS[rot]
    return frame if code is None else cv2.rotate(frame, code)


def _pick_rotation(path: Path, n_probe: int = 8, stride: int = 10) -> int:
    """Some phones/apps drop the rotation flag. Try all four orientations on a
    few early frames and keep the one where the face is found most often."""
    cap = _open(path)
    frames = []
    i = 0
    while len(frames) < n_probe:
        ok, fr = cap.read()
        if not ok:
            break
        if i % stride == 0:
            frames.append(fr)
        i += 1
    cap.release()
    if not frames:
        return 0
    tracker = FaceTracker()
    scores = {}
    for rot in _ROTATIONS:
        scores[rot] = sum(tracker.detect(_rotate(f, rot)) is not None for f in frames)
        if rot == 0 and scores[0] >= len(frames) * 0.75:
            return 0  # upright works, skip the rest
    best = max(scores, key=scores.get)
    return best if scores[best] > scores[0] else 0


def _clean_timestamps(ts_ms: np.ndarray, fps: float):
    """Use the container's real timestamps if sane, else fall back to i/fps."""
    n = len(ts_ms)
    t = ts_ms / 1000.0
    d = np.diff(t)
    if n > 2 and np.all(np.isfinite(t)) and (d > 0).mean() > 0.95 and t[-1] > t[0]:
        # drop the odd out-of-order / duplicate stamp so time strictly increases
        prev_max = np.maximum.accumulate(t)
        keep = np.concatenate([[True], t[1:] > prev_max[:-1]])
        return t, keep, "container"
    if not fps or fps <= 1 or fps > 240:
        fps = 30.0
    return np.arange(n) / fps, np.ones(n, bool), "frame_index"


def process_video(path, roi_mode: str = "face", rotation: int | str = "auto",
                  keep_signals: bool = False, max_seconds: float | None = None) -> dict:
    """Measure heart rate from a face video.

    roi_mode: "face"  - detect the face and use forehead + cheeks (normal use)
              "full"  - use the whole frame (only for synthetic test videos)
    rotation: "auto" or 0/90/180/270
    keep_signals: include raw/pulse traces and spectrum in the result (for plots)
    """
    path = Path(path)
    t_start = time.time()
    res: dict = {"file": path.name, "path": str(path), "status": "ok", "error": ""}

    if rotation == "auto":
        rot = _pick_rotation(path) if roi_mode == "face" else 0
    else:
        rot = int(rotation)
        if rot not in _ROTATIONS:
            raise ValueError("rotation must be auto, 0, 90, 180 or 270")
    cap = _open(path)
    fps_reported = cap.get(cv2.CAP_PROP_FPS) or 0.0
    res.update(rotation=rot, fps_reported=round(float(fps_reported), 3),
               codec=_fourcc(cap))
    tracker = FaceTracker(fps=fps_reported if fps_reported > 1 else 30.0)

    ts, rgb, luma, clipped, valid_frac, centres, sizes = [], [], [], [], [], [], []
    scene = []  # whole-frame brightness: lighting level independent of skin tone
    bg = []     # brightness of the background (frame minus face): no pulse, only lighting
    det_tries = det_hits = 0
    width = height = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC))
        frame = _rotate(frame, rot)
        height, width = frame.shape[:2]

        if roi_mode == "full":
            rects = [(0, 0, width, height)]
        else:
            box, detected = tracker.update(frame)
            if detected is not None:
                det_tries += 1
                det_hits += int(detected)
            if box is None:
                rects = []
            else:
                rects = roi_rects(box, frame.shape)
                centres.append((box[0] + box[2] / 2, box[1] + box[3] / 2))
                sizes.append(box[2])

        small = cv2.cvtColor(cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2GRAY).astype(np.float32)
        scene.append(float(small.mean()))
        if roi_mode != "full" and box is not None:
            bx, by, bw, bh = box
            x0, x1 = int((bx - 0.2 * bw) * 64 / width), int(np.ceil((bx + 1.2 * bw) * 64 / width))
            y0, y1 = int((by - 0.2 * bh) * 64 / height), int(np.ceil((by + 1.4 * bh) * 64 / height))
            m = np.ones_like(small, bool)
            m[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = False
            bg.append(float(small[m].mean()) if m.sum() >= 64 else np.nan)
        else:
            bg.append(scene[-1])

        st = roi_stats(frame, rects) if rects else None
        if st is None:
            rgb.append([np.nan] * 3)
            luma.append(np.nan)
            clipped.append(np.nan)
            valid_frac.append(0.0)
        else:
            rgb.append(st["rgb"])
            luma.append(st["luma"])
            clipped.append(st["clipped_frac"])
            valid_frac.append(st["valid_frac"])

        if max_seconds and len(ts) > 1 and (ts[-1] - ts[0]) / 1000 > max_seconds:
            break
    cap.release()

    n = len(ts)
    res.update(width=width, height=height, n_frames=n)
    if n < 10:
        return _fail(res, "video has too few frames", t_start)

    t, keep, ts_source = _clean_timestamps(np.asarray(ts, float), fps_reported)
    rgb = np.asarray(rgb, float)[keep]
    bg = np.asarray(bg, float)[keep]
    t = t[keep]
    duration = float(t[-1] - t[0])
    res.update(timestamp_source=ts_source, duration_s=round(duration, 2),
               fps_effective=round((len(t) - 1) / duration, 2) if duration > 0 else 0.0,
               frame_interval_jitter_ms=round(float(np.std(np.diff(t)) * 1000), 2))

    # ---- quality metrics (raw inputs for the "can we trust this?" gate) ----
    has_face = ~np.isnan(rgb).any(axis=1)
    res["face_frac"] = round(float(has_face.mean()), 3)
    res["face_detect_rate"] = round(det_hits / det_tries, 3) if det_tries else (1.0 if roi_mode == "full" else 0.0)
    res["brightness_mean"] = _r(np.nanmean(luma)) if np.isfinite(luma).any() else float("nan")
    res["brightness_std"] = _r(np.nanstd(luma)) if np.isfinite(luma).any() else float("nan")
    res["clipped_frac"] = _r(np.nanmean(clipped), 4) if np.isfinite(clipped).any() else float("nan")
    res["skin_valid_frac"] = _r(np.mean(valid_frac), 3)
    res["scene_brightness"] = _r(np.mean(scene)) if scene else float("nan")
    if len(centres) > 2:
        c = np.asarray(centres)
        s = float(np.mean(sizes))
        step = np.linalg.norm(np.diff(c, axis=0), axis=1) / s
        res["face_motion"] = _r(np.std(c, axis=0).mean() / s, 4)   # overall drift, in face widths
        res["face_motion_p95"] = _r(np.percentile(step, 95), 4)    # sudden jumps per frame
        res["face_size_px"] = int(s)
    else:
        res["face_motion"] = res["face_motion_p95"] = float("nan")
        res["face_size_px"] = 0

    if has_face.sum() < 0.5 * len(t):
        return _fail(res, "no_face", t_start, status="no_face")

    # ---- signal processing ----
    try:
        rgb = methods.fill_gaps(t, rgb)
        t_u, rgb_u = methods.resample_uniform(t, rgb, TARGET_FS)
        bg_ok = np.isfinite(bg)
        bg_u = (np.interp(t_u, t[bg_ok], bg[bg_ok]) if bg_ok.sum() > 2
                else np.full(len(t_u), np.nan))
        sel = t_u >= t_u[0] + SKIP_START_S
        if sel.sum() > 5 * TARGET_FS:
            t_u, rgb_u, bg_u = t_u[sel], rgb_u[sel], bg_u[sel]
        if len(t_u) < 5 * TARGET_FS:
            return _fail(res, "less than 5 s of usable video", t_start)

        signals = {}
        for name, fn in methods.METHODS.items():
            pulse = fn(rgb_u, TARGET_FS)
            hr, snr, f, p = methods.estimate_hr(pulse, TARGET_FS)
            res[f"hr_{name}"] = _r(hr, 1)
            res[f"snr_{name}"] = _r(snr, 2)
            signals[name] = (pulse, f, p)

        win = methods.windowed_hr(signals[MAIN_METHOD][0], TARGET_FS)
        res["hr_windows_median"] = _r(np.nanmedian(win), 1)
        res["hr_windows_std"] = _r(np.nanstd(win), 2)
        res["hr_bpm"] = res[f"hr_{MAIN_METHOD}"]
        res["snr_db"] = res[f"snr_{MAIN_METHOD}"]
        # how many methods agree within 5 bpm of the main one
        res["methods_agree"] = int(sum(abs(res[f"hr_{m}"] - res["hr_bpm"]) <= 5
                                       for m in methods.METHODS))
        # share of 10 s windows whose HR is within 5 bpm of the answer (robust to one bad window)
        res["hr_windows_agree"] = _r(np.mean(np.abs(win - res["hr_bpm"]) <= 5), 3)
        # lighting flicker: the background has no pulse, so a rhythm there is the light.
        # bg_flicker_pct = size of heart-rate-band rhythm in the background (% of its brightness)
        # bg_pulse_corr  = how much the "pulse" we measured looks like that background rhythm
        if np.isfinite(bg_u).all() and bg_u.mean() > 1:
            bg_bp = methods.bandpass(bg_u, TARGET_FS)
            res["bg_flicker_pct"] = _r(100 * bg_bp.std() / bg_u.mean(), 3)
            pp = signals[MAIN_METHOD][0]
            c = np.corrcoef(bg_bp, pp)[0, 1] if bg_bp.std() > 0 and pp.std() > 0 else 0.0
            res["bg_pulse_corr"] = _r(abs(c), 3)
        else:
            res["bg_flicker_pct"] = res["bg_pulse_corr"] = float("nan")
    except Exception as e:  # keep batch runs going
        return _fail(res, f"processing error: {e}", t_start)

    if keep_signals:
        res["_signals"] = {"t": t_u, "rgb": rgb_u, "methods": signals, "windows_hr": win}
    res["processing_s"] = round(time.time() - t_start, 1)
    return res


def _fail(res, msg, t_start, status="error"):
    res["status"] = status
    res["error"] = msg
    res["processing_s"] = round(time.time() - t_start, 1)
    return res


def _r(x, nd=2):
    x = float(x)
    return round(x, nd) if np.isfinite(x) else x


def _fourcc(cap):
    v = int(cap.get(cv2.CAP_PROP_FOURCC))
    s = "".join(chr((v >> 8 * i) & 0xFF) for i in range(4))
    return s if s.isprintable() and s.strip() else ""
