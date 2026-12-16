"""Face detection / tracking and skin region-of-interest (ROI) extraction.

Uses OpenCV's bundled Haar cascade (no model download, works on any
Python version). Detection runs on a downscaled grey frame every few
frames, and the box is smoothed between detections so the ROI does not
jitter (jitter adds noise to the colour signal).
"""
from __future__ import annotations

import cv2
import numpy as np

# ROIs as fractions of the face box (x0, y0, x1, y1).
# Forehead + both cheeks: most blood-perfused, least affected by
# eyes, mouth movement, beard and hair.
ROIS = {
    "forehead": (0.30, 0.08, 0.70, 0.22),
    "cheek_l": (0.15, 0.50, 0.38, 0.72),
    "cheek_r": (0.62, 0.50, 0.85, 0.72),
}

# Pixels darker/brighter than this are excluded (deep shadow, glare,
# sensor clipping). Kept deliberately permissive on the dark end so we do
# NOT throw away darker skin tones - see README "fairness note".
LUMA_MIN = 15
LUMA_MAX = 245


class FaceTracker:
    def __init__(self, detect_every: int = 3, detect_width: int = 480,
                 smooth: float = 0.35, max_hold_s: float = 1.0, fps: float = 30.0):
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(path)
        if self.cascade.empty():
            raise RuntimeError(f"could not load Haar cascade from {path}")
        self.detect_every = detect_every
        self.detect_width = detect_width
        self.smooth = smooth
        self.max_hold = max(int(max_hold_s * fps), detect_every * 2)
        self.box = None          # smoothed (x, y, w, h) as floats
        self.since_seen = 10**9  # frames since last real detection
        self.frame_idx = 0

    def detect(self, frame_bgr: np.ndarray):
        """Return the largest face (x, y, w, h) in full-res coords, or None."""
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, self.detect_width / w)
        small = cv2.resize(frame_bgr, None, fx=scale, fy=scale) if scale < 1 else frame_bgr
        gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        min_side = max(int(min(gray.shape) * 0.12), 30)
        faces = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                              minSize=(min_side, min_side))
        if len(faces) == 0:
            return None
        x, y, fw, fh = max(faces, key=lambda r: r[2] * r[3])
        return np.array([x, y, fw, fh], dtype=float) / scale

    def update(self, frame_bgr: np.ndarray):
        """Returns (box or None, detected_this_frame: bool | None).

        detected_this_frame is None on frames where detection was skipped.
        """
        detected = None
        if self.frame_idx % self.detect_every == 0 or self.box is None:
            found = self.detect(frame_bgr)
            detected = found is not None
            if found is not None:
                if self.box is None or self.since_seen > self.max_hold:
                    self.box = found
                else:
                    self.box = self.smooth * found + (1 - self.smooth) * self.box
                self.since_seen = 0
        self.frame_idx += 1
        if detected is not True:
            self.since_seen += 1
        if self.box is None or self.since_seen > self.max_hold:
            return None, detected
        return self.box.copy(), detected


def roi_rects(box, frame_shape):
    """Turn a face box into integer ROI rectangles clipped to the frame."""
    x, y, w, h = box
    H, W = frame_shape[:2]
    rects = []
    for fx0, fy0, fx1, fy1 in ROIS.values():
        x0, y0 = int(x + fx0 * w), int(y + fy0 * h)
        x1, y1 = int(x + fx1 * w), int(y + fy1 * h)
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, W), min(y1, H)
        if x1 - x0 >= 2 and y1 - y0 >= 2:
            rects.append((x0, y0, x1, y1))
    return rects


def roi_stats(frame_bgr: np.ndarray, rects):
    """Mean RGB over valid skin pixels in all ROIs, plus quality stats.

    Returns dict with rgb (3,), luma, clipped_frac, valid_frac, or None.
    """
    pix = [frame_bgr[y0:y1, x0:x1].reshape(-1, 3) for x0, y0, x1, y1 in rects]
    if not pix:
        return None
    px = np.concatenate(pix).astype(np.float32)
    luma = 0.114 * px[:, 0] + 0.587 * px[:, 1] + 0.299 * px[:, 2]
    clipped = (px >= 250).any(axis=1)
    valid = (luma >= LUMA_MIN) & (luma <= LUMA_MAX) & ~clipped
    if valid.sum() < 50:
        return None
    bgr = px[valid].mean(axis=0)
    return {
        "rgb": bgr[::-1].astype(float),
        "luma": float(luma.mean()),
        "clipped_frac": float(clipped.mean()),
        "valid_frac": float(valid.mean()),
    }
