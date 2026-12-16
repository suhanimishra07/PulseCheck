#!/usr/bin/env python3
"""Make controlled "bad" versions of a good face video, to test the quality gate.

With only ~10-40 real recordings we can't wait for every failure to happen
naturally. Instead we take each good clip and damage it in one known way.
That gives a controlled experiment: same person, same moment, same reference
heart rate, only one thing changed.

  python tools/degrade_video.py videos/P01_rest.mov -o videos_degraded/
  python tools/degrade_video.py videos/ -o videos_degraded/ --kinds dark shake

Writes <name>__<kind>.avi for each kind, plus <name>__control.avi (the same
clip re-encoded with no damage). Always compare against __control, not the
original, because re-encoding alone can weaken the pulse. Files are written as
high-quality MJPG (quality 95) and scaled to at most 720 px tall (--max-height)
to keep the size reasonable; ordinary .mp4 (mp4v) compression is too lossy here
and wipes out the tiny colour change we are measuring.

Kinds:
  control  re-encoded, no damage
  dark     brightness x0.25 + sensor noise          (dim void deck / bus stop at night)
  shake    random hand-shake, ~6% of frame width     (handheld, walking)
  flicker  3% brightness flicker at 1.3 Hz           (fluorescent beat, lands in the HR band)
  glare    over-exposed, highlights clipped          (direct sun / bright lamp)
  far      face shrunk to 35% size                   (phone held too far away)
  lowfps   every 3rd frame kept                      (old phone / power saving)
  short    first 12 seconds only
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from measure_hr import find_videos  # noqa: E402
from rppg.pipeline import _open, _pick_rotation, _rotate  # noqa: E402

KINDS = ["control", "dark", "shake", "flicker", "glare", "far", "lowfps", "short"]


def _read(path: Path, max_height: int = 720):
    rot = _pick_rotation(path)
    cap = _open(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        f = _rotate(f, rot)
        if max_height and f.shape[0] > max_height:
            s = max_height / f.shape[0]
            f = cv2.resize(f, (int(f.shape[1] * s) // 2 * 2, max_height), interpolation=cv2.INTER_AREA)
        frames.append(f)
    cap.release()
    return frames, float(fps)


def _write(path: Path, frames, fps):
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    if not vw.isOpened():
        raise IOError(f"cannot write {path}")
    vw.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
    for f in frames:
        vw.write(f)
    vw.release()


def degrade(frames, fps, kind, seed=0):
    rng = np.random.default_rng(seed)
    if kind == "control":
        return frames, fps
    if kind == "dark":
        out = []
        for f in frames:
            g = f.astype(np.float32) * 0.25 + rng.normal(0, 2.5, f.shape).astype(np.float32)
            out.append(np.clip(g, 0, 255).astype(np.uint8))
        return out, fps
    if kind == "glare":
        lut = np.clip(np.arange(256) * 1.9 + 20, 0, 255).astype(np.uint8)
        return [cv2.LUT(f, lut) for f in frames], fps
    if kind == "flicker":
        out = []
        for i, f in enumerate(frames):
            k = 1.0 + 0.03 * np.sin(2 * np.pi * 1.3 * i / fps)
            out.append(cv2.convertScaleAbs(f, alpha=k))
        return out, fps
    if kind == "shake":
        h, w = frames[0].shape[:2]
        amp = 0.06 * w
        pos = np.zeros(2)
        out = []
        for f in frames:
            pos = 0.85 * pos + rng.normal(0, amp * 0.35, 2)   # jerky random walk
            pos = np.clip(pos, -amp, amp)
            M = np.float32([[1, 0, pos[0]], [0, 1, pos[1]]])
            out.append(cv2.warpAffine(f, M, (w, h), borderMode=cv2.BORDER_REPLICATE))
        return out, fps
    if kind == "far":
        h, w = frames[0].shape[:2]
        s = 0.35
        out = []
        for f in frames:
            small = cv2.resize(f, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            bg = cv2.resize(cv2.resize(f, (w // 16, h // 16)), (w, h))   # blurred backdrop
            y0, x0 = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
            bg[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
            out.append(bg)
        return out, fps
    if kind == "lowfps":
        return frames[::3], fps / 3
    if kind == "short":
        return frames[:int(12 * fps)], fps
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", type=Path, help="video or folder of videos")
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--kinds", nargs="+", default=KINDS, choices=KINDS)
    ap.add_argument("--max-height", type=int, default=720, help="downscale taller videos (0 = keep size)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for v in find_videos(a.target):
        frames, fps = _read(v, a.max_height)
        if not frames:
            print(f"{v.name}: could not read, skipped")
            continue
        for kind in a.kinds:
            fr, f2 = degrade(frames, fps, kind)
            dst = a.out / f"{v.stem}__{kind}.avi"
            _write(dst, fr, f2)
            print(dst)


if __name__ == "__main__":
    main()
