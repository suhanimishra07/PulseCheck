#!/usr/bin/env python3
"""Make a synthetic "skin" video with a known heart rate, to check the
pipeline end to end (video decoding -> resampling -> POS -> HR).

The pulse is a tiny (~0.4 %) colour change in the realistic skin-pulse
direction, buried under camera noise and a slow brightness drift - the
same kind of signal the real pipeline has to dig out.

  python tools/make_test_video.py output/test_72bpm_30fps.mp4 --bpm 72 --fps 30
  python measure_hr.py output/test_72bpm_30fps.mp4 --roi full
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

PULSE_DIR = np.array([0.33, 0.77, 0.53])  # R, G, B relative pulse strength (Wang 2017)


def make(path, bpm=72.0, fps=30.0, seconds=30.0, size=(320, 240),
         amplitude=0.004, noise=4.0, drift=0.03, seed=0):
    rng = np.random.default_rng(seed)
    w, h = size
    base_rgb = np.array([185.0, 135.0, 115.0])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    f_hr = bpm / 60.0
    for i in range(int(seconds * fps)):
        t = i / fps
        pulse = amplitude * PULSE_DIR * np.sin(2 * np.pi * f_hr * t)
        light = 1.0 + drift * np.sin(2 * np.pi * 0.15 * t)  # slow lighting change
        rgb = base_rgb * light * (1.0 + pulse)
        frame = np.empty((h, w, 3), np.float32)
        frame[:] = rgb[::-1]  # to BGR
        frame += rng.normal(0, noise, frame.shape).astype(np.float32)
        vw.write(np.clip(frame, 0, 255).astype(np.uint8))
    vw.release()
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--bpm", type=float, default=72)
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--seconds", type=float, default=30)
    a = ap.parse_args()
    print(make(a.out, a.bpm, a.fps, a.seconds))
