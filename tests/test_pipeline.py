"""Run:  .venv/bin/python -m pytest tests -q   (or: python tests/test_pipeline.py)"""
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from rppg import methods, process_video  # noqa: E402
from make_test_video import PULSE_DIR, make  # noqa: E402


def synthetic_trace(bpm, t, amp=0.004, noise=0.002, seed=0):
    rng = np.random.default_rng(seed)
    base = np.array([150.0, 110.0, 90.0])
    light = 1 + 0.05 * np.sin(2 * np.pi * 0.2 * t)[:, None]
    pulse = amp * PULSE_DIR * np.sin(2 * np.pi * bpm / 60 * t)[:, None]
    return base * light * (1 + pulse) * (1 + rng.normal(0, noise, (len(t), 3)))


def test_methods_recover_hr():
    fs = 30.0
    t = np.arange(0, 30, 1 / fs)
    for bpm in (50, 72, 100, 150):
        rgb = synthetic_trace(bpm, t)
        for name, fn in methods.METHODS.items():
            hr, snr, *_ = methods.estimate_hr(fn(rgb, fs), fs)
            assert abs(hr - bpm) < 2, (name, bpm, hr)


def test_variable_frame_rate_and_low_fps():
    """Budget phone: ~15 fps with irregular frame spacing."""
    rng = np.random.default_rng(1)
    dt = rng.uniform(1 / 18, 1 / 12, 450)  # 12-18 fps jitter
    t = np.cumsum(dt)
    rgb = synthetic_trace(88, t)
    t_u, rgb_u = methods.resample_uniform(t, rgb, 30.0)
    hr, *_ = methods.estimate_hr(methods.pos(rgb_u, 30.0), 30.0)
    assert abs(hr - 88) < 2, hr


def test_missing_face_frames_are_filled():
    fs = 30.0
    t = np.arange(0, 30, 1 / fs)
    rgb = synthetic_trace(66, t)
    rgb[100:130] = np.nan  # face lost for 1 s
    filled = methods.fill_gaps(t, rgb)
    hr, *_ = methods.estimate_hr(methods.pos(filled, fs), fs)
    assert abs(hr - 66) < 2, hr


def test_video_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        for bpm, fps in ((72, 30), (110, 24), (60, 15)):
            p = make(Path(d) / f"v_{bpm}_{fps}.mp4", bpm=bpm, fps=fps, seconds=20)
            r = process_video(p, roi_mode="full", rotation=0)
            assert r["status"] == "ok", r
            assert abs(r["hr_bpm"] - bpm) < 3, (bpm, fps, r["hr_bpm"])


def test_unreadable_file_reports_error():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "junk.mp4"
        p.write_bytes(b"not a video")
        try:
            r = process_video(p, rotation=0)
            assert r["status"] != "ok"
        except IOError:
            pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
