#!/usr/bin/env python3
"""Pulse Check - measure heart rate from face videos.

Examples
  python measure_hr.py videos/clip01.mp4
  python measure_hr.py videos/ -o output/results.csv --plots output/plots
  python measure_hr.py videos/ --rotation 90        # force rotation if auto fails

One CSV row per video. Main answer is `hr_bpm` (POS method). The other
columns are quality metrics used by the "can we trust this?" check and
by the analysis (fps, brightness, face motion, SNR ...).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from rppg import process_video

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".3gp", ".webm"}

COLUMNS = [
    "file", "status", "hr_bpm", "snr_db", "methods_agree",
    "hr_pos", "hr_chrom", "hr_green", "snr_pos", "snr_chrom", "snr_green",
    "hr_windows_median", "hr_windows_std", "hr_windows_agree", "bg_flicker_pct", "bg_pulse_corr",
    "face_frac", "face_detect_rate", "face_motion", "face_motion_p95", "face_size_px",
    "brightness_mean", "brightness_std", "clipped_frac", "skin_valid_frac", "scene_brightness",
    "fps_reported", "fps_effective", "frame_interval_jitter_ms", "timestamp_source",
    "duration_s", "n_frames", "width", "height", "rotation", "codec",
    "processing_s", "error", "path",
]


def find_videos(target: Path):
    if target.is_file():
        return [target]
    return sorted(p for p in target.rglob("*")
                  if p.suffix.lower() in VIDEO_EXT and not p.name.startswith("."))


def save_plot(res: dict, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sig = res["_signals"]
    t = sig["t"] - sig["t"][0]
    pulse, f, p = sig["methods"]["pos"]
    fig, ax = plt.subplots(3, 1, figsize=(10, 8))
    g = sig["rgb"][:, 1]
    ax[0].plot(t, g, color="tab:green", lw=0.8)
    ax[0].set_title("Raw mean green value of skin (what the camera sees)")
    ax[0].set_xlabel("seconds")
    ax[1].plot(t, pulse, color="tab:red", lw=0.9)
    ax[1].set_title("Extracted pulse signal (POS)")
    ax[1].set_xlabel("seconds")
    bpm = f * 60
    m = (bpm >= 40) & (bpm <= 220)
    ax[2].plot(bpm[m], p[m], color="k", lw=1)
    ax[2].axvline(res["hr_bpm"], color="tab:red", ls="--")
    ax[2].set_title(f"Spectrum - peak at {res['hr_bpm']:.1f} bpm (SNR {res['snr_db']:.1f} dB)")
    ax[2].set_xlabel("beats per minute")
    ax[2].set_yticks([])
    fig.suptitle(res["file"])
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{Path(res['file']).stem}.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", type=Path, help="a video file or a folder of videos")
    ap.add_argument("-o", "--out", type=Path, default=Path("output/results.csv"))
    ap.add_argument("--plots", type=Path, help="folder to save one diagnostic PNG per video")
    ap.add_argument("--roi", choices=["face", "full"], default="face",
                    help="'full' uses the whole frame - only for synthetic test videos")
    ap.add_argument("--rotation", default="auto", help="auto | 0 | 90 | 180 | 270")
    ap.add_argument("--max-seconds", type=float, help="only analyse the first N seconds")
    args = ap.parse_args(argv)

    videos = find_videos(args.target)
    if not videos:
        sys.exit(f"no videos found at {args.target}")

    rotation = args.rotation if args.rotation == "auto" else int(args.rotation)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, v in enumerate(videos, 1):
        print(f"[{i}/{len(videos)}] {v.name} ... ", end="", flush=True)
        res = process_video(v, roi_mode=args.roi, rotation=rotation,
                            keep_signals=bool(args.plots), max_seconds=args.max_seconds)
        if res["status"] == "ok":
            print(f"{res['hr_bpm']:.1f} bpm  (SNR {res['snr_db']:.1f} dB, "
                  f"{res['fps_effective']} fps, face {res['face_frac']:.0%}, "
                  f"{res['processing_s']}s)")
            if args.plots:
                save_plot(res, args.plots)
        else:
            print(f"{res['status'].upper()}: {res['error']}")
        res.pop("_signals", None)
        rows.append(res)

    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    ok = sum(r["status"] == "ok" for r in rows)
    print(f"\n{ok}/{len(rows)} videos processed -> {args.out}")


if __name__ == "__main__":
    main()
