#!/usr/bin/env python3
"""Check the pipeline against UBFC-rPPG style data: folders that each hold
`vid.avi` + `ground_truth.txt` (line 1 = PPG waveform, line 2 = HR bpm,
line 3 = time in seconds).

  python tools/eval_ubfc.py videos/            # searches subfolders
  python tools/eval_ubfc.py videos/ --plots output/plots

Reference HR = mean of the device's HR line over the same seconds the
pipeline analysed (first second skipped, like the pipeline).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rppg import process_video  # noqa: E402
from rppg.pipeline import SKIP_START_S  # noqa: E402


def reference_hr(gt_path: Path, duration_s: float) -> float:
    _ppg, hr, t = np.loadtxt(gt_path)[:3]
    t = t - t[0]
    m = (t >= SKIP_START_S) & (t <= duration_s)
    return float(hr[m].mean() if m.any() else hr.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--plots", type=Path)
    a = ap.parse_args()

    gts = sorted(a.root.rglob("ground_truth.txt"))
    rows = []
    for gt in gts:
        vids = [p for p in gt.parent.iterdir() if p.suffix.lower() in {".avi", ".mp4", ".mov"}]
        if not vids:
            print(f"{gt.parent}: no video next to ground_truth.txt - skipped")
            continue
        r = process_video(vids[0], keep_signals=bool(a.plots))
        if r["status"] != "ok":
            print(f"{gt.parent.name}: {r['status']} {r['error']}")
            continue
        ref = reference_hr(gt, r["duration_s"])
        err = r["hr_bpm"] - ref
        rows.append(err)
        print(f"{gt.parent.name:20s} ref {ref:6.1f}  pos {r['hr_pos']:6.1f}  "
              f"chrom {r['hr_chrom']:6.1f}  green {r['hr_green']:6.1f}  "
              f"error {err:+6.1f} bpm  (SNR {r['snr_db']:.1f} dB)")
        if a.plots:
            from measure_hr import save_plot
            r["file"] = f"{gt.parent.name}_{r['file']}"
            save_plot(r, a.plots)
    if rows:
        e = np.abs(rows)
        print(f"\n{len(rows)} videos  MAE {e.mean():.2f} bpm  "
              f"within 5 bpm: {np.mean(e <= 5):.0%}")
    elif not gts:
        print("no ground_truth.txt found")


if __name__ == "__main__":
    main()
