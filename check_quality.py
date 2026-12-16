#!/usr/bin/env python3
"""Pulse Check - "can we trust this reading?"

Run the quality gate on a video, a folder of videos, or an existing
results.csv from measure_hr.py (fast: no re-processing).

  python check_quality.py videos/clip01.mov                 # one video, prints the verdict
  python check_quality.py videos/ -o output/gated.csv        # folder
  python check_quality.py output/results.csv -o output/gated.csv
  python check_quality.py output/results.csv --thresholds my_thresholds.json

Adds these columns to every row:
  gate_verdict   PASS | RETAKE | LOW_SIGNAL
  gate_show_hr   1 if the number would be shown to the user
  gate_reasons   every failed check, most important first (e.g. "too_dark;weak_pulse")
  gate_message   the sentence the user would see
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

from rppg.quality import assess, load_thresholds

GATE_COLS = ["gate_verdict", "gate_show_hr", "gate_reasons", "gate_message"]


def gate_rows(rows, th):
    out = []
    for r in rows:
        g = assess(r, th)
        r = dict(r)
        r.update(gate_verdict=g["verdict"], gate_show_hr=int(g["show_hr"]),
                 gate_reasons=";".join(g["reasons"]), gate_message=g["message"])
        out.append(r)
    return out


def rows_from_videos(target: Path, rotation):
    from measure_hr import COLUMNS, find_videos
    from rppg import process_video
    videos = find_videos(target)
    if not videos:
        sys.exit(f"no videos found at {target}")
    rows = []
    for i, v in enumerate(videos, 1):
        print(f"[{i}/{len(videos)}] {v.name} ... ", end="", flush=True)
        r = process_video(v, rotation=rotation)
        g = assess(r)
        print(f"{g['verdict']:10s} {g['message']}")
        rows.append({k: r.get(k, "") for k in COLUMNS})
    return rows, COLUMNS


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", type=Path, help="video file, folder of videos, or results.csv")
    ap.add_argument("-o", "--out", type=Path, help="write gated CSV here")
    ap.add_argument("--thresholds", type=Path, help="JSON file overriding default thresholds")
    ap.add_argument("--rotation", default="auto")
    a = ap.parse_args(argv)
    th = load_thresholds(a.thresholds)

    if a.target.suffix.lower() == ".csv":
        with open(a.target, newline="") as fh:
            reader = csv.DictReader(fh)
            rows, cols = list(reader), list(reader.fieldnames or [])
    else:
        rot = a.rotation if a.rotation == "auto" else int(a.rotation)
        rows, cols = rows_from_videos(a.target, rot)

    gated = gate_rows(rows, th)

    if len(gated) == 1 and not a.out:
        r = gated[0]
        if a.target.suffix.lower() == ".csv":
            print(f"{r['gate_verdict']}: {r['gate_message']}")
        if r["gate_reasons"]:
            print(f"failed checks: {r['gate_reasons'].replace(';', ', ')}")
        return

    v = Counter(r["gate_verdict"] for r in gated)
    reasons = Counter(x for r in gated for x in r["gate_reasons"].split(";") if x)
    n = len(gated)
    print(f"\n{n} videos: PASS {v['PASS']} ({v['PASS']/n:.0%}), "
          f"RETAKE {v['RETAKE']}, LOW_SIGNAL {v['LOW_SIGNAL']}")
    if reasons:
        print("failed checks:", ", ".join(f"{k} {c}" for k, c in reasons.most_common()))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols + [c for c in GATE_COLS if c not in cols],
                               extrasaction="ignore")
            w.writeheader()
            w.writerows(gated)
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
