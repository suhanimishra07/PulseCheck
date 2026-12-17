#!/usr/bin/env python3
"""Match pulse-camera readings to smartwatch/oximeter references and analyse accuracy.

Examples:
  python tools/analyze_accuracy.py output/results.csv --ref recordings_log.csv
  python tools/analyze_accuracy.py output/merged.csv --ref-col ref_hr
  python tools/analyze_accuracy.py output/results.csv --ref recordings_log.csv \
      --group phone location skin_tone activity

The reference CSV needs columns `file` and the reference-heart-rate column
(default `ref_hr`).  Output is an accuracy report, matched rows, scatter plot,
and Bland-Altman plots.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK = "#191919"
BLUE = "#257de0"
GREY = "#666666"


def base_name(value: object) -> str:
    """Strip directories and controlled-degradation suffixes for matching."""
    name = Path(str(value)).name
    stem = Path(name).stem
    return stem.split("__", 1)[0]


def load_and_match(results: Path, ref: Path | None, ref_col: str) -> pd.DataFrame:
    df = pd.read_csv(results)
    if "file" not in df:
        sys.exit("results CSV needs a 'file' column")

    if ref is not None:
        rf = pd.read_csv(ref)
        if "file" not in rf or ref_col not in rf:
            sys.exit(f"{ref} needs columns 'file' and '{ref_col}'")
        rf = rf.drop_duplicates("file", keep="last")

        exact = dict(zip(rf["file"].astype(str), rf[ref_col]))
        by_name = dict(zip(rf["file"].map(base_name), rf[ref_col]))

        df[ref_col] = [
            exact.get(str(f), by_name.get(base_name(f), np.nan))
            for f in df["file"]
        ]

        extra = [c for c in rf.columns if c not in ("file", ref_col) and c not in df.columns]
        if extra:
            rf_meta = rf.assign(_match=rf["file"].map(base_name)).drop_duplicates("_match")
            meta = rf_meta.set_index("_match")[extra]
            df = df.join(meta, on=df["file"].map(base_name).rename("_match"))

    if ref_col not in df:
        sys.exit(f"no '{ref_col}' column - pass --ref or --ref-col")

    df[ref_col] = pd.to_numeric(df[ref_col], errors="coerce")
    df["hr_bpm"] = pd.to_numeric(df["hr_bpm"], errors="coerce")
    matched = df[df[ref_col].notna()].copy()
    matched["error_bpm"] = matched["hr_bpm"] - matched[ref_col]
    matched["abs_error_bpm"] = matched["error_bpm"].abs()
    matched["reference_mean_bpm"] = (matched["hr_bpm"] + matched[ref_col]) / 2
    matched["reference_difference_bpm"] = matched["error_bpm"]

    missing = len(df) - len(matched)
    if missing:
        print(f"note: {missing} video(s) have no matching reference reading")
    if matched.empty:
        sys.exit("no matched readings found")
    return matched.reset_index(drop=True)


def accuracy_stats(df: pd.DataFrame, ref_col: str) -> dict:
    valid = df[df["hr_bpm"].notna() & df[ref_col].notna()].copy()
    n = len(valid)
    if n == 0:
        return {"n": 0, "MAE": np.nan, "median_AE": np.nan, "RMSE": np.nan,
                "within_5_bpm": np.nan, "within_10_bpm": np.nan, "r": np.nan,
                "mean_difference": np.nan, "loa_low": np.nan, "loa_high": np.nan}

    ae = valid["abs_error_bpm"].to_numpy()
    errors = valid["error_bpm"].to_numpy()
    r = np.nan
    if n >= 3 and np.std(valid["hr_bpm"]) > 0 and np.std(valid[ref_col]) > 0:
        r = float(np.corrcoef(valid["hr_bpm"], valid[ref_col])[0, 1])

    mean_diff = float(np.mean(errors))
    sd_diff = float(np.std(errors, ddof=1)) if n >= 2 else 0.0
    return {
        "n": n,
        "MAE": float(np.mean(ae)),
        "median_AE": float(np.median(ae)),
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "within_5_bpm": float(np.mean(ae <= 5)),
        "within_10_bpm": float(np.mean(ae <= 10)),
        "r": r,
        "mean_difference": mean_diff,
        "loa_low": mean_diff - 1.96 * sd_diff,
        "loa_high": mean_diff + 1.96 * sd_diff,
    }


def fmt(value: float, pct: bool = False, nd: int = 1) -> str:
    if value is None or not np.isfinite(value):
        return "-"
    return f"{value:.{nd}%}" if pct else f"{value:.{nd}f}"


def style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#bbbbbb")
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors=GREY, labelsize=9)
    ax.grid(color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_scatter(df: pd.DataFrame, ref_col: str, path: Path) -> None:
    valid = df[df["hr_bpm"].notna()]
    lo = float(min(valid[ref_col].min(), valid["hr_bpm"].min()) - 5)
    hi = float(max(valid[ref_col].max(), valid["hr_bpm"].max()) + 5)

    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    xs = np.array([lo, hi])
    ax.fill_between(xs, xs - 5, xs + 5, color="#eeeeee", lw=0, label="within ±5 bpm")
    ax.plot(xs, xs, color="#bbbbbb", lw=1)
    ax.scatter(valid[ref_col], valid["hr_bpm"], s=55, color=BLUE,
               edgecolor="white", linewidth=1.2)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Smartwatch / oximeter (bpm)", color=INK)
    ax.set_ylabel("Camera estimate (bpm)", color=INK)
    ax.set_title("Reference vs camera heart rate", color=INK, fontsize=12, loc="left")
    ax.legend(frameon=False, fontsize=8.5)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_bland_altman(df: pd.DataFrame, ref_col: str, path: Path, title: str = "All matched readings") -> None:
    valid = df[df["hr_bpm"].notna()]
    means = valid["reference_mean_bpm"].to_numpy()
    diffs = valid["reference_difference_bpm"].to_numpy()

    mean_diff = float(np.mean(diffs))
    sd_diff = float(np.std(diffs, ddof=1)) if len(diffs) >= 2 else 0.0
    low = mean_diff - 1.96 * sd_diff
    high = mean_diff + 1.96 * sd_diff

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.scatter(means, diffs, s=55, color=BLUE, edgecolor="white", linewidth=1)
    ax.axhline(mean_diff, color="#191919", lw=1.5, label=f"bias {mean_diff:+.1f} bpm")
    ax.axhline(low, color="#d14b47", lw=1.2, ls="--", label=f"lower LoA {low:+.1f}")
    ax.axhline(high, color="#d14b47", lw=1.2, ls="--", label=f"upper LoA {high:+.1f}")
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.set_xlabel("Mean of camera and reference (bpm)", color=INK)
    ax.set_ylabel("Camera minus reference (bpm)", color=INK)
    ax.set_title(title, color=INK, fontsize=12, loc="left")
    ax.legend(frameon=False, fontsize=8.5)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def markdown_table_row(label: str, s: dict) -> str:
    return (f"| {label} | {s['n']} | {fmt(s['MAE'])} | {fmt(s['median_AE'])} | "
            f"{fmt(s['RMSE'])} | {fmt(s['within_5_bpm'], pct=True, nd=0)} | "
            f"{fmt(s['within_10_bpm'], pct=True, nd=0)} | {fmt(s['r'], nd=2)} | "
            f"{fmt(s['mean_difference'])} | {fmt(s['loa_low'])} to {fmt(s['loa_high'])} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path, help="results.csv or a merged CSV")
    ap.add_argument("--ref", type=Path, help="CSV with file and reference heart rate")
    ap.add_argument("--ref-col", default="ref_hr", help="reference column name (default: ref_hr)")
    ap.add_argument("--group", nargs="*", default=["phone", "location", "skin_tone", "activity"],
                    help="metadata columns for subgroup analysis")
    ap.add_argument("--out", "-o", type=Path, default=Path("output/accuracy"))
    args = ap.parse_args()

    df = load_and_match(args.results, args.ref, args.ref_col)
    args.out.mkdir(parents=True, exist_ok=True)

    df.to_csv(args.out / "matched_rows.csv", index=False)
    plot_scatter(df, args.ref_col, args.out / "scatter.png")
    plot_bland_altman(df, args.ref_col, args.out / "bland_altman.png")

    overall = accuracy_stats(df, args.ref_col)
    lines = [
        "# Heart-rate accuracy analysis",
        "",
        f"Matched {len(df)} recordings to their reference readings.",
        "",
        "## Overall",
        "",
        "| readings | n | MAE (bpm) | median AE | RMSE | within ±5 bpm | within ±10 bpm | Pearson r | mean bias | 95% limits of agreement |",
        "|---|---|---|---|---|---|---|---|---|---|",
        markdown_table_row("All", overall),
        "",
        "*Bias is camera minus reference; Bland-Altman limits are bias ± 1.96 SD.*",
        "",
    ]

    for col in args.group:
        if col not in df:
            print(f"note: no column '{col}', skipped")
            continue

        lines += [f"## By {col}", "", "| group | n | MAE (bpm) | median AE | RMSE | within ±5 bpm | within ±10 bpm | Pearson r | mean bias | 95% limits of agreement |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for value, sub in df.groupby(col, dropna=False, sort=True):
            label = "missing" if pd.isna(value) else str(value)
            stats = accuracy_stats(sub, args.ref_col)
            lines.append(markdown_table_row(label, stats))

            safe = label.lower().replace(" ", "_").replace("/", "_")
            if len(sub) >= 2:
                filename = f"bland_altman_{col}_{safe}.png"
                plot_bland_altman(sub, args.ref_col, args.out / filename,
                                  title=f"Bland-Altman: {col} = {label}")
        lines.append("")

    lines += [
        "## Interpret with care",
        "",
        "- With fewer than about 30 recordings, MAE and correlation are noisy.",
        "- Pearson correlation does not measure agreement; use MAE and Bland-Altman bias/limits.",
        "- Report group differences only when the subgroup sample is large enough and collection is comparable.",
        "",
    ]

    (args.out / "accuracy_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:14]))
    print(f"\n-> {args.out}/accuracy_report.md, matched_rows.csv, scatter.png, bland_altman.png")


if __name__ == "__main__":
    main()
