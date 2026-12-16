#!/usr/bin/env python3
"""Does the quality gate actually help? Compare the error with and without it.

Needs a reference heart rate (smartwatch / oximeter) for each video. Give it
either one merged CSV that already has a reference column, or results.csv plus
a separate reference file.

  # CS3's merged file (pipeline columns + ref_hr + phone/location/skin_tone...)
  python tools/evaluate_gate.py output/merged.csv --group phone location skin_tone activity

  # results.csv + a small reference sheet with columns: file, ref_hr
  python tools/evaluate_gate.py output/results.csv --ref recordings_log.csv

  # degraded-video experiment: references only for the originals is fine,
  # P01_rest__dark.avi picks up the reference of P01_rest.*
  python tools/evaluate_gate.py output/degraded_results.csv --ref recordings_log.csv

Writes to --out (default output/gate_eval/):
  gate_report.md            the numbers, ready to paste into the one-pager
  gate_eval_rows.csv        every video with its verdict, reasons and error
  scatter.png               reference vs measured, accepted vs rejected
  error_vs_coverage.png     what happens as we reject more of the weakest-signal videos

Small-sample warning: with 10-40 videos, every number here is noisy. The
report prints a bootstrap 95% interval for the improvement - quote it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rppg.quality import assess, load_thresholds  # noqa: E402

BIG_ERROR = 10.0   # bpm: a reading this far off would mislead a screening
CLOSE = 5.0        # bpm: "close enough" (common rPPG benchmark threshold)
C_ACCEPT, C_REJECT, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"


# ---------------------------------------------------------------- loading ---
def _stem(name: str) -> str:
    return Path(str(name)).stem.split("__")[0]


def load(results: Path, ref: Path | None, ref_col: str) -> pd.DataFrame:
    df = pd.read_csv(results)
    if ref is not None:
        rf = pd.read_csv(ref)
        if "file" not in rf or ref_col not in rf:
            sys.exit(f"{ref} needs columns 'file' and '{ref_col}'")
        rf = rf.drop_duplicates("file")
        exact = dict(zip(rf["file"].astype(str), rf[ref_col]))
        by_stem = dict(zip(rf["file"].map(_stem), rf[ref_col]))
        df[ref_col] = [exact.get(str(f), by_stem.get(_stem(f), np.nan)) for f in df["file"]]
        extra = [c for c in rf.columns if c not in ("file", ref_col) and c not in df.columns]
        if extra:  # bring over log columns (phone, location, skin_tone ...) by stem
            meta = rf.assign(_s=rf["file"].map(_stem)).drop_duplicates("_s").set_index("_s")[extra]
            df = df.join(meta, on=df["file"].map(_stem).rename("_s"))
    if ref_col not in df:
        sys.exit(f"no '{ref_col}' column - pass --ref or --ref-col")
    df[ref_col] = pd.to_numeric(df[ref_col], errors="coerce")
    missing = df[ref_col].isna().sum()
    if missing:
        print(f"note: {missing} video(s) have no reference HR and are left out")
    return df[df[ref_col].notna()].reset_index(drop=True)


def apply_gate(df: pd.DataFrame, th: dict) -> pd.DataFrame:
    g = [assess(r, th) for r in df.to_dict("records")]
    df = df.copy()
    df["gate_verdict"] = [x["verdict"] for x in g]
    df["accepted"] = [x["show_hr"] for x in g]
    df["gate_reasons"] = [";".join(x["reasons"]) for x in g]
    df["hr_bpm"] = pd.to_numeric(df["hr_bpm"], errors="coerce")
    return df


# ---------------------------------------------------------------- metrics ---
def stats(err: pd.Series, meas=None, ref=None) -> dict:
    e = err.dropna().abs()
    out = {"n": int(len(e))}
    if len(e) == 0:
        return out | {"MAE": np.nan, "RMSE": np.nan, "within5": np.nan, "off10": np.nan, "r": np.nan}
    out |= {"MAE": e.mean(), "RMSE": float(np.sqrt((e ** 2).mean())),
            "within5": (e <= CLOSE).mean(), "off10": (e > BIG_ERROR).mean()}
    if meas is not None and len(e) >= 3 and np.std(meas) > 0 and np.std(ref) > 0:
        out["r"] = float(np.corrcoef(meas, ref)[0, 1])
    else:
        out["r"] = np.nan
    return out


def bootstrap_gain(err: np.ndarray, acc: np.ndarray, n_boot=5000, seed=0):
    """95% CI for (MAE of all readings) - (MAE of accepted readings)."""
    rng = np.random.default_rng(seed)
    gains = []
    n = len(err)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if acc[i].sum() == 0:
            continue
        gains.append(err[i].mean() - err[i][acc[i]].mean())
    if not gains:
        return np.nan, np.nan
    return tuple(np.percentile(gains, [2.5, 97.5]))


def coverage_curve(err: np.ndarray, score: np.ndarray, n_rand=2000, seed=0):
    """Reject the lowest-score videos one by one. Returns coverage, MAE kept,
    and the average MAE if the same number were rejected at random."""
    order = np.argsort(-score)        # best first
    n = len(err)
    cov, mae, rnd = [], [], []
    rng = np.random.default_rng(seed)
    for k in range(n, 0, -1):         # keep k best
        cov.append(k / n)
        mae.append(err[order[:k]].mean())
        rnd.append(np.mean([err[rng.choice(n, k, replace=False)].mean() for _ in range(200)]))
    return np.array(cov), np.array(mae), np.array(rnd)


def fmt(x, pct=False, nd=1):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    return f"{100 * x:.0f}%" if pct else f"{x:.{nd}f}"


def stats_row(label, s):
    return (f"| {label} | {s['n']} | {fmt(s['MAE'])} | {fmt(s['RMSE'])} | "
            f"{fmt(s['within5'], True)} | {fmt(s['off10'], True)} | {fmt(s.get('r'), nd=2)} |")


# ------------------------------------------------------------------ plots ---
def _style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(color="#eeeeee", lw=0.8)
    ax.set_axisbelow(True)


def plot_scatter(df, ref_col, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    lo = np.nanmin([df[ref_col].min(), df["hr_bpm"].min()]) - 5
    hi = np.nanmax([df[ref_col].max(), df["hr_bpm"].max()]) + 5
    xs = np.array([lo, hi])
    ax.fill_between(xs, xs - CLOSE, xs + CLOSE, color="#eeeeee", lw=0, label=f"within ±{CLOSE:.0f} bpm")
    ax.plot(xs, xs, color="#bbbbbb", lw=1)
    a, r = df[df.accepted], df[~df.accepted]
    ax.scatter(a[ref_col], a["hr_bpm"], s=60, color=C_ACCEPT, edgecolor="white", lw=1.5,
               label=f"accepted ({len(a)})", zorder=4)
    ax.scatter(r[ref_col], r["hr_bpm"], s=46, marker="X", color=C_REJECT, edgecolor="white", lw=1,
               label=f"rejected: 'please retake' ({len(r)})", zorder=3)
    ax.set_xlim(lo, hi), ax.set_ylim(lo, hi)
    ax.set_xlabel("Reference heart rate (bpm)", color=INK)
    ax.set_ylabel("Camera heart rate (bpm)", color=INK)
    ax.set_title("Readings the gate accepted vs rejected", color=INK, fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_coverage(cov, mae, rnd, gate_cov, gate_mae, path, score_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.plot(cov * 100, rnd, color="#9c9c9c", lw=2, ls="--", label="reject at random")
    ax.plot(cov * 100, mae, color=C_ACCEPT, lw=2, label=f"reject lowest {score_name} only")
    if np.isfinite(gate_mae):
        ax.scatter([gate_cov * 100], [gate_mae], s=80, color=C_REJECT, edgecolor="white", lw=2, zorder=4,
                   label=f"full gate (keeps {gate_cov:.0%}, MAE {gate_mae:.1f} bpm)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0, -0.16), ncol=3, labelcolor=INK)
    ax.invert_xaxis()
    ax.set_xlabel("Videos kept (%)", color=INK)
    ax.set_ylabel("Mean absolute error of kept videos (bpm)", color=INK)
    ax.set_title("Error of the videos we keep, as we reject more", color=INK, fontsize=11, loc="left")
    ax.set_ylim(bottom=0)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------- main ---
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path, help="results.csv / merged CSV")
    ap.add_argument("--ref", type=Path, help="CSV with columns file + reference HR")
    ap.add_argument("--ref-col", default="ref_hr")
    ap.add_argument("--group", nargs="*", default=[], help="columns to break results down by")
    ap.add_argument("--thresholds", type=Path)
    ap.add_argument("--out", type=Path, default=Path("output/gate_eval"))
    a = ap.parse_args()

    th = load_thresholds(a.thresholds)
    df = apply_gate(load(a.results, a.ref, a.ref_col), th)
    ok = df["hr_bpm"].notna()
    df["error"] = df["hr_bpm"] - df[a.ref_col]
    df["abs_error"] = df["error"].abs()
    a.out.mkdir(parents=True, exist_ok=True)

    measured = df[ok]
    acc = measured[measured.accepted]
    rej = measured[~measured.accepted]
    s_all = stats(measured.error, measured.hr_bpm, measured[a.ref_col])
    s_acc = stats(acc.error, acc.hr_bpm, acc[a.ref_col])
    s_rej = stats(rej.error, rej.hr_bpm, rej[a.ref_col])
    lo, hi = bootstrap_gain(measured.abs_error.to_numpy(), measured.accepted.to_numpy())

    L = ["# Quality gate evaluation", ""]
    L += [f"{len(df)} videos with a reference reading; {ok.sum()} produced a number; "
          f"{df.accepted.sum()} passed the gate ({df.accepted.mean():.0%}).", ""]
    if s_acc["n"]:
        L += ["**Headline.** Without the gate, "
              f"{fmt(s_all['off10'], True)} of readings were more than {BIG_ERROR:.0f} bpm off and "
              f"the mean error was {fmt(s_all['MAE'])} bpm. With the gate, the readings shown to the user "
              f"had a mean error of {fmt(s_acc['MAE'])} bpm and {fmt(s_acc['off10'], True)} were more than "
              f"{BIG_ERROR:.0f} bpm off. The gate asked for a retake on {len(df) - df.accepted.sum()} of {len(df)} videos.", ""]
        L += [f"Improvement in mean error: {fmt(s_all['MAE'] - s_acc['MAE'])} bpm "
              f"(bootstrap 95% interval {fmt(lo)} to {fmt(hi)} bpm). "
              + ("The interval is above zero, so the gate helps on this data." if lo > 0 else
                 "The interval includes zero: with this many videos we can't yet say the gate helps."), ""]
    L += ["## Error with and without the gate", "",
          "| readings | n | MAE (bpm) | RMSE | within ±5 bpm | off by >10 bpm | r |",
          "|---|---|---|---|---|---|---|",
          stats_row("all (no gate)", s_all), stats_row("accepted by gate", s_acc),
          stats_row("rejected by gate", s_rej), ""]

    # verdict breakdown
    L += ["## Verdicts", "", "| verdict | n | MAE of those readings |", "|---|---|---|"]
    for v in ("PASS", "RETAKE", "LOW_SIGNAL"):
        sub = measured[measured.gate_verdict == v]
        L.append(f"| {v} | {(df.gate_verdict == v).sum()} | {fmt(sub.abs_error.mean())} |")
    L.append("")

    # per check
    L += ["## Which checks fired, and were they right?", "",
          "A useful check fires on videos with high error. "
          "'MAE flagged' much higher than 'MAE not flagged' means the check is catching bad readings.", "",
          "| check | videos flagged | MAE flagged | MAE not flagged | flagged & error ≤5 bpm (false alarm) |",
          "|---|---|---|---|---|"]
    codes = sorted({c for r in df.gate_reasons for c in r.split(";") if c})
    for c in codes:
        f = measured.gate_reasons.str.split(";").apply(lambda xs: c in xs)
        L.append(f"| {c} | {int(f.sum())} | {fmt(measured[f].abs_error.mean())} | "
                 f"{fmt(measured[~f].abs_error.mean())} | {int((f & (measured.abs_error <= CLOSE)).sum())} |")
    L.append("")

    # degraded-video experiment (file names with __kind)
    kinds = df["file"].astype(str).map(lambda s: Path(s).stem.split("__")[1] if "__" in Path(s).stem else None)
    if kinds.notna().any():
        df["_kind"] = kinds
        L += ["## Controlled degradation experiment", "",
              "Same clips, damaged one way at a time (tools/degrade_video.py). "
              "'caught' = gate asked for a retake.", "",
              "| damage | videos | MAE (bpm) | readings off >5 bpm | caught by gate | of the bad ones, caught |",
              "|---|---|---|---|---|---|"]
        for k in ["control"] + sorted(set(kinds.dropna()) - {"control"}):
            sub = df[df._kind == k]
            if sub.empty:
                continue
            bad = sub.abs_error > CLOSE
            caught_bad = (~sub.accepted & bad).sum()
            L.append(f"| {k} | {len(sub)} | {fmt(sub.abs_error.mean())} | {int(bad.sum())} | "
                     f"{int((~sub.accepted).sum())} | {f'{caught_bad}/{int(bad.sum())}' if bad.any() else '-'} |")
        L.append("")

    # groups (phone, location, skin tone ...)
    for gcol in a.group:
        if gcol not in df:
            print(f"note: no column '{gcol}', skipped")
            continue
        L += [f"## By {gcol}", "",
              f"| {gcol} | videos | pass rate | MAE all | MAE accepted |", "|---|---|---|---|---|"]
        rates = {}
        for gval, sub in df.groupby(gcol, dropna=False):
            rates[gval] = sub.accepted.mean()
            L.append(f"| {gval} | {len(sub)} | {sub.accepted.mean():.0%} | {fmt(sub.abs_error.mean())} | "
                     f"{fmt(sub[sub.accepted].abs_error.mean())} |")
        if len(rates) > 1 and max(rates.values()) - min(rates.values()) > 0.2:
            L += ["", f"**Check this:** pass rate differs by more than 20 points across {gcol}. "
                  + ("For skin tone, look at which checks fired for the lower group "
                     "(see gate_eval_rows.csv) - the gate must not turn away people because of skin tone."
                     if "skin" in gcol.lower() or "fitz" in gcol.lower() else
                     "Look at which checks fired for the lower group in gate_eval_rows.csv.")]
        L.append("")

    # plots
    plot_scatter(measured, a.ref_col, a.out / "scatter.png")
    snr = pd.to_numeric(measured.get("snr_db"), errors="coerce").fillna(-99).to_numpy()
    if len(measured) >= 4:
        cov, mae, rnd = coverage_curve(measured.abs_error.to_numpy(), snr)
        plot_coverage(cov, mae, rnd, len(acc) / len(measured), s_acc.get("MAE", np.nan),
                      a.out / "error_vs_coverage.png", "SNR")

    L += ["## Thresholds used", "", "| threshold | value |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in th.items()]
    L += ["", f"_Small sample: {len(df)} videos. Treat these as an early check, not a final accuracy claim._"]

    (a.out / "gate_report.md").write_text("\n".join(L) + "\n")
    keep = [c for c in ["file", a.ref_col, "hr_bpm", "error", "gate_verdict", "gate_reasons", "snr_db",
                        "methods_agree", "hr_windows_agree", "scene_brightness", "brightness_mean",
                        "face_motion", "bg_flicker_pct", *a.group] if c in df]
    df[keep].to_csv(a.out / "gate_eval_rows.csv", index=False)
    print("\n".join(L[:8]))
    print(f"\n-> {a.out}/gate_report.md, scatter.png, error_vs_coverage.png, gate_eval_rows.csv")


if __name__ == "__main__":
    main()
