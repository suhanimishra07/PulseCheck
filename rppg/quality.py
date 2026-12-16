"""Quality gate: "can we trust this reading?"

Takes the result dict from `process_video` (or one row of results.csv) and
decides whether the heart rate should be shown, or whether the user should
be asked to retake the video.

    from rppg import process_video
    from rppg.quality import assess
    r = process_video("clip.mov")
    g = assess(r)
    print(g["verdict"], g["message"])     # "PASS"  "Heart rate: 74 bpm"
                                          # "RETAKE" "It's too dark. ..."

Two layers of checks:

1. CAPTURE checks - was the video recorded well enough to even try?
   (face found, close enough, lighting, glare, flickering light, movement,
   length, fps)
   These have a clear fix the user can act on, so each has its own message.

2. SIGNAL checks - the video looked fine, but did a clear pulse come out?
   (SNR of the heart-rate peak, agreement between POS/CHROM/GREEN,
   stability of HR across 10 s windows)
   These catch problems the capture checks can't see (e.g. talking,
   fluorescent flicker aliasing into the heart-rate band).

Verdicts:
   PASS        - show the number
   RETAKE      - a capture check failed; tell the user what to fix
   LOW_SIGNAL  - capture was fine but the pulse was not clear; ask for a retake

Thresholds live in DEFAULT_THRESHOLDS below and can be overridden with a JSON
file (see `load_thresholds`). They were set BEFORE looking at our recordings,
from the pipeline's own behaviour and the rPPG literature, so that the test of
"does rejecting bad videos lower the error?" is honest. Only tune them on
data you are not also using to report the final result.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

# ---------------------------------------------------------------------------
# Thresholds. Every value has a reason; change them in a JSON file, not here.
# ---------------------------------------------------------------------------
DEFAULT_THRESHOLDS = {
    # --- capture ---
    "min_duration_s": 20.0,        # Welch spectrum uses 10 s segments; <20 s = too few to average
    "min_fps": 10.0,               # below ~10 fps the 0.7-3.5 Hz band gets too close to Nyquist
    "min_face_frac": 0.80,         # face usable in >=80% of frames, else gaps are interpolated guesses
    "min_face_size_px": 120,       # cheek ROI ~ 23% x 22% of face -> ~600 px per cheek at 120 px
    "min_scene_brightness": 45.0,  # whole-frame mean grey level (0-255). Measures the LIGHT, not the skin
    "min_skin_brightness": 25.0,   # absolute floor on skin luma, deliberately low (fairness, see below)
    "max_clipped_frac": 0.05,      # >5% of skin pixels blown out = glare / direct light
    "max_brightness_cv": 0.06,     # skin brightness std / mean; >6% = lighting changing or auto-exposure hunting
    "max_face_motion": 0.10,       # overall drift of face centre, in face widths
    "max_face_motion_p95": 0.04,   # sudden jumps: 95th pct per-frame movement, in face widths
    "max_bg_flicker_pct": 0.5,     # rhythm in the BACKGROUND in the 42-210 bpm band, % of its brightness.
                                   # The background has no pulse, so a rhythm there is the light (fluorescent beat)
    "max_bg_pulse_corr": 0.6,      # our "pulse" correlates with that background rhythm -> it is the light, not the heart
    # --- signal ---
    "min_snr_db": -3.0,            # power at the HR peak (+harmonic) vs rest of band. Deliberately lenient:
                                   # with 10 s Welch segments even a perfect pulse scores only ~0-3 dB here
    "min_methods_agree": 2,        # at least 2 of POS/CHROM/GREEN within 5 bpm (POS counts itself)
    "min_hr_windows_agree": 0.70,  # >=70% of 10 s windows within 5 bpm of the answer
    "max_hr_windows_std": 25.0,    # fallback only, if hr_windows_agree is missing (older results.csv)
}

# Fairness note on brightness: skin brightness depends on skin tone as well
# as on lighting, so a "skin too dark" rule would reject darker-skinned people
# in perfectly good light. We therefore judge darkness mainly by the WHOLE
# FRAME (`scene_brightness`) and keep only a very low floor on skin brightness
# for the case where the sensor really has nothing to work with. If
# `scene_brightness` is missing (older results.csv), we fall back to the skin
# floor only. evaluate_gate.py reports rejection rate by skin tone so we can
# check this actually holds.

# Order = priority. If several fail, the user sees the first message only
# (one clear instruction beats a list), but every reason is recorded.
CHECKS = [
    # code,           layer,     user message
    ("no_face",       "capture", "We couldn't find your face. Face the camera straight on, with your whole face in the frame."),
    ("too_dark",      "capture", "It's too dark. Move to a brighter spot or face a light source, then try again."),
    ("glare",         "capture", "There's too much glare on your face. Move away from direct light or a bright window behind the camera."),
    ("too_far",       "capture", "You're too far from the camera. Hold the phone closer so your face fills about a third of the screen."),
    ("face_lost",     "capture", "Your face went out of view during the recording. Keep your whole face in the frame until it finishes."),
    ("moving",        "capture", "You moved too much. Rest the phone on something, sit still and try not to talk."),
    ("flicker",       "capture", "The light is flickering (common with fluorescent tubes). Move to steadier light, such as daylight or a different lamp."),
    ("light_changing","capture", "The lighting kept changing. Avoid moving shadows and changing light, then try again."),
    ("too_short",     "capture", "The recording was too short. Hold still for at least 30 seconds."),
    ("low_fps",       "capture", "The camera recorded too few frames per second. Turn off power-saving mode and try again in better light."),
    ("weak_pulse",    "signal",  "We couldn't get a clear reading. Sit still, stay quiet and try again in steady light."),
    ("methods_disagree","signal","We couldn't get a clear reading. Sit still, stay quiet and try again in steady light."),
    ("unstable",      "signal",  "The reading kept changing during the recording. Sit still and try again."),
    ("pipeline_error","capture", "Something went wrong reading this video. Please record it again."),
]
_CHECK_INFO = {c[0]: (c[1], c[2]) for c in CHECKS}
_PRIORITY = {c[0]: i for i, c in enumerate(CHECKS)}


def load_thresholds(path: str | Path | None = None) -> dict:
    """Defaults, overridden by any keys in a JSON file."""
    th = dict(DEFAULT_THRESHOLDS)
    if path:
        with open(path) as fh:
            user = json.load(fh)
        unknown = set(user) - set(th)
        if unknown:
            raise KeyError(f"unknown threshold(s) in {path}: {sorted(unknown)}")
        th.update(user)
    return th


def _num(r: dict, key: str) -> float:
    """Read a number from a result dict or a CSV row ('' / missing -> nan)."""
    v = r.get(key, float("nan"))
    try:
        v = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return v


def _bad(x: float) -> bool:
    return not math.isfinite(x)


def run_checks(r: dict, th: dict | None = None) -> list[str]:
    """Return the list of failed check codes (empty list = all passed)."""
    th = th or DEFAULT_THRESHOLDS
    status = str(r.get("status", "ok"))
    fails: list[str] = []

    if status == "no_face":
        return ["no_face"]
    if status not in ("ok", ""):
        return ["pipeline_error"]

    # ---------------- capture ----------------
    face_frac = _num(r, "face_frac")
    if _bad(face_frac) or face_frac < 0.5:
        fails.append("no_face")
    elif face_frac < th["min_face_frac"]:
        fails.append("face_lost")

    scene = _num(r, "scene_brightness")
    skin = _num(r, "brightness_mean")
    if (not _bad(scene) and scene < th["min_scene_brightness"]) or \
       (not _bad(skin) and skin < th["min_skin_brightness"]):
        fails.append("too_dark")

    if _num(r, "clipped_frac") > th["max_clipped_frac"]:
        fails.append("glare")

    size = _num(r, "face_size_px")
    if not _bad(size) and 0 < size < th["min_face_size_px"]:
        fails.append("too_far")

    if _num(r, "face_motion") > th["max_face_motion"] or \
       _num(r, "face_motion_p95") > th["max_face_motion_p95"]:
        fails.append("moving")

    b_std = _num(r, "brightness_std")
    if not _bad(skin) and skin > 0 and b_std / skin > th["max_brightness_cv"]:
        fails.append("light_changing")

    if _num(r, "bg_flicker_pct") > th["max_bg_flicker_pct"] or \
       _num(r, "bg_pulse_corr") > th["max_bg_pulse_corr"]:
        fails.append("flicker")

    if _num(r, "duration_s") < th["min_duration_s"]:
        fails.append("too_short")
    if _num(r, "fps_effective") < th["min_fps"]:
        fails.append("low_fps")

    # ---------------- signal ----------------
    snr = _num(r, "snr_db")
    if _bad(snr) or snr < th["min_snr_db"]:
        fails.append("weak_pulse")
    agree = _num(r, "methods_agree")
    if not _bad(agree) and agree < th["min_methods_agree"]:
        fails.append("methods_disagree")
    w_agree = _num(r, "hr_windows_agree")
    if not _bad(w_agree):
        if w_agree < th["min_hr_windows_agree"]:
            fails.append("unstable")
    elif _num(r, "hr_windows_std") > th["max_hr_windows_std"]:
        fails.append("unstable")
    if _bad(_num(r, "hr_bpm")):
        fails.append("weak_pulse")

    return sorted(set(fails), key=_PRIORITY.get)


def assess(r: dict, th: dict | None = None) -> dict:
    """Full verdict for one video.

    Returns:
      verdict          PASS | RETAKE | LOW_SIGNAL
      show_hr          True only for PASS
      hr_bpm           the number to show (nan unless PASS)
      reasons          all failed check codes, most important first
      message          one sentence for the user
      capture_ok       all capture checks passed
      signal_ok        all signal checks passed
    """
    fails = run_checks(r, th)
    capture = [f for f in fails if _CHECK_INFO[f][0] == "capture"]
    signal = [f for f in fails if _CHECK_INFO[f][0] == "signal"]
    hr = _num(r, "hr_bpm")

    if not fails:
        verdict, msg = "PASS", f"Heart rate: {hr:.0f} bpm"
    elif capture:
        verdict, msg = "RETAKE", "Please retake. " + _CHECK_INFO[capture[0]][1]
    else:
        verdict, msg = "LOW_SIGNAL", "Please retake. " + _CHECK_INFO[signal[0]][1]

    return {
        "verdict": verdict,
        "show_hr": verdict == "PASS",
        "hr_bpm": hr if verdict == "PASS" else float("nan"),
        "reasons": fails,
        "message": msg,
        "capture_ok": not capture,
        "signal_ok": not signal,
    }


def describe_checks() -> list[dict]:
    """For docs / the README table."""
    return [{"code": c, "layer": l, "message": m} for c, l, m in CHECKS]
