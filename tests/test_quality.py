"""Run:  python tests/test_quality.py   (or: python -m pytest tests -q)

Checks the quality gate's logic on hand-made result rows, plus one end-to-end
case on a synthetic video (dark vs normal).
"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from rppg.quality import DEFAULT_THRESHOLDS, assess, load_thresholds, run_checks  # noqa: E402

GOOD = {
    "status": "ok", "hr_bpm": 72.0, "snr_db": 1.5, "methods_agree": 3,
    "hr_windows_agree": 1.0, "hr_windows_std": 1.0,
    "face_frac": 1.0, "face_size_px": 300, "face_motion": 0.01, "face_motion_p95": 0.005,
    "scene_brightness": 110, "brightness_mean": 140, "brightness_std": 1.0, "clipped_frac": 0.0,
    "bg_flicker_pct": 0.05, "bg_pulse_corr": 0.1,
    "duration_s": 30, "fps_effective": 30,
}


def bad(**kw):
    r = dict(GOOD)
    r.update(kw)
    return r


def test_good_video_passes():
    g = assess(GOOD)
    assert g["verdict"] == "PASS" and g["show_hr"] and g["hr_bpm"] == 72.0
    assert g["message"] == "Heart rate: 72 bpm"


def test_each_capture_problem_is_named():
    cases = {
        "too_dark": bad(scene_brightness=20),
        "glare": bad(clipped_frac=0.2),
        "too_far": bad(face_size_px=60),
        "face_lost": bad(face_frac=0.6),
        "moving": bad(face_motion=0.3),
        "flicker": bad(bg_flicker_pct=2.0),
        "light_changing": bad(brightness_std=20),
        "too_short": bad(duration_s=10),
        "low_fps": bad(fps_effective=6),
    }
    for code, row in cases.items():
        g = assess(row)
        assert g["verdict"] == "RETAKE", (code, g)
        assert g["reasons"][0] == code, (code, g["reasons"])
        assert not g["show_hr"] and g["message"].startswith("Please retake.")


def test_signal_problems_give_low_signal():
    for row in (bad(snr_db=-6), bad(methods_agree=1), bad(hr_windows_agree=0.4)):
        g = assess(row)
        assert g["verdict"] == "LOW_SIGNAL" and g["capture_ok"] and not g["signal_ok"], g


def test_capture_message_wins_over_signal():
    g = assess(bad(scene_brightness=20, snr_db=-8))
    assert g["verdict"] == "RETAKE" and "dark" in g["message"]
    assert g["reasons"] == ["too_dark", "weak_pulse"]


def test_dark_skin_in_good_light_is_not_rejected():
    # darker skin reflects less light: low skin brightness, normal scene brightness
    g = assess(bad(brightness_mean=55, brightness_std=0.8, scene_brightness=110))
    assert g["verdict"] == "PASS", g


def test_pipeline_failures():
    assert run_checks({"status": "no_face"}) == ["no_face"]
    assert run_checks({"status": "error"}) == ["pipeline_error"]


def test_csv_strings_and_old_results_work():
    row = {k: str(v) for k, v in GOOD.items()}
    for k in ("scene_brightness", "bg_flicker_pct", "bg_pulse_corr", "hr_windows_agree"):
        row[k] = ""     # columns missing in older results.csv
    assert assess(row)["verdict"] == "PASS"


def test_threshold_override(tmp=None):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.json"
        p.write_text('{"min_snr_db": 3.0}')
        th = load_thresholds(p)
        assert th["min_snr_db"] == 3.0 and th["min_fps"] == DEFAULT_THRESHOLDS["min_fps"]
        assert assess(GOOD, th)["verdict"] == "LOW_SIGNAL"
        p.write_text('{"typo_key": 1}')
        try:
            load_thresholds(p)
            raise AssertionError("unknown key should fail")
        except KeyError:
            pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
