# Pulse Check: heart rate from a face video

The pipeline takes a phone video of someone's face and returns their heart rate in bpm. It also returns quality metrics, which the "can we trust this?" check uses.

## Setup (once)

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`opencv-python` is pinned to 4.10 for two reasons. OpenCV 5 removed the face detector we use, and some newer 4.x Mac wheels can't decode phone videos because they're built without FFmpeg.

## Run

```bash
# one video
python measure_hr.py videos/clip01.mov

# a whole folder (subfolders included) -> CSV + one diagnostic plot per video
python measure_hr.py videos/ -o output/results.csv --plots output/plots
```

Options:

| flag | use |
|---|---|
| `--plots DIR` | saves raw signal, pulse wave and spectrum per video (good for the demo) |
| `--rotation 90` | force a rotation if auto-detect picks the wrong one (default `auto`) |
| `--max-seconds 30` | analyse only the first N seconds |
| `--roi full` | use the whole frame, only for the synthetic test videos |

## How it works

1. **Read frames with their real timestamps.** Cheap Android phones often record at a variable frame rate (e.g. 15 to 30 fps), so we never assume evenly spaced frames. `fps_effective` and `frame_interval_jitter_ms` show what the phone actually did.
2. **Fix rotation.** Portrait phone videos are stored sideways. We use the phone's rotation flag, and if the face still isn't found we try all four orientations.
3. **Find the face** (OpenCV Haar detector, every 3rd frame, smoothed). Then take the **forehead and both cheeks**.
4. **Average the skin colour** in those regions for each frame. Glare/clipped pixels and very deep shadow are excluded.
5. **Resample to 30 Hz** and skip the first second, while auto-exposure settles.
6. **Extract the pulse** with three methods: **POS** (main), CHROM and GREEN. Then band-pass filter to 42–210 bpm.
7. **Heart rate = the peak of the spectrum.** We also compute SNR and a 10 s sliding-window HR.

## Output columns (`results.csv`)

| column | meaning |
|---|---|
| `file` | video file name. **CS3 joins on this** with the recording log |
| `status` | `ok`, `no_face` or `error` (see `error` column) |
| `hr_bpm` | **the answer** (POS method) |
| `hr_pos`, `hr_chrom`, `hr_green` | HR from each method, for comparing methods |
| `methods_agree` | how many of the 3 methods are within 5 bpm of `hr_bpm` (3 = all agree) |
| `snr_db` | how clearly the heart-rate peak stands out. Higher = more trustworthy |
| `hr_windows_std` | spread of HR across 10 s windows. Large = unstable reading |
| `face_frac` | fraction of frames with a usable face region |
| `face_detect_rate` | fraction of detection attempts that found a face |
| `face_motion` | how much the face drifted, in face-widths (std of centre) |
| `face_motion_p95` | sudden jumps: 95th percentile per-frame movement, in face-widths |
| `face_size_px` | face width in pixels (small = too far from camera) |
| `brightness_mean`, `brightness_std` | skin brightness 0–255, and how much it flickered |
| `clipped_frac` | fraction of skin pixels blown out by glare |
| `skin_valid_frac` | fraction of ROI pixels kept after shadow/glare filtering |
| `fps_reported`, `fps_effective`, `frame_interval_jitter_ms` | phone frame rate as claimed vs actual |
| `duration_s`, `n_frames`, `width`, `height`, `rotation`, `codec` | video facts |

**For CS2 (quality gate):** these are ready-made gate inputs: `brightness_mean`, `brightness_std`, `clipped_frac`, `face_frac`, `face_motion`, `face_motion_p95`, `face_size_px`, `snr_db`, `methods_agree` and `hr_windows_std`. You can also call it from Python:

```python
from rppg import process_video
r = process_video("clip.mov")          # dict with every column above
```

## Recording tips (for the field lead)

- **30 seconds or longer** per clip. Keep the person still, face filling about a third of the frame, front camera or back camera on a stand.
- Don't use beauty filters, portrait mode or HDR video if the phone lets you turn them off.
- Note the exact start time so the smartwatch/oximeter reading matches the clip.
- File names: something like `P03_budgetphone_hawker_rest.mov` makes analysis easier. The log is still the source of truth.

## Testing

```bash
python tests/test_pipeline.py
```

The tests use synthetic signals and videos with a known heart rate at 15, 24 and 30 fps, plus variable frame rate and lost-face gaps. They all recover the true HR to within 2–3 bpm. They prove the signal processing is correct, **not** that it works on real faces. Only the real recordings vs the oximeter can show that.

To make your own synthetic clip:
```bash
python tools/make_test_video.py output/test.mp4 --bpm 80 --fps 15
python measure_hr.py output/test.mp4 --roi full
```

## Fairness note

The shadow filter is deliberately permissive (`LUMA_MIN = 15` in `rppg/face.py`), so it doesn't throw away darker skin. We avoid the common YCrCb "skin colour" mask because its fixed ranges were tuned mostly on lighter skin. Check `skin_valid_frac` by Fitzpatrick type in the analysis. If it drops for darker skin in dim places, that is a finding worth reporting.

## Known limitations

- Haar face detection needs a roughly frontal face. Strongly turned heads give `no_face`.
- Movement, talking and flickering fluorescent lights all add noise. That's expected, and it is what the quality gate is for.
- MediaPipe (more precise face landmarks) is not used. It has no build for Python 3.13 yet.
