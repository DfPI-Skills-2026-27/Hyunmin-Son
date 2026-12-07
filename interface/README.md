# Gesture Sculpture — interface

UCL Bartlett, Design for Performance and Interaction — Hyunmin Son.

Meme gesture images/videos → AI tags → skeleton "motion drawings" → a Streamlit app
where you draw with your hands in front of a webcam, while Blender builds a 3D
sculpture of the movement. Finished sculptures go into an archive and a map.

---

## 1. Setup

1. Python 3.13 (tested), then:
   ```powershell
   python -m pip install -r requirements.txt
   ```
2. **Blender 5.2** (for the live sculpture, re-renders and the map).
3. Optional: **Ollama** with `qwen3.5:4b` on `localhost:11434` (`motion_agent.py` picks
   mood / thickness / colour). The app runs without it.
4. AI models (`yolo26n.pt`, `yolo26n-pose.pt`, MediaPipe `*.task` / `*.tflite`) are not
   in the repo. They are downloaded automatically on first run.

## 2. Dataset

The meme dataset and the generated drawings are **not** in this repository.

- Download: **[Dataset (OneDrive, UCL login required)](https://liveuclac.sharepoint.com/:f:/r/sites/DfPI2026-27/Shared%20Documents/Digital%20Skills%20-%20CODING/Hyunmin%20Son?d=waeabef1750a74d848867a54300328b80&csf=1&web=1&e=JF4oAQ)**

By default the code looks for the data in your **Downloads** folder
(`Path.home() / "Downloads"`). To use another folder, set `GESTURE_DATA`:

```powershell
$env:GESTURE_DATA = "D:\gesture-data"
```

Expected layout inside that folder:

```
<GESTURE_DATA>/
├── pinterest_gestures/<gesture>/*.jpg        ← source memes (Pinterest)
├── giphy_gestures/videos/<gesture>/*.mp4     ← source memes (GIPHY)
└── gesture_drawings/                         ← made by make_drawings.py
    ├── giphy/<gesture>/<gesture>_<id>.png (+ .json motion data)
    ├── pinterest/<gesture>/...
    ├── sculptures/<YYYYmmdd_HHMMSS>/         ← saved by the app
    └── map/                                  ← made by build_map.py
```

**9 gestures:** clapping, eye_roll, facepalm, finger_heart, heart_hands, shrug,
thumbs_down, thumbs_up, wink. Drawings are 200 px tall (widths ~166–364 px).

`GESTURE_SCULPTURES` can point the archive at a different sculptures folder.

## 3. Run

1. Start Blender with the sculpture server (HTTP on `127.0.0.1:8800`):
   ```powershell
   & "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" --python blender_sculpture.py
   ```
2. Start the app (opens on `http://localhost:8501`):
   ```powershell
   python -m streamlit run app.py
   ```

Pages: **Drawing** (webcam + hand gestures → 2D drawing and Blender sculpture, styles
Tube / Grid / Scanline), **Archive** (saved sculptures, replay, re-render),
**Map** (all sculptures placed on one floor). Older modes are in the **Lab** menu.

## 4. Pipeline

| Step | File | What it does |
|---|---|---|
| 2 | `analyze.py` | YOLO detect + pose on source memes → `labels.json` (generated, not in the repo) |
| 3–4 | `make_drawings.py` | YOLO pose over time → PNG drawing + `.json` motion data per clip |
| 5 | `app.py` | Streamlit app "Gesture Sculpture" |

Helper modules:

| File | Role |
|---|---|
| `blender_link.py` | app → Blender (background thread) |
| `blender_sculpture.py` | runs inside Blender: live sculpture (Tube / Grid / Scanline), save, re-render |
| `build_map.py` | runs inside headless Blender: builds the map image and walk-through video |
| `sculpture_archive.py` | saving sculptures, replay videos, re-renders, map build |
| `archive_canvas.py` | archive page pan/zoom canvas (Streamlit component) |
| `hand_gestures.py` | MediaPipe hand gestures (clap, heart, thumbs up/down) |
| `strokes.py` | wrist stroke smoothing + 2D ink canvas |
| `scanlines.py` | body segmentation → scan lines for the Scanline style |
| `pose_match.py` | pose similarity + DTW against the meme motion data ("Meme Twin") |
| `motion_agent.py` | Ollama: mood / thickness / colour |
| `sound.py` | Do-Re-Mi synth from hand height |
| `test_send.py` | sends a fake skeleton to Blender to test the connection |

## 5. Testing without a webcam

```powershell
$env:GESTURE_CAMERA = "C:/path/to/test.mp4"   # loops a video instead of the webcam
$env:GESTURE_VOLUME = "0"                      # mutes the synth
```

## 6. TouchDesigner

The drawings are also used in TouchDesigner collages (Non-Commercial licence: every
TOP ≤ 1280 × 1280). The `.toe` project is not part of this folder.
