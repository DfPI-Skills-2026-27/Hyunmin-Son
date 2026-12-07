# Gesture Meme Archive — Hyunmin Son
DfPI Digital Skills 2026/27

Scraped gesture memes turned into tools for drawing and 3D sculpture.

- interface/ — live drawing interface (Streamlit + MediaPipe + Blender).
  See interface/README.md for setup and how to run.
  - `scraping/` — Collects gesture memes: Pinterest with Selenium and GIPHY through its official API (set `$env:GIPHY_API_KEY` first).
- `touchdesigner/` — Webcam gesture test: copy a meme's gesture and `gesture_live.py` shows that meme and sends it over OSC to a TouchDesigner collage built by `td_collage_setup.py` (the `.toe` project is not included).

Dataset: 497 images · 540 videos · 9 gestures
Dataset (OneDrive, UCL login required): [https://liveuclac.sharepoint.com/:f:/r/sites/DfPI2026-27/Shared%20Documents/Digital%20Skills%20-%20CODING/Hyunmin%20Son?d=waeabef1750a74d848867a54300328b80&csf=1&web=1&e=DzQYPS](https://liveuclac.sharepoint.com/:f:/r/sites/DfPI2026-27/Shared%20Documents/Digital%20Skills%20-%20CODING/Hyunmin%20Son?d=waeabef1750a74d848867a54300328b80&csf=1&web=1&e=AW787S)
