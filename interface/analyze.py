"""
2단계: AI(YOLO)로 밈 분석하기
- 무엇이 보이는지 (person, cat, dog ...)        -> objects 태그
- 사람 포즈 (hands up, hands together ...)        -> pose 태그
결과는 labels.json 에 저장되고, app.py 가 이걸 읽어서 검색에 씀.
중간에 꺼도 괜찮음: 다시 실행하면 이어서 분석함.
"""
import json
import shutil
import sys
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

# ── 내 데이터셋 폴더 (app.py 와 같은 경로) ──
# 데이터셋 폴더: 기본 = 이 PC 의 Downloads. 다른 곳이면 환경변수 GESTURE_DATA 로 바꾸기
DATA_ROOT = Path(os.environ.get("GESTURE_DATA") or Path.home() / "Downloads")
FOLDERS = [
    DATA_ROOT / "pinterest_gestures",
    DATA_ROOT / "giphy_gestures" / "videos",
]
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
VIDEO_EXT = {".mp4", ".webm", ".mov"}
FRAMES_PER_CLIP = 4          # 영상/GIF 하나에서 몇 장 뽑아 볼지
OUT = Path(__file__).parent / "labels.json"
TMP = Path("C:/yolo_tmp")    # 한글 경로 때문에 영상이 안 열릴 때 쓰는 임시 폴더


# ── 1. AI 모델 불러오기 (처음 한 번은 자동 다운로드) ──
def load_model(names):
    for name in names:
        try:
            print(f"Loading {name} ...")
            return YOLO(name)
        except Exception as e:
            print(f"  {name} failed, trying next ({e})")
    sys.exit("Could not load a YOLO model. Check your internet connection.")


detector = load_model(["yolo26n.pt", "yolo11n.pt"])        # 물체 찾기
poser = load_model(["yolo26n-pose.pt", "yolo11n-pose.pt"])  # 사람 뼈대 찾기


# ── 2. 파일에서 그림(프레임) 몇 장 꺼내기 ──
def pick(n):
    return np.linspace(0, n - 1, min(FRAMES_PER_CLIP, n)).astype(int)


def frames_from_image(path):
    img = Image.open(path)
    if getattr(img, "is_animated", False):          # 움짤(GIF 등)
        frames = []
        for i in pick(img.n_frames):
            img.seek(int(i))
            frames.append(img.convert("RGB").copy())
        return frames
    return [img.convert("RGB")]


def open_video(path):
    cap = cv2.VideoCapture(str(path))
    if cap.isOpened():
        return cap
    TMP.mkdir(exist_ok=True)                        # 한글 경로 문제 → 임시 복사
    tmp = TMP / ("clip" + path.suffix.lower())
    shutil.copy(path, tmp)
    return cv2.VideoCapture(str(tmp))


def frames_from_video(path):
    cap = open_video(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    if n > 0:
        for i in pick(n):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, f = cap.read()
            if ok:
                frames.append(f)
    cap.release()
    if not frames:                                  # 프레임 수를 모를 때: 다 읽고 고르기
        cap = open_video(path)
        everything = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            everything.append(f)
        cap.release()
        if everything:
            frames = [everything[i] for i in pick(len(everything))]
    return frames


# ── 3. 뼈대 점 위치로 포즈 이름 붙이기 ──
# 점 번호: 0 코, 5 왼어깨, 6 오른어깨, 9 왼손목, 10 오른손목
def pose_tags(all_xy, all_conf):
    tags = set()
    for xy, conf in zip(all_xy, all_conf):
        def p(i):
            return xy[i] if conf[i] > 0.5 else None

        nose, ls, rs, lw, rw = p(0), p(5), p(6), p(9), p(10)
        if ls is None or rs is None:
            continue
        sw = np.linalg.norm(ls - rs)                # 어깨 너비 = 기준 길이
        if sw < 1:
            continue
        wrists = [w for w in (lw, rw) if w is not None]
        head_y = nose[1] if nose is not None else min(ls[1], rs[1]) - sw * 0.5

        if any(w[1] < head_y for w in wrists):
            tags.add("hands up")
        if nose is not None and any(np.linalg.norm(w - nose) < sw * 0.7 for w in wrists):
            tags.add("hand near face")
        if lw is not None and rw is not None:
            d = np.linalg.norm(lw - rw)
            if d < sw * 0.5:
                tags.add("hands together")
            elif d > sw * 2.5:
                tags.add("arms open")
    return tags


# ── 4. 프레임들을 AI 에게 보여주고 태그 모으기 ──
def analyze(frames):
    objects, poses = set(), set()
    for f in frames:
        r = detector(f, conf=0.4, verbose=False)[0]
        seen = {r.names[int(c)] for c in r.boxes.cls}
        objects |= seen
        if "person" in seen:
            k = poser(f, conf=0.4, verbose=False)[0].keypoints
            if k is not None and len(k):
                xy = k.xy.cpu().numpy()
                conf = k.conf.cpu().numpy() if k.conf is not None else np.ones(xy.shape[:2])
                poses |= pose_tags(xy, conf)
    return sorted(objects), sorted(poses)


# ── 5. 전체 파일 돌리기 ──
def save(labels):
    OUT.write_text(json.dumps(labels, ensure_ascii=False, indent=1), encoding="utf-8")


labels = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
files = [
    f for root in FOLDERS if root.exists()
    for f in root.rglob("*") if f.suffix.lower() in IMAGE_EXT | VIDEO_EXT
]
todo = [f for f in files if str(f) not in labels]
print(f"\n{len(files)} files found, {len(todo)} to analyse\n")

for i, f in enumerate(todo, 1):
    try:
        frames = frames_from_video(f) if f.suffix.lower() in VIDEO_EXT else frames_from_image(f)
        objects, poses = analyze(frames)
        labels[str(f)] = {"objects": objects, "pose": poses}
        print(f"[{i}/{len(todo)}] {f.name}: {objects} {poses}")
    except Exception as e:
        print(f"[{i}/{len(todo)}] {f.name}: skipped ({e})")
    if i % 20 == 0:
        save(labels)

save(labels)
print(f"\nDone! Saved to {OUT}")
