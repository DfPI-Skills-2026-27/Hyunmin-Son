"""
3+4단계: 내 변환 스크립트 — 밈 영상/이미지 → 움직임 드로잉 + 모션 데이터
- 사람 뼈대를 시간 순서대로 겹쳐 그림 (옅은 회색 = 처음, 진한 검정 = 끝)
- 양 손목이 지나간 길을 색 선으로 그림 (빨강 = 왼손, 파랑 = 오른손)
- 뼈대 좌표도 JSON 으로 저장 → 나중에 TouchDesigner 등에서 모션 데이터로 사용
결과: Downloads/gesture_drawings 폴더에 .png(드로잉) + .json(모션) 저장
중간에 꺼도 괜찮음: 다시 실행하면 안 만든 것만 이어서 만듦.
"""
import json
import shutil
import sys
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# ── 설정 ──
# 데이터셋 폴더: 기본 = 이 PC 의 Downloads. 다른 곳이면 환경변수 GESTURE_DATA 로 바꾸기
DATA_ROOT = Path(os.environ.get("GESTURE_DATA") or Path.home() / "Downloads")
SOURCES = {
    "pinterest": DATA_ROOT / "pinterest_gestures",
    "giphy": DATA_ROOT / "giphy_gestures" / "videos",
}
OUT_ROOT = DATA_ROOT / "gesture_drawings"
LABELS = Path(__file__).parent / "labels.json"   # analyze.py 결과 (사람 있는 파일만 처리)
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
VIDEO_EXT = {".mp4", ".webm", ".mov"}
FRAMES = 24                  # 영상 하나에서 몇 장을 겹쳐 그릴지
TMP = Path("C:/yolo_tmp")

# 뼈대 연결선 (점 번호 쌍): 얼굴, 팔, 몸통, 다리
EDGES = [(0, 1), (0, 2), (1, 3), (2, 4),
         (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
         (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16)]
WRISTS = {9: (60, 60, 220), 10: (220, 110, 40)}   # 색은 BGR: 왼손목 빨강, 오른손목 파랑


# ── 1. 프레임 꺼내기 ──
def pick(n):
    return np.linspace(0, n - 1, min(FRAMES, n)).astype(int)


def frames_from_image(path):
    img = Image.open(path)
    idxs = pick(img.n_frames) if getattr(img, "is_animated", False) else [0]
    frames = []
    for i in idxs:
        img.seek(int(i))
        frames.append(np.array(img.convert("RGB"))[:, :, ::-1].copy())   # RGB → BGR
    return frames


def open_video(path):
    cap = cv2.VideoCapture(str(path))
    if cap.isOpened():
        return cap
    TMP.mkdir(exist_ok=True)
    tmp = TMP / ("clip" + path.suffix.lower())
    shutil.copy(path, tmp)
    return cv2.VideoCapture(str(tmp))


def frames_from_video(path):
    cap = open_video(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    keep = set(pick(n).tolist()) if n > 0 else None
    frames, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if keep is None or i in keep:
            frames.append(f)
        i += 1
    cap.release()
    if keep is None and len(frames) > FRAMES:
        frames = [frames[j] for j in pick(len(frames))]
    return frames


# ── 2. 프레임마다 뼈대 찾기 (가장 큰 사람이 맨 앞) ──
def find_skeletons(model, frames):
    timeline = []
    for f in frames:
        r = model(f, conf=0.4, verbose=False)[0]
        people = []
        if r.keypoints is not None and len(r.keypoints):
            xy = r.keypoints.xy.cpu().numpy()
            cf = (r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None
                  else np.ones(xy.shape[:2]))
            area = (r.boxes.xywh[:, 2] * r.boxes.xywh[:, 3]).cpu().numpy()
            for p in np.argsort(-area):
                people.append([[round(float(x), 1), round(float(y), 1), round(float(c), 2)]
                               for (x, y), c in zip(xy[p], cf[p])])
        timeline.append(people)
    return timeline


# ── 3. 드로잉 그리기 ──
def ok(p):
    return p[2] > 0.5


def pt(p):
    return int(p[0]), int(p[1])


def draw(timeline, w, h):
    canvas = np.full((h, w, 3), 255, np.uint8)
    th = max(1, round(min(w, h) / 250))              # 그림 크기에 맞춘 선 굵기
    T = len(timeline)

    # 뼈대: 시간이 갈수록 진하게
    for t, people in enumerate(timeline):
        shade = int(210 - 190 * (t / max(T - 1, 1)))
        for kp in people:
            for a, b in EDGES:
                if ok(kp[a]) and ok(kp[b]):
                    cv2.line(canvas, pt(kp[a]), pt(kp[b]), (shade,) * 3, th, cv2.LINE_AA)

    # 손목 궤적: 메인 인물(가장 큰 사람)의 손목 점을 이어서
    for idx, color in WRISTS.items():
        path = [pt(people[0][idx]) if people and ok(people[0][idx]) else None
                for people in timeline]
        for a, b in zip(path, path[1:]):
            if a and b:
                cv2.line(canvas, a, b, color, th * 2, cv2.LINE_AA)
        for p in path:
            if p:
                cv2.circle(canvas, p, th * 2, color, -1, cv2.LINE_AA)
    return canvas


def save_png(img, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", img)[1].tofile(str(path))   # 한글 경로에서도 저장되게


# ── 4. 전체 돌리기 ──
def main():
    from ultralytics import YOLO
    model = None
    for name in ["yolo26n-pose.pt", "yolo11n-pose.pt"]:
        try:
            model = YOLO(name)
            break
        except Exception as e:
            print(f"{name} failed ({e})")
    if model is None:
        sys.exit("Could not load a pose model.")

    labels = json.loads(LABELS.read_text(encoding="utf-8")) if LABELS.exists() else None

    jobs = []
    for src_name, root in SOURCES.items():
        if not root.exists():
            continue
        for f in root.rglob("*"):
            if f.suffix.lower() not in IMAGE_EXT | VIDEO_EXT:
                continue
            if labels is not None and "person" not in labels.get(str(f), {}).get("objects", []):
                continue                                     # 사람 없는 밈은 건너뜀
            out = OUT_ROOT / src_name / f.relative_to(root).parent / (f.stem + ".png")
            if not out.exists():
                jobs.append((f, out))

    print(f"\n{len(jobs)} files to draw\n")
    made = 0
    for i, (f, out) in enumerate(jobs, 1):
        try:
            frames = frames_from_video(f) if f.suffix.lower() in VIDEO_EXT else frames_from_image(f)
            if not frames:
                print(f"[{i}/{len(jobs)}] {f.name}: no frames")
                continue
            timeline = find_skeletons(model, frames)
            if not any(timeline):
                print(f"[{i}/{len(jobs)}] {f.name}: no skeleton found")
                continue
            h, w = frames[0].shape[:2]
            save_png(draw(timeline, w, h), out)
            out.with_suffix(".json").write_text(json.dumps({
                "source": str(f), "width": w, "height": h,
                "keypoint_order": "COCO-17 [x, y, confidence]",
                "frames": timeline,
            }), encoding="utf-8")
            made += 1
            print(f"[{i}/{len(jobs)}] {f.name}: drawn")
        except Exception as e:
            print(f"[{i}/{len(jobs)}] {f.name}: skipped ({e})")

    print(f"\nDone! {made} drawings saved in {OUT_ROOT}")


if __name__ == "__main__":
    main()
