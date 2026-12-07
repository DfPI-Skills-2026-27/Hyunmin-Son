import base64
import functools
import hashlib
import html
import json
import os
import random
import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from blender_link import BlenderLink   # Live Drawing → Blender 3D 조각 (blender_link.py)
from motion_agent import MotionAgent, motion_summary   # Ollama AI 가 조각 모양 고르기
import pose_match as pm                # Meme Mirror: 포즈 닮은 정도 재기 (pose_match.py)
import sound                           # Perform: 손 높이로 도레미 소리 (sound.py)
import hand_gestures as hg             # 손 제스처 = 그리기 도구 (MediaPipe, hand_gestures.py)
import strokes                         # 손목 점 다듬기: 튀는 점 끊기 등 (strokes.py)
import sculpture_archive as archive    # 👍 완성 → 아카이브 저장 (sculpture_archive.py)
import scanlines                       # Scanline Body: 몸 실루엣 → 가로줄 (scanlines.py)
import archive_canvas as acanvas        # Archive: 어두운 끌기/확대 캔버스 (archive_canvas.py)

# ── 1. 내 데이터셋 폴더 경로: 기본 = 이 PC 의 Downloads. 다른 곳이면 환경변수 GESTURE_DATA 로 바꾸기 ──
DATA_ROOT = Path(os.environ.get("GESTURE_DATA") or Path.home() / "Downloads")
FOLDERS = [
    DATA_ROOT / "pinterest_gestures",
    DATA_ROOT / "giphy_gestures" / "videos",
    DATA_ROOT / "gesture_drawings",   # make_drawings.py 결과
]
DRAWINGS = FOLDERS[2]
LABELS_FILE = Path(__file__).parent / "labels.json"     # analyze.py 가 만든 AI 태그

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
VIDEO_EXT = {".mp4", ".webm", ".mov"}


# ── 2. 데이터 불러오기 ──
@st.cache_data
def load_dataset():
    items = []
    for root in FOLDERS:
        if not root.exists():
            continue
        for f in root.rglob("*"):
            ext = f.suffix.lower()
            if root == DRAWINGS:
                if ext == ".png":
                    kind = "drawing"
                elif ext in VIDEO_EXT:
                    kind = "video"           # Save film 으로 만든 필름 (film 폴더)
                else:
                    continue                 # .json 모션 파일은 화면에 안 보여줌
            elif ext in IMAGE_EXT:
                kind = "image"
            elif ext in VIDEO_EXT:
                kind = "video"
            else:
                continue
            rel = f.relative_to(root)
            words = [root.name] + list(rel.parent.parts) + [f.stem]
            if kind == "drawing":
                words += ["drawing", "skeleton", "motion"]
            tags = " ".join(words).lower().replace("_", " ").replace("-", " ")
            items.append({"path": str(f), "kind": kind, "tags": tags,
                          "folder": rel.parent.as_posix()})
    return items


@st.cache_data
def load_labels(mtime):
    if not LABELS_FILE.exists():
        return {}
    return json.loads(LABELS_FILE.read_text(encoding="utf-8"))


def show_meme(d):
    if d["kind"] in ("image", "drawing"):
        st.image(d["path"])
    else:
        st.video(d["path"], autoplay=True, loop=True, muted=True)


# ════════════════════════════════════════════
#  모드 A: Archive — 키워드 검색
# ════════════════════════════════════════════
def archive_page(data, labels):
    st.caption(f"Total {len(data)} files · AI-analysed {len(labels)}")
    query = st.text_input("Search", placeholder="e.g. wink, cat, hands up")
    kinds = st.multiselect("Type", ["image", "video", "drawing"],
                           default=["image", "video", "drawing"])
    limit = st.slider("Max results", 6, 60, 24, step=6)

    words = query.lower().split()
    results = []
    for d in data:
        ai = labels.get(d["path"], {})
        ai_tags = ai.get("objects", []) + ai.get("pose", [])
        searchable = d["tags"] + " " + " ".join(ai_tags)
        if d["kind"] in kinds and all(w in searchable for w in words):
            results.append((d, ai_tags))
    st.write(f"**{len(results)}** results")

    cols = st.columns(4)
    for i, (d, ai_tags) in enumerate(results[:limit]):
        with cols[i % 4]:
            show_meme(d)
            caption = d["folder"]
            if ai_tags:
                caption += " · " + ", ".join(ai_tags)
            st.caption(caption)


# ════════════════════════════════════════════
#  모드 B: Pose Game — 웹캠 포즈 → 밈
# ════════════════════════════════════════════
# 우선순위 순서 (위에 있을수록 먼저 인식)
GESTURES = ["wink", "hands up", "hands together", "hand near face", "arms open"]
EMOJI = {"wink": "😉", "hands up": "🙌", "hands together": "👏",
         "hand near face": "🤔", "arms open": "🤗"}
HOLD_FRAMES = 5        # 같은 포즈가 몇 프레임 연속이면 인정할지
MIN_SHOW_SEC = 2.5     # 밈 하나를 최소 몇 초 보여줄지


@st.cache_resource
def load_pose_model():
    from ultralytics import YOLO
    for name in ["yolo26n-pose.pt", "yolo11n-pose.pt"]:
        try:
            return YOLO(name)
        except Exception:
            continue
    return None


FACE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/1/face_landmarker.task")
FACE_MODEL_FILE = Path(__file__).parent / "face_landmarker.task"


@st.cache_resource
def load_face_model():
    """MediaPipe 얼굴 모델 (눈 감김 정도를 0~1 숫자로 알려줌). 처음 한 번 자동 다운로드."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    if not FACE_MODEL_FILE.exists():
        urllib.request.urlretrieve(FACE_MODEL_URL, FACE_MODEL_FILE)
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=FACE_MODEL_FILE.read_bytes()),
        output_face_blendshapes=True,
        num_faces=1,
        running_mode=vision.RunningMode.IMAGE,
    )
    return mp, vision.FaceLandmarker.create_from_options(options)


def pose_tags(all_xy, all_conf):
    """analyze.py 와 같은 규칙: 뼈대 점 위치로 포즈 이름 붙이기"""
    tags = set()
    for xy, conf in zip(all_xy, all_conf):
        def p(i):
            return xy[i] if conf[i] > 0.5 else None
        nose, ls, rs, lw, rw = p(0), p(5), p(6), p(9), p(10)
        if ls is None or rs is None:
            continue
        sw = np.linalg.norm(ls - rs)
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


def is_wink(rgb, mp, face_model):
    """한쪽 눈은 감기고(0.5 이상) 다른 쪽은 떠 있으면(0.3 미만) 윙크로 봄"""
    result = face_model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.face_blendshapes:
        return False
    s = {c.category_name: c.score for c in result.face_blendshapes[0]}
    left, right = s.get("eyeBlinkLeft", 0), s.get("eyeBlinkRight", 0)
    return max(left, right) > 0.5 and min(left, right) < 0.3


def memes_for(gesture, data, labels):
    """포즈에 맞는 밈 후보: 윙크는 폴더 이름, 나머지는 AI 포즈 태그로 찾기"""
    media = [d for d in data if d["kind"] in ("image", "video")]
    if gesture == "wink":
        found = [d for d in media if "wink" in d["tags"]]
    else:
        found = [d for d in media if gesture in labels.get(d["path"], {}).get("pose", [])]
    if not found:                                              # 없으면 이름으로라도
        found = [d for d in media if gesture in d["tags"]]
    return found


class LoopingVideo:
    """테스트용 가짜 웹캠: 영상 파일을 끝나면 처음부터 계속 반복 재생"""
    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        self.frame_sec = 1 / (self.cap.get(cv2.CAP_PROP_FPS) or 25)   # 원래 영상 속도대로 재생
        self.next_at = time.time()

    def isOpened(self):
        return self.cap.isOpened()

    def read(self):
        # 진짜 웹캠처럼 '시간' 에 맞춰 다음 프레임 (빨리 돌면 기다리고, 늦으면 기다리지 않음)
        wait = self.next_at - time.time()
        if wait > 0:
            time.sleep(wait)
        self.next_at = max(self.next_at, time.time() - self.frame_sec) + self.frame_sec
        ok, frame = self.cap.read()
        if not ok:                                             # 끝까지 갔으면 처음으로
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        return ok, frame

    def release(self):
        self.cap.release()


CAM_WARMUP_SEC = 3.0          # 카메라를 연 뒤 첫 화면을 기다리는 시간 (방금 닫은 카메라를 다시 열면 잠깐 빈 화면이 옴)


def open_camera():
    """
    웹캠 열기 (톱니 패널의 Camera 번호). 화면을 바꿔 다시 그릴 때 방금 닫은 카메라를 바로 다시 열면
    Windows(DirectShow) 가 처음 몇 장을 못 주는 경우가 있어서 → 첫 화면이 올 때까지 기다리고, 안 오면 2번 더 시도
    """
    test_video = os.environ.get("GESTURE_CAMERA")              # 테스트할 때만: 웹캠 대신 영상 파일
    if test_video:
        return LoopingVideo(test_video)
    idx = int(st.session_state.get("cam_index", 0))
    for attempt in range(3):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            until = time.time() + CAM_WARMUP_SEC
            while time.time() < until:
                ok, _ = cap.read()
                if ok:
                    return cap
                time.sleep(0.05)
        cap.release()
        time.sleep(0.5)
    st.error(f"Camera {idx} is not sending pictures. Close other apps using the camera (TouchDesigner, Zoom, OBS) "
             "or pick another camera number in the ⚙ panel.")
    return None


def game_page(data, labels):
    st.write("Strike a pose in front of your webcam: "
             + " · ".join(f"{EMOJI[g]} {g}" for g in GESTURES))
    run = st.toggle("Camera on")
    left, right = st.columns(2)
    cam_box = left.empty()
    status_box = left.empty()
    meme_box = right.empty()
    caption_box = right.empty()

    if not run:
        cam_box.info("Turn on the camera to start.")
        return

    model = load_pose_model()
    if model is None:
        st.error("Could not load the YOLO pose model.")
        return
    try:
        mp, face_model = load_face_model()
    except Exception as e:
        mp, face_model = None, None
        st.warning(f"Wink detection is off (face model not loaded: {e})")

    cap = open_camera()
    if cap is None:
        return

    history = deque(maxlen=HOLD_FRAMES)
    current, shown_at = None, 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                status_box.warning("Camera frame not received.")
                break
            frame = cv2.flip(frame, 1)                         # 거울처럼 보이게

            # 1) 포즈 + 윙크 인식
            r = model(frame, imgsz=320, conf=0.5, verbose=False)[0]
            found = set()
            k = r.keypoints
            if k is not None and len(k):
                xy = k.xy.cpu().numpy()
                conf = k.conf.cpu().numpy() if k.conf is not None else np.ones(xy.shape[:2])
                found |= pose_tags(xy, conf)
            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if face_model is not None and is_wink(rgb, mp, face_model):
                found.add("wink")
            gesture = next((g for g in GESTURES if g in found), None)
            history.append(gesture)

            # 2) 카메라 화면 (뼈대 그려서)
            view = r.plot(boxes=False)
            cam_box.image(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
            status_box.markdown(
                f"### {EMOJI[gesture]} {gesture}" if gesture else "### …")

            # 3) 같은 포즈가 몇 프레임 유지되면 밈 띄우기
            stable = (len(history) == HOLD_FRAMES and history[0] is not None
                      and all(h == history[0] for h in history))
            if stable and history[0] != current and time.time() - shown_at > MIN_SHOW_SEC:
                current, shown_at = history[0], time.time()
                pool = memes_for(current, data, labels)
                if pool:
                    meme = random.choice(pool)
                    with meme_box.container():
                        show_meme(meme)
                    caption_box.caption(f"{EMOJI[current]} {current} · {meme['folder']}")
                else:
                    meme_box.info(f"No memes found for '{current}'")
    finally:
        cap.release()                                          # 끌 때 카메라 반납


# ════════════════════════════════════════════
#  모드 C: Live Drawing — 내 움직임이 실시간 드로잉으로
#  (make_drawings.py 와 같은 스타일: 뼈대 선 + 손목 궤적)
# ════════════════════════════════════════════
EDGES = [(0, 1), (0, 2), (1, 3), (2, 4),
         (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
         (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16)]
WRIST_COLORS = {9: (60, 60, 220), 10: (220, 110, 40)}   # BGR: 왼손목 빨강, 오른손목 파랑
SEND_EVERY = 3     # 몇 프레임마다 뼈대를 Blender 로 보낼지
SUMMARY_SEC = 5.0  # AI 에게 최근 몇 초 동안의 움직임을 요약해서 보여줄지


@st.cache_resource
def get_blender_link():
    """Blender 연결은 앱 전체에서 하나만 (화면이 새로고침돼도 계속 유지)"""
    return BlenderLink()


@st.cache_resource
def get_agent():
    """AI 에이전트도 앱 전체에서 하나만"""
    return MotionAgent()


def show_agent(agent, box):
    """AI 의 최신 결정: 분위기, 굵기, 색 견본, 짧은 이유"""
    d = agent.decision
    if d is None:
        box.caption(f"🤖 AI form agent: {agent.status}")
        return
    swatch = "".join(f"<span style='color:{d[k]}'>■</span>" for k in ("left_color", "right_color"))
    status = "" if agent.status == "ok" else f" · <i>{html.escape(agent.status)}</i>"
    box.markdown(
        f"🤖 **{d['mood']}** · tube {d['thickness']:.2f} · {swatch}{status}<br>"
        f"<small>{html.escape(d['reason'])}</small>",                 # AI 글은 그대로 안 믿고 escape
        unsafe_allow_html=True)


def show_blender(link, img_box, status_box):
    """Blender 스냅샷 + 연결 상태 표시"""
    if link.snapshot:
        img_box.image(link.snapshot, caption="Blender motion sculpture (time ↑)")
    if link.online is None:
        status_box.caption("… connecting to Blender")
    elif link.online:
        status_box.caption("🟢 Blender connected")
    else:
        status_box.caption("⚪ Blender not connected: open Blender with blender_sculpture.py")
        return
    f = link.film
    if f is None:
        return
    name = Path(f.get("path", "")).name
    if f["state"] in ("queued", "rendering"):
        status_box.caption(f"🎬 Making film… frame {f.get('frame', 0)} / {f.get('frames', 0) or '?'} "
                           "(the sculpture pauses until it's done)")
    elif f["state"] == "done":
        if not getattr(link, "film_archived", False):          # 처음 끝났을 때 한 번만 Archive 새로고침
            link.film_archived = True
            load_dataset.clear()
        status_box.caption(f"🎬 Film saved: {name} (search 'film' in Archive)")
    elif f["state"] == "error":
        status_box.caption(f"⚠️ Film failed: {f.get('error', '')}")


def blender_state(link):
    """Blender 칸을 다시 그려야 하는지 판단용: 새 사진 / 연결 / 필름 진행이 바뀌면 다시"""
    f = link.film or {}
    return link.snapshot_no, link.online, f.get("state"), f.get("frame")


def start_film(link, canvas):
    """'Save film': 지금 2D 드로잉 + 저장 위치를 Blender 로 → 15초 필름 (gesture_drawings/film)"""
    out = DRAWINGS / "film" / f"film_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    link.film_archived = False
    link.request_film(np.clip(canvas, 0, 255).astype(np.uint8), out)
    return out


@st.fragment(run_every=2)
def blender_panel(link, agent):
    """카메라가 꺼져 있을 때도 2초마다 이 부분만 새로고침 (나머지 화면은 그대로)"""
    show_blender(link, st.empty(), st.empty())
    if agent is not None:
        show_agent(agent, st.empty())


def to_rgb(img):
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)


def main_person(r):
    """화면에서 가장 크게 보이는 사람의 뼈대 점"""
    k = r.keypoints
    if k is None or not len(k):
        return None
    xy = k.xy.cpu().numpy()
    conf = k.conf.cpu().numpy() if k.conf is not None else np.ones(xy.shape[:2])
    area = (r.boxes.xywh[:, 2] * r.boxes.xywh[:, 3]).cpu().numpy()
    i = int(np.argmax(area))
    return xy[i], conf[i]


def save_live_drawing(canvas):
    """그린 걸 gesture_drawings/live 폴더에 저장 → Archive 에서 'live' 로 검색됨"""
    out = DRAWINGS / "live" / f"live_{time.strftime('%Y%m%d_%H%M%S')}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    img = np.clip(canvas, 0, 255).astype(np.uint8)
    cv2.imencode(".png", img)[1].tofile(str(out))                       # 한글 경로 OK
    load_dataset.clear()                                                # 목록 새로고침
    return out


# ── 먹 붓 느낌 (Step 3): 미색 종이 위에 먹 / 붉은 먹 / 쪽빛 ──
PAPER = (226, 237, 244)                                        # 미색 한지 (BGR)
INK = np.array([32, 28, 28], np.float32)                       # 먹색
BRUSH_INK = {9: np.array([48, 58, 178], np.float32),           # 붉은 먹 (예전 빨강 자리)
             10: np.array([118, 72, 38], np.float32)}          # 쪽빛 (예전 파랑 자리)
WASH = 0.22                                                    # 뼈대 먹물이 한 번에 얼마나 진하게 (겹치면 진해짐)
BRUSH = 0.75                                                   # 손목 붓 자국 진하기


@st.cache_data(max_entries=4)
def paper_texture(h, w):
    """종이 결: 미색 바탕 + 은은한 얼룩 + 가로 섬유결 (크기마다 한 번만 만들어 둠)"""
    rng = np.random.default_rng(7)
    blotch = cv2.resize(rng.normal(0, 1, (h // 6 + 2, w // 6 + 2)).astype(np.float32), (w, h),
                        interpolation=cv2.INTER_CUBIC)         # 부드러운 얼룩
    fibre = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigmaX=4, sigmaY=0.7)
    paper = np.empty((h, w, 3), np.float32)
    paper[:] = PAPER
    paper += (3.0 * blotch + 9.0 * fibre)[..., None]           # 가로로 긴 섬유결
    return paper


def ink(canvas, mask, color, strength, pts, pad):
    """
    mask(0~1) 모양대로 종이에 먹을 스미게: 이미 칠한 곳 위에 또 칠하면 더 진해짐
    pts 주변(pad 여유)만 계산 → 화면 전체를 매번 계산하지 않아서 빠름
    """
    h, w = mask.shape
    pts = np.asarray(pts)
    x0, y0 = np.clip(pts.min(0).astype(int) - pad, 0, [w, h])
    x1, y1 = np.clip(pts.max(0).astype(int) + pad + 1, 0, [w, h])
    if x1 <= x0 or y1 <= y0:
        return
    a = (cv2.GaussianBlur(mask[y0:y1, x0:x1], (3, 3), 0) * strength)[..., None]   # 가장자리가 살짝 번지게
    region = canvas[y0:y1, x0:x1]
    region *= 1 - a
    region += color * a


def get_canvas(key, prev_key, h, w, fade):
    """드로잉 종이 가져오기 (없거나 크기가 다르면 새 종이). 오래된 먹은 fade 만큼 종이색으로 바램"""
    paper = paper_texture(h, w)
    canvas = st.session_state.get(key)
    if canvas is None or canvas.shape[:2] != (h, w):
        canvas = paper.copy()                                  # 새 미색 종이
        st.session_state[prev_key] = {}
    if fade > 0:
        canvas = canvas * (1 - fade) + paper * fade            # 오래된 먹은 점점 종이로 바램
    return canvas


def draw_on_canvas(canvas, person, prev, frame_no, color=None, size=1.0):
    """
    뼈대(옅은 먹물 선) + 손목 궤적(붓 자국)을 종이에 그리기 → 이번 손목 위치를 돌려줌 (다음에 이어 그리게)
    붓: 천천히 움직이면 굵게, 빨리 움직이면 가늘게 (붓을 '휙' 그은 것처럼), 붓털 자국도 남김
    """
    new_prev = {}
    if person is None:
        return new_prev
    xy, conf = person
    h, w = canvas.shape[:2]
    if frame_no % 2 == 0:                                      # 뼈대는 2프레임마다 한 번
        mask = np.zeros((h, w), np.float32)
        used = []
        for a, b in EDGES:
            if conf[a] > 0.5 and conf[b] > 0.5:
                cv2.line(mask, (int(xy[a][0]), int(xy[a][1])),
                         (int(xy[b][0]), int(xy[b][1])), 1.0, 2, cv2.LINE_AA)
                used += [xy[a], xy[b]]
        if used:
            ink(canvas, mask, INK, WASH, used, 4)
    # color / size: 손 제스처 도구 화면에서 고른 색(두 손 같은 색)과 굵기 배율. 안 주면 예전처럼 붉은 먹/쪽빛
    brushes = BRUSH_INK if color is None else {i: np.array(color, np.float32) for i in BRUSH_INK}
    for idx, color in brushes.items():                         # 손목 궤적: 붓 자국
        if conf[idx] < 0.5:
            continue
        p = (int(xy[idx][0]), int(xy[idx][1]))
        if idx in prev:
            q = prev[idx]
            d = float(np.hypot(p[0] - q[0], p[1] - q[1]))
            th = int(np.clip((17 - d * 0.3) * size, max(2, 3 * size), 15 * size))   # 느리면 굵게, 빠르면 가늘게
            mask = np.zeros((h, w), np.float32)
            cv2.line(mask, q, p, 0.85, th, cv2.LINE_AA)        # 붓 몸통
            cv2.circle(mask, p, max(th // 2, 1), 0.85, -1, cv2.LINE_AA)
            if d > 1:                                          # 붓털 자국: 몸통 안쪽에 진한 가는 줄 몇 개
                nx, ny = -(p[1] - q[1]) / d, (p[0] - q[0]) / d
                for off in (-0.35, 0.05, 0.3):
                    o = (int(nx * th * off), int(ny * th * off))
                    cv2.line(mask, (q[0] + o[0], q[1] + o[1]), (p[0] + o[0], p[1] + o[1]), 1.0, 1, cv2.LINE_AA)
            ink(canvas, mask, color, BRUSH, [q, p], th + 4)
        new_prev[idx] = p
    return new_prev


FOSSIL_HOLD_SEC = 0.5  # 제스처를 이만큼 유지하면 Blender 에 화석 하나


class GestureHold:
    """
    제스처 화석 도우미 (Live Drawing / Perform 공용)
    - 매 프레임 지금 제스처를 알아봄 (Pose Game 과 같은 규칙 + 윙크)
    - 같은 제스처가 FOSSIL_HOLD_SEC 초 이어지면 한 번만 '발사' → 다른 제스처로 바뀌거나 풀어야 다시
    """
    def __init__(self):
        try:
            self.face = load_face_model()          # 윙크용 MediaPipe (이 PC 에서는 Windows 보안이 막을 수 있음)
        except Exception:
            self.face = None
        self.current, self.since, self.fired = None, 0.0, False

    def update(self, person, frame):
        """매 프레임 부름 → 화석을 남길 제스처 이름 (없으면 None)"""
        tags = set()
        if person is not None:
            xy, conf = person
            tags = pose_tags([xy], [conf])
            if self.face is not None:
                rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if is_wink(rgb, *self.face):
                    tags.add("wink")
        g = next((x for x in GESTURES if x in tags), None)    # 여러 개면 GESTURES 순서가 먼저
        now = time.time()
        if g != self.current:
            self.current, self.since, self.fired = g, now, False
            return None
        if g is not None and not self.fired and now - self.since >= FOSSIL_HOLD_SEC:
            self.fired = True
            return g
        return None


class AgentFeed:
    """
    AI 에이전트 도우미 (Live Drawing / Perform 공용)
    - add(): 매 프레임 내 뼈대를 기록
    - step(): 1초마다 최근 움직임 요약을 AI 에게 넘기고, 새 결정이 나오면 Blender 와 화면에 전달
    """
    def __init__(self, agent):
        self.agent = agent
        self.history = deque()           # 최근 SUMMARY_SEC 초 동안의 뼈대 기록
        self.last_summary = 0.0
        self.sent_no = agent.decision_no if agent else 0   # Blender 로 보낸 마지막 결정 번호
        self.shown = None                # 화면에 보여준 마지막 (결정 번호, 상태)

    def add(self, person):
        if self.agent is not None and person is not None:
            xy, conf = person
            self.history.append((time.time(), xy, conf, pose_tags([xy], [conf])))

    def step(self, link, box):
        agent = self.agent
        if agent is None:
            return
        now = time.time()
        while self.history and self.history[0][0] < now - SUMMARY_SEC:
            self.history.popleft()                             # 오래된 기록 버리기
        if now - self.last_summary > 1:                        # AI 는 따로 5초마다 생각함
            self.last_summary = now
            agent.update_summary(motion_summary(list(self.history)))
        if agent.decision_no != self.sent_no and link is not None:
            self.sent_no = agent.decision_no
            link.send_style(agent.decision)                    # 새 결정 → Blender 에 적용
        if (agent.decision_no, agent.status) != self.shown:
            self.shown = (agent.decision_no, agent.status)
            show_agent(agent, box)


def drawing_page():
    st.write("Move in front of your webcam and your body leaves an ink drawing. "
             "Ink wash = skeleton (older = fainter), vermilion and indigo brush = your two wrists.")
    c1, c2, c3 = st.columns([2, 1, 1])
    run = c1.toggle("Camera on", key="draw_cam")
    trail = c1.slider("Trail length", 0, 100, 80, help="100 = lines never fade")
    to_blender = c1.toggle("Blender 3D view", value=True, key="blender_on",
                           help="Sends your skeleton to Blender (blender_sculpture.py)")
    use_agent = c1.toggle("AI form agent (Ollama)", value=True, key="agent_on", disabled=not to_blender,
                          help="Local AI (qwen3.5:4b) reads your movement and picks the sculpture's mood, "
                               "tube thickness and colour every few seconds")
    link = get_blender_link() if to_blender else None
    agent = get_agent() if (to_blender and use_agent) else None
    if c2.button("Clear"):
        st.session_state.pop("canvas", None)
        st.session_state.pop("prev_wrists", None)
        if link is not None:
            link.clear()                                   # Blender 조각도 같이 지우기
    if c3.button("Save to dataset") and "canvas" in st.session_state:
        saved = save_live_drawing(st.session_state.canvas)
        st.success(f"Saved {saved.name} — search 'live' in Archive")
    if c3.button("Save film", disabled=link is None, help="15-second fly-up film of the Blender sculpture, "
                 "opening with this drawing. Takes about 1–2 minutes; saved to Archive ('film')")             and "canvas" in st.session_state:
        st.toast(f"🎬 Making {start_film(link, st.session_state.canvas).name}…")

    left, right = st.columns(2)
    cam_box, draw_box = left.empty(), right.empty()
    blender_slot = right.empty()        # 2D 드로잉 아래에 Blender + AI (자리 하나: Perform 과 같은 이유)
    panel = blender_slot.container()
    blender_box, blender_status, agent_box = panel.empty(), panel.empty(), panel.empty()
    if "canvas" in st.session_state:
        draw_box.image(to_rgb(st.session_state.canvas))
    if not run:
        cam_box.info("Turn on the camera to start drawing.")
        if link is not None:
            with blender_slot.container():
                blender_panel(link, agent)
        return

    model = load_pose_model()
    if model is None:
        st.error("Could not load the YOLO pose model.")
        return
    cap = open_camera()
    if cap is None:
        return

    fade = (100 - trail) / 1000          # 매 프레임 흰색으로 얼마나 덮을지 (0 = 안 지워짐)
    frame_no = 0
    shown = None                         # 마지막으로 화면에 보여준 Blender 상태 (None = 아직 안 보여줌)
    feed = AgentFeed(agent)
    hold = GestureHold() if link is not None else None   # 제스처 0.5초 유지 → Blender 화석
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                st.warning("Camera frame not received.")
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            canvas = get_canvas("canvas", "prev_wrists", h, w, fade)
            r = model(frame, imgsz=320, conf=0.5, verbose=False)[0]
            person = main_person(r)
            new_prev = draw_on_canvas(canvas, person, st.session_state.get("prev_wrists", {}), frame_no)
            if person is not None and link is not None and frame_no % SEND_EVERY == 0:
                link.send_pose(*person, w, h)                  # Blender 로 보내기 (기다리지 않음)
            fossil = hold.update(person, frame) if hold is not None else None
            if fossil is not None:
                img, meme = twin_image_now(person)              # 그 순간 가장 닮은 밈 사진
                link.send_gesture(fossil, *person, w, h, img, meme)   # 모양 + 밈 사진 판
                st.toast(f"🦴 Fossil: {fossil}")
            feed.add(person)
            feed.step(link, agent_box)

            st.session_state.canvas = canvas
            st.session_state.prev_wrists = new_prev
            cam_box.image(to_rgb(r.plot(boxes=False)))
            draw_box.image(to_rgb(canvas))
            # Blender 사진은 새로 받았을 때만 다시 그림 (약 2초마다)
            if link is not None and blender_state(link) != shown:
                shown = blender_state(link)
                show_blender(link, blender_box, blender_status)
            frame_no += 1
    finally:
        cap.release()


# ════════════════════════════════════════════
#  모드 D: Meme Mirror — 밈 포즈 따라 하기 / 내 몸으로 밈 찾기
#  (포즈 비교는 pose_match.py: 어깨 기준 정규화 + 상반신 점 비교)
# ════════════════════════════════════════════
UNLOCK_PCT = 75        # 이 % 이상을
UNLOCK_SEC = 2.0       # 이 초 동안 유지하면 Unlocked!
LOCK_PCT = 60          # 이 % 넘으면 유령이 '가장 닮은 밈 프레임' 에 멈춰서 미세 조정 도와줌
GHOST_FPS = 8          # 유령 뼈대가 밈 동작을 재생하는 빠르기
UPPER_EDGES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10)]   # 상반신 연결선: 어깨, 왼팔, 오른팔
LEFT_RED, RIGHT_BLUE = (60, 60, 220), (220, 110, 40)     # BGR (드로잉과 같은 색)


@st.cache_resource
def get_meme_library():
    """밈 모션 JSON 전부 불러와서 정규화 (앱 켤 때 한 번만, 약 0.2초)"""
    return pm.load_library()


def copy_candidates(library):
    """따라 하기 좋은 밈: 어느 프레임에서든 팔 점(팔꿈치/손목) 3개 이상 보이는 것"""
    return [m for m in library if m["vis"][:, [7, 8, 9, 10]].sum(1).max() >= 3]


def draw_upper(img, pts, vis, th, torso, left=None, right=None):
    """상반신 뼈대 그리기. pts = 화면 픽셀 좌표 (17x2). 왼팔/오른팔 색을 따로 줄 수 있음"""
    colors = {(5, 6): torso, (5, 7): left or torso, (7, 9): left or torso,
              (6, 8): right or torso, (8, 10): right or torso}
    p = [(int(x), int(y)) for x, y in pts]
    for a, b in UPPER_EDGES:
        if vis[a] and vis[b]:
            cv2.line(img, p[a], p[b], colors[(a, b)], th, cv2.LINE_AA)
    if vis[0] and vis[5] and vis[6]:                          # 머리: 코 + 목에서 코까지 선
        neck = (pts[5] + pts[6]) / 2
        r = max(int(np.linalg.norm(pts[5] - pts[6]) * 0.22), 3)
        cv2.line(img, (int(neck[0]), int(neck[1])), p[0], torso, th, cv2.LINE_AA)
        cv2.circle(img, p[0], r, torso, th, cv2.LINE_AA)


def body_anchor(user_kp, w, h):
    """유령을 어디에 얼마나 크게 그릴지: 내 어깨 가운데/너비. 내가 안 보이면 화면 가운데"""
    xy, conf = user_kp
    if conf[5] > 0.5 and conf[6] > 0.5:
        sw = float(np.linalg.norm(xy[5] - xy[6]))
        if sw > 10:
            return (xy[5] + xy[6]) / 2, sw
    return np.array([w / 2, h * 0.45]), w * 0.22


def save_duet(meme, meme_k, user_frames):
    """
    듀엣 드로잉 저장: 밈 뼈대(회색, 오래된 프레임일수록 옅게) + 내 뼈대(빨강/파랑)를 겹쳐서
    gesture_drawings/duet 에 저장 → Archive 에서 'duet' 이나 밈 이름으로 검색됨
    """
    W, H = 640, 480
    canvas = np.full((H, W, 3), 255, np.uint8)
    centre, width = np.array([W / 2, H * 0.42]), 150.0
    T = len(meme["pts"])
    for t in range(T):                                         # 밈 동작 전체: 옅은 회색
        shade = int(225 - 75 * t / max(T - 1, 1))
        draw_upper(canvas, pm.denormalise(meme["pts"][t], centre, width), meme["vis"][t],
                   1, (shade,) * 3)
    draw_upper(canvas, pm.denormalise(meme["pts"][meme_k], centre, width),   # 맞춘 순간: 진한 회색
               meme["vis"][meme_k], 4, (110, 110, 110))
    for i, (pts, vis) in enumerate(user_frames):               # 내가 버틴 2초 동안의 뼈대
        last = i == len(user_frames) - 1
        draw_upper(canvas, pm.denormalise(pts, centre, width), vis, 3 if last else 1,
                   (40, 40, 40), LEFT_RED, RIGHT_BLUE)
    out = DRAWINGS / "duet" / f"duet_{meme['name']}_{time.strftime('%Y%m%d_%H%M%S')}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", canvas)[1].tofile(str(out))           # 한글 경로 OK
    load_dataset.clear()                                       # Archive 목록 새로고침
    return out


def pick_meme(pool):
    """다음 밈 고르기 (방금 한 것과 다른 걸로)"""
    last = st.session_state.get("mirror_meme")
    choices = [m for m in pool if m["json"] != last] or pool
    st.session_state.mirror_meme = random.choice(choices)["json"]


def copy_meme_page(library):
    pool_all = copy_candidates(library)
    gestures = sorted({m["gesture"] for m in pool_all})
    c1, c2, c3 = st.columns([2, 2, 1])
    run = c1.toggle("Camera on", key="mirror_cam")
    gesture = c2.selectbox("Gesture", ["any"] + gestures, key="mirror_gesture")
    pool = [m for m in pool_all if gesture in ("any", m["gesture"])]
    by_json = {m["json"]: m for m in pool}
    unlock_pct = c1.slider("Unlock at %", 50, 95, UNLOCK_PCT, step=5, key="mirror_threshold",
                           help="Lower = easier. Tune this while testing with your webcam")
    if c3.button("Next meme") or st.session_state.get("mirror_meme") not in by_json:
        pick_meme(pool)
    meme = by_json[st.session_state.mirror_meme]

    if "mirror_unlocked" in st.session_state:                  # 방금 성공한 것 보여주기
        saved = st.session_state.pop("mirror_unlocked")
        st.success(f"🔓 Unlocked! Duet drawing saved: {Path(saved).name} (search 'duet' in Archive)")
        st.image(saved, width=320)

    left, right = st.columns(2)
    cam_box = left.empty()
    with right:
        st.caption(f"Copy this meme · {meme['site']} / {meme['gesture']} / {meme['name']}")
        src = Path(meme["source"])
        if src.suffix.lower() in VIDEO_EXT:
            st.video(str(src), autoplay=True, loop=True, muted=True)
        else:
            st.image(str(src))
    bar_box, hold_box = right.empty(), right.empty()

    if not run:
        cam_box.info(f"Turn on the camera, then match the meme's pose. Stay above {unlock_pct}% "
                     f"for {UNLOCK_SEC:.0f} seconds to unlock. The grey ghost shows the meme's "
                     "upper body on top of yours.")
        return
    model = load_pose_model()
    if model is None:
        st.error("Could not load the YOLO pose model.")
        return
    cap = open_camera()
    if cap is None:
        return

    score, above_since, hold = 0.0, None, []
    T = len(meme["pts"])
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                st.warning("Camera frame not received.")
                break
            frame = cv2.flip(frame, 1)                         # 거울처럼
            h, w = frame.shape[:2]
            r = model(frame, imgsz=320, conf=0.5, verbose=False)[0]
            person = main_person(r)

            # 1) 닮은 정도: 지금 내 포즈 vs 밈의 모든 프레임 중 가장 닮은 것
            user = None
            if person is not None:
                xy, conf = person
                user = pm.normalise(np.column_stack([xy, conf]))
            raw, best_k = pm.pose_similarity(user, meme["pts"], meme["vis"])
            score = 0.6 * score + 0.4 * raw                    # 숫자가 덜 튀게 부드럽게

            # 2) 유령 뼈대: 평소엔 밈 동작 재생, 가까워지면 가장 닮은 프레임에 멈춤
            k = best_k if score >= LOCK_PCT else int(time.time() * GHOST_FPS) % T
            anchor = body_anchor(person, w, h) if person is not None else body_anchor(
                (np.zeros((17, 2)), np.zeros(17)), w, h)
            ghost = frame.copy()
            ghost_color = (120, 220, 120) if score >= unlock_pct else (230, 230, 230)
            draw_upper(ghost, pm.denormalise(meme["pts"][k], *anchor), meme["vis"][k], 10, ghost_color)
            view = cv2.addWeighted(ghost, 0.55, frame, 0.45, 0)   # 반투명 유령
            if person is not None:
                draw_upper(view, xy, conf > 0.5, 3, (255, 255, 255), LEFT_RED, RIGHT_BLUE)
            cam_box.image(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))

            # 3) 75% 이상을 2초 버티면 Unlocked!
            now = time.time()
            if score >= unlock_pct and user is not None:
                above_since = above_since or now
                hold.append(user)
            else:
                above_since, hold = None, []
            held = now - above_since if above_since else 0.0
            bar_box.progress(int(score), text=f"Similarity {score:.0f}%")
            hold_box.markdown(f"**Hold it… {held:.1f} / {UNLOCK_SEC:.0f}s**" if above_since
                              else f"Get above {unlock_pct}% and hold for {UNLOCK_SEC:.0f}s")
            if held >= UNLOCK_SEC:
                st.session_state.mirror_unlocked = str(save_duet(meme, best_k, hold))
                pick_meme(pool)                                # 다음 밈
                st.rerun()                                     # 화면 새로 그리기 (카메라는 finally 에서 반납)
    finally:
        cap.release()


def meme_mirror_page():
    library = get_meme_library()
    st.write(f"Mirror the memes with your body · {len(library)} meme motions loaded")
    sub = st.radio("Mode", ["Copy the Meme", "Body Search"], horizontal=True,
                   label_visibility="collapsed", key="mirror_sub")
    if sub == "Copy the Meme":
        copy_meme_page(library)
    else:
        st.info("Body Search is coming in the next step.")


# ════════════════════════════════════════════
#  모드 P: Perform — 전부 한 화면에 (메인 페이지)
#  ┌ 웹캠 + 뼈대 ┬ Live Drawing 종이 ┐
#  └ Meme Twin   ┴ Blender 조각 + AI ┘
# ════════════════════════════════════════════
TWIN_SEC = 1.0         # Meme Twin 을 몇 초마다 다시 찾을지
TMP_DIR = Path("C:/yolo_tmp")   # OpenCV 가 한글 경로 영상을 못 열 때 복사해 두는 곳 (다른 스크립트와 같음)


@st.cache_data(max_entries=200)
def meme_frame(source, frame_i):
    """
    밈의 '그 순간' 사진 한 장 (RGB). frame_i = 모션 JSON 의 몇 번째 프레임인지
    make_drawings.py 는 영상에서 24장을 고르게 뽑았으니, 같은 계산으로 원래 프레임 번호를 찾음
    """
    path = Path(source)
    if path.suffix.lower() not in VIDEO_EXT:                   # 사진 밈 (pinterest)
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    else:
        TMP_DIR.mkdir(exist_ok=True)
        name = hashlib.md5(source.encode("utf-8")).hexdigest()[:12]   # 같은 밈 = 항상 같은 이름
        tmp = TMP_DIR / f"twin_{name}{path.suffix.lower()}"
        if not tmp.exists():
            tmp.write_bytes(path.read_bytes())                 # 한글 경로 피하기
        cap = cv2.VideoCapture(str(tmp))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        picks = np.linspace(0, n - 1, min(24, n)).astype(int) if n > 0 else []
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(picks[frame_i]) if frame_i < len(picks) else frame_i)
        ok, img = cap.read()
        cap.release()
        if not ok:
            return None
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


@st.cache_resource
def get_twin_index():
    """모든 밈 프레임을 한 배열로 (Live Drawing 에서 화석 순간에 Meme Twin 을 바로 찾으려고)"""
    return pm.build_index(get_meme_library())


def twin_image_now(person, picker=None):
    """
    밈 화석용 사진: 지금 내 포즈의 Meme Twin 프레임 (RGB) + 밈 이름
    - Perform: 화면에 보이는 Meme Twin 그대로 (picker)
    - Live Drawing: Meme Twin 칸이 없으니 이 순간 가장 닮은 밈을 한 번 찾음
    """
    if picker is not None and picker.meme is not None:
        m, k, mirrored = picker.meme, picker.frame, picker.mirrored
    else:
        user = pm.normalise(np.column_stack(person)) if person is not None else None
        if user is None:
            return None, ""
        scores, frames, mirrors = pm.twin_scores(user, get_twin_index())
        i = int(np.argmax(scores))
        if scores[i] < pm.TwinPicker.MIN_SCORE:                # 별로 안 닮았으면 사진 없이
            return None, ""
        m, k, mirrored = get_meme_library()[i], int(frames[i]), bool(mirrors[i])
    img = meme_frame(m["source"], m["frame_idx"][k])
    if img is not None and mirrored:
        img = cv2.flip(img, 1)                                 # 화면에서처럼 거울 포즈면 뒤집어서
    return img, m["name"]


def show_twin(picker, img_box, info_box):
    """Meme Twin 칸: 가장 닮은 밈의 그 순간 + 닮은 정도 %"""
    m = picker.meme
    if m is None:
        img_box.caption("Strike a pose… looking for your meme twin")
        return
    img = meme_frame(m["source"], m["frame_idx"][picker.frame])
    if img is not None:
        if picker.mirrored:
            img = cv2.flip(img, 1)                             # 거울 포즈로 닮았으면 밈도 뒤집어서
        img_box.image(img)
    with info_box.container():
        st.progress(int(picker.score), text=f"Twin similarity {picker.score:.0f}%")
        st.caption(f"{m['gesture']} · {m['site']} / {m['name']}" + (" · mirrored" if picker.mirrored else ""))


@st.cache_resource
def get_synth():
    """스피커 연결은 앱 전체에서 하나만. 스피커가 없으면 None (소리 없이 계속)"""
    try:
        return sound.Synth()
    except Exception as e:
        print("[sound] 스피커를 못 열었음:", e)
        return None


def perform_page():
    c1, c2, c3, c4 = st.columns([1, 1, 1.4, 1])
    run = c1.toggle("Camera on", key="perf_cam")
    sound_on = c1.toggle("Do-Re-Mi sound", value=True, key="perf_sound",
                         help="Right hand height = do re mi … (melody), left hand = bass an octave lower, "
                              "hands together = drum. A note plays when a hand enters a new line.")
    to_blender = c2.toggle("Blender", value=True, key="perf_blender",
                           help="Sends your skeleton to Blender (blender_sculpture.py)")
    use_agent = c2.toggle("AI mood (Qwen)", value=True, key="perf_agent", disabled=not to_blender,
                          help="Local AI picks the sculpture's mood, tube thickness and colour")
    trail = c3.slider("Trail length", 0, 100, 80, key="perf_trail", help="100 = lines never fade")
    link = get_blender_link() if to_blender else None
    agent = get_agent() if (to_blender and use_agent) else None
    if c4.button("Clear"):
        st.session_state.pop("perf_canvas", None)
        st.session_state.pop("perf_prev", None)
        if link is not None:
            link.clear()                                       # Blender 조각도 같이 지우기
    if c4.button("Save drawing") and "perf_canvas" in st.session_state:
        saved = save_live_drawing(st.session_state.perf_canvas)
        st.toast(f"Saved {saved.name} (search 'live' in Archive)")
    if c4.button("Save film", disabled=link is None, help="15-second fly-up film of the Blender sculpture, "
                 "opening with this drawing. Takes about 1–2 minutes; saved to Archive ('film')")             and "perf_canvas" in st.session_state:
        st.toast(f"🎬 Making {start_film(link, st.session_state.perf_canvas).name}…")

    # 2 x 2 칸 만들기
    top_l, top_r = st.columns(2)
    bot_l, bot_r = st.columns(2)
    top_l.markdown("**You**")
    cam_box = top_l.empty()
    top_r.markdown("**Drawing**")
    draw_box = top_r.empty()
    bot_l.markdown("**Meme Twin**")
    twin_panel = bot_l.empty().container()
    twin_img, twin_info = twin_panel.empty(), twin_panel.empty()
    bot_r.markdown("**Sculpture**")
    # Blender 칸은 '자리 하나' 에 담음: 카메라 꺼짐(자동 새로고침 조각) ↔ 켜짐(직접 갱신) 이 같은 자리를
    # 덮어써야 옛날 사진이 화면에 남지 않음 (Streamlit 은 계속 도는 루프 중엔 옛 요소를 안 지움)
    blender_slot = bot_r.empty()
    panel = blender_slot.container()
    blender_box, blender_status, agent_box = panel.empty(), panel.empty(), panel.empty()

    twin_img.caption("Turn on the camera: the meme whose pose is closest to yours appears here.")
    if "perf_canvas" in st.session_state:
        draw_box.image(to_rgb(st.session_state.perf_canvas))
    if link is None:
        blender_status.caption("Blender is off")
    if not run:
        cam_box.info("Turn on the camera to start performing.")
        if link is not None:
            with blender_slot.container():
                blender_panel(link, agent)                     # 카메라 꺼져 있어도 2초마다 새로고침
        return

    model = load_pose_model()
    if model is None:
        st.error("Could not load the YOLO pose model.")
        return
    cap = open_camera()
    if cap is None:
        return

    fade = (100 - trail) / 1000
    frame_no, shown = 0, None
    feed = AgentFeed(agent)
    hold = GestureHold() if link is not None else None   # 제스처 0.5초 유지 → Blender 화석
    picker = pm.TwinPicker(get_meme_library())   # Meme Twin 고르는 도우미 (깜빡임 방지 규칙 포함)
    last_twin, twin_shown = 0.0, None
    show_twin(picker, twin_img, twin_info)
    doremi = sound.DoReMi()                      # 손 높이 → 음 칸 (새 칸에 들어갈 때만 소리)
    synth = get_synth() if sound_on else None
    if sound_on and synth is None:
        st.warning("No speaker found: Do-Re-Mi will draw notes but stay silent.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                st.warning("Camera frame not received.")
                break
            frame = cv2.flip(frame, 1)                         # 거울처럼
            h, w = frame.shape[:2]

            # 1) 뼈대 찾기
            r = model(frame, imgsz=320, conf=0.5, verbose=False)[0]
            person = main_person(r)

            # 2) 드로잉 종이에 그리기 (Live Drawing 과 같은 함수)
            canvas = get_canvas("perf_canvas", "perf_prev", h, w, fade)
            st.session_state.perf_prev = draw_on_canvas(
                canvas, person, st.session_state.get("perf_prev", {}), frame_no)

            # 2-B) Do-Re-Mi: 손이 새 음 칸에 들어가면 짧은 음 + 드로잉에 그 음 색깔 점
            if sound_on and person is not None:
                for kind, note, pos in doremi.update(*person, h):
                    if synth is not None:
                        synth.play(kind, note)
                    sound.stamp(canvas, kind, note, pos)
            st.session_state.perf_canvas = canvas

            # 3) Blender + AI 에이전트 (Live Drawing 과 같은 도우미)
            if person is not None and link is not None and frame_no % SEND_EVERY == 0:
                link.send_pose(*person, w, h)
            fossil = hold.update(person, frame) if hold is not None else None
            if fossil is not None:
                img, meme = twin_image_now(person, picker)      # 지금 화면의 Meme Twin 사진
                link.send_gesture(fossil, *person, w, h, img, meme)   # 모양 + 밈 사진 판
                st.toast(f"🦴 Fossil: {fossil}")
            feed.add(person)
            feed.step(link, agent_box)

            # 4) Meme Twin: 1초마다 지금 포즈와 가장 닮은 밈 찾기 (확실히 더 닮은 게 있을 때만 바뀜)
            if time.time() - last_twin >= TWIN_SEC:
                last_twin = time.time()
                user = pm.normalise(np.column_stack(person)) if person is not None else None
                picker.update(user)
                key = (picker.current, picker.frame, picker.mirrored, int(picker.score))
                if key != twin_shown:                          # 바뀐 게 있을 때만 다시 그림
                    twin_shown = key
                    show_twin(picker, twin_img, twin_info)

            # 5) 화면 갱신 (Do-Re-Mi 가 켜져 있으면 웹캠 위에 옅은 음 안내선)
            view = r.plot(boxes=False)
            if sound_on:
                sound.draw_guides(view, doremi)
            cam_box.image(to_rgb(view))
            draw_box.image(to_rgb(canvas))
            if link is not None and blender_state(link) != shown:
                shown = blender_state(link)
                show_blender(link, blender_box, blender_status)
            frame_no += 1
    finally:
        cap.release()


# ════════════════════════════════════════════
#  모드 H: Hand Tools — 손 제스처 도구 시험 화면 (Step 2)
#  Step 5 에서 새 drawing 페이지로 합쳐질 예정. 지금은 인식이 잘 되는지 확인 + 숫자 조정용
# ════════════════════════════════════════════
@st.cache_resource
def get_scanner():
    """MediaPipe 셀피 세그멘테이션 (Scanline Body). 앱 전체에서 하나만. 못 불러오면 None → 스캔라인만 빠짐"""
    try:
        return scanlines.Scanner()
    except Exception as e:
        print("[scanlines] 세그멘테이션 모델을 못 불러옴:", e)
        return None


@st.cache_resource
def get_hand_reader():
    """MediaPipe 손 제스처 모델은 앱 전체에서 하나만 (처음 한 번 자동 다운로드)"""
    return hg.HandReader()


# ── 도구 상태: 색 팔레트 / 굵기 3단계 (Step 3) ──
# 박수로 바꾸는 색 5개: 2D 붓과 Blender 튜브가 같은 색 (검정 잉크는 뺌)
def hex_bgr(code):
    """'#F5222D' → OpenCV 색 순서 (B, G, R)"""
    code = code.lstrip("#")
    return tuple(int(code[k:k + 2], 16) for k in (4, 2, 0))


# (이름, 2D 붓 색 BGR, Blender 튜브 색)
PALETTE = [(name, hex_bgr(code), code) for name, code in (
    ("red", "#F5222D"),
    ("blue", "#1F4FD8"),
    ("green", "#2E9A3E"),
    ("yellow", "#FFC400"),
    ("pink", "#F58FB5"),
)]
THICKNESS = [("thin", 0.6, 0.02), ("medium", 1.0, 0.05), ("thick", 1.7, 0.10)]   # (이름, 2D 붓 배율, Blender 튜브)
MAX_CHECKPOINTS = 10
BLENDER_STYLES = {"Tube": "tube", "Grid Path": "grid", "Scanline Body": "scanline"}   # 메뉴 이름 → Blender 스타일
MIN_SESSION_SEC = 5.0                                          # 새 조각 시작 뒤 이 초 안의 👍 는 무시 (실수로 연달아 저장 방지)
BRUSH_PX = 4.5                                                 # 손가락 붓 기본 굵기 (px) × 굵기 배율 (예전 9 의 절반)
CANVAS_BG = (255, 255, 255)                                    # 드로잉 배경: 단색 흰색 #FFFFFF (종이 질감 없음)


def white_canvas(h, w):
    """Hand Tools 드로잉 배경: 질감 없는 흰 바탕"""
    return np.full((h, w, 3), CANVAS_BG, np.float32)
BRUSH_OPACITY = 0.6                                            # 손가락 붓 불투명도 (아래 레이어)
BODY_COLOR = (26, 26, 26)                                      # 몸 라인 #1A1A1A, 불투명도 100%, 맨 위 레이어
BODY_PX = 1.0                                                  # 몸 라인 굵기 (얇고 선명하게)
BODY_EVERY = 6                                                 # 몸 라인을 몇 프레임마다 그릴지 (약 0.25초)
BODY_HALF_LIFE = 4.0                                           # 몸 라인이 이 초마다 절반으로 옅어짐 (0 = 안 흐려짐)
MEME_ROOT = DATA_ROOT / "pinterest_gestures"
UNDO_MEME_FALLBACK = "facepalm"                                # thumbs_down 폴더가 없을 때만 대신 씀 (2026-12-05 부터 있음)


def bgr_hex(bgr):
    return "#{:02x}{:02x}{:02x}".format(bgr[2], bgr[1], bgr[0])


def tool_style():
    """지금 색/굵기 → Blender 스타일 (두 손 같은 색, mood 는 'none' = 기본 조명)"""
    _, _, glow = PALETTE[st.session_state.color_idx]
    return {"mood": "none", "thickness": THICKNESS[st.session_state.thick_idx][2],
            "left_color": glow, "right_color": glow, "reason": ""}


def tool_meme(tool):
    """발동한 제스처의 밈 폴더에서 사진 한 장 (jpg 바이트, 이름). 폴더가 없으면 None"""
    folder = MEME_ROOT / hg.TOOLS[tool]["meme"]
    if not folder.exists():
        folder = MEME_ROOT / UNDO_MEME_FALLBACK
    files = sorted(folder.glob("*.jpg"))
    if not files:
        return None, ""
    f = random.choice(files)
    return f.read_bytes(), f"{folder.name}/{f.stem}"


def save_checkpoint(canvas):
    """되돌리기 지점: 지금 시간 + 캔버스 복사본 (최대 10개, 가장 오래된 것부터 버림)"""
    cps = st.session_state.checkpoints
    cps.append((time.time(), canvas.copy()))
    if len(cps) > MAX_CHECKPOINTS:
        cps.pop(1)                                             # 맨 처음(빈 종이)은 남김


def apply_tool(tool, canvas, link):
    """
    손 제스처가 발동했을 때 하는 일. 바뀐 캔버스를 돌려줌 (되돌리기면 예전 캔버스)
    👏 색 / 🫶 굵기: 체크포인트 저장 → 바꾸기 → Blender 새 스타일(새 튜브)
    👎 되돌리기: 마지막 체크포인트로 (2D 캔버스 + Blender 같은 시간으로)
    👍 완성: Step 4 에서 저장 연결
    """
    ss = st.session_state
    ss.events.append({"t": round(time.time() - ss.session_start, 2), "gesture": tool})
    if tool == "clap":
        save_checkpoint(canvas)
        ss.color_idx = (ss.color_idx + 1) % len(PALETTE)
        if link is not None:
            link.send_style(tool_style())
        msg = f"colour → {PALETTE[ss.color_idx][0]}"
    elif tool == "heart":
        save_checkpoint(canvas)
        ss.thick_idx = (ss.thick_idx + 1) % len(THICKNESS)
        if link is not None:
            link.send_style(tool_style())
        msg = f"thickness → {THICKNESS[ss.thick_idx][0]}"
    elif tool == "thumbs_down":
        cps = ss.checkpoints
        t, old = cps.pop() if len(cps) > 1 else cps[0]         # 처음 빈 종이는 지우지 않고 남김
        canvas = old.copy()
        ss.events[-1]["to"] = round(max(t - ss.session_start, 0.0), 3)   # 다시 렌더할 때 같은 시간으로 되돌리기
        if link is not None:
            link.undo(t)
            link.send_style(tool_style())                      # 되돌린 뒤에도 지금 색/굵기로
        msg = f"undo → back {time.time() - t:.0f} s ({len(cps) - 1} more undos left)"
    else:
        return canvas                                          # 👍 완성: 저장/토스트는 finish_sculpture 가
    if link is not None and tool != "thumbs_up":
        jpg, name = tool_meme(tool)
        if jpg is not None:
            link.send_meme(jpg, name)                          # (선택) 그 제스처 밈 사진을 조각 옆에
    st.toast(f"{hg.TOOLS[tool]['label']} · {msg}")
    return canvas


GUIDE_ORDER = ["clap", "heart", "thumbs_down", "thumbs_up"]   # 안내 4줄 순서: 색 → 굵기 → 되돌리기 → 완성
GUIDE_DOES = {"clap": "colour", "heart": "thickness", "thumbs_down": "undo", "thumbs_up": "finish"}


def guide_folder(tool):
    """제스처 안내 썸네일을 고를 밈 폴더 (폴더가 없으면 facepalm 으로 대신)"""
    folder = MEME_ROOT / hg.TOOLS[tool]["meme"]
    return folder if folder.exists() else MEME_ROOT / UNDO_MEME_FALLBACK


def pick_guide_thumb(tool, avoid=None):
    """그 제스처 밈 폴더에서 사진 하나 (방금 것과 다른 걸로)"""
    files = sorted(guide_folder(tool).glob("*.jpg"))
    choices = [f for f in files if str(f) != avoid] or files
    return str(random.choice(choices)) if choices else ""


@st.cache_data(max_entries=200)
def thumb_b64(path, size=64):
    """썸네일: 가운데를 정사각형으로 잘라 작게 → base64 (HTML 에 바로 넣으려고)"""
    if not path:
        return ""
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return ""
    h, w = img.shape[:2]
    m = min(h, w)
    img = cv2.resize(img[(h - m) // 2:(h + m) // 2, (w - m) // 2:(w + m) // 2], (size, size),
                     interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf.tobytes()).decode() if ok else ""


def guide_html(thumbs, counts, active=None, flash=None, progress=0.0):
    """제스처 안내 4줄 HTML. flash = 방금 발동 (강조), active = 지금 하고 있는 중 (진행 막대)"""
    rows = []
    for k in GUIDE_ORDER:
        icon, name = hg.TOOLS[k]["label"].split(" ", 1)
        cls = "gs-row gs-flash" if k == flash else ("gs-row gs-active" if k == active else "gs-row")
        bar = (f"<div class='gs-bar'><div style='width:{int(progress * 100)}%'></div></div>"
               if k == active and k != flash else "")
        rows.append(
            f"<div class='{cls}'><img src='data:image/jpeg;base64,{thumb_b64(thumbs.get(k, ''))}'>"
            f"<div class='gs-txt'><div class='gs-name'>{icon} {name}</div>"
            f"<div class='gs-does'>{GUIDE_DOES[k]} · ×{counts.get(k, 0)}</div>{bar}</div></div>")
    return "<div class='gs-guide'>" + "".join(rows) + "</div>"


def chips_html(counts, color_idx, thick_idx, active=None, flash=None, progress=0.0):
    """
    캔버스 아래 가로 한 줄 알약 칩: "👏 colour 2" … + 지금 붓 색/굵기 칩
    flash = 방금 발동 → 그 칩이 지금 붓 색으로 잠깐 빛남 / active = 지금 하고 있는 중 → 아래 얇은 진행 막대
    """
    name, bgr, _ = PALETTE[color_idx]
    code = bgr_hex(bgr)
    chips = []
    for k in GUIDE_ORDER:
        icon = hg.TOOLS[k]["label"].split(" ", 1)[0]
        cls = "gs-chip gs-chip-flash" if k == flash else ("gs-chip gs-chip-active" if k == active else "gs-chip")
        bar = (f"<i class='gs-chip-bar' style='width:{int(progress * 100)}%'></i>"
               if k == active and k != flash else "")
        chips.append(f"<span class='{cls}' style='--glow:{code}'>{icon} {GUIDE_DOES[k]} "
                     f"<b>{counts.get(k, 0)}</b>{bar}</span>")
    tname, size, _ = THICKNESS[thick_idx]
    chips.append(f"<span class='gs-chip gs-chip-brush'><i class='gs-swatch' style='background:{code}'></i>"
                 f"<i class='gs-stroke' style='background:{code};height:{int(2 + 4 * size)}px'></i>"
                 f"{name} · {tname}</span>")
    return "<div class='gs-chips'>" + "".join(chips) + "</div>"


PIP_FRAC = 0.27                    # 웹캠 PiP 폭 = 드로잉 폭의 이 비율
PIP_LINE = (234, 229, 229)         # PiP 테두리 #E5E5EA (BGR)


@functools.lru_cache(maxsize=8)
def rounded_mask(h, w, r):
    """둥근 모서리 사각형 마스크 (0~1, 가장자리 부드럽게: 4배로 그려서 줄임)"""
    k = 4
    big = np.zeros((h * k, w * k), np.uint8)
    R = r * k
    cv2.rectangle(big, (R, 0), (w * k - R, h * k), 255, -1)
    cv2.rectangle(big, (0, R), (w * k, h * k - R), 255, -1)
    for cx, cy in ((R, R), (w * k - R, R), (R, h * k - R), (w * k - R, h * k - R)):
        cv2.circle(big, (cx, cy), R, 255, -1)
    return (cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255)[..., None]


def with_pip(canvas, cam_bgr):
    """
    화면에 보여줄 때만: 드로잉 왼쪽 아래 구석에 웹캠을 작게 (picture-in-picture, 둥근 모서리)
    저장되는 drawing.png 에는 안 들어감 (ink.view 는 그대로)
    """
    img = np.clip(canvas, 0, 255).astype(np.uint8)
    H, W = img.shape[:2]
    pw = int(W * PIP_FRAC)
    ph = int(pw * cam_bgr.shape[0] / cam_bgr.shape[1])
    m = int(W * 0.025)
    x0, y0 = m, H - m - ph
    small = cv2.resize(cam_bgr, (pw, ph), interpolation=cv2.INTER_AREA).astype(np.float32)
    img = img.copy()
    roi = img[y0 - 1:y0 + ph + 1, x0 - 1:x0 + pw + 1].astype(np.float32)   # 1px 테두리 먼저
    outer = rounded_mask(ph + 2, pw + 2, max(pw // 16, 4) + 1)
    roi = roi * (1 - outer) + np.array(PIP_LINE, np.float32) * outer
    inner = rounded_mask(ph, pw, max(pw // 16, 4))
    roi[1:-1, 1:-1] = roi[1:-1, 1:-1] * (1 - inner) + small * inner
    img[y0 - 1:y0 + ph + 1, x0 - 1:x0 + pw + 1] = roi.astype(np.uint8)
    return img


def show_blender_card(link, box):
    """Blender 카드 (검정): 스냅샷, 아직 없으면 어두운 빈 카드 + 작은 Mono 상태 글자"""
    if link is not None and link.snapshot:
        box.image(link.snapshot, width="stretch")
        return
    msg = ("Blender off" if link is None else "Connecting to Blender…" if link.online is None
           else "Waiting for the sculpture" if link.online else "Blender offline · open blender_sculpture.py")
    box.markdown(f"<div class='gs-dark'><span>{msg}</span></div>", unsafe_allow_html=True)


@st.fragment(run_every=2)
def blender_card_live(link):
    """카메라가 꺼져 있을 때도 2초마다 Blender 카드만 새로고침"""
    show_blender_card(link, st.empty())


def drawing_style():
    """다시 보기 영상을 똑같이 그리려고 motion.json 에 같이 저장하는 그리기 설정"""
    return {"bg": list(CANVAS_BG), "palette": [list(p[1]) for p in PALETTE],
            "thickness": [t[1] for t in THICKNESS], "brush_px": BRUSH_PX, "opacity": BRUSH_OPACITY,
            "body_color": list(BODY_COLOR), "body_px": BODY_PX, "body_every": BODY_EVERY,
            "body_half_life": BODY_HALF_LIFE, "edges": [list(e) for e in EDGES]}


def finish_sculpture(ink, link, w, h):
    """
    👍 완성: 아카이브 폴더에 저장 (drawing.png, motion.json, replay.mp4 = 스레드 / snapshot.png, sculpture.glb = Blender)
    → 캔버스 + Blender 조각 + 세션 기록 초기화 (다음 사람 시작). 저장 번호를 돌려줌
    """
    ss = st.session_state
    ink.end_all()
    ink.commit()
    folder = archive.new_folder()
    n = archive.count_saved()
    used_c, used_k = [], []                                   # 쓴 색/굵기 (처음 쓴 순서대로)
    for f in ss.motion_frames:
        if PALETTE[f["c"] % len(PALETTE)][2] not in used_c:
            used_c.append(PALETTE[f["c"] % len(PALETTE)][2])
        if THICKNESS[f["k"] % len(THICKNESS)][0] not in used_k:
            used_k.append(THICKNESS[f["k"] % len(THICKNESS)][0])
    # version 2: 다른 스타일로 다시 렌더할 수 있게 손목 궤적(frames 의 wr/s), 제스처 순간(tools),
    # 스캔라인(scans), 되돌리기 목표 시간(events 의 to), 고른 Blender 스타일(blender) 까지 저장
    motion = {"version": 2, "number": n, "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
              "duration": round(time.time() - ss.session_start, 1), "w": w, "h": h,
              "frames": ss.motion_frames, "events": ss.events, "counts": dict(ss.tool_counts),
              "colors_used": used_c, "thickness_used": used_k,
              "palette": [p[2] for p in PALETTE], "thickness_values": [t[2] for t in THICKNESS],
              "style": drawing_style(), "tools": ss.tool_log, "scans": ss.scan_frames,
              "send_every": SEND_EVERY,
              "blender": {"mode": ss.get("sent_style") or "tube", "grid_step": ss.get("sent_grid") or 0.1}}
    ss.save_status = {"n": n, "folder": str(folder), "state": "saving"}
    archive.save_async(folder, ink.view, motion, motion["style"], ss.save_status)
    if link is not None:
        link.save_and_clear(folder)                            # Blender: 저장 → 비우기
    # 다음 사람: 새 종이, 기록 비우기, 기본 색/굵기
    ss.checkpoints, ss.events, ss.motion_frames, ss.scan_frames, ss.tool_log = [], [], [], [], []
    ss.tool_counts = {k: 0 for k in hg.TOOLS}
    ss.session_start = time.time()
    ss.color_idx, ss.thick_idx = 0, 1
    ss.tracker.reset()
    ss.pop("tool_canvas", None)
    if link is not None:
        link.send_style(tool_style())
    st.toast(f"👍 Saved #{n}")
    return n


def tracked_person(person, pts):
    """YOLO 뼈대에서 손목 두 점만 다듬은 점으로 바꿈. 선이 끊긴 손목은 '안 보임'(확신도 0)으로"""
    if person is None:
        return None
    xy, conf = person[0].copy(), person[1].copy()
    for i, p in pts.items():
        if p is None:
            conf[i] = 0.0
        else:
            xy[i] = p["pt"]
    return xy, conf


def hand_tools_page():
    ss = st.session_state
    ss.setdefault("color_idx", 0)
    ss.color_idx %= len(PALETTE)                               # 팔레트 개수가 바뀌어도 범위 안으로
    ss.setdefault("thick_idx", 1)
    ss.setdefault("events", [])
    ss.setdefault("checkpoints", [])
    ss.setdefault("session_start", time.time())
    ss.setdefault("tool_counts", {k: 0 for k in hg.TOOLS})
    ss.setdefault("tracker", strokes.StrokeTracker())
    ss.setdefault("motion_frames", [])                         # 세션 동안의 원본 뼈대 프레임 (완성 때 motion.json)
    ss.setdefault("scan_frames", [])                           # 세션 동안의 몸 실루엣 가로줄 (Scanline Body)
    ss.setdefault("tool_log", [])                              # 세션 동안의 제스처 순간 (id, 색, 유지 시간) → 다시 렌더

    # ── 1) 큰 카드 두 개 (같은 크기): 왼쪽 드로잉(흰, 웹캠 PiP) / 오른쪽 Blender(검정) ──
    card_l, card_r = st.columns(2, gap="medium")
    card_l.markdown("<div class='gs-mono gs-cardlabel'>Drawing</div>", unsafe_allow_html=True)
    sculpt_label = card_r.empty()
    draw_box = card_l.container(key="drawcard").empty()
    blender_slot = card_r.container(key="blendercard").empty()   # 카메라 꺼짐(조각 새로고침) / 켜짐 같은 자리

    # ── 2) 아래 한 줄: 왼쪽 = 제스처 칩 + 붓 칩 / 오른쪽 = Camera·Blender 켜기, 스타일, Clear, 톱니 ──
    chips_col, ctrl_col = st.columns([1.15, 1], vertical_alignment="center", gap="medium")
    tools_box = chips_col.empty()
    # 오른쪽 조작 줄: 가로 flex (각 요소는 내용 폭만큼, 오른쪽 정렬, 좁으면 줄바꿈)
    ctl = ctrl_col.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center",
                             gap="small", key="ctrlrow")
    run = ctl.toggle("Camera", key="hand_cam")
    to_blender = ctl.toggle("Blender", value=True, key="hand_blender")
    link = get_blender_link() if to_blender else None
    # Blender 조각 스타일: 바꾸면 Blender 가 이 세션 기록으로 바로 다시 지음
    style_label = ctl.radio("Blender style", list(BLENDER_STYLES), horizontal=True, key="blender_style",
                            format_func=lambda x: x.split(" ")[0], label_visibility="collapsed")
    if link is not None and (ss.get("sent_style") != BLENDER_STYLES[style_label] or link.mode is None):
        link.send_mode(BLENDER_STYLES[style_label])
        ss.sent_style = BLENDER_STYLES[style_label]
    sculpt_label.markdown(f"<div class='gs-mono gs-cardlabel'>Sculpture · {style_label}</div>",
                          unsafe_allow_html=True)
    if ctl.button("Clear"):                                     # 새 종이 + Blender 조각도 비우기
        for k in ("tool_canvas", "tool_prev", "checkpoints", "events", "ink"):
            ss.pop(k, None)
        ss.checkpoints, ss.events, ss.session_start = [], [], time.time()
        ss.motion_frames, ss.scan_frames, ss.tool_log = [], [], []
        ss.tool_counts = {k: 0 for k in hg.TOOLS}
        ss.tracker.reset()
        if link is not None:
            link.clear()
            link.send_style(tool_style())
    # 톱니바퀴: 기준값 조정 패널 (Streamlit 에는 옆에서 밀려 나오는 서랍이 없어서 떠 있는 패널로)
    with ctl.popover("", icon=":material/settings:", key="tune", help="Tune thresholds"), \
            st.container(key="tune_body"):
        st.markdown("<div class='gs-h2'>Tune thresholds</div>", unsafe_allow_html=True)
        # 카메라 번호: 0 이 가상 카메라(OBS 등)라 화면이 이상하면 1, 2 … 로
        st.selectbox("Camera device", [0, 1, 2, 3], key="cam_index", format_func=lambda i: f"Camera {i}",
                     help="If the picture looks wrong (e.g. it shows your screen), try another number")
        st.markdown("<div class='gs-mono' style='margin:8px 0 16px'>hand-size / shoulder units</div>",
                    unsafe_allow_html=True)
        t1, t2, t3 = st.columns(3)
        # key 가 있어야 화면이 새로고침돼도 슬라이더 값이 유지됨 → 그 값을 hand_gestures 의 기준값에 넣음
        hg.HEART_INDEX = t1.slider("Heart: index tips <", 0.2, 1.5, hg.HEART_INDEX, 0.05, key="t_heart_i")
        hg.HEART_THUMB = t1.slider("Heart: thumb tips <", 0.2, 1.5, hg.HEART_THUMB, 0.05, key="t_heart_t")
        hg.CLAP_PALM = t2.slider("Clap: palms <", 0.4, 2.5, hg.CLAP_PALM, 0.1, key="t_clap_p")
        hg.CLAP_WRIST = t2.slider("Clap (YOLO): wrists <", 0.2, 1.2, hg.CLAP_WRIST, 0.05, key="t_clap_w")
        hg.THUMB_SCORE = t3.slider("Thumb up/down score ≥", 0.3, 0.95, hg.THUMB_SCORE, 0.05, key="t_thumb")
        st.markdown("<div class='gs-mono gs-tune-sec'>Line smoothing · stroke breaking</div>",
                    unsafe_allow_html=True)
        f1, f2, f3 = st.columns(3)
        # 한 프레임에 어깨너비의 이 비율보다 멀리 튀면 새 선. 아주 빠르게 휘두를 때 선이 끊기면 올리기
        strokes.JUMP = f3.slider("Jump → new stroke (× shoulder width)", 0.1, 0.8,
                                 strokes.JUMP, 0.05, key="t_jump")
        # min_cutoff 낮을수록 가만히 있을 때 더 매끈 / beta 높을수록 빨리 그을 때 덜 늦게 따라옴
        strokes.MIN_CUTOFF = f1.slider("min_cutoff (lower = smoother when slow)", 0.1, 5.0,
                                       strokes.MIN_CUTOFF, 0.1, key="t_min_cutoff")
        strokes.BETA = f2.slider("beta (higher = less lag when fast)", 0.0, 0.2,
                                 strokes.BETA, 0.005, format="%.3f", key="t_beta")
        st.markdown("<div class='gs-mono gs-tune-sec'>Blender Grid Path · Scanline Body</div>",
                    unsafe_allow_html=True)
        g1, s1, s2 = st.columns(3)
        grid_step = g1.slider("Grid spacing (m)", 0.04, 0.3, 0.1, 0.02, key="t_grid",
                              help="Bigger = chunkier circuit steps. Blender rebuilds the sculpture at once")
        if link is not None and ss.get("sent_grid") != grid_step:
            link.send_settings({"grid_step": grid_step})
            ss.sent_grid = grid_step
        # 줄이 많을수록 촘촘한 몸 / 몇 프레임마다 한 장 쌓을지 (작을수록 빽빽하게 쌓임)
        scanlines.ROWS = s1.slider("Scanline rows", 10, 80, scanlines.ROWS, 5, key="t_scan_rows")
        scanlines.EVERY = s2.slider("Stack a scan every N frames", 1, 10, scanlines.EVERY, 1, key="t_scan_every")
        st.markdown("<div class='gs-mono gs-tune-sec'>Body lines (top layer)</div>", unsafe_allow_html=True)
        b1, b2 = st.columns(2)
        global BODY_EVERY, BODY_HALF_LIFE
        # 몸 라인이 너무 빽빽하면: 덜 자주 그리기(숫자 ↑) / 더 빨리 흐려지기(초 ↓). 0초 = 계속 쌓임
        BODY_EVERY = b1.slider("Draw body lines every N frames", 1, 20, BODY_EVERY, 1, key="t_body_every")
        BODY_HALF_LIFE = b2.slider("Old body lines fade to half in (s, 0 = never)", 0.0, 20.0,
                                   BODY_HALF_LIFE, 0.5, key="t_body_fade")

    # ── 3) 맨 아래 Mono 상태 줄: "18 FPS · HAND 16 MS · UNDO 5" + 저장 상태 ──
    status_box = st.empty()
    stat = {"perf": "", "save": ""}

    def show_status():
        parts = [x for x in (stat["perf"], stat["save"]) if x]
        status_box.markdown(f"<div class='gs-statusline'>{' · '.join(parts) or '&nbsp;'}</div>",
                            unsafe_allow_html=True)

    def show_save():
        stt = ss.get("save_status")
        if stt:
            stat["save"] = {"saving": f"Saving #{stt['n']}…", "done": f"Saved #{stt['n']} → archive"}.get(
                stt["state"], f"Saving #{stt['n']} failed")
        show_status()

    if "guide_thumbs" not in ss:                               # 제스처마다 밈 썸네일 하나씩 (밈 사진 판용)
        ss.guide_thumbs = {k: pick_guide_thumb(k) for k in GUIDE_ORDER}
    chip_args = {"active": None, "flash": None, "progress": 0.0}

    def show_tools(active=None, flash=None, progress=0.0):
        chip_args.update(active=active, flash=flash, progress=progress)
        tools_box.markdown(chips_html(ss.tool_counts, ss.color_idx, ss.thick_idx, active, flash, progress),
                           unsafe_allow_html=True)

    def show_state():                                          # 붓 색/굵기 칩은 같은 줄 → 줄 전체 다시
        show_tools(**chip_args)

    show_tools()
    if "tool_canvas" in ss:
        draw_box.image(to_rgb(ss.tool_canvas), width="stretch")
    else:                                                      # 아직 그림이 없으면 빈 흰 종이
        draw_box.image(to_rgb(white_canvas(480, 640)), width="stretch")
    if not run:
        stat["perf"] = "Camera off · turn it on and draw with your wrists"
        show_save()
        if link is not None:
            with blender_slot.container():
                blender_card_live(link)
        else:
            show_blender_card(None, blender_slot)
        return
    stat["perf"] = "Starting camera…"
    show_save()
    blender_box = blender_slot
    model = load_pose_model()
    try:
        reader = get_hand_reader()
    except Exception as e:
        st.error(f"MediaPipe gesture model could not load: {e}")
        return
    cap = open_camera()
    if model is None or cap is None:
        return
    if link is not None:
        link.send_style(tool_style())                          # Blender 튜브를 지금 색/굵기로 시작

    show_nav_status(True, link)                                # 상단 바: ● Camera 초록
    if not ss.motion_frames:                                   # 아직 기록이 없으면: 카메라를 켠 지금부터 세션 시작
        ss.session_start = time.time()
    scanner = get_scanner()                                    # 몸 실루엣 (없으면 스캔라인만 빠짐)
    scan_rows = []                                             # 가장 최근 가로줄 (웹캠 화면 미리보기)
    hold = hg.ToolHold()
    last_body = 0.0                                            # 몸 라인을 마지막으로 그린 시간 (흐려지기 계산)
    shown_save = None                                          # 화면에 보여준 저장 상태
    active_tool = None                                         # 방금 발동해서 아직 유지 중인 제스처 (큐브 키우기)
    flash, flash_until, shown_tools, shown_blender = None, 0.0, None, None
    times = deque(maxlen=30)
    frame_no = 0
    misses = 0                                                 # 연달아 못 받은 화면 수 (잠깐 끊기는 건 기다림)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                misses += 1
                if misses < 60:                                # ~3초까지는 기다려 봄
                    time.sleep(0.05)
                    continue
                st.warning("The camera stopped sending pictures. Turn Camera off and on again, "
                           "or pick another camera number in the ⚙ panel.")
                break
            misses = 0
            t0 = time.time()
            frame = cv2.flip(frame, 1)                         # 거울처럼
            h, w = frame.shape[:2]
            r = model(frame, imgsz=320, conf=0.5, verbose=False)[0]
            person = main_person(r)
            ss.motion_frames.append({"t": round(time.time() - ss.session_start, 3), "kp": archive.kp_list(person),
                                     "c": ss.color_idx, "k": ss.thick_idx})   # 다시 보기용 기록 (다듬기 전 원본)

            # 1) 드로잉 (흐려지지 않는 종이: 되돌리기 지점과 그대로 비교되게)
            ink = ss.get("ink")
            if ink is None or (ink.h, ink.w) != (h, w):
                ink = ss.ink = strokes.InkCanvas(white_canvas(h, w))
                if "tool_canvas" in ss and ss.tool_canvas.shape[:2] == (h, w):
                    ink.restore(ss.tool_canvas)                # 카메라를 껐다 켜도 그리던 그림 이어서
            if not ss.checkpoints:
                ss.checkpoints.append((time.time(), ink.layers()))      # 맨 처음 = 빈 종이 (붓 + 몸 라인 레이어)
            _, bgr, _ = PALETTE[ss.color_idx]
            ink.set_brush(bgr, BRUSH_OPACITY)
            pts = ss.tracker.update(person, w)                 # 손목 점 다듬기 (끊김/점프 → 새 선, 떨림 제거)
            drawn = tracked_person(person, pts)
            if drawn is not None:                              # 다시 렌더용: Blender 로 가는 것과 같은 손목 점 + 선 번호
                ss.motion_frames[-1]["wr"] = [[round(float(drawn[0][i][0]), 1), round(float(drawn[0][i][1]), 1),
                                               round(float(drawn[1][i]), 2)] for i in strokes.WRISTS]
                ss.motion_frames[-1]["s"] = [int(ss.tracker.tracks[i].stroke) for i in strokes.WRISTS]
            if frame_no % BODY_EVERY == 0:                     # 몸 라인 (맨 위 레이어): 가끔 그리고, 오래된 건 흐리게
                now = time.time()
                if BODY_HALF_LIFE > 0 and last_body:
                    ink.fade_body(0.5 ** ((now - last_body) / BODY_HALF_LIFE))
                last_body = now
                if drawn is not None:
                    dxy, dconf = drawn
                    ink.body_lines([(dxy[a], dxy[b]) for a, b in EDGES if dconf[a] > 0.5 and dconf[b] > 0.5],
                                   BODY_COLOR, BODY_PX)
            sw = strokes.shoulder_width(drawn[0], drawn[1], w) if drawn is not None else 0.15 * w
            for i, p in pts.items():                           # 손목: 매끈한 곡선 붓
                if p is None:
                    if not ss.tracker.tracks[i].active:
                        ink.end(i)                             # 손이 사라짐 → 선 마무리
                else:                                          # 굵기 = 손하트 굵기 기준 × 속도 (빠르면 가늘게)
                    width = strokes.brush_width(BRUSH_PX * THICKNESS[ss.thick_idx][1], p["speed"], sw)
                    ink.add_point(i, p["pt"], width, p["new"])
            canvas = ink.view
            if drawn is not None and link is not None and frame_no % SEND_EVERY == 0:
                # Blender 도 다듬은 점(끊김/점프 처리 + 떨림 제거)을 씀 + 선 번호 → 새 선마다 따로 튜브
                link.send_pose(*drawn, w, h, strokes={i: ss.tracker.tracks[i].stroke for i in strokes.WRISTS})

            # 1-2) Scanline Body: N 프레임마다 몸 실루엣을 가로줄로 (스타일과 상관없이 기록 → 나중에 바꿔도 됨)
            if scanner is not None and frame_no % scanlines.EVERY == 0:
                scan_rows = scanlines.rows_of(scanner.mask(frame), scanlines.ROWS)
                now = time.time()
                ss.scan_frames.append({"t": round(now - ss.session_start, 3), "rows": scan_rows})
                if link is not None:
                    link.send_scan({"t": now, "w": w, "h": h, "rows": scan_rows})

            # 2) 손 제스처 → 도구
            hands = reader.read(frame)                         # 원본 크기 프레임으로 손 인식
            tool = hg.classify(hands, person)
            fired = hold.update(tool)
            if fired == "thumbs_up" and time.time() - ss.session_start < MIN_SESSION_SEC:
                st.toast("👍 Draw a little first: finishing works after 5 s")   # 방금 저장했는데 또 저장되는 것 방지
                fired = None
            if fired:
                ss.tool_counts[fired] += 1
                ink.end_all()                                  # 지금 선 마무리 + 확정 → 체크포인트가 정확하게
                ink.commit()
                canvas = apply_tool(fired, ink.layers(), link)   # 되돌리기 지점 = 붓 + 몸 라인 레이어
                if fired == "thumbs_down":
                    ink.restore(canvas)                        # 되돌리기: 그 시점 그림으로
                elif fired == "thumbs_up":                     # 완성 → 저장 → 다음 사람을 위한 새 종이
                    finish_sculpture(ink, link, w, h)
                    ink = ss.ink = strokes.InkCanvas(white_canvas(h, w))
                canvas = ink.view
                ss.tracker.reset()                             # 다음 점은 새 선 (옛 손 위치에서 이어 긋지 않게)
                if fired in ("clap", "heart", "thumbs_down"):  # Grid: 큐브 / Scanline: 색 판
                    ss.tool_seq = ss.get("tool_seq", 0) + 1
                    active_tool = {"id": ss.tool_seq, "gesture": fired, "t": time.time(), "last": time.time(),
                                   "kp": archive.kp_list(drawn) if drawn is not None else None, "w": w, "h": h,
                                   "color": PALETTE[ss.color_idx][2]}
                    if link is not None:
                        link.send_tool({**{k: v for k, v in active_tool.items() if k != "last"}, "hold": 0.0})
                    ss.tool_log.append({"id": active_tool["id"], "gesture": fired,
                                        "t": round(active_tool["t"] - ss.session_start, 3), "kp": active_tool["kp"],
                                        "color": active_tool["color"], "hold": 0.0})
                flash, flash_until = fired, time.time() + 1.5
                ss.guide_thumbs[fired] = pick_guide_thumb(fired, ss.guide_thumbs.get(fired))   # 다른 밈으로
                show_state()
            ss.tool_canvas = canvas
            if active_tool is not None:
                if hold.current == active_tool["gesture"] and hold.fired:
                    if ss.tool_log and ss.tool_log[-1]["id"] == active_tool["id"]:
                        ss.tool_log[-1]["hold"] = round(time.time() - active_tool["t"], 2)
                    if time.time() - active_tool["last"] >= 0.3 and link is not None:
                        active_tool["last"] = time.time()
                        link.send_tool({**{k: v for k, v in active_tool.items() if k != "last"},
                                        "hold": round(time.time() - active_tool["t"], 2)})
                else:
                    active_tool = None                         # 손을 풀면 끝

            # 3) 화면
            view = r.plot(boxes=False, kpt_radius=3)
            if ss.get("sent_style") == "scanline":
                scanlines.draw_rows(view, scan_rows)           # 지금 Blender 로 가는 가로줄 미리보기
            hg.draw_hands(view, hands, tool, hold.progress)
            draw_box.image(to_rgb(with_pip(canvas, view)), width="stretch")   # 웹캠 = 드로잉 왼쪽 아래 PiP
            now_flash = flash if time.time() < flash_until else None
            prog = round(hold.progress, 1)                     # 진행 막대는 0.1 단위로만 다시 그림
            if (tool, now_flash, prog) != shown_tools:
                shown_tools = (tool, now_flash, prog)
                show_tools(tool, now_flash, prog)
            if link is not None and blender_state(link) != shown_blender:
                if shown_blender is None or shown_blender[1] != link.online:
                    show_nav_status(True, link)                # 상단 바: Blender 연결이 바뀌면
                shown_blender = blender_state(link)
                show_blender_card(link, blender_box)
            times.append(time.time() - t0)
            if len(times) == times.maxlen and frame_no % 15 == 0:
                scan_ms = f" · scan {scanner.ms:.0f} ms" if scanner is not None else " · scan off"
                stat["perf"] = (f"{1 / np.mean(times):.0f} fps · hand {reader.ms:.0f} ms{scan_ms} · "
                                f"undo {len(ss.checkpoints) - 1}")
                show_status()
            stt = ss.get("save_status") or {}
            if (stt.get("n"), stt.get("state")) != shown_save:     # 저장 스레드 진행 상황이 바뀌면
                shown_save = (stt.get("n"), stt.get("state"))
                show_save()
            frame_no += 1
    finally:
        cap.release()


# ════════════════════════════════════════════
#  archive / map 페이지 (Step 5-2, 5-3 에서 채움)
# ════════════════════════════════════════════
SCULPTURES = archive.SCULPTURES               # Step 4: 👍 완성하면 여기에 하나씩 저장 (sculpture_archive.py)
MAP_DIR = archive.MAP_DIR                      # Step 6: build_map.py 결과 (조각 폴더 옆 map)


GESTURE_ICON = {"clap": "👏", "heart": "🫶", "thumbs_down": "👎", "thumbs_up": "👍"}
MODEL_VIEWER_JS = "https://unpkg.com/@google/model-viewer@3.5.0/dist/model-viewer.min.js"   # 3D 보기 (브라우저가 불러옴)


@st.cache_data(max_entries=500)
def sculpture_info(folder, mtime):
    """motion.json 에서 목록/세부 화면에 필요한 것만 (뼈대 프레임 자체는 빼고). mtime 이 바뀌면 다시 읽음"""
    try:
        m = json.loads((Path(folder) / "motion.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        m = {}
    return {"folder": folder, "name": Path(folder).name, "number": m.get("number"),
            "saved": m.get("saved", ""), "duration": float(m.get("duration", 0) or 0),
            "counts": m.get("counts", {}), "events": m.get("events", []),
            "colors": m.get("colors_used", []), "thickness": m.get("thickness_used", []),
            "frames": len(m.get("frames", [])), "saved_style": archive.saved_style(m),
            "can": {mode: archive.style_ok(m, mode) for mode in archive.STYLES}}


def list_sculptures():
    """저장된 조각 목록 (최신 먼저). 아직 저장 중(motion.json 없음)인 폴더는 빼기"""
    if not SCULPTURES.exists():
        return []
    items = []
    for d in sorted((d for d in SCULPTURES.iterdir() if d.is_dir()), key=lambda d: d.name, reverse=True):
        mj = d / "motion.json"
        if mj.exists():
            items.append(dict(sculpture_info(str(d), mj.stat().st_mtime)))
    for i, it in enumerate(reversed(items), 1):              # 번호가 없으면 오래된 순서대로 매김
        it["number"] = it["number"] or i
    return items


@st.cache_data(max_entries=500)
def sculpture_thumb(folder, mtime, width=360):
    """격자 썸네일: snapshot.png (없으면 drawing.png) 를 4:3 으로 작게 → base64"""
    for name in ("snapshot.png", "drawing.png"):
        f = Path(folder) / name
        if f.exists():
            img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                img = cv2.resize(img, (width, width * 3 // 4), interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                return base64.b64encode(buf.tobytes()).decode()
    return ""


@st.cache_data(max_entries=20)
def glb_b64(path, mtime):
    return base64.b64encode(Path(path).read_bytes()).decode()


def pick_sculpture(name):
    st.session_state.arch_sel = name


def on_canvas_pick():
    """캔버스에서 카드를 누름 → 오른쪽 패널에 그 조각 / 빈 곳을 누름 → 닫기"""
    v = acanvas.picked("arch_canvas")
    if v:
        st.session_state.arch_sel = None if v == acanvas.NONE else v


def model_viewer(glb_path):
    """돌려 볼 수 있는 3D (model-viewer 웹 컴포넌트). glb 는 base64 로 페이지 안에 넣음"""
    data = glb_b64(str(glb_path), glb_path.stat().st_mtime)
    st.components.v1.html(f"""
        <script type="module" src="{MODEL_VIEWER_JS}"></script>
        <model-viewer src="data:model/gltf-binary;base64,{data}" camera-controls auto-rotate
            rotation-per-second="18deg" exposure="1.2" shadow-intensity="0" environment-image="neutral"
            interaction-prompt="none"
            style="width:100%;height:300px;background:#0A0A0A;border-radius:20px;"></model-viewer>
        """, height=304)


def timeline_html(events, duration):
    """제스처 타임라인: 가로 선 위에 몇 초에 어떤 제스처를 했는지 + 아래 목록"""
    duration = max(duration, max([e["t"] for e in events], default=0), 1)
    marks = "".join(
        f"<span title='{e['t']:.1f}s {e['gesture']}' style='position:absolute;left:{100 * e['t'] / duration:.1f}%;"
        f"top:2px;transform:translateX(-50%)'>{GESTURE_ICON.get(e['gesture'], '·')}</span>" for e in events)
    rows = " · ".join(f"{int(e['t'] // 60)}:{int(e['t'] % 60):02d} {GESTURE_ICON.get(e['gesture'], '')}"
                      for e in events)
    end = f"{int(duration // 60)}:{int(duration % 60):02d}"
    return (f"<div class='gs-tl'><div class='gs-tl-line'></div>{marks}</div>"
            f"<div class='gs-tl-axis'><span>0:00</span><span>{end}</span></div>"
            f"<div class='gs-does'>{rows or 'no gestures'}</div>")


@st.cache_resource
def rerender_jobs():
    """다시 렌더 진행 상황 (폴더, 스타일) → {"state", "error", ...}. 앱을 다시 그려도 남아 있게"""
    return {}


def version_glb(folder, mode, saved_style):
    """이 스타일의 3D 파일: 저장 때 스타일이면 sculpture.glb, 다시 렌더한 거면 sculpture_<스타일>.glb"""
    named = folder / f"sculpture_{mode}.glb"
    if named.exists():
        return named
    return folder / "sculpture.glb" if mode == saved_style else named


def version_png(folder, mode, saved_style):
    """이 스타일의 렌더 사진: 저장 때 스타일이면 snapshot.png, 다시 렌더한 거면 snapshot_<스타일>.png"""
    named = folder / f"snapshot_{mode}.png"
    if named.exists():
        return named
    return folder / "snapshot.png" if mode == saved_style else named


@st.fragment(run_every=2)
def rerender_progress(folder, mode):
    """다시 렌더 중: 2초마다 확인 → 끝나면 화면 전체를 다시 그려서 새 렌더 보여주기"""
    job = rerender_jobs().get((folder, mode), {})
    if job.get("state") != "rendering":
        st.rerun()
    sec = time.time() - job.get("started", time.time())
    st.markdown(f"<div class='gs-dark'><span>Rendering as {archive.STYLES[mode]} · {sec:.0f} s</span></div>",
                unsafe_allow_html=True)


def mmss(sec):
    sec = int(sec)
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60}:{sec % 60:02d}"


def gestures_text(counts):
    return " &nbsp;·&nbsp; ".join(f"{GESTURE_ICON[k]} {counts.get(k, 0)}" for k in GESTURE_ICON)


def meta_html(rows):
    """Mono 이름 / 값 두 칸 표 (위아래 얇은 선)"""
    return "<div class='gs-meta'>" + "".join(f"<span>{k}</span><div>{v}</div>" for k, v in rows) + "</div>"


def short_date(it):
    """카드 아래 날짜: 2026.12.06 00:10"""
    return it["saved"][:16].replace("-", ".") if it["saved"] else it["name"]


@st.dialog("Replay", width="large")
def replay_dialog(path, title):
    """움직임 다시 보기를 크게 (Replay 버튼)"""
    st.markdown(f"<div class='gs-mono'>{title} · movement replay</div>", unsafe_allow_html=True)
    st.video(path, loop=True, autoplay=True, muted=True)


def archive_intro(items):
    """오른쪽 패널, 아무것도 안 골랐을 때: 소개 글 + 전체 요약"""
    lede = ("Every sculpture here is one drawing session. Meme gestures were the drawing tools: "
            "👏 changed the colour, 🫶 the thickness, 👎 undid a stroke and 👍 finished it, "
            "while Blender built the movement of the body into a form.")
    html_ = ["<div class='gs-mono'>Archive</div><div class='gs-display'>Gesture sculptures</div>",
             f"<p class='gs-lede'>{lede}</p>"]
    if items:
        total = {k: sum(it["counts"].get(k, 0) for it in items) for k in GESTURE_ICON}
        styles = {}
        for it in items:
            styles[it["saved_style"]] = styles.get(it["saved_style"], 0) + 1
        html_.append(meta_html([
            ("Sculptures", len(items)),
            ("Total time", mmss(sum(it["duration"] for it in items))),
            ("Gestures", gestures_text(total)),
            ("Styles", " &nbsp;·&nbsp; ".join(f"{archive.STYLES[m]} {n}" for m, n in styles.items())),
            ("First", items[-1]["saved"] or items[-1]["name"]),
            ("Latest", items[0]["saved"] or items[0]["name"])]))
        html_.append("<div class='gs-mono gs-hint'>Select a sculpture on the canvas to open it</div>")
    else:
        html_.append("<div class='gs-mono gs-hint'>Hold 👍 for one second on the Drawing page "
                     "to save the first sculpture</div>")
    st.markdown("".join(html_), unsafe_allow_html=True)


def sculpture_detail(it):
    """
    오른쪽 패널, 조각을 골랐을 때: 큰 렌더(스타일별, 3D 로 돌려보기) → 움직임 영상 → Mono 정보
    → Replay / Re-render 버튼 → 드로잉 + 제스처 타임라인
    다시 렌더는 창 없는 Blender 로 (원래 파일은 그대로 두고 snapshot_<스타일>.png / sculpture_<스타일>.glb 추가)
    """
    ss = st.session_state
    folder, saved = Path(it["folder"]), it["saved_style"]
    num = f"#{it['number']:03d}" if isinstance(it["number"], int) else f"#{it['number']}"
    head = st.container(horizontal=True, vertical_alignment="center", key="archhead")
    head.markdown("<div class='gs-mono'>Sculpture</div>", unsafe_allow_html=True, width="content")
    head.button("Close", key="arch_close", type="tertiary", icon=":material/close:",
                on_click=pick_sculpture, args=(None,))
    st.markdown(f"<div class='gs-display'>{num}</div>", unsafe_allow_html=True)

    # 스타일 고르기 (메뉴 글자는 바꾸지 않음: 글자가 바뀌면 Streamlit 이 선택을 잃어버림)
    names = list(archive.STYLES)
    mode = st.radio("Sculpture style", names, index=names.index(saved), horizontal=True,
                    format_func=lambda m: archive.STYLES[m].split(" ")[0],
                    key=f"arch_style_{it['name']}", label_visibility="collapsed")
    glb, png = version_glb(folder, mode, saved), version_png(folder, mode, saved)
    jobs = rerender_jobs()
    job = jobs.get((str(folder), mode))
    rendering = bool(job and job.get("state") == "rendering")

    # 큰 렌더
    with st.container(key="archrender"):
        if rendering:
            rerender_progress(str(folder), mode)
        elif ss.get("arch_3d") and glb.exists():
            model_viewer(glb)
        elif png.exists():
            st.image(str(png), width="stretch")
        else:
            why = ("3D not saved · Blender was off" if mode == saved
                   else f"Not rendered as {archive.STYLES[mode]} yet")
            st.markdown(f"<div class='gs-dark'><span>{why}</span></div>", unsafe_allow_html=True)
    have = [archive.STYLES[m].split(" ")[0] for m in names if version_glb(folder, m, saved).exists()]
    row = st.container(horizontal=True, vertical_alignment="center", key="archrow")
    row.markdown(f"<div class='gs-mono'>Rendered · {', '.join(have) or 'none'}</div>", unsafe_allow_html=True)
    row.toggle("3D", key="arch_3d", disabled=not glb.exists() or rendering)

    # 움직임 영상
    replay = folder / "replay.mp4"
    has_replay = replay.exists() and replay.stat().st_size > 0
    st.markdown("<div class='gs-mono gs-sec'>Movement</div>", unsafe_allow_html=True)
    with st.container(key="archvideo"):
        if has_replay:
            st.video(str(replay), loop=True, autoplay=True, muted=True)
        else:
            st.markdown("<div class='gs-dark'><span>Replay still being made…</span></div>", unsafe_allow_html=True)

    # Mono 정보
    swatches = "".join(f"<span class='gs-sw' style='background:{c}'></span>" for c in it["colors"])
    st.markdown(meta_html([
        ("ID", f"{num} &nbsp;<span class='gs-faint'>{it['name']}</span>"),
        ("Date", it["saved"] or "–"),
        ("Duration", mmss(it["duration"])),
        ("Gestures", gestures_text(it["counts"])),
        ("Colours", swatches or "–"),
        ("Thickness", ", ".join(it["thickness"]) or "–"),
        ("Saved as", archive.STYLES[saved])]), unsafe_allow_html=True)

    # Replay / Re-render
    ok, why = it["can"][mode]
    btns = st.container(horizontal=True, gap="small")
    if btns.button("Replay", key="arch_replay", type="primary", icon=":material/play_arrow:",
                   disabled=not has_replay):
        replay_dialog(str(replay), num)
    again = glb.exists()
    if btns.button(f"{'Re-render' if again else 'Render'} as {archive.STYLES[mode].split(' ')[0]}",
                   key=f"arch_rr_{it['name']}_{mode}", icon=":material/refresh:", disabled=not ok or rendering,
                   help=(f"Can't: {why}" if not ok else
                         "A background Blender rebuilds this sculpture from its saved data (about 30–60 s)")):
        status = jobs[(str(folder), mode)] = {"state": "rendering"}
        archive.rerender_async(folder, mode, status)
        st.rerun()
    if job and job.get("state") == "error":
        st.error(f"Re-render failed: {job['error'][-300:]}")
    elif not ok:
        st.markdown(f"<div class='gs-mono gs-hint'>Can't render as {archive.STYLES[mode]}: {why}</div>",
                    unsafe_allow_html=True)

    # 드로잉 + 제스처 타임라인
    if (folder / "drawing.png").exists():
        st.markdown("<div class='gs-mono gs-sec'>Drawing</div>", unsafe_allow_html=True)
        with st.container(key="archdrawing"):
            st.image(str(folder / "drawing.png"), width="stretch")
    st.markdown("<div class='gs-mono gs-sec'>Gesture timeline</div>", unsafe_allow_html=True)
    st.markdown(timeline_html(it["events"], it["duration"]), unsafe_allow_html=True)


def archive_sculptures_page():
    """왼쪽 2/3 = 어두운 캔버스 (끌기/확대, 카드 누르면 선택) / 오른쪽 1/3 = 밝은 패널 (소개 또는 세부)"""
    ss = st.session_state
    items = list_sculptures()
    sel = ss.get("arch_sel")
    if sel not in {it["name"] for it in items}:
        sel = ss.arch_sel = None
    cards = []
    for it in items:
        mt = (Path(it["folder"]) / "motion.json").stat().st_mtime
        cards.append({"id": it["name"], "thumb": sculpture_thumb(it["folder"], mt, 320),
                      "label": f"#{it['number']:03d}" if isinstance(it["number"], int) else f"#{it['number']}",
                      "date": short_date(it)})
    with st.container(key="archpage"):
        left, right = st.columns([2, 1], gap=None, wrap=False)
        with left:
            acanvas.archive_canvas(cards, sel, label=f"Archive · {len(items)} sculptures",
                                   empty="No sculptures yet", key="arch_canvas", on_pick=on_canvas_pick)
        with right, st.container(key="archpanel"):
            if sel is None:
                archive_intro(items)
            else:
                sculpture_detail(next(it for it in items if it["name"] == sel))


@st.cache_resource
def map_job():
    """지도 만들기 진행 상황 (앱을 다시 그려도 남아 있게)"""
    return {}


@st.fragment(run_every=2)
def map_progress():
    """지도 만드는 중 (왼쪽 어두운 면): 2초마다 확인 → 끝나면 화면 전체를 다시 그림"""
    job = map_job()
    if job.get("state") != "rendering":
        st.rerun()
    sec = time.time() - job.get("started", time.time())
    st.markdown(f"<div class='gs-soon'><span>Map</span><div>Building…</div>"
                f"<p>{html.escape(job.get('step', '') or 'starting Blender')} · {sec:.0f} s</p>"
                "<i class='gs-busy'></i></div>", unsafe_allow_html=True)


def map_meta():
    """map.json → (지도에 있는 조각 수, 만든 시각, 3D 가 없어 빠진 조각 수). 없으면 None"""
    try:
        m = json.loads((MAP_DIR / "map.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return len(m.get("sculptures", [])), m.get("built", ""), len(m.get("skipped_no_glb", []))


def map_page():
    """
    Archive 와 같은 틀: 왼쪽 2/3 = 어두운 면 (위에서 본 지도 / 걸어 다니는 영상, 없으면 'Coming soon')
    오른쪽 1/3 = 밝은 패널 (설명 + 요약 + 만들기 버튼). 지도 = 박수(가로) × 손하트(깊이)
    """
    top, walk = MAP_DIR / "map_top.png", MAP_DIR / "map_walk.mp4"
    job = map_job()
    busy = job.get("state") == "rendering"
    meta = map_meta() if top.exists() else None
    n_saved = len(list_sculptures())
    with st.container(key="mappage"):
        left, right = st.columns([2, 1], gap=None, wrap=False)
        with left, st.container(key="mapstage"):
            if busy:
                map_progress()
            elif top.exists():
                n = meta[0] if meta else "–"
                st.markdown(f"<div class='gs-stage-label'>Map · {n} sculptures</div>", unsafe_allow_html=True)
                views = ["Top", "Walk"] if walk.exists() else ["Top"]
                with st.container(key="mapview"):
                    view = st.radio("View", views, horizontal=True, key="map_view", label_visibility="collapsed",
                                    format_func={"Top": "Top view", "Walk": "Walk-through"}.get)
                if view == "Walk":
                    st.video(str(walk), loop=True, autoplay=True, muted=True)
                else:
                    st.image(str(top), width="stretch")
            else:
                st.markdown("<div class='gs-soon'><span>Map</span><div>Coming soon</div>"
                            f"<p>{'No map built yet · build it from the panel' if n_saved else 'Save a sculpture first'}"
                            "</p></div>", unsafe_allow_html=True)
        with right, st.container(key="mappanel"):
            lede = ("Every saved sculpture stands on one floor. Left to right: more 👏 claps (colour changes). "
                    "Front to back: more 🫶 hearts (thickness changes). The walk-through films a path "
                    "between them at eye height.")
            parts = ["<div class='gs-mono'>Map</div><div class='gs-display'>Sculpture map</div>",
                     f"<p class='gs-lede'>{lede}</p>"]
            if meta:
                on_map, built, skipped = meta
                rows = [("On the map", on_map), ("Built", built or "–"),
                        ("Across", "👏 claps &nbsp;→"), ("Depth", "🫶 hearts &nbsp;↑"),
                        ("Views", "Top view · Walk-through" if walk.exists() else "Top view")]
                if skipped:
                    rows.append(("Skipped", f"{skipped} without a 3D model"))
                parts.append(meta_html(rows))
                if n_saved > on_map:
                    parts.append(f"<div class='gs-mono gs-hint'>{n_saved - on_map} new sculptures since this build"
                                 " · rebuild to add them</div>")
            else:
                parts.append(meta_html([("Sculptures", n_saved), ("Map", "not built yet")]))
            st.markdown("".join(parts), unsafe_allow_html=True)
            # 만들기: 영상까지 하면 2~3분 (창 없는 Blender)
            with_walk = st.toggle("Walk-through video · adds 2–3 min", value=True, key="map_walk")
            if st.button("Rebuild map" if top.exists() else "Build map", type="primary", icon=":material/map:",
                         disabled=busy or not n_saved, key="map_build"):
                job.clear()
                job.update(state="rendering", started=time.time())
                archive.build_map_async(with_walk, job)
                st.rerun()
            if job.get("state") == "error":
                st.error(f"Map build failed: {job['error'][-300:]}")
            elif job.get("state") == "done":
                st.markdown(f"<div class='gs-mono gs-hint'>Built in {job.get('sec', 0):.0f} s</div>",
                            unsafe_allow_html=True)


# ════════════════════════════════════════════
#  디자인 기본값 (전 페이지 공통, 애플 스타일)
#  색/폰트/알약 버튼 = .streamlit/config.toml, 나머지(숨기기, 카드, hover) = 여기 CSS
#  배경 #F5F5F7 · 카드 #FFFFFF · 글자 #1D1D1F · 보조 글자 #6E6E73 · 구분선 #E5E5EA · 어두운 면 #0A0A0A
#  강조색 없음: 붓 5색은 데이터(붓 색, 제스처 표시)에만. 간격은 8px 단위
# ════════════════════════════════════════════
STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');
:root {
  --gs-bg: #F5F5F7; --gs-card: #FFFFFF; --gs-ink: #1D1D1F; --gs-sub: #6E6E73;
  --gs-line: #E5E5EA; --gs-dark: #0A0A0A; --gs-radius: 20px;
  --gs-shadow: 0 1px 2px rgba(0,0,0,.04), 0 4px 16px rgba(0,0,0,.04);
  --gs-shadow-up: 0 2px 4px rgba(0,0,0,.05), 0 10px 28px rgba(0,0,0,.08);
  --gs-ease: 200ms ease;
  --gs-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}

/* Streamlit 기본 UI 숨기기: 상단 헤더 줄, 햄버거 메뉴, Deploy, 실행 중 표시, 무지개 줄, footer
   (왼쪽 Lab 사이드바를 여는 단추만 남김) */
[data-testid="stHeader"] {background: transparent; height: 0; min-height: 0;}
[data-testid="stToolbar"], [data-testid="stToolbarActions"], [data-testid="stMainMenu"],
[data-testid="stAppDeployButton"], [data-testid="stStatusWidget"], [data-testid="stDecoration"],
footer, #MainMenu {display: none !important; visibility: hidden;}
[data-testid="stSidebar"], [data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapsedControl"] {display: none !important;}   /* Lab 은 상단 바 메뉴로 옮김 */

/* 바탕, 글자, 여백 */
html, body, [data-testid="stAppViewContainer"], .stApp {background: var(--gs-bg); color: var(--gs-ink);
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;}
.block-container {padding: 32px 40px 48px; max-width: 1560px;}
h1, h2, h3, h4 {font-weight: 500; letter-spacing: -0.01em; text-transform: none;}
p, li, label, .stMarkdown {letter-spacing: -0.003em;}
[data-testid="stCaptionContainer"], .stCaption {color: var(--gs-sub);}

/* 카드: 흰 면, 둥근 모서리 20px, 아주 옅은 그림자 */
.gs-card {background: var(--gs-card); border-radius: var(--gs-radius); box-shadow: var(--gs-shadow); padding: 24px;}
[data-testid="stExpander"] details {background: var(--gs-card); border: 1px solid var(--gs-line);
  border-radius: 16px; box-shadow: var(--gs-shadow);}
[data-testid="stImage"] img, [data-testid="stVideo"] video {border-radius: 16px;}

/* 버튼: 알약. 선택(primary) = 검정 바탕 + 흰 글자, 나머지 = 흰 바탕 + 얇은 테두리. hover 살짝 뜸 */
.stButton > button, .stDownloadButton > button, [data-testid="stPopover"] button {
  border-radius: 999px; padding: 6px 18px; font-weight: 500; font-size: .875rem;
  transition: transform var(--gs-ease), box-shadow var(--gs-ease), background var(--gs-ease);}
.stButton > button[kind="secondary"], .stButton > button[kind="tertiary"]:hover,
[data-testid="stPopover"] button {background: var(--gs-card); border: 1px solid var(--gs-line); color: var(--gs-ink);}
.stButton > button[kind="primary"] {background: var(--gs-ink); border: 1px solid var(--gs-ink); color: #FFFFFF;}
.stButton > button:hover:not(:disabled), [data-testid="stPopover"] button:hover {
  transform: translateY(-1px); box-shadow: var(--gs-shadow-up); border-color: #D2D2D7;}
.stButton > button[kind="primary"]:hover:not(:disabled) {background: #000000; color: #FFFFFF;}
.stButton > button:active:not(:disabled) {transform: translateY(0); box-shadow: none;}
.stButton > button:focus:not(:active) {box-shadow: 0 0 0 3px rgba(29,29,31,.12);}

/* 가로 라디오 → 알약 묶음 (선택 = 검정, 나머지 = 흰 바탕 + 얇은 테두리) */
[data-testid="stRadioGroup"][aria-orientation="horizontal"] {gap: 8px; flex-wrap: wrap;}
[data-testid="stRadioGroup"][aria-orientation="horizontal"] [data-testid="stRadioOption"] {margin: 0; padding: 6px 16px;
  border-radius: 999px; background: var(--gs-card); border: 1px solid var(--gs-line); cursor: pointer;
  transition: transform var(--gs-ease), box-shadow var(--gs-ease), background var(--gs-ease);}
[data-testid="stRadioGroup"][aria-orientation="horizontal"] [data-testid="stRadioOption"]:hover {
  transform: translateY(-1px); box-shadow: var(--gs-shadow-up);}
[data-testid="stRadioGroup"][aria-orientation="horizontal"] [data-testid="stRadioOption"] > div > div:not([data-testid]) {
  display: none;}                                                     /* 동그라미 숨김 */
[data-testid="stRadioGroup"][aria-orientation="horizontal"] [data-testid="stRadioOption"][data-selected="true"] {
  background: var(--gs-ink); border-color: var(--gs-ink);}
[data-testid="stRadioGroup"][aria-orientation="horizontal"] [data-testid="stRadioOption"][data-selected="true"] p {color: #FFFFFF;}
[data-testid="stRadioGroup"][aria-orientation="horizontal"] [data-testid="stRadioOption"] p {font-size: .875rem; font-weight: 500;}

/* 상단 바: 얇게, 위에 붙어 있음 (스크롤해도), 반투명 + 흐림 (애플 스타일) */
.st-key-topbar {position: sticky; top: 0; z-index: 999; margin: -32px -40px 24px; padding: 6px 40px;
  width: calc(100% + 80px) !important; max-width: none !important; box-sizing: border-box;      /* 선이 화면 끝까지 */
  background: rgba(245,245,247,.82); backdrop-filter: saturate(180%) blur(20px);
  -webkit-backdrop-filter: saturate(180%) blur(20px); border-bottom: 1px solid var(--gs-line);}
.st-key-topbar [data-testid="stHorizontalBlock"] {gap: 16px;}
.gs-brand {font-size: .9375rem; font-weight: 500; letter-spacing: -0.01em; color: var(--gs-ink); white-space: nowrap;}
/* 가운데 탭: 알약 대신 글자 + 선택된 탭만 아래 얇은 밑줄 */
.st-key-page [data-testid="stRadioGroup"][aria-orientation="horizontal"] {justify-content: center; gap: 32px;}
.st-key-page [data-testid="stRadioGroup"][aria-orientation="horizontal"] [data-testid="stRadioOption"] {
  background: transparent; border: none; border-bottom: 1.5px solid transparent; border-radius: 0;
  padding: 8px 2px 6px; box-shadow: none; transform: none;}
.st-key-page [data-testid="stRadioGroup"][aria-orientation="horizontal"] [data-testid="stRadioOption"] p {
  color: var(--gs-sub); font-weight: 400; transition: color var(--gs-ease);}
.st-key-page [data-testid="stRadioGroup"][aria-orientation="horizontal"] [data-testid="stRadioOption"]:hover {
  transform: none; box-shadow: none;}
.st-key-page [data-testid="stRadioGroup"][aria-orientation="horizontal"] [data-testid="stRadioOption"]:hover p {color: var(--gs-ink);}
.st-key-page [data-testid="stRadioGroup"][aria-orientation="horizontal"] [data-testid="stRadioOption"][data-selected="true"] {
  background: transparent; border-bottom-color: var(--gs-ink);}
.st-key-page [data-testid="stRadioGroup"][aria-orientation="horizontal"] [data-testid="stRadioOption"][data-selected="true"] p {
  color: var(--gs-ink); font-weight: 500;}
/* 오른쪽 상태 pill: 연결되면 초록 점, 아니면 회색 점 */
.gs-status {display: flex; gap: 8px; justify-content: flex-end; align-items: center;}
.gs-pill {display: inline-flex; align-items: center; gap: 6px; padding: 4px 12px; border-radius: 999px;
  background: var(--gs-card); border: 1px solid var(--gs-line); font-size: .75rem; color: var(--gs-ink); white-space: nowrap;}
.gs-dot {display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: #C7C7CC;
  transition: background var(--gs-ease), box-shadow var(--gs-ease);}
.gs-dot.on {background: #34C759; box-shadow: 0 0 0 3px rgba(52,199,89,.16);}
.st-key-topbar [data-testid="stPopover"] button {padding: 3px 12px; min-height: 0; font-size: .75rem;
  white-space: nowrap; min-width: 64px;}
.st-key-topbar [data-testid="stPopover"] button p {overflow: visible; text-overflow: clip;}
/* 알림(toast)은 오른쪽 아래로 (상단 바의 상태 pill / Lab 메뉴를 가리지 않게) */
[data-testid="stToastContainer"] {top: auto !important; bottom: 24px;}

/* drawing 페이지: 같은 크기 카드 두 개 (흰 드로잉 / 검정 Blender) */
.gs-cardlabel {margin: 0 0 8px 4px;}
.st-key-drawcard [data-testid="stImage"] img, .st-key-blendercard [data-testid="stImage"] img {
  width: 100%; aspect-ratio: 4 / 3; object-fit: cover; border-radius: var(--gs-radius); box-shadow: var(--gs-shadow);}
.st-key-drawcard [data-testid="stImage"] img {background: #FFFFFF;}
.st-key-blendercard [data-testid="stImage"] img {background: var(--gs-dark);}
.gs-dark {aspect-ratio: 4 / 3; background: var(--gs-dark); border-radius: var(--gs-radius); box-shadow: var(--gs-shadow);
  display: flex; align-items: center; justify-content: center;}
.gs-dark span {font-family: var(--gs-mono); font-size: .6875rem; letter-spacing: .08em; text-transform: uppercase; color: #6E6E73;}
/* 제스처 칩: 알약, 인식되는 순간 지금 붓 색으로 잠깐 빛남 */
.gs-chips {display: flex; flex-wrap: wrap; gap: 6px; align-items: center;}
.gs-chip {position: relative; display: inline-flex; align-items: center; gap: 5px; padding: 5px 12px;
  border-radius: 999px; background: var(--gs-card); border: 1px solid var(--gs-line); font-size: .78rem;
  color: var(--gs-ink); white-space: nowrap; overflow: hidden;
  transition: box-shadow var(--gs-ease), border-color var(--gs-ease), transform var(--gs-ease);}
.gs-chip b {font-family: var(--gs-mono); font-weight: 500; font-size: .75rem; color: var(--gs-sub);}
.gs-chip-active {border-color: #C7C7CC;}
.gs-chip-flash {border-color: var(--glow); transform: translateY(-1px); animation: gs-glow 1.5s ease-out forwards;}
@keyframes gs-glow {
  0% {box-shadow: 0 0 0 4px color-mix(in srgb, var(--glow) 30%, transparent), 0 0 24px color-mix(in srgb, var(--glow) 60%, transparent);}
  100% {box-shadow: 0 0 0 2px color-mix(in srgb, var(--glow) 12%, transparent), 0 0 8px color-mix(in srgb, var(--glow) 20%, transparent);}}
.gs-chip-bar {position: absolute; left: 0; bottom: 0; height: 2px; background: var(--gs-ink);}
.gs-swatch {display: inline-block; width: 12px; height: 12px; border-radius: 50%;}
.gs-stroke {display: inline-block; width: 26px; border-radius: 4px;}
.gs-statusline {font-family: var(--gs-mono); font-size: .6875rem; letter-spacing: .06em; text-transform: uppercase;
  color: var(--gs-sub); margin-top: 8px;}
/* 톱니바퀴 설정 패널 (넓게) */
[data-testid="stPopoverBody"]:has(.st-key-tune_body) {width: 760px; max-width: 92vw; padding: 24px;}
.st-key-tune button > div > div[aria-hidden="true"] {display: none;}      /* 톱니 옆 ▾ 숨김: 아이콘만 */
.st-key-tune button {min-width: 40px; padding: 0 12px;}
.st-key-ctrlrow [data-testid="stRadioGroup"] {flex-wrap: nowrap;}          /* 스타일 알약은 한 줄로 */
.gs-tune-sec {margin: 16px 0 8px;}

/* 작은 기술 정보 라벨: Mono, 작게, 대문자 허용 */
.gs-mono {font-family: var(--gs-mono); font-size: .6875rem; letter-spacing: .06em;
  text-transform: uppercase; color: var(--gs-sub);}
code, pre {font-family: var(--gs-mono);}

/* 기존 화면 요소들 (새 색으로) */
.gs-title {font-size: 1rem; font-weight: 500; letter-spacing: -0.01em; padding-top: 8px; color: var(--gs-ink);}
.gs-h2 {font-size: 1.0625rem; font-weight: 500; margin: 0 0 16px; letter-spacing: -0.01em;}
.gs-note {color: var(--gs-sub); font-size: .9375rem; line-height: 1.6; padding: 40px 0; font-weight: 300;}
.gs-guide {display: flex; flex-direction: column; gap: 8px; margin-bottom: 16px;}
.gs-row {display: flex; align-items: center; gap: 12px; padding: 8px; border-radius: 16px; background: var(--gs-card);
         border: 1px solid var(--gs-line); transition: all var(--gs-ease);}
.gs-row img {width: 48px; height: 48px; border-radius: 12px; object-fit: cover; flex: none;}
.gs-txt {flex: 1; min-width: 0;}
.gs-name {font-size: .8125rem; font-weight: 500;}
.gs-does {font-size: .75rem; color: var(--gs-sub);}
.gs-active {border-color: #C7C7CC; box-shadow: var(--gs-shadow);}
.gs-flash {box-shadow: 0 0 0 3px rgba(29,29,31,.10), var(--gs-shadow-up); transform: translateY(-1px);}
.gs-bar {height: 3px; background: var(--gs-line); border-radius: 2px; margin-top: 4px;}
.gs-bar div {height: 3px; background: var(--gs-ink); border-radius: 2px;}
.gs-thumb {width: 100%; aspect-ratio: 4 / 3; object-fit: cover; border-radius: 16px; display: block;
           border: 2px solid transparent; transition: transform var(--gs-ease), box-shadow var(--gs-ease);}
.gs-thumb:hover {transform: translateY(-2px); box-shadow: var(--gs-shadow-up);}
.gs-sel {border-color: var(--gs-ink);}
.gs-tl {position: relative; height: 26px; margin-top: 4px;}
.gs-tl-line {position: absolute; left: 0; right: 0; top: 12px; height: 1px; background: var(--gs-line);}
.gs-tl-axis {display: flex; justify-content: space-between; font-family: var(--gs-mono); font-size: .6875rem; color: var(--gs-sub);}
.gs-info {display: grid; grid-template-columns: 1fr 1fr; gap: 8px 24px; font-size: .8125rem; margin-top: 16px;}
.gs-info span:first-child {display: block; font-family: var(--gs-mono); font-size: .625rem; letter-spacing: .06em;
  text-transform: uppercase; color: var(--gs-sub); margin-bottom: 2px;}
/* archive 페이지: 왼쪽 어두운 캔버스(화면 끝까지) + 오른쪽 밝은 패널 (따로 스크롤) */
[data-testid="stMainBlockContainer"]:has(.st-key-archpage, .st-key-mappage) {padding-bottom: 0;}
[data-testid="stMain"]:has(.st-key-archpage, .st-key-mappage) {overflow-y: hidden;}       /* 페이지는 고정, 오른쪽 패널만 스크롤 */
.st-key-archpage, .st-key-mappage {margin: -40px -40px 0; width: calc(100% + 80px) !important; max-width: none !important;}
.st-key-archpage [data-testid="stHorizontalBlock"]:has(.st-key-archpanel),
.st-key-mappage [data-testid="stHorizontalBlock"]:has(.st-key-mappanel) {gap: 0;}
.st-key-archpanel, .st-key-mappanel {height: calc(100vh - 69px) !important; max-height: calc(100vh - 69px); overflow-y: auto;
  padding: 28px 40px 48px; box-sizing: border-box; flex-wrap: nowrap; overscroll-behavior: contain;}
.st-key-archhead, .st-key-archrow {justify-content: space-between;}
.st-key-archhead [data-testid="stMarkdownContainer"] p, .st-key-archhead .gs-mono {margin: 0;}
.gs-display {font-size: 2rem; font-weight: 300; letter-spacing: -0.02em; line-height: 1.15; margin: 6px 0 16px;
  color: var(--gs-ink);}
.gs-lede {font-size: .9375rem; font-weight: 300; line-height: 1.65; color: var(--gs-sub); margin: 0 0 24px;}
.gs-meta {display: grid; grid-template-columns: 104px 1fr; gap: 10px 16px; padding: 16px 0; margin: 16px 0;
  border-top: 1px solid var(--gs-line); border-bottom: 1px solid var(--gs-line); font-size: .8125rem; color: var(--gs-ink);}
.gs-meta > span {font-family: var(--gs-mono); font-size: .6875rem; letter-spacing: .06em; text-transform: uppercase;
  color: var(--gs-sub); padding-top: 2px;}
/* map 페이지: 왼쪽 어두운 면 (Archive 캔버스와 같은 바탕 + 격자) */
.st-key-mapstage {position: relative; height: calc(100vh - 69px) !important; flex: 0 0 auto !important; background-color: var(--gs-dark);
  background-image: linear-gradient(#1C1C1C 1px, transparent 1px), linear-gradient(90deg, #1C1C1C 1px, transparent 1px);
  background-size: 40px 40px; justify-content: center; padding: 72px 40px 88px; box-sizing: border-box; overflow: hidden;}
.st-key-mapstage [data-testid="stImage"] img, .st-key-mapstage video {width: 100%; height: calc(100vh - 69px - 160px);
  object-fit: contain; border-radius: 12px; background: transparent;}
.gs-stage-label {position: absolute; left: 18px; top: 18px; padding: 7px 12px; border-radius: 999px;
  background: rgba(10,10,10,.72); font-family: var(--gs-mono); font-size: .6875rem; letter-spacing: .08em;
  text-transform: uppercase; color: #6E6E73;}
.st-key-mapstage [data-testid="stElementContainer"]:has(.gs-stage-label) {position: absolute; left: 0; top: 0;}
.st-key-mapview {position: absolute !important; left: 24px; bottom: 24px; width: auto !important; z-index: 2;}
.st-key-mapview [data-testid="stRadioGroup"] {padding: 4px; gap: 2px; background: rgba(28,28,30,.85);
  border: 1px solid #2C2C2E; border-radius: 999px; flex-wrap: nowrap;}
.st-key-mapview [data-testid="stRadioOption"] {background: transparent !important; border: 0 !important; color: #AEAEB2 !important;}
.st-key-mapview [data-testid="stRadioOption"] * {color: inherit !important;}
.st-key-mapview [data-testid="stRadioOption"][data-selected="true"] {background: #EDEDED !important; color: #0A0A0A !important;}
.gs-soon {text-align: center; color: #EDEDED; position: relative;}
.gs-soon span, .gs-soon p {font-family: var(--gs-mono); font-size: .6875rem; letter-spacing: .08em;
  text-transform: uppercase; color: #6E6E73; margin: 0;}
.gs-soon div {font-size: 2.75rem; font-weight: 300; letter-spacing: -0.02em; margin: 12px 0 14px;}
.gs-busy {display: block; width: 160px; height: 2px; margin: 24px auto 0; background: #2C2C2E; position: relative;
  overflow: hidden; border-radius: 2px;}
.gs-busy::after {content: ""; position: absolute; top: 0; left: -40%; width: 40%; height: 100%; background: #EDEDED;
  animation: gs-slide 1.4s ease-in-out infinite;}
@keyframes gs-slide {to {left: 100%;}}
.gs-faint {font-family: var(--gs-mono); font-size: .6875rem; color: var(--gs-sub);}
[data-testid^="stBaseButton"]:disabled {opacity: .35; cursor: not-allowed;}      /* 못 누르는 버튼은 흐리게 */
.gs-hint {margin-top: 16px;}
.st-key-mappanel .gs-hint {margin-bottom: 20px;}
.gs-sec {margin: 24px 0 8px;}
.st-key-archrender img, .st-key-archvideo video, .st-key-archdrawing img {width: 100%; border-radius: var(--gs-radius);
  display: block;}
.st-key-archrender img {aspect-ratio: 4 / 3; object-fit: cover; background: var(--gs-dark);}
.st-key-archvideo video {background: #FFFFFF; box-shadow: var(--gs-shadow);}
.st-key-archdrawing img {background: #FFFFFF; box-shadow: var(--gs-shadow);}
.gs-sw {display: inline-block; width: 14px; height: 14px; border-radius: 50%; margin-right: 4px;}
</style>
"""

# ════════════════════════════════════════════
#  상단 바: 왼쪽 이름 / 가운데 Drawing·Archive·Map 탭 / 오른쪽 상태 pill (카메라, Blender) + Lab 메뉴
# ════════════════════════════════════════════
PAGES = ["drawing", "archive", "map"]
LAB = ["off", "Perform", "Archive (search)", "Pose Game", "Live Drawing", "Meme Mirror"]
NAV = {}                                        # 상태 pill 자리 (drawing 카메라 루프가 직접 바꿈)


def status_pills(cam_on, link):
    """● Camera  ● Blender connected : 켜져/연결돼 있으면 초록 점, 아니면 회색 점"""
    if link is None:
        b_text, b_on = "Blender off", False
    elif link.online:
        b_text, b_on = "Blender connected", True
    elif link.online is None:
        b_text, b_on = "Blender connecting…", False
    else:
        b_text, b_on = "Blender offline", False
    dot = lambda on: f"<i class='gs-dot{' on' if on else ''}'></i>"
    return (f"<div class='gs-status'><span class='gs-pill'>{dot(cam_on)}Camera</span>"
            f"<span class='gs-pill'>{dot(b_on)}{b_text}</span></div>")


def nav_link():
    """상태 표시용 Blender 연결 (drawing 페이지에서 Blender 를 끄면 None)"""
    return get_blender_link() if st.session_state.get("hand_blender", True) else None


def show_nav_status(cam_on, link):
    """카메라 루프 안에서 상태 pill 바꾸기"""
    box = NAV.get("status")
    if box is not None:
        box.markdown(status_pills(cam_on, link), unsafe_allow_html=True)


@st.fragment(run_every=3)
def nav_status_live():
    """카메라 루프가 안 돌 때: 3초마다 Blender 연결 상태 다시 확인"""
    st.markdown(status_pills(False, nav_link()), unsafe_allow_html=True)


def leave_lab():
    st.session_state.lab = "off"


def top_bar():
    with st.container(key="topbar"):
        left, mid, right = st.columns([1, 1.3, 1], vertical_alignment="center")
        left.markdown("<div class='gs-brand'>Gesture Meme Archive</div>", unsafe_allow_html=True)
        page = mid.radio("page", PAGES, format_func=str.capitalize, horizontal=True,
                         label_visibility="collapsed", key="page", on_change=leave_lab)
        r1, r2 = right.columns([4, 1], vertical_alignment="center", gap="small")
        NAV["status"] = r1.empty()
        with r2.popover("Lab"):
            st.selectbox("Earlier experiments", LAB, key="lab")
    return page


st.set_page_config(page_title="Gesture Meme Archive", layout="wide", initial_sidebar_state="collapsed")
st.markdown(STYLE, unsafe_allow_html=True)

page = top_bar()
lab = st.session_state.get("lab", "off")
if lab == "off" and page == "drawing" and st.session_state.get("hand_cam"):
    show_nav_status(True, nav_link())                  # 카메라 루프가 계속 바꿈 (같은 자리)
else:
    with NAV["status"].container():
        nav_status_live()

if lab == "off":
    if page == "drawing":
        hand_tools_page()
    elif page == "archive":
        archive_sculptures_page()
    else:
        map_page()
else:
    l1, l2 = st.columns([6, 1], vertical_alignment="center")
    l1.markdown(f"<div class='gs-mono'>Lab · {lab}</div>", unsafe_allow_html=True)
    l2.button("Back", key="lab_back", on_click=leave_lab)
    if lab in ("Archive (search)", "Pose Game"):
        data = load_dataset()
        labels = load_labels(LABELS_FILE.stat().st_mtime if LABELS_FILE.exists() else 0)
    if lab == "Perform":
        perform_page()
    elif lab == "Archive (search)":
        archive_page(data, labels)
    elif lab == "Pose Game":
        game_page(data, labels)
    elif lab == "Live Drawing":
        drawing_page()
    else:
        meme_mirror_page()
