r"""
Gesture Live — 웹캠 제스처를 감지해서 TouchDesigner에 콜라주 신호 보내기

흐름: 웹캠 → MediaPipe(얼굴 표정 / 손 관절 인식) → 내가 정한 규칙으로 제스처 판단
      → 제스처가 잠깐 유지되면 collage\index.json 에서 그 포즈의 SAM 조각 + 원본 영상 고르기
      → OSC로 TouchDesigner에 전송 (주소 /burst)

감지하는 제스처 (폴더 8개 전부)
    wink          한쪽 눈만 감기
    eye_roll      두 눈을 위로 굴리기
    thumbs_up     엄지척
    finger_heart  손가락 하트 (엄지·검지 교차, 나머지 손가락 접기)
    heart_hands   두 손으로 큰 하트 (두 검지 끝·두 엄지 끝 맞대기)
    clapping      박수 (두 손이 떨어졌다가 붙는 순간)
    facepalm      손바닥으로 얼굴 가리기
    shrug         두 손 활짝 펴서 양옆으로 벌리기

실행 (PowerShell):
    cd "$HOME\Downloads\giphy_gestures"
    live_env\Scripts\python.exe gesture_live.py
    (데이터 폴더가 다른 곳이면: $env:GIPHY_DATA = "D:\...\giphy_gestures")

창이 뜨면:
    q 또는 ESC  : 끄기
    1 ~ 9       : 제스처 없이 포즈 1~9번 콜라주를 바로 터뜨리기 (TouchDesigner 연결 테스트용)
"""
import csv
import json
import os
import random
import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from pythonosc.udp_client import SimpleUDPClient

# ───────────────────────── 설정 ─────────────────────────
# 데이터 폴더: 기본 = 이 PC 의 Downloads\giphy_gestures. 다른 곳이면 환경변수 GIPHY_DATA 로 바꾸기
DATA_ROOT = Path(os.environ.get("GIPHY_DATA") or Path.home() / "Downloads" / "giphy_gestures")
INDEX_FILE = DATA_ROOT / "workshop_outputs" / "collage" / "index.json"
CHECKPOINTS_DIR = DATA_ROOT / "checkpoints"

TD_HOST, TD_PORT = "127.0.0.1", 7000   # TouchDesigner OSC In DAT 포트와 같아야 해요
CAMERA_INDEX = 0                       # 웹캠이 안 잡히면 1로

# 감지한 제스처 → 내 포즈 폴더 이름. None이면 무시해요.
GESTURE_TO_FOLDER = {
    "wink": "wink",
    "eye_roll": "eye_roll",
    "Thumb_Up": "thumbs_up",
    "finger_heart": "finger_heart",
    "heart_hands": "heart_hands",
    "clapping": "clapping",
    "facepalm": "facepalm",
    "shrug": "shrug",
    # 폴더는 없지만 쓰고 싶으면 폴더 이름을 넣기
    "mouth_open": None,
    "smile": None,
    "Victory": None,
    "Pointing_Up": None,
    "ILoveYou": None,
}

# 먼저 확인하는 순서 (위에 있을수록 우선)
GESTURE_PRIORITY = [
    "heart_hands", "clapping", "shrug",          # 두 손 제스처
    "wink", "eye_roll",                          # 얼굴
    "finger_heart", "Thumb_Up", "Victory", "Pointing_Up", "ILoveYou",   # 한 손
    "facepalm", "mouth_open", "smile",
]

# ── 감지 기준 (화면 왼쪽 위 점수를 보면서 조절하세요) ──
WINK_CLOSED = 0.50      # 감은 눈 점수가 이보다 높고
WINK_OPEN = 0.25        # 뜬 눈 점수가 이보다 낮으면 → 윙크
EYE_ROLL = 0.45         # 두 눈의 '위를 보는' 점수 평균
MOUTH_OPEN = 0.60
SMILE = 0.70
HAND_MIN_SCORE = 0.60   # 엄지척 등 기본 손동작의 최소 확신도

# 손 크기(손목~가운데 손가락 뿌리 길이)를 1로 봤을 때의 거리 기준
FINGER_HEART_TOUCH = 0.45   # 엄지 끝과 검지 끝이 이만큼 가까우면 '맞닿음'
HEART_TOUCH = 0.70          # 두 손 하트: 두 검지 끝, 두 엄지 끝 사이 거리
CLAP_FAR = 2.2              # 박수: 두 손바닥이 이만큼 떨어져 있다가
CLAP_NEAR = 1.3             #       이만큼 가까워지면 박수 한 번
SHRUG_SPREAD = 4.0          # 으쓱: 두 손바닥 사이 가로 거리
FACEPALM_HAND_TO_FACE = 0.35  # 페이스팜: 손 크기가 얼굴 너비의 이 비율 이상 (얼굴 가까이)

HOLD_FRAMES = 5         # 같은 제스처가 연속 몇 프레임 유지되면 발사할지
GESTURE_HOLD = {"clapping": 1, "facepalm": 4, "shrug": 8}   # 제스처별로 따로 (박수는 순간 동작이라 1)
COOLDOWN_SECONDS = 1.5  # 한 번 발사한 뒤 쉬는 시간
PIECES_PER_BURST = 12   # 한 번에 보낼 조각 수 (TouchDesigner 슬롯 수 N과 맞추기)

# ── 밈 창 (웹캠 옆에 그 제스처의 밈 띄우기) ──
MEME_PANEL = True       # False면 웹캠 화면만
CATALOG_CSV = DATA_ROOT / "workshop_outputs" / "catalog_with_clip.csv"
MEME_MIN_MATCH = 0.3    # CLIP 라벨 일치도가 이보다 높은 밈만 (노트북 3번에서 만든 점수)
MEME_TOP_CLIPS = 15     # 포즈마다 점수 높은 순으로 몇 개 중에서 고를지
MEME_FPS = 5            # 밈 프레임이 바뀌는 속도 (움짤처럼)
WINDOW_WIDTH = 1600     # 창 전체 가로 크기(px). 화면보다 크면 줄이기

MODEL_URLS = {
    "face_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "gesture_recognizer.task":
        "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
}

# 손 관절 번호 (MediaPipe 21개 점)
WRIST = 0
THUMB_TIP = 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_PIP, RING_TIP = 14, 16
PINKY_PIP, PINKY_TIP = 18, 20
PALM = [0, 5, 9, 13, 17]


# ───────────────────────── 준비 ─────────────────────────
def model_bytes(name):
    """MediaPipe 모델 파일을 처음 한 번 내려받고, 내용을 bytes로 읽기.
    (Windows 한글 경로에서는 MediaPipe가 파일 경로를 못 여는 경우가 있어서 bytes로 넘겨요)"""
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    path = CHECKPOINTS_DIR / name
    if not path.exists():
        print(f"모델 내려받는 중: {name}")
        urllib.request.urlretrieve(MODEL_URLS[name], path)
    return path.read_bytes()


def load_index():
    if not INDEX_FILE.exists():
        raise FileNotFoundError(f"{INDEX_FILE} 가 없어요. 노트북 8번 셀을 먼저 실행하세요.")
    index = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
    index = {name: entry for name, entry in index.items() if entry["pieces"] or entry["videos"]}
    for gesture, folder in GESTURE_TO_FOLDER.items():
        if folder is not None and folder not in index:
            print(f"⚠ '{gesture}' → '{folder}' 폴더가 index.json에 없어요. 있는 폴더: {', '.join(index)}")
    return index


def create_detectors():
    face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes("face_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
    ))
    hands = vision.GestureRecognizer.create_from_options(vision.GestureRecognizerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes("gesture_recognizer.task")),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    ))
    return face, hands


def open_camera():
    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        raise RuntimeError("웹캠을 열 수 없어요. 다른 프로그램(Zoom 등)이 쓰고 있는지 보거나 CAMERA_INDEX를 1로 바꿔보세요.")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return camera


# ───────────────────────── 손 모양 계산 ─────────────────────────
def to_pixels(landmarks, width, height):
    """MediaPipe 점(0~1 비율) → 픽셀 좌표 배열 (가로세로 비율이 달라서 픽셀로 바꿔서 거리 계산)"""
    return np.array([[p.x * width, p.y * height] for p in landmarks], dtype=float)


def dist(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def hand_size(pts):
    return dist(pts[WRIST], pts[MIDDLE_MCP]) + 1e-6


def palm_center(pts):
    return pts[PALM].mean(axis=0)


def is_curled(pts, tip, pip):
    """손가락 끝이 가운데 마디보다 손목에 더 가까우면 접힌 것"""
    return dist(pts[tip], pts[WRIST]) < dist(pts[pip], pts[WRIST])


def is_open_hand(pts):
    return not any(is_curled(pts, tip, pip) for tip, pip in
                   ((INDEX_TIP, INDEX_PIP), (MIDDLE_TIP, MIDDLE_PIP), (RING_TIP, RING_PIP), (PINKY_TIP, PINKY_PIP)))


def is_finger_heart(pts):
    """엄지 끝과 검지 끝이 맞닿고, 가운데·약지·새끼는 접혀 있고, 검지는 주먹처럼 말려 있지 않음"""
    size = hand_size(pts)
    touching = dist(pts[THUMB_TIP], pts[INDEX_TIP]) < FINGER_HEART_TOUCH * size
    others_curled = all(is_curled(pts, tip, pip) for tip, pip in
                        ((MIDDLE_TIP, MIDDLE_PIP), (RING_TIP, RING_PIP), (PINKY_TIP, PINKY_PIP)))
    index_out = dist(pts[INDEX_TIP], pts[WRIST]) > dist(pts[INDEX_MCP], pts[WRIST]) * 1.05
    return touching and others_curled and index_out


def is_heart_hands(a, b):
    """두 검지 끝끼리, 두 엄지 끝끼리 맞닿고, 검지가 엄지보다 위 (하트 모양)"""
    size = (hand_size(a) + hand_size(b)) / 2
    index_touch = dist(a[INDEX_TIP], b[INDEX_TIP]) < HEART_TOUCH * size
    thumb_touch = dist(a[THUMB_TIP], b[THUMB_TIP]) < HEART_TOUCH * size
    index_above = (a[INDEX_TIP][1] + b[INDEX_TIP][1]) / 2 < (a[THUMB_TIP][1] + b[THUMB_TIP][1]) / 2
    wrists_apart = dist(a[WRIST], b[WRIST]) > 1.0 * size
    return index_touch and thumb_touch and index_above and wrists_apart


def fingers_point_up(pts):
    """손목→가운데 손가락 끝 방향이 위쪽이면 True (박수 준비 자세)"""
    v = pts[MIDDLE_TIP] - pts[WRIST]
    return v[1] < -0.6 * (np.linalg.norm(v) + 1e-6)


def is_shrug(a, b):
    """두 손 활짝 펴고, 양옆으로 넓게 벌리고, 높이는 비슷하고, 손가락이 위가 아니라 옆·앞을 향함
    (손가락이 위를 향하면 박수 준비 자세라서 제외)"""
    size = (hand_size(a) + hand_size(b)) / 2
    ca, cb = palm_center(a), palm_center(b)
    spread = abs(ca[0] - cb[0]) > SHRUG_SPREAD * size
    level = abs(ca[1] - cb[1]) < 1.5 * size
    sideways = not fingers_point_up(a) and not fingers_point_up(b)
    return is_open_hand(a) and is_open_hand(b) and spread and level and sideways


# ───────────────────────── 감지 ─────────────────────────
class GestureDetector:
    """매 프레임 얼굴·손 결과를 받아서 제스처 이름을 돌려줘요. 박수처럼 시간이 필요한 건 기억해 둬요."""

    def __init__(self):
        self.clap_history = deque()   # (시간, 두 손 거리)
        self.face_box = None          # 마지막으로 본 얼굴 위치 (손이 얼굴을 가려도 잠깐 기억)
        self.face_seen_at = -10.0

    def update(self, face_result, hand_result, now, width, height):
        found = set()
        info = {"scores": {}, "hands": [], "clap": None, "face_box": None}

        # 얼굴
        if face_result.face_blendshapes:
            scores = {c.category_name: c.score for c in face_result.face_blendshapes[0]}
            info["scores"] = scores
            left, right = scores.get("eyeBlinkLeft", 0), scores.get("eyeBlinkRight", 0)
            if max(left, right) > WINK_CLOSED and min(left, right) < WINK_OPEN:
                found.add("wink")
            if (scores.get("eyeLookUpLeft", 0) + scores.get("eyeLookUpRight", 0)) / 2 > EYE_ROLL:
                found.add("eye_roll")
            if scores.get("jawOpen", 0) > MOUTH_OPEN:
                found.add("mouth_open")
            if (scores.get("mouthSmileLeft", 0) + scores.get("mouthSmileRight", 0)) / 2 > SMILE:
                found.add("smile")
        if face_result.face_landmarks:
            pts = to_pixels(face_result.face_landmarks[0], width, height)
            self.face_box = (*pts.min(axis=0), *pts.max(axis=0))
            self.face_seen_at = now
            info["face_box"] = self.face_box

        # 손
        hands = [to_pixels(h, width, height) for h in hand_result.hand_landmarks]
        info["hands"] = hands
        for gestures in hand_result.gestures:
            if gestures and gestures[0].category_name != "None" and gestures[0].score >= HAND_MIN_SCORE:
                found.add(gestures[0].category_name)
        for pts in hands:
            if is_finger_heart(pts):
                found.add("finger_heart")
            if self._covers_face(pts, now):
                found.add("facepalm")

        if len(hands) >= 2:
            a, b = hands[0], hands[1]
            if is_heart_hands(a, b):
                found.add("heart_hands")
            if is_shrug(a, b):
                found.add("shrug")
            gap = dist(palm_center(a), palm_center(b)) / ((hand_size(a) + hand_size(b)) / 2)
            info["clap"] = gap
            self.clap_history.append((now, gap))
        while self.clap_history and now - self.clap_history[0][0] > 1.0:
            self.clap_history.popleft()
        if self._clapped(now):
            found.add("clapping")
            self.clap_history.clear()

        info["found"] = sorted(found)
        for gesture in GESTURE_PRIORITY:
            if gesture in found and GESTURE_TO_FOLDER.get(gesture):
                return gesture, info
        return None, info

    def _covers_face(self, pts, now):
        if self.face_box is None or now - self.face_seen_at > 1.0:
            return False
        x0, y0, x1, y1 = self.face_box
        face_width = x1 - x0
        margin = 0.1 * face_width
        cx, cy = palm_center(pts)
        inside = x0 - margin < cx < x1 + margin and y0 - margin < cy < y1 + margin
        return inside and hand_size(pts) > FACEPALM_HAND_TO_FACE * face_width

    def _clapped(self, now):
        """1초 안에 '멀리 떨어짐' 다음에 '가까이 붙음'이 있었고, 붙은 게 방금(0.2초 안)이면 박수"""
        far_times = [t for t, gap in self.clap_history if gap > CLAP_FAR]
        near_times = [t for t, gap in self.clap_history if gap < CLAP_NEAR]
        return bool(far_times and near_times and max(near_times) > min(far_times) and now - max(near_times) < 0.2)


# ───────────────────────── 발사 ─────────────────────────
def burst(client, index, folder, last_video):
    entry = index[folder]
    pieces = random.sample(entry["pieces"], min(PIECES_PER_BURST, len(entry["pieces"])))
    videos = [v for v in entry["videos"] if v != last_video] or entry["videos"]
    video = random.choice(videos) if videos else ""
    client.send_message("/burst", [folder, video] + pieces)
    print(f"💥 {folder}: 조각 {len(pieces)}개" + (f", 영상 {Path(video).name}" if video else ""))
    return video


def read_image(path):
    """한글 경로에서도 읽히게 이미지 읽기 (cv2.imread는 Windows 한글 경로에서 실패해요)"""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


class MemePanel:
    """웹캠 옆에 띄울 밈 창. 노트북에서 뽑은 프레임들을 움짤처럼 돌려 보여줘요."""

    def __init__(self):
        self.clips = {}       # 포즈 → [프레임 경로 목록(장면 순서), ...]  (CLIP 점수 높은 순)
        self.cache = {}
        self.frames, self.folder, self.shown_at, self.last_clip = [], "", 0.0, None
        if not CATALOG_CSV.exists():
            print(f"⚠ {CATALOG_CSV.name} 가 없어서 밈 창을 비워둘게요 (노트북 3번 셀 실행 필요)")
            return
        groups = {}
        with open(CATALOG_CSV, encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                key = (row["category"], row["clip_id"])
                match = float(row["label_match"]) if row.get("label_match") not in (None, "", "nan") else 0.0
                group = groups.setdefault(key, {"match": 0.0, "frames": []})
                group["match"] = max(group["match"], match)
                group["frames"].append((int(row["frame_index"]), row["frame_path"]))
        for (category, _), group in groups.items():
            frames = [path for _, path in sorted(group["frames"])]
            self.clips.setdefault(category, []).append((group["match"], frames))
        for category, items in self.clips.items():
            items.sort(key=lambda item: item[0], reverse=True)
            good = [frames for match, frames in items if match >= MEME_MIN_MATCH]
            self.clips[category] = (good or [frames for _, frames in items])[:MEME_TOP_CLIPS]

    def show(self, folder, now):
        options = [clip for clip in self.clips.get(folder, []) if clip is not self.last_clip] or self.clips.get(folder, [])
        if not options:
            return
        self.last_clip = random.choice(options)
        self.frames, self.folder, self.shown_at = self.last_clip, folder, now

    def _image(self, path):
        if path not in self.cache:
            self.cache[path] = read_image(path)
        return self.cache[path]

    def render(self, height, width, now):
        panel = np.full((height, width, 3), 245, np.uint8)
        if not self.frames:
            cv2.putText(panel, "make a gesture!", (40, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (120, 120, 120), 2)
            return panel
        image = self._image(self.frames[int((now - self.shown_at) * MEME_FPS) % len(self.frames)])
        if image is None:
            return panel
        scale = min(width / image.shape[1], (height - 60) / image.shape[0])
        resized = cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)))
        top, left = 60 + (height - 60 - resized.shape[0]) // 2, (width - resized.shape[1]) // 2
        panel[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
        cv2.putText(panel, self.folder, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (40, 40, 40), 2)
        return panel


def draw_overlay(frame, info, current, hold, need, message):
    """미리보기 창에 점수·손 관절·얼굴 박스 표시 (OpenCV 글자는 영어만 돼요)"""
    if info["face_box"] is not None:
        x0, y0, x1, y1 = (int(v) for v in info["face_box"])
        cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 3)
    for pts in info["hands"]:
        for x, y in pts.astype(int):
            cv2.circle(frame, (x, y), 4, (0, 255, 255), -1)
    scores = info["scores"]
    rows = [
        ("eyeBlinkLeft", scores.get("eyeBlinkLeft", 0)),
        ("eyeBlinkRight", scores.get("eyeBlinkRight", 0)),
        ("eyeLookUp", (scores.get("eyeLookUpLeft", 0) + scores.get("eyeLookUpRight", 0)) / 2),
        ("jawOpen", scores.get("jawOpen", 0)),
        ("smile", (scores.get("mouthSmileLeft", 0) + scores.get("mouthSmileRight", 0)) / 2),
    ]
    for i, (label, value) in enumerate(rows):
        y = 30 + i * 28
        cv2.rectangle(frame, (12, y - 14), (12 + int(200 * value), y + 4), (0, 200, 255), -1)
        cv2.putText(frame, f"{label} {value:.2f}", (220, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    y = 30 + len(rows) * 28
    clap = f"{info['clap']:.1f}" if info["clap"] is not None else "-"
    cv2.putText(frame, f"hands {len(info['hands'])}  clap gap {clap}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, "seen: " + (", ".join(info["found"]) or "-"), (12, y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"detected: {current or '-'}  hold {hold}/{need}", (12, y + 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, message, (12, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)


def main():
    index = load_index()
    folders = list(index)
    print("포즈 목록 (숫자키로 테스트):", ", ".join(f"{i + 1}={name}" for i, name in enumerate(folders[:9])))
    client = SimpleUDPClient(TD_HOST, TD_PORT)
    face, hands = create_detectors()
    camera = open_camera()
    detector = GestureDetector()
    meme = MemePanel() if MEME_PANEL else None

    current, hold = None, 0
    last_fire, last_video, last_timestamp = 0.0, "", -1
    message = ""
    started = time.perf_counter()
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("웹캠 화면을 읽지 못했어요.")
                break
            frame = cv2.flip(frame, 1)   # 거울처럼
            height, width = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp = max(int((time.perf_counter() - started) * 1000), last_timestamp + 1)
            last_timestamp = timestamp
            now = time.perf_counter()

            gesture, info = detector.update(
                face.detect_for_video(image, timestamp),
                hands.recognize_for_video(image, timestamp),
                now, width, height,
            )

            hold = hold + 1 if gesture and gesture == current else (1 if gesture else 0)
            current = gesture
            need = GESTURE_HOLD.get(gesture, HOLD_FRAMES)
            if gesture and hold >= need and now - last_fire > COOLDOWN_SECONDS:
                folder = GESTURE_TO_FOLDER[gesture]
                if folder in index:
                    last_video = burst(client, index, folder, last_video)
                    message = f"BURST: {gesture}"
                    last_fire = now
                    if meme:
                        meme.show(folder, now)

            draw_overlay(frame, info, current, hold, need, message)
            view = frame
            if meme:
                view = np.hstack([frame, meme.render(height, int(height * 0.9), now)])
            if view.shape[1] > WINDOW_WIDTH:
                view = cv2.resize(view, (WINDOW_WIDTH, int(view.shape[0] * WINDOW_WIDTH / view.shape[1])))
            cv2.imshow("Gesture Live  (q = quit, 1-9 = test)", view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if ord("1") <= key <= ord("9") and key - ord("1") < len(folders):
                folder = folders[key - ord("1")]
                last_video = burst(client, index, folder, last_video)
                message = f"TEST: {folder}"
                if meme:
                    meme.show(folder, now)
    finally:
        camera.release()
        cv2.destroyAllWindows()
        face.close()
        hands.close()


if __name__ == "__main__":
    main()
