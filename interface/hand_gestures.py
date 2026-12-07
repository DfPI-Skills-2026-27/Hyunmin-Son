"""
손 제스처 = 그리기 도구 (MediaPipe Gesture Recognizer)
- 👍 엄지척(1.0초)  → 완성 (아카이브 저장)
- 👎 엄지 아래(0.6초) → 되돌리기
- 🫶 손하트(0.5초)   → 굵기 바꾸기
- 👏 박수(0.4초)     → 색 바꾸기
몸 뼈대/드로잉은 지금처럼 YOLO, 손 제스처만 MediaPipe.

손 크기 hs = 손목(0) ~ 가운데손가락 뿌리(9) 거리 → 멀리 서 있어도 같은 규칙이 통하게 모든 거리를 hs 로 나눔

직접 테스트:  python hand_gestures.py  (밈 영상/사진으로 4가지가 잡히는지)
"""
import time
import urllib.request
import os
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
             "gesture_recognizer/float16/1/gesture_recognizer.task")
MODEL_FILE = HERE / "gesture_recognizer.task"

# ── 도구 이름 (코드 안) → 화면에 보일 이름, 기능, 유지 시간, 피드백 밈 폴더 ──
TOOLS = {
    "heart":       {"label": "🫶 Hand heart", "does": "thickness", "hold": 0.5, "meme": "heart_hands"},
    "thumbs_down": {"label": "👎 Thumbs down", "does": "undo",      "hold": 0.6, "meme": "thumbs_down"},
    "thumbs_up":   {"label": "👍 Thumbs up",   "does": "finish",    "hold": 1.0, "meme": "thumbs_up"},
    "clap":        {"label": "👏 Clap",        "does": "colour",    "hold": 0.4, "meme": "clapping"},
}
PRIORITY = ["heart", "thumbs_down", "thumbs_up", "clap"]   # 동시에 여러 개면 앞에 있는 것
THUMB_SCORE = 0.6          # Thumb_Up / Thumb_Down 확신도 이 이상만
HEART_INDEX = 0.5          # 손하트: 두 검지 끝 거리 < 0.5·hs
HEART_THUMB = 0.8          # 손하트: 두 엄지 끝 거리 < 0.8·hs (엄지가 살짝 떨어진 하트도 많아서 검지보다 느슨하게)
CLAP_PALM = 1.0            # 박수: 두 손바닥 중심 거리 < 1.0·hs
CLAP_WRIST = 0.5           # 박수(보조): YOLO 두 손목 거리 < 0.5·어깨너비
COOLDOWN = 1.0             # 발동 후 이만큼은 다시 안 됨 (초)
EVERY = 2                  # 손 인식은 몇 프레임에 한 번 (화면이 느려지지 않게)

# 손 21점 연결선 (그리기용)
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
              (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


# ════════════════════════════════════════════
# 1. 손 읽기: 모델 불러오기 + 프레임에서 손 찾기
# ════════════════════════════════════════════
def load_recognizer():
    """MediaPipe 제스처 모델 (처음 한 번 자동 다운로드, 약 8MB)"""
    from mediapipe.tasks.python import BaseOptions, vision
    if not MODEL_FILE.exists():
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
    options = vision.GestureRecognizerOptions(
        base_options=BaseOptions(model_asset_buffer=MODEL_FILE.read_bytes()),
        running_mode=vision.RunningMode.VIDEO,      # 영상 모드: 프레임 사이를 이어서 추적 → 더 안정적
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.GestureRecognizer.create_from_options(options)


class HandReader:
    """
    매 프레임 read() → 손 목록. 실제 인식은 EVERY 프레임마다 한 번 (나머지는 직전 결과 재사용)
    손 하나 = {"pts": 21x2 픽셀 좌표, "gesture": 'Thumb_Up' 등, "score": 0~1, "hs": 손 크기(px)}
    """
    def __init__(self):
        import mediapipe as mp
        self.mp = mp
        self.model = load_recognizer()
        self.start = time.time()
        self.last_ts = -1
        self.n = 0
        self.hands = []
        self.ms = 0.0                                  # 마지막 인식에 걸린 시간 (화면 표시용)

    def read(self, frame_bgr):
        """frame_bgr = YOLO 용으로 줄이기 전의 원본 프레임 (손이 작으면 인식이 약해서)"""
        self.n += 1
        if (self.n - 1) % EVERY:
            return self.hands
        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        ts = max(int((time.time() - self.start) * 1000), self.last_ts + 1)   # 영상 모드는 시간이 늘 증가해야 함
        self.last_ts = ts
        t0 = time.perf_counter()
        r = self.model.recognize_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ts)
        self.ms = (time.perf_counter() - t0) * 1000
        hands = []
        for i, lms in enumerate(r.hand_landmarks):
            pts = np.array([[p.x * w, p.y * h] for p in lms], np.float32)
            g = r.gestures[i][0] if i < len(r.gestures) and r.gestures[i] else None
            hands.append({"pts": pts, "gesture": g.category_name if g else "None",
                          "score": float(g.score) if g else 0.0,
                          "hs": float(np.linalg.norm(pts[0] - pts[9])) or 1.0})
        self.hands = hands
        return hands


# ════════════════════════════════════════════
# 2. 손 모양 → 도구 이름 (판단 규칙)
# ════════════════════════════════════════════
def palm(hand):
    """손바닥 중심 = 손목(0), 검지 뿌리(5), 새끼 뿌리(17) 평균"""
    return hand["pts"][[0, 5, 17]].mean(0)


def classify(hands, person=None):
    """
    손 목록 (+ YOLO 뼈대, 박수 보조용) → 지금 하고 있는 도구 이름 또는 None
    우선순위: 손하트 > 엄지 아래 > 엄지척 > 박수
    """
    found = set()
    if len(hands) >= 2:
        a, b = sorted(hands, key=lambda x: -x["hs"])[:2]        # 가장 크게 보이는 두 손
        hs = (a["hs"] + b["hs"]) / 2
        thumbs = np.linalg.norm(a["pts"][4] - b["pts"][4]) / hs
        index = np.linalg.norm(a["pts"][8] - b["pts"][8]) / hs
        index_above = (a["pts"][8][1] + b["pts"][8][1]) < (a["pts"][4][1] + b["pts"][4][1])   # 화면은 위가 y 작음
        if thumbs < HEART_THUMB and index < HEART_INDEX and index_above:
            found.add("heart")
        elif np.linalg.norm(palm(a) - palm(b)) / hs < CLAP_PALM:
            found.add("clap")
    for hnd in hands:
        if hnd["gesture"] == "Thumb_Down" and hnd["score"] >= THUMB_SCORE:
            found.add("thumbs_down")
        if hnd["gesture"] == "Thumb_Up" and hnd["score"] >= THUMB_SCORE:
            found.add("thumbs_up")
    # 박수 보조: 손이 겹쳐서 MediaPipe 가 한 손만 잡을 때 → YOLO 두 손목이 가까우면 박수로 인정
    if len(hands) < 2 and person is not None and "heart" not in found:
        xy, conf = person
        if min(conf[5], conf[6], conf[9], conf[10]) > 0.5:
            sw = np.linalg.norm(xy[5] - xy[6])
            if sw > 1 and np.linalg.norm(xy[9] - xy[10]) / sw < CLAP_WRIST:
                found.add("clap")
    return next((t for t in PRIORITY if t in found), None)


# ════════════════════════════════════════════
# 3. 유지 → 발동 (ToolHold): 기존 GestureHold 와 같은 방식 + 쿨다운
# ════════════════════════════════════════════
class ToolHold:
    """
    같은 도구 모양을 TOOLS[...]['hold'] 초 유지하면 한 번 발동
    발동 후: COOLDOWN 초 동안 쉼 + 손을 풀었다가(다른 모양/없음) 다시 해야 재발동
    """
    def __init__(self):
        self.current, self.since, self.fired = None, 0.0, False
        self.last_fire = -COOLDOWN

    @property
    def progress(self):
        """지금 모양을 얼마나 유지했는지 0~1 (화면 진행 막대용)"""
        if self.current is None or self.fired:
            return 0.0
        return min((time.time() - self.since) / TOOLS[self.current]["hold"], 1.0)

    def update(self, tool, now=None):
        """매 프레임 부름 → 이번에 발동한 도구 이름 (없으면 None)"""
        now = time.time() if now is None else now
        if tool != self.current:
            self.current, self.since, self.fired = tool, now, False
            return None
        if tool is None or self.fired or now - self.last_fire < COOLDOWN:
            return None
        if now - self.since >= TOOLS[tool]["hold"]:
            self.fired, self.last_fire = True, now
            return tool
        return None


# ════════════════════════════════════════════
# 4. 디버그 그리기: 손 21점 + 지금 제스처 이름 + 유지 진행률
# ════════════════════════════════════════════
def draw_hands(img, hands, tool, progress):
    for hnd in hands:
        p = hnd["pts"].astype(int)
        for a, b in HAND_EDGES:
            cv2.line(img, tuple(p[a]), tuple(p[b]), (80, 220, 255), 2, cv2.LINE_AA)
        for q in p:
            cv2.circle(img, tuple(q), 3, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(img, f"{hnd['gesture']} {hnd['score']:.2f}", (int(p[0][0]) - 30, int(p[0][1]) + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 220, 255), 1, cv2.LINE_AA)
    h, w = img.shape[:2]
    if tool is not None:                                 # 아래쪽에 이름 + 진행 막대
        label = TOOLS[tool]["label"].split(" ", 1)[1] + f" -> {TOOLS[tool]['does']}"
        cv2.rectangle(img, (10, h - 42), (w - 10, h - 10), (0, 0, 0), -1)
        cv2.rectangle(img, (10, h - 42), (10 + int((w - 20) * progress), h - 10), (60, 180, 60), -1)
        cv2.putText(img, label, (18, h - 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return img


# ── 직접 실행하면: 밈으로 4가지 규칙 확인 ──
if __name__ == "__main__":
    import json
    root = Path(os.environ.get("GESTURE_DATA") or Path.home() / "Downloads")
    tmp = Path("C:/yolo_tmp")
    tmp.mkdir(exist_ok=True)

    def frames_of(path, n=24):
        """영상이면 고르게 n장, 사진이면 1장 (한글 경로 피해서 복사)"""
        if path.suffix.lower() in (".jpg", ".jpeg", ".png"):
            return [cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)]
        t = tmp / ("hg_" + path.name)
        t.write_bytes(path.read_bytes())
        cap = cv2.VideoCapture(str(t))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        out = []
        for i in np.linspace(0, max(total - 1, 0), min(n, max(total, 1))).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, f = cap.read()
            if ok:
                out.append(f)
        cap.release()
        t.unlink(missing_ok=True)
        return out

    def tools_in(path, rotate=False):
        """파일 하나의 프레임마다 classify → 나온 도구 이름 집합 (손을 새로 읽으려고 사진 모드처럼 매번 새 리더)"""
        seen = {}
        reader = HandReader()
        for f in frames_of(path):
            if rotate:
                f = cv2.rotate(f, cv2.ROTATE_180)          # 엄지척을 뒤집으면 엄지 아래
            for _ in range(EVERY):                          # EVERY 프레임마다 인식하니까 같은 프레임을 두 번
                hands = reader.read(f)
            t = classify(hands)
            seen[t] = seen.get(t, 0) + 1
        return seen

    t0 = time.time()
    HandReader()
    print(f"model ready ({MODEL_FILE.name}, {MODEL_FILE.stat().st_size // 1024} KB, {time.time() - t0:.1f}s)")
    for name, folder, rotate in (("thumbs_up", "thumbs_up", False), ("thumbs_down (thumbs_up turned 180°)", "thumbs_up", True),
                                 ("heart", "heart_hands", False), ("clap", "clapping", False),
                                 ("normal (eye_roll)", "eye_roll", False)):
        files = sorted((root / "pinterest_gestures" / folder).glob("*.jpg"))[:25]
        hits = {}
        for f in files:
            for k, v in tools_in(f, rotate).items():
                hits[k] = hits.get(k, 0) + v
        print(f"{name:38s} {len(files)} photos -> {json.dumps({str(k): v for k, v in hits.items()})}")
