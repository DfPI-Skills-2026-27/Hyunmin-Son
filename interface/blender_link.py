"""
app.py ↔ Blender 연결 담당 (blender_sculpture.py 가 Blender 안에서 돌고 있어야 함)
- 뼈대 점을 Blender 로 보내고, Blender 가 렌더한 사진(스냅샷)을 받아옴
- 통신은 '따로 도는 일꾼(스레드)' 이 함 → Blender 가 꺼져 있거나 느려도 웹캠 화면은 안 멈춤
"""
import base64
import json
import os
import threading
import time
import urllib.request
from collections import deque

BLENDER_URL = os.environ.get("BLENDER_URL", "http://127.0.0.1:8800")  # blender_sculpture.py 와 같은 주소/포트
SNAPSHOT_SEC = 1.0                       # 몇 초마다 스냅샷을 받아올지 (Blender RENDER_SEC 와 맞춤)
RETRY_SEC = 3.0                          # 연결 안 되면 몇 초 쉬었다가 다시 시도할지


def _post(path, data):
    req = urllib.request.Request(BLENDER_URL + path, data=json.dumps(data).encode(),
                                 headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=1).read()


def _get(path):
    with urllib.request.urlopen(BLENDER_URL + path, timeout=2) as r:
        return r.read() if r.status == 200 else None    # 204 = 아직 사진 없음


class BlenderLink:
    def __init__(self):
        self.outbox = deque(maxlen=30)   # 보낼 뼈대들 (밀리면 오래된 것부터 버림)
        self.want_clear = False
        self.style_pending = None        # 보낼 스타일 (없으면 None)
        self.gestures = deque(maxlen=10)  # 보낼 제스처 화석들
        self.film_request = None         # 보낼 필름 요청 (없으면 None)
        self.undo_pending = None         # 보낼 되돌리기 시간 (없으면 None)
        self.save_pending = None         # 보낼 저장 요청 (없으면 None)
        self.mode = None                 # 지금 조각 스타일 (Blender 를 다시 켜면 다시 보냄)
        self.tools = deque(maxlen=50)    # 보낼 제스처 순간들
        self.scans = deque(maxlen=20)    # 보낼 몸 실루엣 가로줄들 (Scanline)
        self.settings_pending = None     # 보낼 Tune 값
        self.mode_pending = None
        self.memes = deque(maxlen=5)     # 보낼 밈 사진 판들
        self.film = None                 # 필름 진행 상황 (Blender 의 /film 대답). None = 필름 없음
        self.online = None               # Blender 와 연결됐는지 (None = 아직 모름, 처음 확인 중)
        self.snapshot = None             # 가장 최근 스냅샷 PNG (bytes)
        self.snapshot_no = 0             # 새 사진을 받을 때마다 +1 (화면 갱신 판단용)
        threading.Thread(target=self._loop, daemon=True).start()

    # ── app.py 에서 부르는 것들 (바로 돌아옴, 기다리지 않음) ──
    def send_pose(self, xy, conf, w, h, strokes=None):
        """
        뼈대 17점을 보낼 목록에 넣기
        strokes = {손목 번호: 선 번호} (Hand Tools 화면). 선 번호가 바뀌면 Blender 가 튜브를 이어 붙이지 않고 새로 시작
        """
        kp = [[float(x), float(y), float(c)] for (x, y), c in zip(xy, conf)]
        msg = {"t": time.time(), "w": int(w), "h": int(h), "kp": kp}
        if strokes:
            msg["strokes"] = {str(k): int(v) for k, v in strokes.items()}
        self.outbox.append(msg)

    def clear(self):
        """Blender 조각 지우기 요청"""
        self.outbox.clear()
        self.want_clear = True

    def send_gesture(self, gesture, xy, conf, w, h, image=None, meme=""):
        """
        제스처 화석: 0.5초 유지된 제스처 이름 + 그 순간 뼈대 → Blender 가 그 높이에 모양 하나 남김
        image = 그 순간 Meme Twin 사진 (RGB 배열, 없으면 None) → Blender 가 반투명 사진 판으로 세움
        """
        kp = [[float(x), float(y), float(c)] for (x, y), c in zip(xy, conf)]
        msg = {"gesture": gesture, "t": time.time(), "w": int(w), "h": int(h), "kp": kp, "meme": meme}
        if image is not None:
            import cv2
            s = 320 / max(image.shape[:2])                    # 보내기 가볍게 320px 로 줄임
            small = cv2.resize(image, None, fx=min(s, 1), fy=min(s, 1), interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                msg["image"] = base64.b64encode(jpg.tobytes()).decode()
        self.gestures.append(msg)

    def send_tool(self, msg):
        """제스처 순간 (Grid: 큐브 / Scanline: 색 판). 같은 id 로 다시 보내면 '계속 유지 중' → 큐브가 커짐"""
        self.tools.append(msg)

    def send_scan(self, msg):
        """몸 실루엣 가로줄 한 장 {"t", "w", "h", "rows"} (Scanline Body). 어느 스타일이든 보내 둠 → 바꾸면 바로 다시 지음"""
        self.scans.append(msg)

    def send_settings(self, settings):
        """Tune 패널 값 (격자 간격 등) → Blender 가 바로 다시 지음"""
        self.settings_pending = dict(settings)

    def send_mode(self, mode):
        """조각 스타일 바꾸기 (tube / grid / scanline). Blender 를 다시 켜도 다시 보내려고 기억해 둠"""
        self.mode = mode
        self.mode_pending = mode

    def save_and_clear(self, folder):
        """완성 (👍): Blender 가 지금 조각을 folder 에 저장(snapshot.png, sculpture.glb)한 뒤 비움"""
        self.outbox.clear()
        self.scans.clear()
        self.save_pending = {"folder": str(folder)}
        self.want_clear = True

    def undo(self, t):
        """되돌리기 요청: 시간 t (앱의 체크포인트) 이후에 생긴 조각을 Blender 가 지움"""
        self.outbox.clear()                       # 아직 안 보낸 뼈대도 버림 (지울 구간이니까)
        self.scans.clear()
        self.undo_pending = float(t)

    def send_meme(self, jpg_bytes, name):
        """제스처 도구 발동 순간의 밈 사진 한 장 → 지금 높이에 반투명 판"""
        self.memes.append({"t": time.time(), "image": base64.b64encode(jpg_bytes).decode(), "meme": name})

    def request_film(self, drawing_bgr, path):
        """'Save film': 지금 2D 드로잉(BGR 배열) + 저장할 mp4 경로 → Blender 가 15초 필름을 만듦 (1~2분)"""
        import cv2
        ok, png = cv2.imencode(".png", drawing_bgr)
        if ok:
            self.film_request = {"drawing": base64.b64encode(png.tobytes()).decode(), "path": str(path)}
            self.film = {"state": "queued", "frame": 0, "frames": 0, "path": str(path), "error": ""}

    def send_style(self, style):
        """AI 에이전트가 고른 모양(분위기/굵기/색)을 Blender 로 (가장 최신 것만)"""
        keys = ("mood", "thickness", "left_color", "right_color")
        self.style_pending = {k: style[k] for k in keys}

    # ── 일꾼 스레드: 보내고, 2초마다 사진 받아오기 ──
    def _loop(self):
        last_snap = last_film = 0.0
        while True:
            try:
                save, self.save_pending = self.save_pending, None
                if save is not None:
                    _post("/save", save)                 # 저장이 비우기보다 먼저
                if self.want_clear:
                    self.want_clear = False
                    _post("/clear", {})
                mode, self.mode_pending = self.mode_pending, None
                if mode is not None:
                    _post("/mode", {"mode": mode})        # 스타일 (비운 뒤에도 유지되게 비우기 다음에)
                settings, self.settings_pending = self.settings_pending, None
                if settings is not None:
                    _post("/settings", settings)
                undo, self.undo_pending = self.undo_pending, None
                if undo is not None:
                    _post("/undo", {"t": undo})          # 되돌리기를 스타일보다 먼저 (그다음 새 튜브)
                style, self.style_pending = self.style_pending, None
                if style is not None:
                    _post("/style", style)
                while self.memes:
                    _post("/meme", self.memes.popleft())
                req, self.film_request = self.film_request, None
                if req is not None:
                    _post("/film", req)                 # 필름 시작 (Blender 가 1~2분 동안 렌더)
                if self.film is not None and self.film.get("state") in ("queued", "rendering") \
                        and time.time() - last_film > 1:
                    last_film = time.time()             # 필름 만드는 동안 1초마다 진행 상황
                    with urllib.request.urlopen(BLENDER_URL + "/film", timeout=2) as r:
                        self.film = json.loads(r.read())
                while self.outbox:
                    _post("/pose", self.outbox.popleft())
                while self.scans:                     # 스캔라인 (뼈대와 같은 시간 순서)
                    _post("/scan", self.scans.popleft())
                while self.tools:                     # 제스처 순간 (뼈대 다음에 → 같은 높이)
                    _post("/tool", self.tools.popleft())
                while self.gestures:                  # 뼈대 다음에 보내야 같은 높이에 맞게 들어감
                    _post("/gesture", self.gestures.popleft())
                if time.time() - last_snap > SNAPSHOT_SEC:
                    last_snap = time.time()
                    png = _get("/snapshot")
                    if png and png != self.snapshot:
                        self.snapshot = png
                        self.snapshot_no += 1
                self.online = True
                time.sleep(0.05)
            except OSError:                       # Blender 꺼짐 / 연결 실패
                self.online = False
                self.mode_pending = self.mode         # 다시 연결되면 스타일부터 다시 알려줌
                self.outbox.clear()               # 못 보낸 건 버림 (나중에 한꺼번에 몰려가지 않게)
                self.scans.clear()
                self.gestures.clear()
                time.sleep(RETRY_SEC)
