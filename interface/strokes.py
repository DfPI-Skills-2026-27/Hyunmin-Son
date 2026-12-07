"""
손목 점 다듬기 (Hand Tools 화면): 점을 저장하기 '전' 단계에서 고쳐서, 2D 캔버스와 Blender 튜브가 같은 깨끗한 점을 씀
1) 튀는 점 끊기: 손 인식이 2프레임 이상 끊겼다가 다시 잡히거나, 갑자기 어깨너비의 25% 이상 점프하면
   → 앞 선에 이어 붙이지 않고 새 stroke 시작 (화면을 가로지르는 직선이 안 생기게)
2) 떨림 제거: 손목 좌표에 One Euro Filter
   → 천천히 움직일 땐 많이 부드럽게(떨림 제거), 빨리 움직일 땐 조금만(선이 늦게 따라오지 않게)
3) 부드러운 곡선 (InkCanvas): stroke 점 사이를 Catmull-Rom 곡선으로 메우고, 이어진 선(polylines)으로 그림
   → 끝/이음새 둥글게, 안티앨리어싱, 2배 크기로 그린 뒤 줄여서 계단현상 없앰
4) 붓 느낌: 빨리 움직이면 가늘게, 천천히 움직이면 굵게 (손하트로 정한 굵기가 기준), 불투명도 85%

직접 테스트:  python strokes.py
"""
import time

import cv2
import numpy as np

WRISTS = (9, 10)           # YOLO 손목 점 번호 (화면이 거울이라 9 = 내 오른손)
MIN_CONF = 0.5             # 이보다 확신도가 낮으면 '안 보임'
GAP_FRAMES = 2             # 이만큼 연속으로 안 보이면 선을 끊음
JUMP = 0.25                # 한 프레임에 어깨너비의 이 비율 이상 움직이면 '튄 점' → 새 선
MIN_CUTOFF = 1.0           # One Euro: 낮을수록 가만히 있을 때 더 부드럽게 (대신 조금 늦게 따라옴)
BETA = 0.02                # One Euro: 높을수록 빨리 움직일 때 덜 늦게 (대신 떨림이 조금 남음)
D_CUTOFF = 1.0             # One Euro: 속도 계산을 얼마나 부드럽게 할지 (보통 그대로)
SPEED_SMOOTH = 0.35        # 붓 굵기용 속도를 얼마나 빨리 따라갈지 (작을수록 굵기가 천천히 바뀜)
WIDTH_MAX, WIDTH_MIN, WIDTH_FALL = 1.3, 0.3, 0.6   # 굵기 배율: 멈춤 1.3배 → 빠를수록 줄어서 최소 0.3배


def brush_width(base, speed, sw):
    """
    속도에 따른 붓 굵기. speed = px/초, sw = 어깨너비(px) → 어깨너비/초 단위로 바꿔서 계산
    1.3 / (1 + 0.6 × 속도): 멈춤 1.3배, 0.5 어깨/초 ≈ 1배, 2 어깨/초 ≈ 0.6배, 4 어깨/초 ≈ 0.38배
    """
    v = speed / max(sw, 1.0)
    return base * float(np.clip(WIDTH_MAX / (1 + WIDTH_FALL * v), WIDTH_MIN, WIDTH_MAX))


class OneEuro:
    """
    One Euro Filter (Casiez 2012): 움직임 속도에 따라 부드럽게 하는 정도를 바꾸는 필터
    cutoff = MIN_CUTOFF + BETA × 속도(px/초) → 느리면 낮은 cutoff(많이 거름), 빠르면 높은 cutoff(덜 거름)
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.x, self.dx, self.t = None, None, None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        x = np.asarray(x, dtype=float)
        if self.x is None:                                     # 첫 점은 그대로
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        a_d = self._alpha(D_CUTOFF, dt)
        self.dx = a_d * (x - self.x) / dt + (1 - a_d) * self.dx   # 속도도 살짝 부드럽게
        a = self._alpha(MIN_CUTOFF + BETA * float(np.linalg.norm(self.dx)), dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x.copy()


def shoulder_width(xy, conf, w):
    """몸 크기 기준. 어깨가 안 보이면 화면 폭의 15% 로 대신"""
    if conf[5] > MIN_CONF and conf[6] > MIN_CONF:
        sw = float(np.linalg.norm(xy[5] - xy[6]))
        if sw > 1:
            return sw
    return 0.15 * w


class WristTrack:
    """손목 하나의 선(stroke) 상태: 지금 그리는 중인지, 몇 번째 선인지, 몇 프레임째 안 보이는지"""
    def __init__(self):
        self.stroke = 0          # 지금 선 번호 (새 선마다 +1)
        self.active = False      # 지금 선을 그리는 중인지
        self.missing = 0         # 연속으로 안 보인 프레임 수
        self.last = None         # 마지막으로 받은 점 (점프 판단용, 필터 전 원래 점)
        self.filter = OneEuro()  # 떨림 제거
        self.prev = None         # 직전 (거른 점, 시간) → 속도 계산
        self.speed = 0.0         # 부드럽게 한 속도 (px/초) → 붓 굵기

    def update(self, p, sw, t):
        """p = 이번 프레임 손목 (x, y) 또는 None, t = 시간(초) → 점 정보 dict 또는 None"""
        if p is None:
            self.missing += 1
            if self.missing >= GAP_FRAMES:
                self.active = False                            # 2프레임 이상 끊김 → 다음 점은 새 선
            return None
        p = np.asarray(p, dtype=float)
        jumped = self.last is not None and np.linalg.norm(p - self.last) > JUMP * sw
        new = not self.active or jumped
        if new:
            self.stroke += 1
            self.active = True
            self.filter.reset()                                # 새 선은 필터도 새로 (옛 위치로 끌려가지 않게)
            self.prev, self.speed = None, 0.0
        self.missing = 0
        self.last = p                                          # 점프 판단은 거르기 전 점으로
        q = self.filter(p, t)
        if self.prev is not None and t > self.prev[1]:         # 붓 굵기용 속도 (거른 점으로, 부드럽게)
            v = np.linalg.norm(q - self.prev[0]) / (t - self.prev[1])
            self.speed += SPEED_SMOOTH * (v - self.speed)
        self.prev = (q, t)
        return {"pt": q, "raw": p, "stroke": self.stroke, "new": new, "speed": self.speed}


class StrokeTracker:
    """두 손목을 같이 관리. 매 프레임 update(person) → {9: 점 정보 또는 None, 10: ...}"""
    def __init__(self):
        self.tracks = {i: WristTrack() for i in WRISTS}

    def update(self, person, w, t=None):
        out = {}
        t = time.time() if t is None else t
        if person is None:
            for i in WRISTS:
                out[i] = self.tracks[i].update(None, 1, t)
            return out
        xy, conf = person
        sw = shoulder_width(xy, conf, w)
        for i in WRISTS:
            p = xy[i] if conf[i] > MIN_CONF else None
            out[i] = self.tracks[i].update(p, sw, t)
        return out

    def reset(self):
        """되돌리기/지우기 뒤: 다음 점은 무조건 새 선"""
        for t in self.tracks.values():
            t.active, t.last, t.missing = False, None, 0


# ════════════════════════════════════════════
# 3. 붓 선 그리기: 부드러운 곡선 + 2배 크기 + 안티앨리어싱
# ════════════════════════════════════════════
SUPER = 2                  # 2배 크기로 그린 뒤 줄이기 (계단현상 제거)
STEP_PX = 2.0              # 곡선을 몇 px 마다 점으로 나눌지 (작을수록 매끈)


def catmull_rom(p0, p1, p2, p3, n):
    """p1 → p2 사이를 지나가는 매끈한 곡선 점 n+1 개 (p0, p3 는 앞뒤 방향을 알려주는 점)"""
    t = np.linspace(0, 1, n + 1)[:, None]
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)


class InkCanvas:
    """
    종이 위 그림. 레이어 순서 (아래 → 위): 종이 → 손가락 붓 → 몸 라인
    - base  = 확정된 붓 그림 (종이 + 지난 색의 붓 자국)
    - cover = 지금 색 붓 자국의 '덮인 정도' (0~1). 같은 선이 겹쳐도 더 진해지지 않게 max 로 합침
    - body  = 몸 라인 (0~1). 붓보다 항상 위 → 손가락 선이 몸 라인을 덮지 않음
    - view  = 화면에 보이는 그림 = base 위에 cover 만큼 지금 색, 그 위에 body 만큼 몸 라인 색
    """
    def __init__(self, paper):
        self.base = paper.astype(np.float32).copy()
        self.h, self.w = self.base.shape[:2]
        self.cover = np.zeros((self.h, self.w), np.float32)
        self.body = np.zeros((self.h, self.w), np.float32)
        self.body_color = np.array([26, 26, 26], np.float32)
        self.view = self.base.copy()
        self.color = np.array([32, 28, 28], np.float32)
        self.opacity = 0.75
        self.pts = {}                                          # 손목마다 지금 선의 점 [(x, y, 굵기)]

    # ── 붓 설정 / 확정 / 되돌리기 ──
    def set_brush(self, color, opacity):
        color = np.asarray(color, np.float32)
        if not np.array_equal(color, self.color) or opacity != self.opacity:
            self.commit()                                      # 색이 바뀌면 지금까지 칠한 걸 확정
            self.color, self.opacity = color, opacity

    def commit(self):
        """지금 색 붓 자국을 base 에 굳힘 (다음 색은 그 위에 겹쳐 칠해짐). 몸 라인은 따로 위에 남음"""
        if self.cover.any():
            a = (self.cover * self.opacity)[..., None]
            self.base = self.base * (1 - a) + self.color * a
            self.cover[:] = 0

    def layers(self):
        """되돌리기 지점 저장용: 붓 그림(3채널) + 몸 라인(1채널) = 4채널 (commit 뒤에 부르기)"""
        return np.dstack([self.base, self.body])

    def restore(self, img):
        """되돌리기: 그 시점 그림으로. 4채널이면 붓/몸 라인을 따로 되살림 (레이어 순서 유지)"""
        img = img.astype(np.float32)
        if img.shape[2] == 4:
            self.base, self.body = img[..., :3].copy(), img[..., 3].copy()
        else:                                                  # 예전 3채널 그림: 몸 라인 레이어 없이
            self.base, self.body = img.copy(), np.zeros((self.h, self.w), np.float32)
        self.cover[:] = 0
        self.pts = {}
        self._refresh(0, 0, self.w, self.h)

    # ── 선 그리기 ──
    def add_point(self, key, xy, width, new):
        """손목 key 의 새 점. new = 새 선 시작이면 앞 선을 마무리하고 새로"""
        if new:
            self.end(key)
        pts = self.pts.setdefault(key, [])
        pts.append((float(xy[0]), float(xy[1]), float(width)))
        if len(pts) >= 3:                                      # 한 점 늦게: p[-3]→p[-2] 구간을 정확한 곡선으로
            p = np.array(pts[-4:] if len(pts) >= 4 else [pts[0]] + pts[-3:])
            self._curve(p[0], p[1], p[2], p[3])

    def end(self, key):
        """선 마무리: 남은 마지막 구간 그리기 (점이 하나뿐이면 둥근 점)"""
        pts = self.pts.pop(key, [])
        if len(pts) == 1:
            self._draw(np.array([pts[0][:2], pts[0][:2]]), np.array([pts[0][2]] * 2))
        elif len(pts) == 2:
            self._draw(np.array([q[:2] for q in pts]), np.array([q[2] for q in pts]))
        elif len(pts) >= 3:
            p = np.array(pts[-3:] + [pts[-1]])
            self._curve(p[0], p[1], p[2], p[3])

    def end_all(self):
        for k in list(self.pts):
            self.end(k)

    def _curve(self, p0, p1, p2, p3):
        """p1 → p2 구간: 곡선 점 + 굵기(두 점 사이를 고르게)"""
        n = int(np.clip(np.linalg.norm(p2[:2] - p1[:2]) / STEP_PX, 1, 40))
        xy = catmull_rom(p0[:2], p1[:2], p2[:2], p3[:2], n)
        widths = np.linspace(p1[2], p2[2], n + 1)
        self._draw(xy, widths)

    def _draw(self, xy, widths):
        """곡선 점들을 2배 크기 조각 위에 이어진 선으로 그림 → 줄여서 cover 에 합치고 화면 갱신"""
        pad = int(widths.max()) + 3
        x0, y0 = np.floor(xy.min(0)).astype(int) - pad
        x1, y1 = np.ceil(xy.max(0)).astype(int) + pad
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, self.w), min(y1, self.h)
        if x1 <= x0 or y1 <= y0:
            return
        patch = np.zeros(((y1 - y0) * SUPER, (x1 - x0) * SUPER), np.uint8)   # 안티앨리어싱은 8bit 에서만 됨
        pts = np.round((xy - [x0, y0]) * SUPER * 16).astype(np.int32)       # 16 = 소수점 4자리 (shift=4)
        th = np.maximum(np.round(widths * SUPER).astype(int), 1)
        start = 0
        for k in range(1, len(pts) + 1):                       # 같은 굵기끼리 묶어서 한 번에 polylines
            if k == len(pts) or th[k] != th[start]:
                run = pts[max(start - 1, 0):k]
                if len(run) == 1:
                    run = np.vstack([run, run])
                cv2.polylines(patch, [run], False, 255, int(th[start]), cv2.LINE_AA, shift=4)
                start = k
        small = cv2.resize(patch, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        region = self.cover[y0:y1, x0:x1]
        np.maximum(region, small, out=region)                  # 같은 선은 겹쳐도 더 진해지지 않음
        self._refresh(x0, y0, x1, y1)

    def wash(self, lines, color, strength, width=2):
        """뼈대 먹물: 겹칠수록 진해지는 옅은 선 (base 에 바로 스밈)"""
        if not lines:
            return
        mask = np.zeros((self.h, self.w), np.float32)
        for a, b in lines:
            cv2.line(mask, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 1.0, width, cv2.LINE_AA)
        allp = np.array([q for ab in lines for q in ab])
        x0, y0 = np.clip(allp.min(0).astype(int) - 4, 0, [self.w, self.h])
        x1, y1 = np.clip(allp.max(0).astype(int) + 5, 0, [self.w, self.h])
        if x1 <= x0 or y1 <= y0:
            return
        a = (cv2.GaussianBlur(mask[y0:y1, x0:x1], (3, 3), 0) * strength)[..., None]
        region = self.base[y0:y1, x0:x1]
        region *= 1 - a
        region += np.asarray(color, np.float32) * a
        self._refresh(x0, y0, x1, y1)

    def body_lines(self, lines, color, width=1.0):
        """
        몸 라인 (어깨, 머리 등): 얇고 선명한 선, 불투명도 100%, 맨 위 레이어
        2배 크기로 그린 뒤 줄여서 가늘어도 매끈. 겹쳐 그려도 max 라서 뭉치지 않음
        """
        if not lines:
            return
        self.body_color = np.asarray(color, np.float32)
        allp = np.array([q for ab in lines for q in ab], dtype=float)
        x0, y0 = np.clip(np.floor(allp.min(0)).astype(int) - 3, 0, [self.w, self.h])
        x1, y1 = np.clip(np.ceil(allp.max(0)).astype(int) + 4, 0, [self.w, self.h])
        if x1 <= x0 or y1 <= y0:
            return
        patch = np.zeros(((y1 - y0) * SUPER, (x1 - x0) * SUPER), np.uint8)
        th = max(int(round(width * SUPER)), 1)
        for a, b in lines:
            pa = np.round((np.asarray(a, dtype=float) - [x0, y0]) * SUPER * 16).astype(np.int32)
            pb = np.round((np.asarray(b, dtype=float) - [x0, y0]) * SUPER * 16).astype(np.int32)
            cv2.line(patch, tuple(pa), tuple(pb), 255, th, cv2.LINE_AA, shift=4)
        small = cv2.resize(patch, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        region = self.body[y0:y1, x0:x1]
        np.maximum(region, small, out=region)
        self._refresh(x0, y0, x1, y1)

    def fade_body(self, factor):
        """
        몸 라인 흐려지기: 전부 factor 배로 옅게 (예: 0.9 = 10% 옅게). 거의 안 보이는 건 지움
        → 지금 동작의 몸 라인은 선명, 지나간 동작은 점점 사라져서 검은 그물처럼 쌓이지 않음
        """
        if factor >= 1 or not self.body.any():
            return
        self.body *= factor
        self.body[self.body < 0.03] = 0
        self._refresh(0, 0, self.w, self.h)

    def _refresh(self, x0, y0, x1, y1):
        """화면 그림의 그 부분만 다시: base 위에 cover 만큼 지금 색 → 그 위에 몸 라인"""
        a = (self.cover[y0:y1, x0:x1] * self.opacity)[..., None]
        paint = self.base[y0:y1, x0:x1] * (1 - a) + self.color * a
        b = self.body[y0:y1, x0:x1][..., None]
        self.view[y0:y1, x0:x1] = paint * (1 - b) + self.body_color * b


# ── 직접 실행: 일부러 끊김/점프가 있는 손목 궤적으로 확인 ──
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    tr = WristTrack()
    sw = 100.0
    events = []
    for k in range(120):
        p = (320 + 80 * np.cos(k / 10), 240 + 80 * np.sin(k / 10))
        if k in (30,):                       # 1프레임만 안 보임 → 이어져야 함
            p = None
        if k in (60, 61, 62):                # 3프레임 안 보임 → 끊겨야 함
            p = None
        if k == 90:                          # 반대편으로 튐 → 끊겨야 함
            p = (600, 50)
        r = tr.update(p, sw, k / 15)
        if r and r["new"]:
            events.append(k)
    print("새 선이 시작된 프레임:", events, "(기대: 0, 63, 90, 91)")

    # 떨림: 원을 도는 손목(30fps)에 ±3px 잡음
    #  - 떨림 = 원에서 옆으로 벗어난 정도 (반지름 오차) → 필터가 줄여야 함
    #  - 늦음 = 진짜 위치보다 원을 따라 몇 px 뒤에 있는지 → 빠를 때 작아야 함
    c, R, fps = np.array([320.0, 240.0]), 100.0, 30
    for speed, label in ((0.02, "slow (60px/s)"), (0.15, "fast (450px/s)")):
        f = OneEuro()
        jit_raw, jit_f, lag = [], [], []
        for k in range(400):
            a = k * speed
            true = c + R * np.array([np.cos(a), np.sin(a)])
            noisy = true + rng.normal(0, 3, 2)
            out = f(noisy, k / fps)
            if k > 30:
                jit_raw.append(abs(np.linalg.norm(noisy - c) - R))
                jit_f.append(abs(np.linalg.norm(out - c) - R))
                ang = np.arctan2(*(out - c)[::-1])
                lag.append(R * ((a - ang + np.pi) % (2 * np.pi) - np.pi))
        print(f"{label:15s} wobble {np.mean(jit_raw):.1f}px -> {np.mean(jit_f):.1f}px | lag behind hand {np.mean(lag):.1f}px")
