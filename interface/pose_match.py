"""
Meme Mirror 의 핵심: 두 포즈가 얼마나 닮았는지 숫자(%)로 재기
- 밈 모션 JSON (make_drawings.py 결과, COCO-17 뼈대) 을 한 번에 불러와서 정규화해 둠
- 정규화: 어깨 가운데를 (0, 0) 으로 옮기고, 어깨 너비를 1 로 맞춤
  → 화면 어디에 서 있든, 카메라에서 멀든 가깝든 같은 포즈면 같은 숫자
- 비교는 상반신만 (코, 어깨, 팔꿈치, 손목): 웹캠은 가까워서 다리가 잘 안 보이니까
- 움직임(여러 프레임) 끼리는 DTW 로 비교: 빠르기가 달라도 같은 동작이면 닮았다고 봄

직접 테스트:  python pose_match.py
"""
import json
import os
from pathlib import Path

import numpy as np

# 데이터셋 폴더: 기본 = 이 PC 의 Downloads. 다른 곳이면 환경변수 GESTURE_DATA 로 바꾸기
DATA_ROOT = Path(os.environ.get("GESTURE_DATA") or Path.home() / "Downloads")
DRAWINGS = DATA_ROOT / "gesture_drawings"
MIN_CONF = 0.5
UPPER = [0, 5, 6, 7, 8, 9, 10]        # 코, 왼/오른 어깨, 왼/오른 팔꿈치, 왼/오른 손목
LR_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]  # 좌우 짝 (거울용)

# 점수 조절용 숫자 (테스트 결과 보고 정함)
CAP = 1.5          # 점 하나가 아무리 멀어도 이 이상은 안 셈 (이상한 점 하나가 점수를 망치지 않게)
MISSING = 1.0      # 밈에는 보이는 점이 내 쪽에서 안 보이면 이만큼 벌점 (팔 숨기기 방지)
ZERO_AT = 1.0      # 평균 거리가 어깨너비 x 이만큼이면 0%. 0 이면 100%
# 점마다 중요도 (UPPER 순서): 어깨는 정규화 기준이라 거의 안 움직여서 덜, 팔은 포즈의 핵심이라 더
# → 테스트: 비슷하게 따라 하면 92% 가 75% 넘고, 엉뚱한 포즈는 9% 만 75% 넘음
WEIGHTS = np.array([1.0, 0.5, 0.5, 2.0, 2.0, 2.0, 2.0])   # 코, 어깨 x2, 팔꿈치 x2, 손목 x2


# ════════════════════════════════════════════
# 1. 정규화: 뼈대 17점 → 어깨 기준 좌표
# ════════════════════════════════════════════
def normalise(kp):
    """kp: [[x, y, 확신도] x 17] → (좌표 17x2, 보이는지 17개) 또는 어깨가 안 보이면 None"""
    kp = np.asarray(kp, dtype=float)
    if kp.shape != (17, 3) or kp[5, 2] < MIN_CONF or kp[6, 2] < MIN_CONF:
        return None
    ls, rs = kp[5, :2], kp[6, :2]
    sw = np.linalg.norm(ls - rs)                     # 어깨 너비 = 몸 크기 기준
    if sw < 1:
        return None
    pts = (kp[:, :2] - (ls + rs) / 2) / sw
    return pts, kp[:, 2] >= MIN_CONF


def mirror(pts, vis):
    """좌우 뒤집기 (거울에 비친 포즈): x 부호 바꾸고 왼쪽/오른쪽 점 번호 바꾸기"""
    order = list(range(17))
    for a, b in LR_PAIRS:
        order[a], order[b] = b, a
    pts = pts[..., order, :].copy()
    pts[..., 0] *= -1
    return pts, vis[..., order]


def denormalise(pts, centre, width):
    """정규화 좌표 → 화면 픽셀 (유령 뼈대를 내 몸 위치/크기에 맞춰 그릴 때)"""
    return pts * width + np.asarray(centre)


# ════════════════════════════════════════════
# 2. 닮은 정도 재기
# ════════════════════════════════════════════
def distance_matrix(user_pts, user_vis, meme_pts, meme_vis):
    """
    내 프레임 N개 x 밈 프레임 T개 의 거리표 (N x T). 값 = 상반신 점들의 평균 거리 (어깨너비 단위)
    user_pts (N,17,2), user_vis (N,17), meme_pts (T,17,2), meme_vis (T,17)
    """
    up, uv = user_pts[:, None, UPPER], user_vis[:, None, UPPER]     # (N,1,7,..)
    mp, mv = meme_pts[None, :, UPPER], meme_vis[None, :, UPPER]     # (1,T,7,..)
    d = np.minimum(np.linalg.norm(up - mp, axis=-1), CAP)           # (N,T,7)
    d = np.where(uv, d, MISSING)                                     # 내 점이 안 보이면 벌점
    w = np.where(mv, WEIGHTS, 0.0)                                   # 밈 점이 안 보이면 안 셈
    return (d * w).sum(-1) / np.maximum(w.sum(-1), 1e-9)             # 중요도를 반영한 평균


def to_percent(dist):
    """거리 → 닮은 정도 % (0 거리 = 100%, ZERO_AT 이상 = 0%)"""
    return float(np.clip(100 * (1 - dist / ZERO_AT), 0, 100))


def pose_similarity(user, meme_pts, meme_vis):
    """
    포즈 하나(지금 내 모습) vs 밈 프레임 여러 개 → (가장 닮은 %, 그 밈 프레임 번호)
    user = normalise() 결과 (None 이면 0%)
    """
    if user is None or len(meme_pts) == 0:
        return 0.0, 0
    d = distance_matrix(user[0][None], user[1][None], meme_pts, meme_vis)[0]
    best = int(np.argmin(d))
    return to_percent(d[best]), best


def dtw(D):
    """
    DTW (Dynamic Time Warping): 내 동작이 밈 동작보다 빠르거나 느려도 맞춰서 비교
    D = 거리표 (내 프레임 N x 밈 프레임 T). 밈의 아무 부분에서 시작/끝나도 됨 (부분 일치)
    → 길을 따라간 평균 거리
    """
    N, T = D.shape
    acc = np.full((N + 1, T + 1), np.inf)
    steps = np.zeros((N + 1, T + 1))
    acc[0, :] = 0                                    # 밈의 어느 프레임에서든 시작 가능
    for i in range(1, N + 1):
        for j in range(1, T + 1):
            # 세 방향 중 가장 싼 길: 둘 다 한 칸 / 나만 한 칸 / 밈만 한 칸
            options = ((acc[i - 1, j - 1], steps[i - 1, j - 1]),
                       (acc[i - 1, j], steps[i - 1, j]),
                       (acc[i, j - 1], steps[i, j - 1]))
            a, s = min(options, key=lambda o: o[0] / max(o[1], 1))
            acc[i, j] = a + D[i - 1, j - 1]
            steps[i, j] = s + 1
    avg = acc[N, 1:] / steps[N, 1:]                  # 밈의 어느 프레임에서든 끝날 수 있음
    return float(avg.min())


def motion_similarity(user_pts, user_vis, meme, allow_mirror=True):
    """내 움직임(여러 프레임) vs 밈 하나 → 닮은 정도 %. 거울 포즈도 인정하면 둘 중 높은 점수"""
    best = dtw(distance_matrix(user_pts, user_vis, meme["pts"], meme["vis"]))
    if allow_mirror:
        mp, mv = mirror(meme["pts"], meme["vis"])
        best = min(best, dtw(distance_matrix(user_pts, user_vis, mp, mv)))
    return to_percent(best)


def resample(seq, n=12):
    """기록한 프레임을 n개로 고르게 줄이기 (3초 동안 몇 프레임이 찍혔든 같은 길이로)"""
    if len(seq) <= n:
        return seq
    idx = np.linspace(0, len(seq) - 1, n).round().astype(int)
    return [seq[i] for i in idx]


def search(user_frames, library, top=3):
    """Body Search: 내 최근 움직임(normalise 결과 리스트) → 가장 닮은 밈 top 개 [(%, 밈), ...]"""
    frames = [f for f in resample(user_frames) if f is not None]
    if len(frames) < 3:
        return []
    up = np.stack([f[0] for f in frames])
    uv = np.stack([f[1] for f in frames])
    scored = [(motion_similarity(up, uv, m), m) for m in library]
    scored.sort(key=lambda s: -s[0])
    return scored[:top]


# ════════════════════════════════════════════
# 2-B. Meme Twin: 지금 내 포즈와 가장 닮은 밈 (1초마다, 깜빡이지 않게)
# ════════════════════════════════════════════
def build_index(library):
    """
    모든 밈의 모든 프레임(+ 거울 버전)을 큰 배열 하나로 합쳐 두기 → 한 번의 계산으로 전부 비교 (빠름)
    밈 i 의 프레임들은 starts[i] ~ starts[i+1] 칸에 모여 있음 (앞 절반 = 원래, 뒤 절반 = 거울)
    """
    pts, vis, starts = [], [], [0]
    for m in library:
        mp, mv = mirror(m["pts"], m["vis"])
        pts += [m["pts"], mp]
        vis += [m["vis"], mv]
        starts.append(starts[-1] + 2 * len(m["pts"]))
    return {"pts": np.concatenate(pts), "vis": np.concatenate(vis), "starts": starts,
            "sizes": [len(m["pts"]) for m in library]}


def twin_scores(user, index):
    """내 포즈 하나 vs 모든 밈 → 밈마다 (가장 닮은 %, 그 프레임 번호, 거울인지) 배열 3개"""
    d = distance_matrix(user[0][None], user[1][None], index["pts"], index["vis"])[0]
    n = len(index["sizes"])
    scores, frames, mirrored = np.zeros(n), np.zeros(n, int), np.zeros(n, bool)
    for i in range(n):
        block = d[index["starts"][i]:index["starts"][i + 1]]
        j = int(np.argmin(block))
        scores[i] = to_percent(block[j])
        frames[i] = j % index["sizes"][i]            # 거울 칸이면 원래 프레임 번호로
        mirrored[i] = j >= index["sizes"][i]
    return scores, frames, mirrored


class TwinPicker:
    """
    Meme Twin 고르기 (깜빡임 방지 규칙)
    - 처음: 가장 닮은 밈이 MIN_SCORE 이상이면 그걸로
    - 그 다음: 지금 밈이 '어떤 밈에게든' MARGIN 점 이상 지는 상태가
      CONFIRM 번 연속(= 약 CONFIRM 초) 이어지면, 그때 가장 닮은 밈으로 바꿈
      (이기는 밈이 매번 달라도 됨 → 계속 움직일 때 옛날 밈에 갇히지 않음)
    - 새 밈도 MIN_SCORE 이상이어야 함: 동작 중간(아무것도 안 닮은 순간)에 엉뚱한 밈으로 안 바뀌게
    - 사람이 안 보이면 그대로 둠
    """
    MIN_SCORE, MARGIN, CONFIRM = 50, 10, 2

    def __init__(self, library):
        self.library = library
        self.index = build_index(library)
        self.current = None          # 지금 보여주는 밈 번호
        self.frame = 0               # 그 밈의 어느 프레임이 가장 닮았는지
        self.mirrored = False
        self.score = 0.0             # 지금 밈과의 닮은 정도 (1초마다 다시 잼)
        self.losses = 0              # 지금 밈이 연속으로 확실히 진 횟수

    def update(self, user):
        """1초마다 부름. 밈이 바뀌었으면 True"""
        if user is None:
            return False
        scores, frames, mirrored = twin_scores(user, self.index)
        best = int(np.argmax(scores))
        switch = False
        if self.current is None:
            switch = scores[best] >= self.MIN_SCORE
        elif best != self.current and scores[best] >= max(scores[self.current] + self.MARGIN,
                                                          self.MIN_SCORE):
            self.losses += 1                           # 확실히 더 닮은 밈이 있음
            switch = self.losses >= self.CONFIRM
        else:
            self.losses = 0                            # 지금 밈이 아직 괜찮음
        if switch:
            self.current, self.losses = best, 0
        if self.current is not None:                   # 지금 밈의 점수/프레임은 매번 새로
            i = self.current
            self.score, self.frame, self.mirrored = float(scores[i]), int(frames[i]), bool(mirrored[i])
        return switch

    @property
    def meme(self):
        return None if self.current is None else self.library[self.current]


# ════════════════════════════════════════════
# 3. 밈 모션 JSON 전부 불러오기 (앱에서는 시작할 때 한 번만 → 캐시)
# ════════════════════════════════════════════
def load_library(root=DRAWINGS):
    """
    gesture_drawings 안의 .json 을 읽어서 정규화된 밈 목록 만들기
    상반신이 제대로 안 보이는 프레임은 버리고, 쓸 만한 프레임이 하나도 없는 밈은 빼기
    """
    library = []
    for f in sorted(root.rglob("*.json")):
        if f.parent.name in ("live", "duet") or "sculptures" in f.relative_to(root).parts:
            continue                                 # 내가 만든 드로잉/완성 조각은 밈이 아님
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        pts, vis, idx = [], [], []
        for i, people in enumerate(data.get("frames", [])):
            n = normalise(people[0]) if people else None   # 가장 크게 보이는 사람만
            # 어깨 + (코, 팔꿈치, 손목 중 3개 이상) 보여야 쓸 만한 프레임
            if n is None or n[1][[0, 7, 8, 9, 10]].sum() < 3:
                continue
            pts.append(n[0])
            vis.append(n[1])
            idx.append(i)
        if not pts:
            continue
        rel = f.relative_to(root)
        library.append({
            "json": str(f),
            "source": data.get("source", ""),          # 원본 밈 (영상/이미지)
            "png": str(f.with_suffix(".png")),         # make_drawings.py 가 만든 드로잉
            "site": rel.parts[0],                      # giphy / pinterest
            "gesture": rel.parent.name,                # clapping, wink, ...
            "name": f.stem,
            "pts": np.stack(pts),                      # (T, 17, 2) 정규화 좌표
            "vis": np.stack(vis),                      # (T, 17) 보이는지
            "frame_idx": idx,                          # 원래 몇 번째 프레임이었는지
            "n_frames": len(data.get("frames", [])),
        })
    return library


# ── 직접 실행하면: 불러오기 + 점수가 말이 되는지 확인 ──
if __name__ == "__main__":
    import random
    import time

    t = time.time()
    lib = load_library()
    print(f"밈 {len(lib)}개 불러옴 ({time.time() - t:.1f}s)")
    moving = [m for m in lib if len(m["pts"]) >= 6]
    print(f"  움직이는 밈 (쓸 만한 프레임 6개 이상): {len(moving)}개, 정지 포즈: {len(lib) - len(moving)}개")

    rng = np.random.default_rng(0)
    random.seed(0)

    # (1) 같은 포즈에 흔들림/크기/위치 변화를 줘도 높은 점수가 나와야 함
    def jitter(pts, sigma):
        return pts + rng.normal(0, sigma, pts.shape)

    same, other = [], []
    for m in random.sample(lib, 200):
        f = (jitter(m["pts"][0], 0.15), m["vis"][0])          # 사람이 따라 할 때 정도의 오차
        same.append(pose_similarity(f, m["pts"][:1], m["vis"][:1])[0])
        o = random.choice(lib)
        other.append(pose_similarity((m["pts"][0], m["vis"][0]), o["pts"], o["vis"])[0])
    print(f"같은 포즈를 따라 함(오차 포함): 평균 {np.mean(same):.0f}%, "
          f"75% 넘는 비율 {np.mean(np.array(same) > 75) * 100:.0f}%")
    print(f"다른 밈의 가장 닮은 프레임: 평균 {np.mean(other):.0f}%, "
          f"75% 넘는 비율 {np.mean(np.array(other) > 75) * 100:.0f}%")

    # (2) Body Search: 밈 동작을 느리게/흔들어서 넣으면 그 밈이 1등이어야 함
    hits, t = 0, time.time()
    trials = random.sample(moving, 20)
    for m in trials:
        T = len(m["pts"])
        slow = np.linspace(0, T - 1, 30).round().astype(int)   # 다른 빠르기로 재생
        frames = [(jitter(m["pts"][k], 0.08), m["vis"][k]) for k in slow]
        top = search(frames, lib)
        hits += top[0][1]["json"] == m["json"]
    dt = (time.time() - t) / len(trials)
    print(f"Body Search 자기 자신 찾기: {hits}/{len(trials)} 1등, 검색 1번에 {dt:.2f}s")
