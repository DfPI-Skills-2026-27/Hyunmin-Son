"""
로컬 AI 에이전트 (Ollama + qwen3.5:4b): 내 움직임 요약을 읽고 3D 조각의 '모양'을 고름
- 몇 초마다 움직임 요약(포즈 태그, 손목 속도 등)을 AI 에게 보여줌
- AI 는 JSON 으로 대답: 분위기(mood), 튜브 굵기, 왼손/오른손 튜브 색, 짧은 이유
- 인터넷 안 씀: 내 컴퓨터의 Ollama (localhost:11434) 에서만 돌아감
- AI 는 '따로 도는 일꾼(스레드)' 에서 생각함 → 대답이 느려도 웹캠 화면은 안 멈춤

직접 테스트:  python motion_agent.py   (가짜 움직임 3가지로 AI 대답 확인)
"""
import json
import re
import threading
import time
import urllib.request

import numpy as np

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL = "qwen3.5:4b"
AGENT_SEC = 5.0          # 몇 초마다 AI 에게 물어볼지
MOODS = ["agitation", "elation", "contemplation"]

# AI 가 꼭 이 모양의 JSON 으로만 대답하게 하는 '틀' (Ollama structured output)
SCHEMA = {
    "type": "object",
    "properties": {
        "mood": {"type": "string", "enum": MOODS},
        "thickness": {"type": "number"},
        "left_color": {"type": "string"},
        "right_color": {"type": "string"},
        "reason": {"type": "string"},
    },
    "required": ["mood", "thickness", "left_color", "right_color", "reason"],
}

# AI 에게 주는 역할 설명 (영어가 작은 모델에서 더 안정적)
SYSTEM = """You are the art director of a live 3D motion sculpture.
A dancer's wrist paths become tubes rising over time. Every few seconds you read a short
summary of the last seconds of movement and choose the form of the NEXT part of the tubes.

Summary fields:
- pose_tags: share of frames with each pose (hands up, hands together, hand near face, arms open)
- wrist_speed: in shoulder-widths per second. Under 0.5 = still, 0.5-2 = moderate, over 2 = fast
- jerkiness: how much the speed changes frame to frame (0 = smooth, over 1 = jerky)
- hands_height: wrists above shoulders in shoulder-widths (positive = raised)
- arm_spread: distance between wrists in shoulder-widths

Choose:
- mood: "agitation" (fast, jerky, tense), "elation" (raised, open, expansive) or
  "contemplation" (slow, still, hands near face or together)
- thickness: tube radius from 0.01 (thin, nervous line) to 0.12 (heavy, generous)
- left_color, right_color: hex colours like "#e04020" that express the mood
- reason: one short sentence (max 15 words) on what in the movement led to your choice

Answer with JSON only."""


# ════════════════════════════════════════════
# 1. 움직임 요약 만들기 (최근 몇 초 동안의 뼈대 기록 → 숫자 몇 개)
# ════════════════════════════════════════════
def motion_summary(history):
    """history: [(시간, xy 17점, 확신도 17개, 포즈 태그 set), ...] → AI 에게 줄 짧은 요약"""
    if len(history) < 5:
        return None
    seconds = history[-1][0] - history[0][0]
    if seconds < 1:
        return None

    tag_count = {}
    for _, _, _, tags in history:
        for tag in tags:
            tag_count[tag] = tag_count.get(tag, 0) + 1
    pose_tags = {tag: round(n / len(history), 2) for tag, n in tag_count.items()}

    speeds = {9: [], 10: []}          # 9 = 왼손목, 10 = 오른손목
    heights, spreads = [], []
    for (t0, xy0, c0, _), (t1, xy1, c1, _) in zip(history, history[1:]):
        if c1[5] < 0.5 or c1[6] < 0.5:              # 어깨가 안 보이면 크기 기준이 없음
            continue
        sw = float(np.linalg.norm(xy1[5] - xy1[6]))  # 어깨 너비 = 몸 크기 기준 (멀리 서도 같은 값)
        dt = t1 - t0
        if sw < 1 or dt <= 0:
            continue
        shoulder_y = (xy1[5][1] + xy1[6][1]) / 2
        for i in (9, 10):
            if c0[i] > 0.5 and c1[i] > 0.5:
                speeds[i].append(float(np.linalg.norm(xy1[i] - xy0[i])) / dt / sw)
            if c1[i] > 0.5:
                heights.append((shoulder_y - xy1[i][1]) / sw)   # 화면은 위쪽이 y 작음
        if c1[9] > 0.5 and c1[10] > 0.5:
            spreads.append(float(np.linalg.norm(xy1[9] - xy1[10])) / sw)

    def avg(v):
        return round(float(np.mean(v)), 2) if v else 0.0

    all_speeds = speeds[9] + speeds[10]
    jerk = [abs(b - a) for s in speeds.values() for a, b in zip(s, s[1:])]
    return {
        "seconds": round(seconds, 1),
        "pose_tags": pose_tags,
        "wrist_speed": {"left": avg(speeds[9]), "right": avg(speeds[10]),
                        "max": round(max(all_speeds), 2) if all_speeds else 0.0},
        "jerkiness": avg(jerk),
        "hands_height": avg(heights),
        "arm_spread": avg(spreads),
    }


# ════════════════════════════════════════════
# 2. AI 에게 물어보기
# ════════════════════════════════════════════
HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
DEFAULT_COLORS = {"left_color": "#dc3c3c", "right_color": "#286edc"}   # 원래 빨강/파랑


def ask_llm(summary):
    body = {
        "model": MODEL,
        "stream": False,
        "think": False,                  # '생각 과정' 끄기 → 대답이 훨씬 빠름
        "format": SCHEMA,
        "options": {"temperature": 0.6},
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": json.dumps(summary)}],
    }
    req = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    # 첫 번째는 모델을 메모리에 올리느라 오래 걸릴 수 있어서 넉넉히 기다림
    with urllib.request.urlopen(req, timeout=120) as r:
        reply = json.loads(r.read())
    return clean(json.loads(reply["message"]["content"]))


def clean(raw):
    """AI 대답이 이상해도 안전하게: 범위 밖 숫자는 자르고, 이상한 색은 기본색으로"""
    mood = raw.get("mood") if raw.get("mood") in MOODS else "contemplation"
    try:
        thickness = min(max(float(raw.get("thickness", 0.04)), 0.01), 0.12)
    except (TypeError, ValueError):
        thickness = 0.04
    d = {"mood": mood, "thickness": round(thickness, 3),
         "reason": str(raw.get("reason", "")).strip()[:160]}
    for key, default in DEFAULT_COLORS.items():
        c = str(raw.get(key, "")).strip()
        d[key] = c if HEX.match(c) else default
    return d


# ════════════════════════════════════════════
# 3. 에이전트 일꾼: 새 요약이 있으면 AGENT_SEC 초마다 AI 에게 물어봄
# ════════════════════════════════════════════
class MotionAgent:
    def __init__(self):
        self.summary = None          # app.py 가 넣어주는 최신 요약
        self.summary_no = 0
        self.decision = None         # AI 의 최신 결정 (dict)
        self.decision_no = 0         # 새 결정마다 +1 (화면 갱신 / Blender 전송 판단용)
        self.status = "waiting for movement…"
        threading.Thread(target=self._loop, daemon=True).start()

    def update_summary(self, summary):
        """app.py 에서 부름 (바로 돌아옴)"""
        if summary is not None:
            self.summary = summary
            self.summary_no += 1

    def _loop(self):
        asked_no, last_ask = 0, 0.0
        while True:
            time.sleep(0.5)
            if self.summary_no == asked_no or time.time() - last_ask < AGENT_SEC:
                continue                             # 새 움직임이 없거나 아직 쉴 시간
            asked_no, last_ask = self.summary_no, time.time()
            self.status = "thinking…"
            try:
                decision = ask_llm(self.summary)
                decision["summary"] = self.summary   # 화면에 '무엇을 보고' 골랐는지도 보여주려고
                self.decision = decision
                self.decision_no += 1
                self.status = "ok"
            except OSError:
                self.status = "Ollama not reachable (is it running?)"
            except (ValueError, KeyError):
                self.status = "AI answer was not valid JSON, will retry"


# ── 직접 실행하면: 가짜 움직임 요약 3가지로 AI 대답 확인 ──
if __name__ == "__main__":
    tests = {
        "fast & jerky": {"seconds": 5.0, "pose_tags": {"arms open": 0.3},
                         "wrist_speed": {"left": 3.1, "right": 2.8, "max": 6.5},
                         "jerkiness": 1.6, "hands_height": -0.2, "arm_spread": 2.4},
        "hands up, open": {"seconds": 5.0, "pose_tags": {"hands up": 0.8, "arms open": 0.6},
                           "wrist_speed": {"left": 1.2, "right": 1.1, "max": 2.0},
                           "jerkiness": 0.3, "hands_height": 1.4, "arm_spread": 3.0},
        "still, hand on face": {"seconds": 5.0, "pose_tags": {"hand near face": 0.9},
                                "wrist_speed": {"left": 0.1, "right": 0.2, "max": 0.4},
                                "jerkiness": 0.05, "hands_height": 0.3, "arm_spread": 0.6},
    }
    for name, summary in tests.items():
        start = time.time()
        print(f"{name:20s} → {ask_llm(summary)}  ({time.time() - start:.1f}s)")
