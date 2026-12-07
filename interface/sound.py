"""
Do-Re-Mi: 손 높이로 소리 내기 (numpy 로 소리를 직접 만들고 sounddevice 로 재생, 새로 설치할 것 없음)
- 오른손 높이 → 도레미파솔라시도 (C 장조, 가운데 도 ~ 높은 도)
- 왼손 높이   → 한 옥타브 낮은 베이스 음
- 두 손 모으기 → 북 소리
- 손이 '새로운 음 칸' 에 들어갈 때만 짧게 한 번 (계속 웅웅거리지 않게)

'오른손' 은 내 진짜 오른손 = 거울처럼 뒤집힌 화면에서 오른쪽에 보이는 손.
뒤집힌 화면에서는 YOLO 가 그 손을 '왼손목(9번)' 이라고 부름 → 그래서 오른손 = 9번 점.

직접 테스트:  python sound.py   (소리 파일 doremi_test.wav 만들기 + 음 칸 계산 확인)
"""
import os
import threading
import time

import numpy as np

RATE = 44100                                   # 1초에 소리 샘플 몇 개
NOTE_NAMES = ["do", "re", "mi", "fa", "sol", "la", "si", "do'"]
MIDI = [60, 62, 64, 65, 67, 69, 71, 72]        # C4 D4 E4 F4 G4 A4 B4 C5 (가운데 도 ~ 높은 도)
# 음마다 색 (BGR, 무지개 순서): 도 빨강 → 높은 도 분홍
NOTE_COLORS = [(60, 60, 230), (40, 140, 250), (40, 210, 240), (80, 200, 80),
               (200, 200, 40), (230, 120, 40), (200, 70, 150), (180, 110, 250)]
MELODY_WRIST, BASS_WRIST = 9, 10               # 뒤집힌 화면 기준: 9번 = 내 오른손, 10번 = 내 왼손

TOP, BOTTOM = 0.08, 0.92     # 화면 위/아래 이 비율 사이를 8칸으로 나눔 (맨 아래 칸 = 도)
HYST = 0.25                  # 칸 경계에서 떨리지 않게: 칸 높이의 25% 만큼 더 넘어가야 바뀜
MIN_GAP = 0.08               # 같은 손이 음을 너무 빨리 연달아 내지 않게 (초)
TOGETHER, APART = 0.45, 0.8  # 두 손 거리(어깨너비 기준)가 0.45 보다 가까워지면 북, 0.8 넘게 벌려야 다시 준비


def midi_to_hz(n):
    return 440.0 * 2 ** ((n - 69) / 12)


# ════════════════════════════════════════════
# 1. 소리 만들기 (미리 한 번 만들어 둠)
# ════════════════════════════════════════════
def tone(freq, length, harmonics, decay, gain):
    """짧은 음 하나: 사인파 + 배음(소리 색깔), 빨리 커졌다가 천천히 작아지는 모양"""
    t = np.arange(int(RATE * length)) / RATE
    wave = sum(a * np.sin(2 * np.pi * freq * (k + 1) * t) for k, a in enumerate(harmonics))
    env = np.minimum(t / 0.005, 1) * np.exp(-t / decay)       # 5ms 동안 커지고, 그다음 줄어듦
    env[-int(RATE * 0.01):] *= np.linspace(1, 0, int(RATE * 0.01))   # 끝을 부드럽게 (딱 소리 방지)
    return (gain * wave * env / sum(harmonics)).astype(np.float32)


def drum(gain=0.7):
    """북 소리: 낮게 떨어지는 '둥' + 아주 짧은 '착' (잡음)"""
    t = np.arange(int(RATE * 0.35)) / RATE
    pitch = 50 + 90 * np.exp(-t / 0.04)                       # 140Hz → 50Hz 로 빠르게 내려감
    body = np.sin(2 * np.pi * np.cumsum(pitch) / RATE) * np.exp(-t / 0.12)
    click = np.random.default_rng(0).normal(0, 1, len(t)) * np.exp(-t / 0.012) * 0.4
    return (gain * (body + click) / 1.4).astype(np.float32)


def make_sounds():
    melody = [tone(midi_to_hz(n), 0.45, [1, 0.35, 0.15], 0.22, 0.30) for n in MIDI]
    bass = [tone(midi_to_hz(n - 12), 0.55, [1, 0.5, 0.1], 0.30, 0.38) for n in MIDI]
    return {"melody": melody, "bass": bass, "drum": drum()}


# ════════════════════════════════════════════
# 2. 믹서: 여러 소리를 겹쳐서 계속 재생 (음이 서로 끊기지 않게)
# ════════════════════════════════════════════
class Synth:
    def __init__(self):
        import sounddevice as sd
        self.sounds = make_sounds()
        self.voices = []                       # 지금 울리고 있는 소리들 [소리, 어디까지 재생했는지]
        self.lock = threading.Lock()
        self.volume = float(os.environ.get("GESTURE_VOLUME", "1"))   # 테스트할 때 0 = 조용히
        self.played = 0                        # 지금까지 낸 소리 개수 (확인용)
        self.stream = sd.OutputStream(samplerate=RATE, channels=1, dtype="float32",
                                      blocksize=512, latency="low", callback=self._callback)
        self.stream.start()

    def play(self, kind, note=0):
        """kind = 'melody' / 'bass' / 'drum'. 바로 돌아옴 (소리는 스피커 쪽 스레드에서 남)"""
        buf = self.sounds[kind] if kind == "drum" else self.sounds[kind][note]
        with self.lock:
            self.voices.append([buf, 0])
            self.voices = self.voices[-12:]    # 너무 많이 겹치면 오래된 것부터 버림
            self.played += 1

    def _callback(self, out, frames, _time, _status):
        """스피커가 소리를 더 달라고 할 때마다 (약 0.01초마다) 불림: 울리는 소리를 다 더해서 넘겨줌"""
        mix = np.zeros(frames, np.float32)
        with self.lock:
            for v in self.voices:
                buf, pos = v
                n = min(frames, len(buf) - pos)
                mix[:n] += buf[pos:pos + n]
                v[1] = pos + n
            self.voices = [v for v in self.voices if v[1] < len(v[0])]
        out[:, 0] = np.tanh(mix * self.volume)                # 너무 크면 부드럽게 눌러줌 (찢어짐 방지)


# ════════════════════════════════════════════
# 3. 손 높이 → 음 칸, 손 모으기 → 북 (소리를 '언제' 낼지 정하는 규칙)
# ════════════════════════════════════════════
def band_edges(h):
    """화면 높이 h 에서 8칸의 경계선 y 좌표 9개 (위에서 아래로)"""
    return np.linspace(TOP * h, BOTTOM * h, 9)


class DoReMi:
    def __init__(self):
        self.zone = {MELODY_WRIST: None, BASS_WRIST: None}       # 손마다 지금 있는 음 칸 (0 = 도)
        self.last = {MELODY_WRIST: 0.0, BASS_WRIST: 0.0}         # 마지막으로 소리 낸 시간
        self.together = False

    def zone_of(self, y, h, current):
        """손목 y 좌표 → 음 칸 번호 (0 = 도, 7 = 높은 도). 경계 근처에선 지금 칸 유지"""
        band = (BOTTOM - TOP) * h / 8
        if current is not None:
            lo = BOTTOM * h - (current + 1) * band - HYST * band    # 지금 칸 + 여유
            hi = BOTTOM * h - current * band + HYST * band
            if lo <= y <= hi:
                return current
        return int(np.clip((BOTTOM * h - y) // band, 0, 7))

    def update(self, xy, conf, h, now=None):
        """매 프레임 부름 → 이번에 낼 소리 목록 [('melody', 칸, 손위치), ('bass', ...), ('drum', None, 위치)]"""
        now = time.time() if now is None else now
        events = []
        for wrist, kind in ((MELODY_WRIST, "melody"), (BASS_WRIST, "bass")):
            if conf[wrist] < 0.5:
                self.zone[wrist] = None                          # 손이 안 보이면 다시 들어올 때 소리
                continue
            z = self.zone_of(xy[wrist][1], h, self.zone[wrist])
            if z != self.zone[wrist] and now - self.last[wrist] >= MIN_GAP:
                self.zone[wrist], self.last[wrist] = z, now
                events.append((kind, z, xy[wrist]))

        # 북: 두 손이 가까워지는 순간 한 번. 다시 벌려야 다음 북을 칠 수 있음
        if min(conf[5], conf[6], conf[9], conf[10]) > 0.5:
            sw = np.linalg.norm(xy[5] - xy[6])
            d = np.linalg.norm(xy[9] - xy[10]) / max(sw, 1)
            if not self.together and d < TOGETHER:
                self.together = True
                events.append(("drum", None, (xy[9] + xy[10]) / 2))
            elif self.together and d > APART:
                self.together = False
        return events


# ════════════════════════════════════════════
# 4. 그리기: 웹캠 위 음 안내선, 드로잉 위 색 점
# ════════════════════════════════════════════
def draw_guides(img, doremi):
    """웹캠 화면에 옅은 가로선 8칸 + 음 이름 (오른쪽 = 멜로디, 왼쪽 = 베이스). 지금 손이 있는 칸은 진하게"""
    import cv2
    h, w = img.shape[:2]
    edges = band_edges(h)
    layer = img.copy()
    for y in edges:
        cv2.line(layer, (0, int(y)), (w, int(y)), (255, 255, 255), 1, cv2.LINE_AA)
    for i in range(8):
        y = int((edges[7 - i] + edges[8 - i]) / 2) + 5          # 칸 가운데 (i = 0 이 맨 아래)
        for wrist, x, align in ((MELODY_WRIST, w - 8, "right"), (BASS_WRIST, 8, "left")):
            active = doremi.zone[wrist] == i
            label = NOTE_NAMES[i]
            scale = 0.55 if wrist == MELODY_WRIST else 0.42
            (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            tx = x - tw if align == "right" else x
            cv2.putText(layer, label, (tx, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                        NOTE_COLORS[i] if active else (255, 255, 255), 2 if active else 1, cv2.LINE_AA)
    cv2.addWeighted(layer, 0.45, img, 0.55, 0, dst=img)          # 옅게 (반투명)
    return img


def stamp(canvas, kind, note, pos):
    """드로잉 종이에 음 색깔 점 찍기: 멜로디 = 채운 점, 베이스 = 굵은 고리, 북 = 검은 고리"""
    import cv2
    p = (int(pos[0]), int(pos[1]))
    if kind == "melody":
        cv2.circle(canvas, p, 9, NOTE_COLORS[note], -1, cv2.LINE_AA)
    elif kind == "bass":
        cv2.circle(canvas, p, 13, NOTE_COLORS[note], 3, cv2.LINE_AA)
    else:
        cv2.circle(canvas, p, 18, (30, 30, 30), 4, cv2.LINE_AA)


# ── 직접 실행하면: 소리 파일 만들기 + 규칙 확인 (스피커로는 안 틂) ──
if __name__ == "__main__":
    import wave
    s = make_sounds()
    for name, freq_list in (("melody", MIDI), ("bass", [n - 12 for n in MIDI])):
        for buf, n in zip(s[name], freq_list):
            spec = np.abs(np.fft.rfft(buf))
            peak = np.fft.rfftfreq(len(buf), 1 / RATE)[np.argmax(spec)]
            assert abs(peak - midi_to_hz(n)) < 3, (name, n, peak)
    print("음 높이 확인 OK: 멜로디", [round(midi_to_hz(n)) for n in MIDI], "Hz, 베이스는 그 절반")
    print("최대 크기:", max(float(np.abs(b).max()) for b in s["melody"] + s["bass"] + [s["drum"]]))

    # 도레미파솔라시도 + 베이스 + 북을 wav 로 저장 (직접 들어보기용)
    gap = np.zeros(int(RATE * 0.25), np.float32)
    song = np.concatenate([np.concatenate([m + b[:len(m)] if i % 4 == 0 else m, gap])   # 도/솔에 베이스
                           for i, (m, b) in enumerate(zip(s["melody"], s["bass"]))] + [s["drum"], gap, s["drum"]])
    song = np.tanh(song)
    with wave.open("doremi_test.wav", "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((song * 32767).astype(np.int16).tobytes())
    print("doremi_test.wav 저장 (도레미파솔라시도, 도/솔에 베이스, 마지막에 북 두 번)")

    # 규칙: 손을 천천히 위로 올리면 8번, 경계에서 떨면 추가로 안 울려야 함
    d, h, t = DoReMi(), 480, 0.0
    xy, conf = np.zeros((17, 2)), np.zeros(17)
    conf[[5, 6, 9]] = 1
    xy[5], xy[6] = (360, 200), (280, 200)
    notes = []
    for y in np.linspace(440, 40, 80):                     # 아래 → 위 로 천천히
        xy[9] = (400, y)
        t += 0.05
        notes += [NOTE_NAMES[e[1]] for e in d.update(xy, conf, h, t) if e[0] == "melody"]
    print("손을 아래→위로:", " ".join(notes))
    edge = band_edges(h)[4]
    xy[9] = (400, edge)                                    # 먼저 경계로 옮기고 (여기서 1번 울리는 건 정상)
    t += 0.05
    d.update(xy, conf, h, t)
    jitter = 0
    for k in range(40):                                    # 칸 경계에서 ±5px 떨기
        xy[9] = (400, edge + (5 if k % 2 else -5))
        t += 0.05
        jitter += len(d.update(xy, conf, h, t))
    print("경계에서 40번 떨었을 때 추가로 난 소리:", jitter, "(0 이어야 함)")
