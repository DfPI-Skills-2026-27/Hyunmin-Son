"""
Scanline Body 용: 몸 실루엣(MediaPipe 셀피 세그멘테이션)을 가로줄 N개로 잘라서 '몸이 있는 구간' 만 남기기
- 마스크 이미지는 통째로 저장하지 않고, 줄마다 [시작 x, 끝 x] 만 → 가볍게
- 결과: [[y, [[x0, x1], [x0, x1], ...]], ...]  (몸이 지나가는 줄만)

직접 테스트:  python scanlines.py   (밈 사진 몇 장으로 줄 수 확인)
"""
import time
import urllib.request
import os
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/"
             "selfie_segmenter/float16/latest/selfie_segmenter.tflite")
MODEL_FILE = HERE / "selfie_segmenter.tflite"
ROWS = 64                  # 가로줄 개수 (Tune 패널에서 바뀜). 촘촘할수록 점묘(디더) 몸이 또렷
EVERY = 3                  # 몇 프레임마다 한 장씩 (Tune 패널에서 바뀜)
MIN_LEN = 4                # 이보다 짧은 구간(px)은 잡음으로 보고 버림
THRESHOLD = 0.5            # 마스크 값이 이보다 크면 '몸'


class Scanner:
    """MediaPipe 셀피 세그멘테이션 (처음 한 번 모델 자동 다운로드, 약 250KB)"""
    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        if not MODEL_FILE.exists():
            urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
        self.mp = mp
        self.model = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_buffer=MODEL_FILE.read_bytes()),
            running_mode=vision.RunningMode.VIDEO, output_confidence_masks=True,
            output_category_mask=False))
        self.start, self.last_ts = time.time(), -1
        self.ms = 0.0

    def mask(self, frame_bgr):
        """몸일 확률 (0~1) 마스크, 프레임과 같은 크기"""
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        ts = max(int((time.time() - self.start) * 1000), self.last_ts + 1)   # 영상 모드는 시간이 늘 증가해야 함
        self.last_ts = ts
        t0 = time.perf_counter()
        r = self.model.segment_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ts)
        self.ms = (time.perf_counter() - t0) * 1000
        m = r.confidence_masks[0].numpy_view()
        m = m[..., 0] if m.ndim == 3 else m
        if m.shape[:2] != frame_bgr.shape[:2]:
            m = cv2.resize(m, (frame_bgr.shape[1], frame_bgr.shape[0]))
        return m


def rows_of(mask, n=None):
    """마스크 → 가로줄 n 개의 '몸이 있는 구간' [[y, [[x0, x1], ...]], ...] (몸이 없는 줄은 뺌)"""
    n = n or ROWS
    h, w = mask.shape[:2]
    out = []
    for y in np.linspace(h * 0.02, h * 0.98, n).astype(int):
        line = np.concatenate([[False], mask[y] > THRESHOLD, [False]])
        edges = np.flatnonzero(np.diff(line.astype(np.int8)))     # 켜짐/꺼짐이 바뀌는 곳
        segs = [[int(a), int(b)] for a, b in zip(edges[::2], edges[1::2]) if b - a >= MIN_LEN]
        if segs:
            out.append([int(y), segs])
    return out


def draw_rows(img, rows, color=(255, 220, 80)):
    """웹캠 화면 위에 스캔라인 미리보기 (Scanline 스타일일 때)"""
    for y, segs in rows:
        for x0, x1 in segs:
            cv2.line(img, (x0, y), (x1, y), color, 1, cv2.LINE_AA)
    return img


if __name__ == "__main__":
    sc = Scanner()
    files = sorted((Path(os.environ.get("GESTURE_DATA") or Path.home() / "Downloads") / "pinterest_gestures" / "shrug").glob("*.jpg"))[:6]
    for f in files:
        img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
        rows = rows_of(sc.mask(img))
        segs = sum(len(s) for _, s in rows)
        print(f"{f.name}: {len(rows)} of {ROWS} rows have body, {segs} segments, {sc.ms:.1f} ms, "
              f"{len(str(rows))} chars")
