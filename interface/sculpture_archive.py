"""
완성한 조각을 아카이브에 저장 (👍 엄지척, drawing 페이지)
폴더: gesture_drawings/sculptures/<YYYYmmdd_HHMMSS>/
- drawing.png : 2D 캔버스
- motion.json : 세션 동안의 모든 뼈대 프레임 + 제스처 기록 + 쓴 색/굵기 + 총 시간
- replay.mp4  : motion.json 으로 2D 드로잉이 그려지는 과정을 다시 그린 짧은 영상 (아카이브 '움직임 다시 보기')
(snapshot.png, sculpture.glb 는 Blender 가 POST /save 로 같은 폴더에 저장)
(snapshot_<스타일>.png, sculpture_<스타일>.glb 는 archive 에서 '다른 스타일로 다시 렌더' 한 결과)

저장은 '따로 도는 일꾼(스레드)' 이 함 → 영상 만드는 동안에도 웹캠 화면이 안 멈춤
직접 테스트:  python sculpture_archive.py <motion.json 이 있는 폴더>  (replay.mp4 다시 만들기)
"""
import json
import math
import os
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import strokes

SCULPTURES = Path(os.environ.get("GESTURE_SCULPTURES")                 # 테스트할 때만 다른 폴더로
                  or Path(os.environ.get("GESTURE_DATA") or Path.home() / "Downloads") / "gesture_drawings" / "sculptures")
REPLAY_MAX_SEC = 12        # 다시 보기 영상 최대 길이 (긴 세션은 빨리 감기)
REPLAY_FPS = 24
REPLAY_HOLD_SEC = 1.5      # 끝에 완성된 그림을 잠깐 멈춰서 보여주기
MAX_CHECKPOINTS = 10
BLENDER_EXE = os.environ.get("BLENDER_EXE", r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")
BLENDER_SCRIPT = Path(__file__).resolve().parent / "blender_sculpture.py"
STYLES = {"tube": "Tube", "grid": "Grid Path", "scanline": "Scanline Body"}   # Blender 스타일 → 메뉴 이름
THICK_BLENDER = [0.02, 0.05, 0.10]       # 굵기 3단계 → Blender 튜브 굵기 (app.py THICKNESS 와 같음)
SEND_EVERY = 3                           # 살아 있을 때처럼 3 프레임마다 뼈대 하나


def new_folder():
    """저장할 새 폴더 (같은 초에 두 번 저장해도 안 겹치게)"""
    SCULPTURES.mkdir(parents=True, exist_ok=True)
    base = time.strftime("%Y%m%d_%H%M%S")
    folder, k = SCULPTURES / base, 1
    while folder.exists():
        k += 1
        folder = SCULPTURES / f"{base}_{k}"
    folder.mkdir()
    return folder


def count_saved():
    return len([d for d in SCULPTURES.iterdir() if d.is_dir()]) if SCULPTURES.exists() else 0


def kp_list(person):
    """YOLO 뼈대 → JSON 에 넣기 좋은 짧은 목록 [[x, y, 확신도] x 17] (소수점 줄여서 파일 작게)"""
    if person is None:
        return None
    xy, conf = person
    return [[round(float(x), 1), round(float(y), 1), round(float(c), 2)] for (x, y), c in zip(xy, conf)]


# ════════════════════════════════════════════
# 다시 보기 영상: 살아 있을 때와 똑같은 순서로 다시 그림 (추적기 → 몸 라인 → 붓)
# ════════════════════════════════════════════
def tracked(person, pts):
    """손목만 다듬은 점으로 (app.tracked_person 과 같음)"""
    if person is None:
        return None
    xy, conf = person[0].copy(), person[1].copy()
    for i, p in pts.items():
        if p is None:
            conf[i] = 0.0
        else:
            xy[i] = p["pt"]
    return xy, conf


def replay_frames(motion, style):
    """motion.json 내용으로 드로잉을 처음부터 다시 그리면서, 영상에 넣을 프레임(RGB)을 하나씩 내줌"""
    w, h = motion["w"], motion["h"]
    ink = strokes.InkCanvas(np.full((h, w, 3), style["bg"], np.float32))
    tracker = strokes.StrokeTracker()
    checkpoints = [(-1.0, ink.layers())]
    events = sorted(motion.get("events", []), key=lambda e: e["t"])
    frames = motion["frames"]
    step = max(1, math.ceil(len(frames) / (REPLAY_MAX_SEC * REPLAY_FPS)))   # 길면 빨리 감기
    ei, last_body = 0, None
    for idx, fr in enumerate(frames):
        t = fr["t"]
        while ei < len(events) and events[ei]["t"] <= t:        # 그 시간까지 일어난 제스처 반영
            g = events[ei]["gesture"]
            ei += 1
            if g in ("clap", "heart", "thumbs_down"):
                ink.end_all()
                ink.commit()
                tracker.reset()
            if g in ("clap", "heart"):
                checkpoints.append((t, ink.layers()))
                if len(checkpoints) > MAX_CHECKPOINTS:
                    checkpoints.pop(1)
            elif g == "thumbs_down":
                _, cp = checkpoints.pop() if len(checkpoints) > 1 else checkpoints[0]
                ink.restore(cp)
        ink.set_brush(style["palette"][fr["c"] % len(style["palette"])], style["opacity"])
        person = None
        if fr["kp"] is not None:
            a = np.array(fr["kp"], np.float32)
            person = (a[:, :2], a[:, 2])
        pts = tracker.update(person, w, t)
        drawn = tracked(person, pts)
        if idx % style["body_every"] == 0:                     # 몸 라인 (맨 위, 오래된 건 흐리게)
            if style["body_half_life"] > 0 and last_body is not None:
                ink.fade_body(0.5 ** ((t - last_body) / style["body_half_life"]))
            last_body = t
            if drawn is not None:
                dxy, dconf = drawn
                ink.body_lines([(dxy[a], dxy[b]) for a, b in style["edges"] if dconf[a] > 0.5 and dconf[b] > 0.5],
                               style["body_color"], style["body_px"])
        sw = strokes.shoulder_width(drawn[0], drawn[1], w) if drawn is not None else 0.15 * w
        base = style["brush_px"] * style["thickness"][fr["k"] % len(style["thickness"])]
        for i, p in pts.items():
            if p is None:
                if not tracker.tracks[i].active:
                    ink.end(i)
            else:
                ink.add_point(i, p["pt"], strokes.brush_width(base, p["speed"], sw), p["new"])
        if idx % step == 0:
            yield cv2.cvtColor(np.clip(ink.view, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)
    ink.end_all()
    last = cv2.cvtColor(np.clip(ink.view, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)
    for _ in range(int(REPLAY_HOLD_SEC * REPLAY_FPS)):        # 끝에 완성 그림 잠깐
        yield last


# ════════════════════════════════════════════
#  다른 스타일로 다시 렌더 (저장된 기록 → Blender 메시지 → 창 없는 Blender)
# ════════════════════════════════════════════
def saved_style(motion):
    """저장할 때 Blender 가 쓰던 스타일 (snapshot.png / sculpture.glb 의 스타일). 예전 조각은 모두 tube"""
    return (motion.get("blender") or {}).get("mode", "tube")


def style_ok(motion, mode):
    """이 조각을 이 스타일로 다시 지을 수 있는지 → (되는지, 안 되면 이유)"""
    if not any(f.get("kp") for f in motion.get("frames", [])):
        return False, "no skeleton frames were saved"
    if mode == "scanline" and not motion.get("scans"):
        return False, "saved before scanlines were recorded"
    return True, ""


def blender_messages(motion, mode):
    """
    motion.json → 살아 있을 때 Blender 로 갔던 것과 같은 메시지들 [[종류, 내용], ...] (시간 순서)
    - 새 조각 (version 2): 다듬은 손목 점 + 선 번호, 제스처 순간(유지 시간), 스캔라인, 되돌리기 목표 시간
    - 예전 조각: 원본 뼈대 + 제스처 기록으로 최대한 비슷하게 (선 번호/유지 시간 없음)
    """
    base = 1_000_000.0                                    # 시간은 차이만 중요 → 아무 기준이나
    w, h = int(motion.get("w", 640)), int(motion.get("h", 480))
    palette = motion.get("palette") or ["#EDEDED"]
    thick = motion.get("thickness_values") or THICK_BLENDER
    every = int(motion.get("send_every", SEND_EVERY))
    frames = motion.get("frames", [])
    out = []                                              # (시간, 같은 시간일 때 순서, 종류, 내용)

    def style_msg(c, k):
        code = palette[c % len(palette)]
        return {"mood": "none", "thickness": thick[k % len(thick)], "left_color": code, "right_color": code,
                "reason": ""}

    def frame_at(t):
        """시간 t 바로 뒤의 프레임 (제스처 순간의 색/뼈대)"""
        return next((f for f in frames if f["t"] >= t), frames[-1] if frames else {})

    last = None
    for i, f in enumerate(frames):
        ck = (f.get("c", 0), f.get("k", 1))
        if ck != last:                                    # 색/굵기가 바뀐 순간 = 새 튜브
            out.append((f["t"], 1, "style", style_msg(*ck)))
            last = ck
        if i % every or not f.get("kp"):
            continue
        kp = [list(p) for p in f["kp"]]
        msg = {"t": base + f["t"], "w": w, "h": h}
        if f.get("wr"):                                   # 다듬은 손목 점 (끊김/점프 처리 + 떨림 제거) + 선 번호
            for j, p in zip((9, 10), f["wr"]):
                kp[j] = list(p)
            msg["strokes"] = {"9": int(f["s"][0]), "10": int(f["s"][1])}
        msg["kp"] = kp
        out.append((f["t"], 2, "pose", msg))
    for s in motion.get("scans", []):
        out.append((s["t"], 2, "scan", {"t": base + s["t"], "w": w, "h": h, "rows": s["rows"]}))

    tools = motion.get("tools")                           # 새 조각: 제스처 순간 (id, 색, 유지 시간)
    cps = [0.0]                                           # 예전 조각: 체크포인트를 앱처럼 다시 따라가서 되돌리기 시간 찾기
    for n, e in enumerate(motion.get("events", [])):
        g, t = e["gesture"], float(e["t"])
        if g in ("clap", "heart"):
            cps.append(t)
            if len(cps) > MAX_CHECKPOINTS:
                cps.pop(1)
        elif g == "thumbs_down":
            back = cps.pop() if len(cps) > 1 else cps[0]
            to = e.get("to", back)
            out.append((t, 0, "undo", {"t": base + float(to)}))
        if tools is None and g in ("clap", "heart", "thumbs_down"):
            f = frame_at(t)
            out.append((t, 3, "tool", {"id": n + 1, "gesture": g, "t": base + t, "kp": f.get("kp"), "w": w, "h": h,
                                       "color": palette[f.get("c", 0) % len(palette)], "hold": 0.0}))
    for tl in tools or []:
        out.append((tl["t"], 3, "tool", {"id": tl["id"], "gesture": tl["gesture"], "t": base + tl["t"],
                                         "kp": tl.get("kp"), "w": w, "h": h, "color": tl["color"],
                                         "hold": float(tl.get("hold", 0))}))
    out.sort(key=lambda x: (x[0], x[1]))
    msgs = [["mode", {"mode": mode}]]
    grid = (motion.get("blender") or {}).get("grid_step")
    if grid:
        msgs.append(["settings", {"grid_step": grid}])
    return msgs + [[k, m] for _, _, k, m in out]


def rerender(folder, mode, status):
    """창 없는 Blender 로 다른 스타일 조각 만들기 → snapshot_<mode>.png + sculpture_<mode>.glb (30초~1분)"""
    folder = Path(folder)
    status.update(state="rendering", error="", started=time.time())
    msgs_file = folder / f"_rerender_{mode}.json"
    try:
        motion = json.loads((folder / "motion.json").read_text(encoding="utf-8"))
        ok, why = style_ok(motion, mode)
        if not ok:
            raise RuntimeError(why)
        msgs_file.write_text(json.dumps(blender_messages(motion, mode)), encoding="utf-8")
        r = subprocess.run([BLENDER_EXE, "-b", "--factory-startup", "--python", str(BLENDER_SCRIPT), "--",
                            "--rerender", str(msgs_file), "--out", str(folder), "--mode", mode],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if not (folder / f"sculpture_{mode}.glb").exists():
            raise RuntimeError((r.stdout + r.stderr).strip()[-400:] or "Blender made no file")
        status["state"] = "done"
    except Exception as e:                                # Blender 가 없거나 실패 → 화면에 이유
        status.update(state="error", error=str(e))
    finally:
        msgs_file.unlink(missing_ok=True)
    status["sec"] = round(time.time() - status["started"], 1)


def rerender_async(folder, mode, status):
    threading.Thread(target=rerender, args=(folder, mode, status), daemon=True).start()


# ════════════════════════════════════════════
#  조각 지도 (Step 6): glb 없는 조각은 먼저 Tube 로 만들고 → build_map.py (창 없는 Blender)
# ════════════════════════════════════════════
MAP_DIR = SCULPTURES.parent / "map"          # map_top.png, map_walk.mp4, map.json
MAP_SCRIPT = Path(__file__).resolve().parent / "build_map.py"


def has_glb(folder):
    return any(Path(folder).glob("sculpture*.glb"))


def build_map(walk, status):
    """지도 만들기: ① 3D 가 없는 조각은 Tube 로 다시 렌더 ② build_map.py → map_top.png (+ map_walk.mp4)"""
    status.update(state="rendering", step="", error="", started=time.time())
    try:
        folders = sorted(d for d in SCULPTURES.iterdir() if d.is_dir()) if SCULPTURES.exists() else []
        missing = [d for d in folders if not has_glb(d) and (d / "motion.json").exists()]
        for k, d in enumerate(missing):              # 예전 조각 (Blender 꺼져 있을 때 저장) → 3D 만들기
            status["step"] = f"making 3D for older sculptures {k + 1}/{len(missing)}"
            st = {}
            rerender(d, "tube", st)
        status["step"] = "laying out sculptures" + (" and filming the walk-through" if walk else "")
        cmd = [BLENDER_EXE, "-b", "--factory-startup", "--python", str(MAP_SCRIPT), "--",
               "--sculptures", str(SCULPTURES), "--out", str(MAP_DIR)]
        if not walk:
            cmd.append("--top-only")
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if "[map] done" not in r.stdout:
            raise RuntimeError((r.stdout + r.stderr).strip()[-400:] or "build_map.py made nothing")
        status["state"] = "done"
    except Exception as e:
        status.update(state="error", error=str(e))
    status["sec"] = round(time.time() - status["started"], 1)


def build_map_async(walk, status):
    threading.Thread(target=build_map, args=(walk, status), daemon=True).start()


def write_mp4(frames, path, w, h):
    """
    프레임들 → H.264 MP4 (브라우저에서 바로 재생됨). imageio_ffmpeg 안의 ffmpeg 사용 (따로 설치 X)
    안 되면 OpenCV mp4v 로 (브라우저에선 안 열릴 수 있음)
    """
    try:
        import imageio_ffmpeg
        writer = imageio_ffmpeg.write_frames(str(path), (w, h), fps=REPLAY_FPS, codec="libx264",
                                             pix_fmt_out="yuv420p", quality=7, macro_block_size=16,
                                             ffmpeg_log_level="error")
        writer.send(None)                                     # 시작
        n = 0
        for f in frames:
            writer.send(np.ascontiguousarray(f).tobytes())
            n += 1
        writer.close()
        return "h264", n
    except Exception as e:
        print("[archive] H.264 실패, mp4v 로:", e)
        tmp = Path("C:/yolo_tmp/replay_tmp.mp4")                # OpenCV 는 한글 경로에 못 씀
        tmp.parent.mkdir(exist_ok=True)
        vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), REPLAY_FPS, (w, h))
        n = 0
        for f in frames:
            vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
            n += 1
        vw.release()
        Path(path).write_bytes(tmp.read_bytes())
        tmp.unlink(missing_ok=True)
        return "mp4v", n


def render_replay(motion, style, path):
    return write_mp4(replay_frames(motion, style), path, motion["w"], motion["h"])


# ════════════════════════════════════════════
# 저장 (스레드)
# ════════════════════════════════════════════
def save(folder, drawing_bgr, motion, style, status):
    """drawing.png → motion.json → replay.mp4 순서로. status(dict) 에 진행 상황을 적음 (화면 표시용)"""
    try:
        status.update(state="saving", step="drawing")
        ok, png = cv2.imencode(".png", np.clip(drawing_bgr, 0, 255).astype(np.uint8))
        (folder / "drawing.png").write_bytes(png.tobytes())
        status.update(step="motion")
        (folder / "motion.json").write_text(json.dumps(motion, ensure_ascii=False), encoding="utf-8")
        status.update(step="replay")
        t0 = time.time()
        codec, n = render_replay(motion, style, folder / "replay.mp4")
        status.update(state="done", step="", codec=codec, replay_frames=n, replay_sec=round(time.time() - t0, 1))
    except Exception as e:
        status.update(state="error", error=str(e)[:200])
        print("[archive] 저장 실패:", e)


def save_async(folder, drawing_bgr, motion, style, status):
    th = threading.Thread(target=save, args=(folder, drawing_bgr.copy(), motion, style, status), daemon=True)
    th.start()
    return th


# ── 직접 실행: 저장된 폴더의 motion.json 으로 replay.mp4 다시 만들기 ──
if __name__ == "__main__":
    import sys
    folder = Path(sys.argv[1])
    motion = json.loads((folder / "motion.json").read_text(encoding="utf-8"))
    t0 = time.time()
    codec, n = render_replay(motion, motion["style"], folder / "replay.mp4")
    print(f"replay.mp4: {n} frames ({codec}) in {time.time() - t0:.1f}s")
