"""
Blender 안에서 돌리는 스크립트: app.py 가 보내는 뼈대 점을 받아서 3D '모션 조각' 만들기
- 뼈대 하나 = 바닥에 누운 얇은 회색 선 한 층. 시간이 지날수록 위로 쌓임 (시간 = Z축)
- 손목이 지나간 길 = 튜브 (빨강 = 왼손, 파랑 = 오른손)
- Blender 는 127.0.0.1:8800 에서 기다림 (내 컴퓨터 안에서만 연결 가능)

실행 (Blender 화면 열기):
    "C:\\Program Files\\Blender Foundation\\Blender 5.2\\blender.exe" --python blender_sculpture.py
화면 없이 서버만 (창 없이 뒤에서 돌리기):
    blender.exe -b --python blender_sculpture.py -- --headless
화면 없이 테스트 (가짜 데이터로 그림 한 장 저장):
    blender.exe -b --python blender_sculpture.py -- --demo demo.png

받는 주소:
    POST /pose      {"t": 초, "w": 화면폭, "h": 화면높이, "kp": [[x, y, 확신도] x 17]}
    POST /gesture   {"gesture": "wink|hands together|hands up|arms open|hand near face",
                     "t", "w", "h", "kp", "image": JPG base64 (선택), "meme": 이름 (선택)}
                    ← 제스처를 0.5초 유지하면 그 높이에 화석 모양 하나 (+ 그 순간 Meme Twin 사진 판)
    POST /clear     조각 전부 지우기
    POST /settings  {"grid_step": m} ← Tune 패널 값 (바뀌면 다시 지음)
    POST /scan      {"t", "w", "h", "rows": [[y, [[x0, x1], ...]], ...]} ← 몸 실루엣 가로줄 (Scanline)
    POST /tool      {"id", "t", "gesture", "color", "hold", "kp"} ← 제스처 순간 (Grid: 큐브, Scanline: 색 판)
    POST /mode      {"mode": "tube|grid|scanline"} ← 조각 스타일 바꾸기 (이 세션 기록으로 바로 다시 지음)
    POST /save      {"folder": 경로} ← 완성 (손 제스처 👍): snapshot.png + sculpture.glb 저장
    POST /undo      {"t": 체크포인트 시간} ← 그 뒤에 생긴 층/튜브/밈 판 지우고 높이 되감기 (손 제스처 👎)
    POST /meme      {"t", "image": JPG base64, "meme": 이름} ← 밈 사진 판만 하나 (손 제스처 도구 발동 때)
    POST /style     {"mood": "agitation|elation|contemplation", "thickness": 0.04,
                     "left_color": "#dd3c3c", "right_color": "#2a6edb"}  ← AI 에이전트가 고른 모양
    GET  /ping      연결 확인
    GET  /snapshot  가장 최근 렌더 사진 (PNG). 아직 없으면 204 (내용 없음)
    POST /film      {"drawing": PNG base64, "path": 저장할 mp4 경로} ← 15초 필름 만들기 (1~2분)
    GET  /film      필름 진행 상황 {"state": idle|queued|rendering|done|error, "frame", "frames", "path"}
"""
import base64
import json
import queue
import random
import sys
import tempfile
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path

import bpy
import numpy as np                  # Blender 에 같이 들어 있음 (따로 설치 안 해도 됨)

# ── 설정 (숫자만 바꿔서 모양 조절) ──
HOST, PORT = "127.0.0.1", 8800
# 데이터셋 폴더: 기본 = 이 PC 의 Downloads. 다른 곳이면 환경변수 GESTURE_DATA 로 바꾸기
DATA_ROOT = Path(os.environ.get("GESTURE_DATA") or Path.home() / "Downloads")
SCALE = 4.0        # 카메라 화면 가로폭이 Blender 에서 몇 m 가 될지
Z_PER_SEC = 0.3    # 1초에 몇 m 씩 위로 쌓을지
KEEP_SEC = 120     # 최근 몇 초까지만 남길지 (한 사람의 세션 전체가 조각에 남게. 느려지면 줄이기)
MIN_CONF = 0.5     # 이보다 확신도가 낮은 점은 무시
BONE_DEPTH = 0.006  # 뼈대 선 굵기 (반지름, m)
TUBE_DEPTH = 0.04   # 손목 튜브 굵기 (반지름, m)
SEGMENT_POINTS = 20  # 손목 튜브를 몇 점마다 한 토막으로 끊을지 (오래된 토막부터 지우려고)
RENDER_SEC = 1.0   # 몇 초마다 스냅샷을 새로 렌더할지 (Eevee 한 장 ~0.15초라 1초면 충분히 가벼움)
SNAPSHOT_FILE = Path(tempfile.gettempdir()) / "gesture_sculpture.png"   # 렌더 사진 임시 파일

# 뼈대 연결선 (점 번호 쌍): app.py / make_drawings.py 와 같음
EDGES = [(0, 1), (0, 2), (1, 3), (2, 4),
         (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
         (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16)]
# 손목: 점 번호 → (오브젝트 이름, 색 RGB 0~1). app.py 드로잉과 같은 빨강/파랑
WRISTS = {9: ("wrist_left", (0.86, 0.24, 0.24)),
          10: ("wrist_right", (0.16, 0.43, 0.86))}
COLLECTION = "MotionSculpture"

# 조각 스타일 (drawing 페이지의 Blender style 메뉴). 바꾸면 이 세션의 기록(history)으로 처음부터 다시 지음
MODES = ("tube", "grid", "scanline")
RECORD = {"pose", "style", "undo", "meme", "gesture", "tool", "scan"}   # 다시 짓기용으로 기록하는 메시지
DEFAULT_SETTINGS = {"grid_step": 0.1}    # Grid(회로) 격자 간격 (m). POST /settings 로 바뀜
# ── Grid = 회로 스타일: 직각으로 꼬불꼬불한 가는 흰 선 + 작은 사각형 + 제스처 때 화면 밖까지 뻗는 가로 신호선 ──
GRID_LINE = 0.004                        # 선 굵기 (반지름, m)
GRID_GLOW, FILL_GLOW = 0.9, 1.0          # 약한 빛 (선 / 칠한 사각형·신호선)
CIRCUIT_DETOUR = 0.55                    # 한두 칸 옆으로 비켜 갈 확률 (높을수록 꼬불꼬불)
CIRCUIT_RUN = 3                          # 한 번에 곧장 가는 최대 칸 수 (작을수록 자주 꺾임)
CIRCUIT_BOX_P = 0.06                     # 꺾이는 점마다 빈 사각형이 붙을 확률
CIRCUIT_FILL_P = 0.05                    # 꺾이는 점마다 칠한 사각형이 붙을 확률
CIRCUIT_ACCENTS = ["#E8DCC8", "#FFFFFF", "#F0A030", "#5A2E44"]   # 붓 색 말고 섞이는 색 (크림, 흰, 주황, 자두)
SIGNAL_LEN = 8.0                         # 신호선 길이 (m): 화면 밖까지
SIGNAL_GAP, SIGNAL_W = 0.045, 0.007      # 신호선 사이 간격 / 굵기 (m)
# ── Scanline = 점묘 스캔 스타일: 크림색 짧은 가로 점선으로 된 몸 + 화면 가장자리 HUD ──
SCAN_DEPTH_PER_SEC = 0.12                # 1초에 몇 m 씩 뒤로 쌓을지 (정면에서 보면 움직임이 겹친 한 몸)
SCAN_LINE = 0.45                         # 점선 굵기 = 줄 간격의 이 비율
SCAN_GLOW = 0.9                          # 약한 빛
SCAN_COLOR = (0.902, 0.878, 0.824)       # 크림 #E6E0D2
SCAN_DASH, SCAN_GAP = (2.0, 9.0), (1.0, 4.0)   # 점선 토막 길이 / 사이 간격 (카메라 픽셀, 최소~최대)
SCAN_MAX_PX = 1.6                        # 점선 굵기 최대 (카메라 픽셀, 반지름)
SCAN_TRAIL_HALF = 2.5                    # 최신 몸 뒤 잔상: 이 장 수마다 절반으로 듬성해짐
SCAN_KEY_SEC, SCAN_KEY_DENS = 1.5, (0.16, 0.05)  # 연속사진처럼 이 초마다 한 장은 남김 (밀도: 최근 → 오래된)
HUD_COLOR, HUD_GLOW = SCAN_COLOR, 0.8
HUD_LINE = 0.0006                        # HUD 선 굵기 (카메라 앞 1 m 기준)
HUD_FONT = Path("C:/Windows/Fonts/consola.ttf")   # Mono 글꼴 (없으면 Blender 기본 글꼴)

# ── 작품 모양 (Step 3): 어두운 배경 + 빛나는 선 + 분위기 조명 + 도는 카메라 + 부드러운 번짐(bloom) ──
BONE_COLOR = (0.929, 0.929, 0.929)     # 기본 선 색 #EDEDED (뼈대, 격자 선, 스캔라인)
GLOW = {"bone": 0.5, "tube": 3.0, "fossil": 2.2, "meme": 0.9}   # 얼마나 밝게 빛날지 (0 = 안 빛남)
# 뼈대 선은 수백 개가 겹쳐서 조금만 빛나도 하얀 판처럼 보임 → 일부러 약하게
BACKGROUND = (0.0, 0.0, 0.0)           # 검은 배경
ORBIT_SEC = 60.0                       # 카메라가 조각 둘레를 한 바퀴 도는 데 몇 초 (0 = 안 돎)
BLOOM_STRENGTH, BLOOM_THRESHOLD = 0.6, 0.7   # 빛 번짐 세기 / 이보다 밝은 곳만 번짐
# Qwen 이 고른 분위기 → 조명 색
MOOD_LIGHT = {"agitation": (1.00, 0.28, 0.15), "elation": (1.00, 0.78, 0.35),
              "contemplation": (0.35, 0.55, 1.00), "none": (0.85, 0.85, 0.90)}
# AI 에이전트의 분위기(mood) → 튜브 단면이 얼마나 둥근지 (0 = 각진 마름모, 클수록 매끈)
MOOD_ROUNDNESS = {"agitation": 0, "contemplation": 3, "elation": 5}


def default_style():
    """에이전트가 아직 아무것도 안 골랐을 때: 처음 빨강/파랑, 기본 굵기"""
    return {"mood": "none", "thickness": TUBE_DEPTH,
            "colors": {i: rgb for i, (_, rgb) in WRISTS.items()}}


def hex_to_rgb(text, fallback):
    """'#ff8800' 같은 색 글자 → (1.0, 0.53, 0.0). 이상한 값이면 원래 색 사용"""
    try:
        text = str(text).lstrip("#")
        if len(text) != 6:
            return fallback
        return tuple(int(text[k:k + 2], 16) / 255 for k in (0, 2, 4))
    except ValueError:
        return fallback


# ════════════════════════════════════════════
# 1. 장면 준비: 어두운 배경, 분위기 조명, 카메라, 빛 번짐, 재료(색)
# ════════════════════════════════════════════
def setup_scene():
    scene = bpy.context.scene
    # Eevee = 빛나는 재료와 번짐을 그릴 수 있는 렌더러. 첫 렌더만 느리고(준비 ~10초) 그다음은 0.2초 정도
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 16              # 적을수록 빠름, 많을수록 매끈
    scene.view_settings.view_transform = "AgX"       # 아주 밝은 빛도 자연스럽게
    scene.render.resolution_x, scene.render.resolution_y = 640, 480   # app.py 화면과 같은 비율
    scene.render.resolution_percentage = 100
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    scene.world.color = BACKGROUND                   # 화면 미리보기용
    bg = scene.world.node_tree.nodes.get("Background") if scene.world.node_tree else None
    if bg is not None:
        bg.inputs["Color"].default_value = (*BACKGROUND, 1)   # 렌더용 어두운 배경

    # 처음 Blender 를 열면 있는 기본 큐브/조명은 치우기 (조명은 분위기 조명으로 대신)
    for name in ("Cube", "Light"):
        obj = bpy.data.objects.get(name)
        if obj is not None:
            bpy.data.objects.remove(obj)

    # 분위기 조명: 조각 위에서 비추는 넓은 조명. 색은 Qwen 의 mood 에 따라 바뀜 (set_mood_light)
    light = bpy.data.objects.get("MoodLight")
    if light is None:
        data = bpy.data.lights.new("MoodLight", "AREA")
        data.size, data.energy = 6.0, 400.0
        light = bpy.data.objects.new("MoodLight", data)
        scene.collection.objects.link(light)

    setup_bloom(scene)

    # 카메라는 '조준점(empty)' 을 계속 바라봄. 조각이 위로 자라면 조준점도 따라 올라감
    target = bpy.data.objects.get("SculptureTarget")
    if target is None:
        target = bpy.data.objects.new("SculptureTarget", None)
        scene.collection.objects.link(target)
    cam = bpy.data.objects.get("SculptureCam")
    if cam is None:
        cam = bpy.data.objects.new("SculptureCam", bpy.data.cameras.new("SculptureCam"))
        scene.collection.objects.link(cam)
        track = cam.constraints.new("TRACK_TO")
        track.target = target
    scene.camera = cam
    return target, cam, light


def setup_bloom(scene):
    """렌더 뒤에 '빛 번짐' 효과: 밝은 선 주변이 부드럽게 퍼지게 (컴포지터의 Glare → Bloom)"""
    ng = bpy.data.node_groups.get("FossilBloom")
    if ng is None:
        ng = bpy.data.node_groups.new("FossilBloom", "CompositorNodeTree")
        ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        render = ng.nodes.new("CompositorNodeRLayers")
        glare = ng.nodes.new("CompositorNodeGlare")
        out = ng.nodes.new("NodeGroupOutput")
        glare.inputs["Type"].default_value = "Bloom"
        glare.inputs["Threshold"].default_value = BLOOM_THRESHOLD
        glare.inputs["Strength"].default_value = BLOOM_STRENGTH
        ng.links.new(render.outputs["Image"], glare.inputs["Image"])
        ng.links.new(glare.outputs["Image"], out.inputs[0])
    scene.compositing_node_group = ng
    scene.render.use_compositing = True


def set_mood_light(light, mood):
    """Qwen 의 분위기 → 조명 색 + 배경에 아주 살짝 같은 색"""
    rgb = MOOD_LIGHT.get(mood, MOOD_LIGHT["none"])
    light.data.color = rgb
    world = bpy.context.scene.world
    k = 0.0 if mood == "none" else 0.004             # 분위기가 없으면(drawing 페이지) 배경은 완전 검정
    tint = tuple(b + k * c for b, c in zip(BACKGROUND, rgb))
    world.color = tint
    bg = world.node_tree.nodes.get("Background") if world.node_tree else None
    if bg is not None:
        bg.inputs["Color"].default_value = (*tint, 1)


def make_material(name, rgb, glow=0.0):
    """이름으로 재료를 찾고, 없으면 새로 만들기. glow > 0 이면 그 색으로 스스로 빛남"""
    # 화면에서 고른 색(sRGB) → Blender 가 계산에 쓰는 색(linear). 안 바꾸면 색이 탁하고 어둡게 나옴
    rgb = tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb)
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.diffuse_color = (*rgb, 1)            # Blender 화면 미리보기에서 쓰는 색
    if mat.node_tree is not None:
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (*(c * 0.3 for c in rgb), 1)   # 겉은 어둡게
            bsdf.inputs["Emission Color"].default_value = (*rgb, 1)                # 빛은 그 색으로
            bsdf.inputs["Emission Strength"].default_value = glow
    return mat


def to_linear(rgb):
    """화면 색(sRGB 0~1) → Blender 계산용 색(linear)"""
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb)


def color_material(name, glow):
    """점마다 색(Col 속성)을 그대로 빛으로 쓰는 재료 (Color Attribute 노드 → glb 에도 색이 같이 감)"""
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*BONE_COLOR, 1)
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    attr = nt.nodes.new("ShaderNodeVertexColor")
    attr.layer_name = "Col"
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = glow
    return mat


def fill_mesh(me, quads, cols):
    """사각형들 (N, 4, 3) + 사각형마다 색 (N, 4 RGBA linear) → 메쉬 하나로 (numpy 로 한 번에)"""
    me.clear_geometry()
    n = len(quads)
    if n == 0:
        return
    V = np.ascontiguousarray(quads, np.float32).reshape(-1, 3)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.ravel())
    me.loops.add(len(V))
    me.loops.foreach_set("vertex_index", np.arange(len(V), dtype=np.int32))
    me.polygons.add(n)
    me.polygons.foreach_set("loop_start", np.arange(0, 4 * n, 4, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(n, 4, dtype=np.int32))
    me.update()
    attr = me.color_attributes.get("Col") or me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    attr.data.foreach_set("color", np.repeat(np.ascontiguousarray(cols, np.float32), 4, axis=0).ravel())


def box_quads(quads, c, w, d, h):
    """가운데 c, 가로 w(x) × 깊이 d(y) × 높이 h(z) 상자의 면 6장을 quads 에 추가"""
    x, y, z = c
    X = (x - w / 2, x + w / 2)
    Y = (y - d / 2, y + d / 2)
    Z = (z - h / 2, z + h / 2)
    P = lambda i, j, k: (X[i], Y[j], Z[k])
    quads += [[P(0, 0, 0), P(1, 0, 0), P(1, 0, 1), P(0, 0, 1)], [P(1, 1, 0), P(0, 1, 0), P(0, 1, 1), P(1, 1, 1)],
              [P(0, 1, 0), P(0, 0, 0), P(0, 0, 1), P(0, 1, 1)], [P(1, 0, 0), P(1, 1, 0), P(1, 1, 1), P(1, 0, 1)],
              [P(0, 0, 1), P(1, 0, 1), P(1, 1, 1), P(0, 1, 1)], [P(0, 1, 0), P(1, 1, 0), P(1, 0, 0), P(0, 0, 0)]]


def make_curve(collection, name, depth, mat):
    """선/튜브를 담을 빈 커브 오브젝트 만들기 (bevel = 선에 굵기를 줘서 튜브로)"""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = depth
    cu.bevel_resolution = 2
    cu.use_fill_caps = True
    cu.materials.append(mat)
    obj = bpy.data.objects.new(name, cu)
    collection.objects.link(obj)
    return obj


def remove_object(obj):
    """오브젝트 + 그 커브 데이터 + 아무도 안 쓰는 재료까지 깔끔하게 지우기"""
    data = obj.data
    mats = list(data.materials) if data is not None else []
    bpy.data.objects.remove(obj)
    if data is not None and data.users == 0:
        if isinstance(data, bpy.types.Mesh):                 # 화석 중 메쉬로 만든 것
            bpy.data.meshes.remove(data)
        else:
            bpy.data.curves.remove(data)
    for m in mats:
        if m is not None and m.users == 0 and m.name != "bone_glow":
            bpy.data.materials.remove(m)


# ════════════════════════════════════════════
# 2-A. 제스처 화석: 제스처를 잠깐(0.5초) 유지하면 그 높이에 특별한 3D 모양을 하나 남김
#      (pts = 그 순간 뼈대 17점의 Blender 좌표, sw = 어깨 너비 → 모양 크기를 몸에 맞춤)
# ════════════════════════════════════════════
FOSSIL_COLORS = {"wink": (0.95, 0.75, 0.20), "hands together": (0.20, 0.72, 0.72),
                 "hands up": (0.95, 0.45, 0.15), "arms open": (0.55, 0.70, 0.95),
                 "hand near face": (0.82, 0.30, 0.70)}


def mesh_object(col, name, verts, faces, gesture):
    """점(verts) + 면(faces) 목록으로 메쉬 오브젝트 만들기"""
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.update()
    me.materials.append(make_material(f"fossil_{gesture}", FOSSIL_COLORS[gesture], GLOW["fossil"]))
    obj = bpy.data.objects.new(name, me)
    col.objects.link(obj)
    return obj


def curve_object(col, name, loops, depth, gesture, cyclic=False):
    """여러 줄의 점 목록 → 굵기 있는 커브 오브젝트 (링, 나선)"""
    obj = make_curve(col, name, depth, make_material(f"fossil_{gesture}", FOSSIL_COLORS[gesture], GLOW["fossil"]))
    for loop in loops:
        sp = obj.data.splines.new("POLY")
        sp.points.add(len(loop) - 1)
        for p, co in zip(sp.points, loop):
            p.co = (*co, 1)
        sp.use_cyclic_u = cyclic
    return obj


def burst(col, name, centre, sw, rng):
    """윙크: 얼굴에서 터져 나가는 작은 점(작은 팔면체) 140개의 구"""
    verts, faces = [], []
    for _ in range(140):
        d = np.array([rng.gauss(0, 1) for _ in range(3)])
        d /= np.linalg.norm(d) + 1e-9
        r = sw * (0.3 + 0.9 * rng.random() ** 0.5)              # 바깥쪽에 더 많이 → 터지는 느낌
        c = centre + d * r
        s = sw * 0.06 * (1.5 - r / (1.2 * sw))                  # 가운데 가까울수록 조금 크게
        k = len(verts)
        verts += [c + (s, 0, 0), c - (s, 0, 0), c + (0, s, 0), c - (0, s, 0), c + (0, 0, s), c - (0, 0, s)]
        faces += [(k, k + 2, k + 4), (k + 2, k + 1, k + 4), (k + 1, k + 3, k + 4), (k + 3, k, k + 4),
                  (k + 2, k, k + 5), (k + 1, k + 2, k + 5), (k + 3, k + 1, k + 5), (k, k + 3, k + 5)]
    return mesh_object(col, name, verts, faces, "wink")


def rings(col, name, centre, sw):
    """손 모으기: 두 손 사이에 위로 쌓이며 작아지는 고리 6개"""
    loops = []
    for k in range(6):
        r = sw * (0.55 - 0.07 * k)
        z = centre[2] + k * sw * 0.07
        loops.append([(centre[0] + r * np.cos(a), centre[1] + r * np.sin(a), z)
                      for a in np.linspace(0, 2 * np.pi, 32, endpoint=False)])
    return curve_object(col, name, loops, sw * 0.02, "hands together", cyclic=True)


def spikes(col, name, wrists, sw, rng):
    """손 들기: 손목마다 위(+Z, 시간 방향)로 부채꼴로 뻗는 가시 4개"""
    verts, faces = [], []
    for w in wrists:
        for j in range(4):
            a = j * np.pi / 2 + rng.random() * 0.6
            tip = w + (sw * 0.3 * np.cos(a), sw * 0.3 * np.sin(a), sw * (1.0 + 0.6 * rng.random()))
            k = len(verts)
            verts += [w + (sw * 0.05 * np.cos(b), sw * 0.05 * np.sin(b), 0)
                      for b in np.linspace(0, 2 * np.pi, 6, endpoint=False)] + [tip]
            faces += [(k + i, k + (i + 1) % 6, k + 6) for i in range(6)] + [tuple(range(k, k + 6))]
    return mesh_object(col, name, verts, faces, "hands up")


def plate(col, name, a, b, sw):
    """팔 벌리기: 두 손목을 잇는 넓고 얇은 판 (그 높이에 수평으로)"""
    d = (b - a)[:2]
    length = np.linalg.norm(d)
    d = d / (length + 1e-9)
    perp = np.array([-d[1], d[0]])
    half_l, half_w, th = length / 2 + sw * 0.2, sw * 0.28, sw * 0.02
    mid = (a + b) / 2
    verts = []
    for sz in (-th, th):
        for sl, sp in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            xy = mid[:2] + d * half_l * sl + perp * half_w * sp
            verts.append((xy[0], xy[1], mid[2] + sz))
    faces = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    return mesh_object(col, name, verts, faces, "arms open")


def spiral(col, name, centre, sw):
    """얼굴 가까이 손: 얼굴을 향해 안쪽으로 감기며 올라가는 나선"""
    n = 140
    a = np.linspace(0, 3.5 * 2 * np.pi, n)
    r = np.linspace(sw * 0.7, sw * 0.05, n)
    z = centre[2] + np.linspace(0, sw * 0.5, n)
    loop = list(zip(centre[0] + r * np.cos(a), centre[1] + r * np.sin(a), z))
    return curve_object(col, name, [loop], sw * 0.03, "hand near face")


MEME_ALPHA = 0.6       # 밈 사진 판의 불투명도 (0 = 안 보임, 1 = 불투명)
MEME_HEIGHT = 1.3      # 밈 사진 판의 높이 (m). 너비는 사진 비율대로
MEME_RADIUS = 2.6      # 조각 가운데에서 이만큼 바깥에 세움 (몸과 안 겹치게)


GOLDEN_ANGLE = np.radians(137.5)   # 해바라기 씨앗 배치: 다음 사진을 이만큼 돌려서 → 기둥 둘레에 고르게


def meme_angle(k):
    """k 번째 밈 사진의 방향: 첫 사진은 카메라 쪽, 그다음부터 황금각만큼씩 돌아감"""
    return np.arctan2(-0.85, 0.5) + k * GOLDEN_ANGLE


def meme_plane(col, name, image_bytes, angle, z):
    """
    밈 화석: Meme Twin 사진을 반투명 판으로 그 높이에 세움. 기둥 바깥쪽을 바라봄
    angle = 기둥 둘레의 어느 방향에 세울지 (meme_angle)
    """
    folder = Path(tempfile.gettempdir()) / "gesture_fossils"
    folder.mkdir(exist_ok=True)
    path = folder / f"{name}.jpg"
    path.write_bytes(image_bytes)
    img = bpy.data.images.load(str(path))
    img.pack()                                       # Blender 안에 저장 → 임시 파일은 지워도 됨
    path.unlink(missing_ok=True)
    aspect = img.size[0] / max(img.size[1], 1)

    out = np.array([np.cos(angle), np.sin(angle)])   # 바깥쪽 방향 (기둥 가운데 → 바깥)
    side = np.array([-out[1], out[0]])               # 판의 가로 방향
    c = out * MEME_RADIUS
    hw, hh = MEME_HEIGHT * aspect / 2, MEME_HEIGHT / 2
    verts = [(*(c - side * hw), z - hh), (*(c + side * hw), z - hh),
             (*(c + side * hw), z + hh), (*(c - side * hw), z + hh)]   # 이 순서면 앞면이 바깥쪽

    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new()
    for loop, co in zip(uv.data, [(0, 0), (1, 0), (1, 1), (0, 1)]):
        loop.uv = co                                 # 사진의 네 귀퉁이를 판의 네 귀퉁이에
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (1, 1, 1, MEME_ALPHA)        # Blender 화면 미리보기용
    tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = img
    mat.node_tree.nodes.active = tex                 # '보여줄 텍스처' 로 지정
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:                             # 다른 렌더러(Eevee)에서도 사진 + 반투명
        bsdf.inputs["Base Color"].default_value = (0, 0, 0, 1)
        mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])   # 사진이 빛으로
        bsdf.inputs["Emission Strength"].default_value = GLOW["meme"]
        bsdf.inputs["Alpha"].default_value = MEME_ALPHA
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"        # Eevee: 진짜 반투명으로 겹쳐 그리기
    me.materials.append(mat)
    obj = bpy.data.objects.new(name, me)
    obj["meme_image"] = img.name                     # 나중에 지울 때 사진도 같이 지우려고
    col.objects.link(obj)
    return obj


def remove_fossil(obj):
    """화석 지우기: 밈 사진 판이면 그 사진도 Blender 에서 지움"""
    img_name = obj.get("meme_image")
    remove_object(obj)
    img = bpy.data.images.get(img_name) if img_name else None
    if img is not None and img.users == 0:
        bpy.data.images.remove(img)


# ════════════════════════════════════════════
# 2-C. Grid Path / Scanline Body 스타일 (Step 2, 3 에서 채움)
# ════════════════════════════════════════════
class GridPath:
    """
    Grid = '회로' 스타일 (레퍼런스: 검정 바탕 위에 직각으로 꼬불꼬불 이어지는 가는 흰 선 + 작은 사각형들)
    - 손목 궤적을 격자 칸에 맞추고, 칸과 칸 사이를 곧장 가지 않고 한두 칸씩 옆으로 비켜 가며 직각으로 이음
    - 꺾이는 점마다 가끔 빈 사각형(흰 테두리) / 칠한 사각형(지금 붓 색 또는 크림·흰·주황·자두색)
    - 제스처 순간(👏 🫶 👎): 그 자리에 붓 색 사각형(유지할수록 커짐) + 화면 밖까지 뻗는 가로 신호선 2~4줄
    - 모양은 기록(strokes, boxes, plates, signals)에서 렌더 직전에 다시 만듦 → 되돌리기는 '기록 자르기'
    - 비켜 가는 방향은 시간으로 정한 난수라서, 다시 지어도(스타일 바꾸기, 다시 렌더) 똑같은 모양
    """
    def __init__(self, sculpture):
        self.sc = sculpture
        self.step = sculpture.settings["grid_step"]
        self.lines = make_curve(sculpture.col, "grid_lines", GRID_LINE,
                                make_material("grid_line", BONE_COLOR, GRID_GLOW))
        self.lines.data.bevel_resolution = 0
        me = bpy.data.meshes.new("grid_fill")
        self.fill = bpy.data.objects.new("grid_fill", me)
        sculpture.col.objects.link(self.fill)
        me.materials.append(color_material("grid_fill", FILL_GLOW))
        self.color = hex_to_rgb("#F5222D", BONE_COLOR)   # 지금 붓 색 (style 메시지로 바뀜)
        self.strokes = []        # [{"wrist", "id", "last": 격자 칸(정수 3개), "route": [(t, (x, y, z)), ...]}]
        self.open = {}           # 손목마다 지금 이어 그리는 stroke (없으면 None)
        self.boxes = []          # 빈 사각형 [(t, (x, y, z), 가로, 세로)]
        self.plates = {}         # 칠한 사각형 이름 → [t, (x, y, z), 가로, 세로, 두께, RGB]
        self.signals = []        # 신호선 [(t, (x, y, z), 방향 ±1, [RGB, ...])]
        self.dirty = True

    def cell(self, p):
        return tuple(int(round(c / self.step)) for c in p)

    def co(self, c):
        return tuple(v * self.step for v in c)

    @staticmethod
    def rng(t, k):
        """시간 + 번호로 정한 난수 (다시 지어도 같은 모양)"""
        return np.random.default_rng((int(round(t * 1000)) * 7919 + k) & 0xFFFFFFFF)

    def pick(self, rng):
        """칠한 사각형 색: 반은 지금 붓 색, 나머지는 크림/흰/주황/자두"""
        if rng.random() < 0.5:
            return self.color
        return hex_to_rgb(CIRCUIT_ACCENTS[int(rng.integers(len(CIRCUIT_ACCENTS)))], BONE_COLOR)

    @staticmethod
    def meander(a, b, rng):
        """격자 칸 a → b 를 축 방향 직선으로만, 가끔 옆으로 한두 칸 비켜 가며 (회로 선처럼)"""
        cur, out = list(a), []
        for _ in range(200):
            d = [b[k] - cur[k] for k in range(3)]
            if not any(d):
                break
            axes = [k for k in range(3) if d[k]]
            k = axes[int(rng.integers(len(axes)))]
            if rng.random() < CIRCUIT_DETOUR:                # 옆으로 비켜 가기 (가로 또는 세로 방향만)
                j = (0, 1)[int(rng.integers(2))]
                if j != k:
                    cur[j] += int(rng.choice((-1, 1))) * int(rng.integers(1, 3))
                    out.append(tuple(cur))
            n = abs(d[k])
            s = int(rng.integers(1, min(n, CIRCUIT_RUN) + 1))
            cur[k] += s if d[k] > 0 else -s
            out.append(tuple(cur))
        for k in range(3):                                   # 다 못 갔으면 남은 축은 곧장
            if cur[k] != b[k]:
                cur[k] = b[k]
                out.append(tuple(cur))
        return out

    def add_pose(self, msg):
        sc = self.sc
        t, w, h, kp = float(msg["t"]), float(msg["w"]), float(msg["h"]), msg["kp"]
        if sc.t0 is None:
            sc.t0 = t
        z = sc.z_of(t)
        sc.z_top, sc.last_t = max(sc.z_top, z), t
        ids = msg.get("strokes") or {}
        for i in WRISTS:
            p = kp[i]
            if len(p) < 3 or p[2] <= MIN_CONF:
                self.open[i] = None                          # 손목이 안 보이면 선 끝
                continue
            c = self.cell(sc.to3d(p[0], p[1], z, w, h))
            cur = self.open.get(i)
            if cur is None:                                  # 이 손목의 마지막 선에 이어 붙임 (회로 한 가닥)
                cur = next((st for st in reversed(self.strokes) if st["wrist"] == i), None)
                self.open[i] = cur
            if cur is None:
                cur = self.open[i] = {"wrist": i, "id": ids.get(str(i)), "last": c, "route": [(t, self.co(c))]}
                self.strokes.append(cur)
                continue
            if c == cur["last"]:
                continue
            rng = self.rng(t, i)
            for corner in self.meander(cur["last"], c, rng):
                co = self.co(corner)
                cur["route"].append((t, co))
                r = rng.random()
                if r < CIRCUIT_BOX_P:                        # 빈 사각형 (흰 테두리)
                    self.boxes.append((t, co, self.step * int(rng.integers(1, 5)),
                                       self.step * int(rng.integers(1, 4))))
                elif r < CIRCUIT_BOX_P + CIRCUIT_FILL_P:     # 칠한 사각형 (납작)
                    s_ = self.step * float(rng.uniform(0.4, 1.3))
                    self.plates[f"p{t:.3f}_{i}_{len(self.plates)}"] = [
                        t, co, s_, s_ * float(rng.uniform(0.6, 1.5)), s_ * 0.15, self.pick(rng)]
            cur["last"] = c
        self.dirty = sc.dirty = True

    def set_style(self, msg):
        self.color = hex_to_rgb(msg.get("left_color"), self.color)   # 지금 붓 색 → 칠한 사각형에 섞임

    def tool(self, msg):
        """제스처: 붓 색 사각형 (같은 id 로 다시 오면 = 유지 중 → 크기만 키움) + 화면 밖까지 뻗는 가로 신호선"""
        sc = self.sc
        t = float(msg["t"])
        hold = float(msg.get("hold", 0))
        size = min(self.step * (1.0 + 1.6 * hold), self.step * 4)
        key = f"tool_{msg.get('id')}"
        if key in self.plates:
            pl = self.plates[key]
            pl[2], pl[3], pl[4] = size, size, size * 0.15
            self.dirty = sc.dirty = True
            return
        if sc.t0 is None:
            sc.t0 = t
        kp, w, h = msg.get("kp"), float(msg.get("w", 640)), float(msg.get("h", 480))
        pts = [kp[i] for i in (9, 10) if kp and len(kp[i]) >= 3 and kp[i][2] > MIN_CONF] if kp else []
        if not pts and kp and kp[0][2] > MIN_CONF:
            pts = [kp[0]]
        x = sum(q[0] for q in pts) / len(pts) if pts else w / 2
        y = sum(q[1] for q in pts) / len(pts) if pts else h / 2
        pos = self.co(self.cell(sc.to3d(x, y, max(sc.z_of(t), 0.0), w, h)))
        rgb = hex_to_rgb(str(msg.get("color", "#EDEDED")), BONE_COLOR)
        self.plates[key] = [t, pos, size, size, size * 0.15, rgb]
        rng = self.rng(t, 99)
        others = [hex_to_rgb(c, BONE_COLOR) for c in ("#FFFFFF", "#F0A030", "#E8DCC8")]
        n = int(rng.integers(2, 5))
        self.signals.append((t, pos, 1 if pos[0] >= 0 else -1, [rgb] + others[:n - 1]))
        self.dirty = sc.dirty = True

    def undo(self, msg):
        """되돌리기: 시간 T 이후의 기록을 자르고 → 높이 되감기 (모양은 flush 때 다시 만듦)"""
        T = float(msg["t"])
        for st in self.strokes:
            st["route"] = [q for q in st["route"] if q[0] <= T]
            if st["route"]:
                st["last"] = self.cell(st["route"][-1][1])
        self.strokes = [st for st in self.strokes if st["route"]]
        self.boxes = [b for b in self.boxes if b[0] <= T]
        self.plates = {k: v for k, v in self.plates.items() if v[0] <= T}
        self.signals = [s for s in self.signals if s[0] <= T]
        self.open = {}
        self.sc.rewind(T)
        self.dirty = self.sc.dirty = True

    def flush(self):
        """기록 → 선(커브) + 사각형/신호선(메쉬, 점마다 색). 바뀐 게 있을 때만"""
        if not self.dirty:
            return
        self.dirty = False
        cu = self.lines.data
        cu.splines.clear()
        for st in self.strokes:
            pts = [co for _, co in st["route"]]
            if len(pts) < 2:
                continue
            sp = cu.splines.new("POLY")
            sp.points.add(len(pts) - 1)
            sp.points.foreach_set("co", np.c_[np.asarray(pts, np.float32), np.ones(len(pts), np.float32)].ravel())
        for _, (x, y, z), w, h in self.boxes:                # 빈 사각형 = 닫힌 선 (정면에서 보이게 x-z 면)
            sp = cu.splines.new("POLY")
            sp.points.add(3)
            sp.points.foreach_set("co", np.array([[x - w / 2, y, z - h / 2, 1], [x + w / 2, y, z - h / 2, 1],
                                                   [x + w / 2, y, z + h / 2, 1], [x - w / 2, y, z + h / 2, 1]],
                                                  np.float32).ravel())
            sp.use_cyclic_u = True
        quads, cols = [], []
        for _, (x, y, z), w, h, d, rgb in self.plates.values():
            box_quads(quads, (x, y, z), w, d, h)
            cols += [rgb] * 6
        for _, (x, y, z), dr, colors in self.signals:        # 신호선: 앞/위 어디서 봐도 보이게 십자 모양 띠 두 장
            a, b = sorted((x, x + dr * SIGNAL_LEN))
            hw = SIGNAL_W / 2
            for k, rgb in enumerate(colors):
                zz = z + (k - (len(colors) - 1) / 2) * SIGNAL_GAP
                quads.append([(a, y, zz - hw), (b, y, zz - hw), (b, y, zz + hw), (a, y, zz + hw)])
                quads.append([(a, y - hw, zz), (b, y - hw, zz), (b, y + hw, zz), (a, y + hw, zz)])
                cols += [rgb, rgb]
        fill_mesh(self.fill.data, np.asarray(quads, np.float32).reshape(-1, 4, 3),
                  np.asarray([(*to_linear(c), 1.0) for c in cols], np.float32).reshape(-1, 4))


class ScanBody:
    """
    Scanline = '점묘 스캔' 스타일 (레퍼런스: 검정 바탕에 크림색 짧은 가로 점선으로 된 몸 + 화면 가장자리 HUD)
    - 매 장의 몸 실루엣 가로줄 [x0, x1] 을 짧은 점선 토막으로 쪼갬. 가운데는 촘촘, 가장자리로 갈수록 듬성
      (왼쪽 위에서 빛이 오는 것처럼) → 점묘(디더) 느낌. 토막은 시간으로 정한 난수라 다시 지어도 같은 모양
    - 시간 순으로 깊이(+Y) 방향으로 조금씩 쌓음 → 정면에서 보면 움직임이 겹친 한 몸
    - 제스처 순간(유지한 동안)의 장은 그때 붓 색
    - 한 장의 점선은 받을 때 한 번만 계산해서 기억 → 렌더 직전에는 이어 붙이기만 (numpy)
    """
    def __init__(self, sculpture):
        self.sc = sculpture
        self.samples = []        # [{"t", "y", "w", "h", "rows", "quads"}]  y = 깊이 (m)
        self.windows = {}        # 제스처 id → [시작 t, 끝 t, 색 RGB]
        self.counts = {}         # 제스처 이름 → 횟수 (HUD 에 표시)
        self.undos = 0
        self.dirty = False
        self.depth_top = 0.0
        me = bpy.data.meshes.new("scan_body")
        self.obj = bpy.data.objects.new("scan_body", me)
        sculpture.col.objects.link(self.obj)
        me.materials.append(color_material("scan_line", SCAN_GLOW))

    def depth(self, t):
        sc = self.sc
        return (t - sc.t0 - sc.t_shift) * SCAN_DEPTH_PER_SEC

    @staticmethod
    def dashes(smp):
        """한 장의 가로줄 → 짧은 점선 사각형들 (N, 4, 3)"""
        s_, w, h, y = SCALE / smp["w"], smp["w"], smp["h"], smp["y"]
        rows = smp["rows"]
        if not rows:
            return np.zeros((0, 4, 3), np.float32)
        gap_row = abs(rows[1][0] - rows[0][0]) if len(rows) > 1 else h / 40
        hh = max(min(gap_row * SCAN_LINE / 2, SCAN_MAX_PX) * s_, 0.002)
        rng = np.random.default_rng(int(round(smp["t"] * 1000)) & 0xFFFFFFFF)
        out = []
        for yy, segs in rows:
            z = (h - yy) * s_                                # 화면 아래 = 바닥 (Z 0), 위로 갈수록 +Z
            top = 0.8 + 0.2 * (1 - yy / h)                   # 위쪽이 조금 더 밝게
            for x0, x1 in segs:
                L = max(x1 - x0, 1.0)
                x = x0 + rng.uniform(0, SCAN_GAP[1])
                while x < x1:
                    dl = rng.uniform(*SCAN_DASH)
                    u = (x - x0) / L
                    edge = min(u, 1 - u) * 2                 # 가장자리 0 → 가운데 1
                    shade = (0.22 + 0.78 * edge ** 0.6 * (0.55 + 0.45 * (1 - u))) * top
                    if rng.random() < shade:
                        xa, xb = (x - w / 2) * s_, (min(x + dl, x1) - w / 2) * s_
                        out.append([(xa, y, z - hh), (xb, y, z - hh), (xb, y, z + hh), (xa, y, z + hh)])
                    x += dl + rng.uniform(*SCAN_GAP)
        return np.asarray(out, np.float32).reshape(-1, 4, 3)

    def add(self, msg):
        sc = self.sc
        t = float(msg["t"])
        if sc.t0 is None:
            sc.t0 = t
        smp = {"t": t, "y": self.depth(t), "w": float(msg["w"]), "h": float(msg["h"]), "rows": msg["rows"]}
        smp["quads"] = self.dashes(smp)
        smp["keep"] = np.random.default_rng(len(self.samples)).random(len(smp["quads"]))   # 듬성하게 남길 때 쓰는 값
        sc.last_t = t
        self.samples.append(smp)
        self.depth_top = max(self.depth_top, smp["y"])
        self.dirty = sc.dirty = True

    def set_style(self, msg):
        pass

    def tool(self, msg):
        """제스처 순간: 그 시간대(유지한 만큼)의 장을 그때 붓 색으로"""
        t, hold = float(msg["t"]), float(msg.get("hold", 0))
        cid = msg.get("id")
        if cid not in self.windows:
            g = str(msg.get("gesture", "gesture"))
            self.counts[g] = self.counts.get(g, 0) + 1
        self.windows[cid] = [t - 0.15, t + hold + 0.15, hex_to_rgb(str(msg.get("color", "#EDEDED")), SCAN_COLOR)]
        self.dirty = self.sc.dirty = True

    def undo(self, msg):
        T = float(msg["t"])
        self.samples = [x for x in self.samples if x["t"] <= T]
        self.windows = {k: v for k, v in self.windows.items() if v[0] <= T}
        self.undos += 1
        self.sc.rewind(T)
        self.depth_top = max([x["y"] for x in self.samples], default=0.0)
        self.dirty = self.sc.dirty = True

    def flush(self):
        """기억해 둔 점선들 → 메쉬 하나 (장마다 색). 바뀐 게 있을 때만"""
        if not self.dirty:
            return
        self.dirty = False
        cream = np.asarray((*to_linear(SCAN_COLOR), 1.0), np.float32)
        wins = [(a, b, np.asarray((*to_linear(c), 1.0), np.float32)) for a, b, c in self.windows.values()]
        arrs, cols = [], []
        n = len(self.samples)
        t_end = self.samples[-1]["t"] if n else 0.0
        t_first = self.samples[0]["t"] if n else 0.0
        span = max(t_end - t_first, 1e-3)
        next_key = t_first
        for k, smp in enumerate(self.samples):
            # 최신 장 = 빽빽한 점묘 몸 / 바로 전 몇 장 = 금방 듬성해지는 잔상
            # 그 밖에는 SCAN_KEY_SEC 마다 한 장만 아주 듬성하게 남김 (연속사진) → 덩어리로 안 뭉침
            f = 0.5 ** ((n - 1 - k) / SCAN_TRAIL_HALF)
            if smp["t"] >= next_key:
                next_key = smp["t"] + SCAN_KEY_SEC
                age = (t_end - smp["t"]) / span
                f = max(f, SCAN_KEY_DENS[0] + (SCAN_KEY_DENS[1] - SCAN_KEY_DENS[0]) * age)
            if f < 0.02:
                continue
            q = smp["quads"][smp["keep"] < f]
            if not len(q):
                continue
            color = next((c for a, b, c in wins if a <= smp["t"] <= b), cream)
            arrs.append(q)
            cols.append(np.broadcast_to(color * np.float32([0.4 + 0.6 * f] * 3 + [1]), (len(q), 4)))
        if not arrs:
            fill_mesh(self.obj.data, np.zeros((0, 4, 3), np.float32), np.zeros((0, 4), np.float32))
            return
        fill_mesh(self.obj.data, np.concatenate(arrs), np.concatenate(cols))


class ScanHUD:
    """
    Scanline 스타일의 화면 가장자리 HUD (레퍼런스의 '기술 화면' 느낌): 작은 Mono 글자, 괄호 상자, 눈금자,
    체크 목록, 빗금 사각형. 카메라(SculptureCam)에 붙어서 같이 움직이고, 값은 렌더 때마다 새로 씀.
    MotionSculpture 밖의 컬렉션이라 sculpture.glb 에는 안 들어감 (스냅샷 사진에만)
    """
    D = 1.0                                                  # 카메라 앞 거리 (m)

    def __init__(self, cam):
        self.cam = cam
        col = bpy.data.collections.get("ScanHUD")
        if col is None:
            col = bpy.data.collections.new("ScanHUD")
            bpy.context.scene.collection.children.link(col)
        for obj in list(col.objects):
            bpy.data.objects.remove(obj)
        self.col = col
        self.mat = make_material("hud", HUD_COLOR, HUD_GLOW)
        self.font = bpy.data.fonts.load(str(HUD_FONT), check_existing=True) if HUD_FONT.exists() else None
        half_w = self.D * 18.0 / cam.data.lens               # 센서 36 mm → 화면 가로 절반
        self.W, self.H = half_w, half_w * 480 / 640
        self.texts = {}
        self.visible = None
        self.build()
        self.show(False)

    # ── 만들기 도우미: (u, v) = 화면 좌표 -1~1 ──
    def at(self, u, v):
        return (u * self.W, v * self.H, -self.D)

    def obj(self, name, data):
        o = bpy.data.objects.new(name, data)
        self.col.objects.link(o)
        o.parent = self.cam
        return o

    def text(self, key, body, u, v, size=0.035, align="LEFT"):
        cu = bpy.data.curves.new(f"hud_{key}", "FONT")
        cu.body, cu.size, cu.align_x = body, size * self.H, align
        if self.font is not None:
            cu.font = self.font
        cu.materials.append(self.mat)
        o = self.obj(f"hud_{key}", cu)
        o.location = self.at(u, v)
        self.texts[key] = cu
        return o

    def build(self):
        lines = []                                           # [(u, v), ...] 선들
        rect = lambda u0, v0, u1, v1: lines.append([(u0, v0), (u1, v0), (u1, v1), (u0, v1), (u0, v0)])
        # 왼쪽 위: 이름 + 빈 상자 / 둘째 칸: 깊이 + ×
        self.text("t1", "GESTURE    SCULPTURE\n[SCAN      BODY]", -0.94, 0.9)
        rect(-0.94, 0.72, -0.76, 0.56)
        lines.append([(-0.85, 0.56), (-0.85, 0.53)])
        self.text("rows", "ROWS 0", -0.94, 0.45, 0.03)
        self.text("t2", "LIVE       DEPTH\n[0.00      M]", -0.62, 0.9)
        lines += [[(-0.56, 0.70), (-0.50, 0.60)], [(-0.56, 0.60), (-0.50, 0.70)]]
        self.text("state", "VERSION LIVE\nFRAMES LOADED", -0.62, 0.45, 0.03)
        # 오른쪽 위: 스캔 속도 + 괄호 상자 + 눈금자
        self.text("t3", "SCAN RATE", 0.12, 0.9, 0.03)
        self.text("rate", "0 / S", 0.94, 0.9, 0.03, "RIGHT")
        rect(0.12, 0.84, 0.94, 0.72)
        self.text("t4", "LIVE", 0.15, 0.76, 0.045)
        self.text("t5", "SCAN", 0.91, 0.76, 0.045, "RIGHT")
        self.ruler(lines, 0.12, 0.94, 0.64)
        self.text("t6", "SYNC\nLIVE", 0.12, 0.56, 0.026)
        self.text("clock", "SESSION\n0:00", 0.94, 0.56, 0.026, "RIGHT")
        # 오른쪽 가운데: 체크 목록 (한 번이라도 했으면 칠한 네모)
        self.checks = {}
        for k, (key, label) in enumerate([("clap", "CHECK CLAP"), ("heart", "CHECK HEART"),
                                          ("thumbs_down", "CHECK UNDO"), ("depth", "CHECK DEPTH"),
                                          ("colour", "CHECK COLOUR")]):
            v = 0.34 - k * 0.075
            rect(0.6, v - 0.012, 0.625, v + 0.022)
            self.text(f"c_{key}", f"—[{label}]", 0.64, v - 0.01, 0.03)
            self.checks[key] = self.square(f"chk_{key}", 0.6, v - 0.012, 0.625, v + 0.022)
        # 아래: 세로선 + 작은 네모 / 상태 목록 / 빗금 사각형
        lines.append([(-0.3, -0.05), (-0.3, -0.97)])
        rect(-0.28, -0.16, -0.255, -0.12)
        rect(-0.28, -0.46, -0.255, -0.42)
        self.text("list", "", -0.62, -0.6, 0.026)
        rect(-0.22, -0.97, 0.0, -0.72)
        for k in range(8):                                   # 빗금
            a = -0.22 + k * 0.03
            lines.append([(max(a, -0.22), -0.97 + max(0, -0.22 - a) * 1.1), (min(a + 0.22, 0.0), -0.72)])
        # 오른쪽 아래: 저장 상자 + 눈금자
        self.text("count", "0 SAMPLES", 0.94, -0.56, 0.03, "RIGHT")
        rect(0.12, -0.62, 0.94, -0.74)
        self.text("t7", "HOLD THUMB", 0.15, -0.71, 0.04)
        self.text("t8", "SAVE", 0.91, -0.71, 0.04, "RIGHT")
        self.ruler(lines, 0.12, 0.94, -0.82)
        self.text("t9", "SYNC\nOFF", 0.12, -0.9, 0.026)
        self.text("t10", "ACTION", 0.94, -0.9, 0.026, "RIGHT")
        cu = bpy.data.curves.new("hud_lines", "CURVE")
        cu.dimensions, cu.bevel_depth, cu.bevel_resolution = "3D", HUD_LINE, 0
        cu.materials.append(self.mat)
        for pts in lines:
            sp = cu.splines.new("POLY")
            sp.points.add(len(pts) - 1)
            for p, (u, v) in zip(sp.points, pts):
                p.co = (*self.at(u, v), 1)
        self.obj("hud_lines", cu)
        self.markers = [self.marker("m1", 0.64), self.marker("m2", -0.82)]

    def ruler(self, lines, u0, u1, v):
        lines.append([(u0, v), (u1, v)])
        n = 40
        for k in range(n + 1):
            u = u0 + (u1 - u0) * k / n
            lines.append([(u, v), (u, v + (0.035 if k % 5 == 0 else 0.018))])

    def square(self, name, u0, v0, u1, v1):
        me = bpy.data.meshes.new(f"hud_{name}")
        me.from_pydata([self.at(u0, v0), self.at(u1, v0), self.at(u1, v1), self.at(u0, v1)], [], [(0, 1, 2, 3)])
        me.materials.append(self.mat)
        return self.obj(f"hud_{name}", me)

    def marker(self, name, v):
        """눈금자 위 작은 역삼각형 (진행 위치)"""
        s = 0.018
        me = bpy.data.meshes.new(f"hud_{name}")
        me.from_pydata([(-s * self.W, (s * 1.6) * self.H, 0), (s * self.W, (s * 1.6) * self.H, 0), (0, 0, 0)],
                       [], [(0, 1, 2)])
        me.materials.append(self.mat)
        o = self.obj(f"hud_{name}", me)
        o.location = self.at(0.12, v + 0.045)
        o["v"] = v + 0.045
        return o

    def show(self, on):
        if on == self.visible:
            return
        self.visible = on
        for o in self.col.objects:
            o.hide_render = o.hide_viewport = not on

    def update(self, sc, scan):
        """렌더 직전: 지금 조각의 숫자들로 글자/체크/눈금 표시 바꾸기"""
        smp = scan.samples
        dur = (smp[-1]["t"] - smp[0]["t"]) if len(smp) > 1 else 0.0
        recent = [x for x in smp if smp and x["t"] >= smp[-1]["t"] - 3]
        rate = (len(recent) - 1) / max(recent[-1]["t"] - recent[0]["t"], 1e-3) if len(recent) > 1 else 0
        rows = len(smp[-1]["rows"]) if smp else 0
        n_g = sum(scan.counts.values())
        tx = self.texts
        tx["rows"].body = f"ROWS {rows}\nSTACK {len(smp)}"
        tx["t2"].body = f"LIVE       DEPTH\n[{scan.depth_top:0.2f}      M]"
        tx["rate"].body = f"{rate:.0f} / S"
        tx["clock"].body = f"SESSION\n{int(dur // 60)}:{int(dur % 60):02d}"
        tx["count"].body = f"{len(smp)} SAMPLES"
        tx["list"].body = ("STORYBOARD READY\nBODY TRACKED\nSCAN VISIBLE\n"
                           f"GESTURES {n_g}\nUNDO {scan.undos}\nDEPTH {scan.depth_top:.2f} M\nON SCHEDULE")
        done = {"clap": scan.counts.get("clap", 0), "heart": scan.counts.get("heart", 0),
                "thumbs_down": scan.counts.get("thumbs_down", 0) + scan.undos,
                "depth": len(smp) > 30, "colour": bool(scan.windows)}
        for key, o in self.checks.items():
            o.hide_render = o.hide_viewport = not (self.visible and done[key])
        p = (dur % 120) / 120                                # 눈금 위 진행 표시 (2분에 한 번)
        for o in self.markers:
            o.location = self.at(0.12 + 0.82 * p, o["v"])


# ════════════════════════════════════════════
# 2. 조각: 뼈대 층 쌓기 + 손목 튜브 잇기
# ════════════════════════════════════════════
class Sculpture:
    def __init__(self):
        SCULPTURE_REF[:] = [self]
        self.target, self.cam, self.light = setup_scene()
        self.hud = ScanHUD(self.cam)  # Scanline 스타일일 때만 보이는 화면 가장자리 글자/눈금
        self.started = time.time()  # 카메라 회전 기준 시간
        self.mode = "tube"          # 지금 스타일 (지우기를 해도 유지)
        self.settings = dict(DEFAULT_SETTINGS)   # 격자 간격 등 (지우기를 해도 유지)
        self.history = []
        self.reset()

    def reset(self, keep_history=False):
        """조각 전부 지우고 처음부터. keep_history = 스타일을 바꿀 때처럼 기록은 남기고 모양만 지움"""
        if not keep_history:
            self.history = []       # 이 세션에 받은 메시지들 (스타일을 바꾸면 이걸로 다시 지음)
        col = bpy.data.collections.get(COLLECTION)
        if col is None:
            col = bpy.data.collections.new(COLLECTION)
            bpy.context.scene.collection.children.link(col)
        for obj in list(col.objects):
            remove_fossil(obj)                       # 밈 사진 판이면 사진까지 지움
        self.col = col
        self.bones = make_curve(col, "skeletons", BONE_DEPTH, make_material("bone_glow", BONE_COLOR, GLOW["bone"]))
        set_mood_light(self.light, "none")
        self.era = 0                # 스타일(분위기)이 바뀔 때마다 +1 → 튜브를 새 오브젝트로 시작
        self.style = default_style()
        self.tubes = self.new_tubes()
        self.t0 = None              # 첫 뼈대가 온 시간 (Z = 0 기준)
        self.layers = deque()       # 뼈대 층마다 (시간, 선 개수) → 오래된 것부터 지우려고
        self.segments = {i: deque() for i in WRISTS}   # 손목 튜브 토막마다 [마지막 시간, 오브젝트]
        self.open_seg = {i: 0 for i in WRISTS}         # 지금 이어 그리는 토막의 점 개수 (0 = 없음)
        self.last_pt = {i: None for i in WRISTS}       # 토막을 끊을 때 이어 붙일 마지막 점
        self.fossils = deque()      # 제스처 화석마다 (시간, 오브젝트)
        self.meme_count = 0         # 지금까지 세운 밈 사진 수 (기둥 둘레 방향 정할 때)
        self.t_shift = 0.0          # 되돌리기로 지운 시간만큼 높이를 당겨옴 (탑에 빈 구간이 안 생기게)
        self.last_t = None          # 마지막으로 받은 뼈대 시간
        self.stroke_ids = {}        # 손목마다 마지막 선 번호 (app 의 strokes.py) → 바뀌면 새 튜브
        self.z_top = 0.0
        self.dirty = True           # 마지막 렌더 이후 바뀐 게 있는지
        self.grid = GridPath(self)  # Grid Path 스타일 (Step 2)
        self.scan = ScanBody(self)  # Scanline Body 스타일 (Step 3)
        self.follow_camera()

    # ── 스타일별로 메시지 처리 ──
    def apply(self, kind, msg):
        """메시지 하나를 지금 스타일로 조각에 반영"""
        if self.mode == "tube":
            fn = {"pose": self.add_pose, "style": self.set_style, "undo": self.undo,
                  "meme": self.add_meme, "gesture": self.add_gesture}.get(kind)
        elif self.mode == "grid":
            fn = {"pose": self.grid.add_pose, "style": self.grid.set_style,
                  "tool": self.grid.tool, "undo": self.grid.undo}.get(kind)
        else:
            fn = {"scan": self.scan.add, "style": self.scan.set_style,
                  "tool": self.scan.tool, "undo": self.scan.undo}.get(kind)
        if fn is not None:
            fn(msg)

    def rewind(self, T):
        """되돌리기 때 높이 되감기 (튜브의 undo 와 같은 규칙): 다음 점이 T 의 높이에서 바로 이어지게"""
        if self.t0 is None or T <= self.t0:
            self.t0, self.t_shift, self.last_t, self.z_top = None, 0.0, None, 0.0
        else:
            self.z_top = max(self.z_of(T), 0.0)
            if self.last_t is not None and self.last_t > T:
                self.t_shift += self.last_t - T
                self.last_t = T

    def set_settings(self, msg):
        """Tune 패널 값 (격자 간격 등). 지금 스타일에 영향이 있으면 바로 다시 지음"""
        changed = {k: v for k, v in msg.items() if k in self.settings and self.settings[k] != v}
        self.settings.update(changed)
        if changed and self.mode != "tube":
            self.rebuild()

    def set_mode(self, mode):
        """스타일 바꾸기: 모양을 지우고, 이 세션의 기록을 처음부터 새 스타일로 다시 지음 (바로 반영)"""
        if mode not in MODES or mode == self.mode:
            return
        self.mode = mode
        self.rebuild()

    def rebuild(self):
        """지금 스타일 + 설정으로, 이 세션 기록을 처음부터 다시 지음"""
        mode = self.mode
        history = self.history
        self.reset(keep_history=True)
        t0 = time.time()
        for kind, msg in history:
            try:
                self.apply(kind, msg)
            except Exception as e:
                print("[sculpture] 다시 짓기 중 건너뜀:", kind, e, flush=True)
        self.dirty = True
        print(f"[sculpture] 스타일 → {mode} (기록 {len(history)}개로 다시 지음, {time.time() - t0:.1f}초)", flush=True)

    def new_tubes(self):
        """지금 스타일(굵기/색/분위기)로 손목 튜브 오브젝트 2개 새로 만들기"""
        self.era += 1
        tubes = {}
        for i, (name, _) in WRISTS.items():
            mat = make_material(f"{name}_{self.era}", self.style["colors"][i], GLOW["tube"])
            obj = make_curve(self.col, f"{name}_{self.era}", self.style["thickness"], mat)
            obj.data.bevel_resolution = MOOD_ROUNDNESS.get(self.style["mood"], 2)
            tubes[i] = obj
        return tubes

    def set_style(self, msg):
        """AI 에이전트가 고른 모양 적용. 지금부터 그리는 튜브만 새 스타일 (예전 튜브는 그대로 = 분위기의 기록)"""
        self.style = {
            "mood": msg.get("mood", "none"),
            "thickness": min(max(float(msg.get("thickness", TUBE_DEPTH)), 0.005), 0.15),
            "colors": {9: hex_to_rgb(msg.get("left_color"), WRISTS[9][1]),
                       10: hex_to_rgb(msg.get("right_color"), WRISTS[10][1])},
        }
        # 아직 아무것도 안 그린 튜브는 버리고 새로 (빈 오브젝트가 쌓이지 않게)
        for obj in self.tubes.values():
            if len(obj.data.splines) == 0:
                remove_object(obj)
        self.tubes = self.new_tubes()
        for i in WRISTS:
            self.open_seg[i] = 0                     # 다음 점부터 새 오브젝트에 새 토막 (끝점은 이어짐)
        self.dirty = True
        set_mood_light(self.light, self.style["mood"])   # 분위기 → 조명 색
        print(f"[sculpture] 스타일: {self.style['mood']}, 굵기 {self.style['thickness']:.3f}", flush=True)

    def to3d(self, x, y, z, w, h):
        """카메라 화면 좌표(픽셀) → Blender 좌표(m). 화면 위쪽 = +Y, 시간 = +Z"""
        s = SCALE / w
        return ((x - w / 2) * s, -(y - h / 2) * s, z)

    def z_of(self, t):
        """시간 → 높이. 되돌리기로 지운 시간(t_shift)만큼 빼서, 지운 뒤에도 바로 이어서 쌓임"""
        return (t - self.t0 - self.t_shift) * Z_PER_SEC

    def add_pose(self, msg):
        t, w, h, kp = float(msg["t"]), float(msg["w"]), float(msg["h"]), msg["kp"]
        if self.t0 is None:
            self.t0 = t
        z = self.z_of(t)
        self.z_top = max(self.z_top, z)
        self.last_t = t
        ok = [len(p) >= 3 and p[2] > MIN_CONF for p in kp]
        pts = [self.to3d(p[0], p[1], z, w, h) for p in kp]

        # (1) 뼈대 한 층: 연결선마다 점 2개짜리 짧은 선
        splines = self.bones.data.splines
        count = 0
        for a, b in EDGES:
            if ok[a] and ok[b]:
                sp = splines.new("POLY")
                sp.points.add(1)                       # 처음 1개 + 1개 = 2개
                sp.points[0].co = (*pts[a], 1)
                sp.points[1].co = (*pts[b], 1)
                count += 1
        self.layers.append((t, count))

        # (2) 손목 튜브: 이전 점에 이어 붙이기. 손목이 안 보이면 끊고 다음에 새로 시작
        strokes = msg.get("strokes") or {}
        for i in WRISTS:
            sid = strokes.get(str(i))
            if sid is not None and sid != self.stroke_ids.get(i):
                self.stroke_ids[i] = sid
                self.open_seg[i], self.last_pt[i] = 0, None    # 새 선 → 앞 튜브에 이어 붙이지 않고 따로
            spl = self.tubes[i].data.splines
            if not ok[i]:
                self.open_seg[i], self.last_pt[i] = 0, None
                continue
            if self.open_seg[i] >= SEGMENT_POINTS:     # 토막이 길어지면 새 토막 (끊김 없이 이어서)
                self.open_seg[i] = 0
            if self.open_seg[i] == 0:
                sp = spl.new("POLY")                   # 새 토막은 점 1개로 시작
                self.segments[i].append([t, self.tubes[i], t])
                if self.last_pt[i] is not None:        # 앞 토막의 끝점에서 이어 시작
                    sp.points[0].co = (*self.last_pt[i], 1)
                    sp.points.add(1)
                    self.open_seg[i] = 1
            else:
                sp = spl[-1]
                sp.points.add(1)
            sp.points[-1].co = (*pts[i], 1)
            self.open_seg[i] += 1
            self.segments[i][-1][0] = t
            self.last_pt[i] = pts[i]

        self.trim(t)
        self.dirty = True

    def add_gesture(self, msg):
        """제스처 화석 하나 추가: 그 순간의 높이(시간)에, 손목/얼굴 위치에 제스처별 모양"""
        gesture = msg.get("gesture")
        t, w, h, kp = float(msg["t"]), float(msg["w"]), float(msg["h"]), msg["kp"]
        if gesture not in FOSSIL_COLORS:
            return
        if self.t0 is None:
            self.t0 = t
        z = self.z_of(t)
        ok = [len(p) >= 3 and p[2] > MIN_CONF for p in kp]
        pts = [np.array(self.to3d(p[0], p[1], z, w, h)) for p in kp]
        sw = float(np.linalg.norm(pts[5] - pts[6])) if ok[5] and ok[6] else 0.6   # 어깨 너비 (m)
        sw = min(max(sw, 0.2), 1.5)
        wrists = [pts[i] for i in (9, 10) if ok[i]]
        if ok[0]:
            face = pts[0]                                      # 코
        elif ok[5] and ok[6]:
            face = (pts[5] + pts[6]) / 2 + (0, sw * 0.6, 0)    # 코가 안 보이면 어깨 위쪽
        else:
            face = wrists[0] if wrists else np.array([0.0, 0.0, z])
        rng = random.Random(int(t * 1000))                     # 화석마다 조금씩 다른 모양
        name = f"fossil_{gesture.replace(' ', '_')}_{len(self.fossils)}_{int(t * 10)}"

        if gesture == "wink":
            obj = burst(self.col, name, face, sw, rng)
        elif gesture == "hand near face":
            obj = spiral(self.col, name, face, sw)
        elif not wrists:
            return                                             # 손목이 안 보이면 손 제스처는 못 만듦
        elif gesture == "hands together":
            obj = rings(self.col, name, sum(wrists) / len(wrists), sw)
        elif gesture == "hands up":
            obj = spikes(self.col, name, wrists, sw, rng)
        elif len(wrists) == 2:                                 # arms open: 두 손목이 다 필요
            obj = plate(self.col, name, wrists[0], wrists[1], sw)
        else:
            return
        self.fossils.append((t, obj))

        # 밈 화석: 같은 순간의 Meme Twin 사진 (app.py 가 보냈을 때만)
        meme = ""
        if msg.get("image"):
            try:
                plane = meme_plane(self.col, f"meme_{name}", base64.b64decode(msg["image"]),
                                   meme_angle(self.meme_count), z)
                self.meme_count += 1
                self.fossils.append((t, plane))
                meme = f" + 밈 {msg.get('meme', '')}"
            except Exception as e:                   # 사진이 이상해도 모양 화석은 남김
                print("[sculpture] 밈 사진 실패:", e, flush=True)
        self.z_top = max(self.z_top, z)
        self.dirty = True
        print(f"[sculpture] 화석: {gesture}{meme} (높이 {z:.2f} m)", flush=True)

    def undo(self, msg):
        """
        되돌리기: 시간 t(앱의 마지막 체크포인트) 이후에 생긴 뼈대 층 / 튜브 토막 / 화석·밈 판을 지우고,
        높이도 그 시점으로 되감은 뒤 지금 스타일로 새 튜브(era)를 시작
        """
        T = float(msg["t"])
        splines = self.bones.data.splines
        while self.layers and self.layers[-1][0] > T:          # 뼈대 층: 최근 것부터
            _, count = self.layers.pop()
            for _ in range(count):
                splines.remove(splines[len(splines) - 1])
        for i in WRISTS:                                       # 튜브 토막: T 이후에 시작된 것
            segs = self.segments[i]
            while segs and segs[-1][2] > T:
                obj = segs.pop()[1]
                spl = obj.data.splines
                spl.remove(spl[len(spl) - 1])
        while self.fossils and self.fossils[-1][0] > T:        # 화석 / 밈 판
            remove_fossil(self.fossils.pop()[1])
        # 비어 버린 튜브 오브젝트 정리 (지금 것 포함) → 지금 스타일로 새로 시작
        for obj in list(self.col.objects):
            if obj.name.startswith("wrist_") and obj.type == "CURVE" and len(obj.data.splines) == 0:
                remove_object(obj)
        self.tubes = self.new_tubes()
        for i in WRISTS:
            self.open_seg[i], self.last_pt[i] = 0, None        # 지운 점에 다시 이어 그리지 않게
        # 높이 되감기: 다음 뼈대가 T 의 높이에서 바로 이어지게
        if self.t0 is None or T <= self.t0:
            self.t0, self.t_shift, self.last_t, self.z_top = None, 0.0, None, 0.0   # 처음까지 → 다음 뼈대가 높이 0
        else:
            self.z_top = max(self.z_of(T), 0.0)              # (시간을 당기기 '전에' T 의 높이)
            if self.last_t is not None and self.last_t > T:
                self.t_shift += self.last_t - T              # 지운 시간만큼 당김
                self.last_t = T
        self.dirty = True
        print(f"[sculpture] 되돌리기 → 높이 {self.z_top:.2f} m 부터 다시", flush=True)

    def add_meme(self, msg):
        """제스처 도구가 발동한 순간: 그 제스처 밈 사진 한 장을 지금 높이에 반투명 판으로"""
        t = float(msg["t"])
        if self.t0 is None:
            self.t0 = t
        z = max(self.z_of(t), 0.0)
        name = f"meme_tool_{self.meme_count}_{int(t * 10)}"
        plane = meme_plane(self.col, name, base64.b64decode(msg["image"]), meme_angle(self.meme_count), z)
        self.meme_count += 1
        self.fossils.append((t, plane))
        self.dirty = True
        print(f"[sculpture] 밈 판: {msg.get('meme', '')} (높이 {z:.2f} m)", flush=True)

    def trim(self, now):
        """KEEP_SEC 보다 오래된 뼈대 층/튜브 토막/화석 지우기 (맨 앞 = 가장 오래된 것)"""
        while self.fossils and self.fossils[0][0] < now - KEEP_SEC:
            remove_fossil(self.fossils.popleft()[1])
        splines = self.bones.data.splines
        while self.layers and self.layers[0][0] < now - KEEP_SEC:
            _, count = self.layers.popleft()
            for _ in range(count):
                splines.remove(splines[0])
        current = list(self.tubes.values())
        for i in WRISTS:
            segs = self.segments[i]
            # 지금 그리는 토막(맨 끝)은 남겨둠
            while len(segs) > 1 and segs[0][0] < now - KEEP_SEC:
                obj = segs.popleft()[1]
                spl = obj.data.splines
                spl.remove(spl[0])                   # 그 오브젝트의 가장 오래된 토막
                if len(spl) == 0 and obj not in current:
                    remove_object(obj)               # 다 지워진 옛날 스타일 튜브는 통째로 삭제

    def flush(self):
        """렌더/저장 직전: Grid / Scanline 모양을 기록에서 다시 만들기 (바뀐 게 있을 때만) + HUD"""
        self.hud.show(self.mode == "scanline")
        if self.mode == "grid":
            self.grid.flush()
        elif self.mode == "scanline":
            self.scan.flush()
            self.hud.update(self, self.scan)

    def follow_camera(self):
        """조각의 가운데 높이를 카메라가 바라보게 (Scanline 은 뒤로 쌓인 깊이의 가운데)"""
        if self.mode == "scanline":
            # 점묘 몸이 늘 읽히게: 정면에서 좌우로만 천천히 흔들림 (한 바퀴 돌지 않음)
            depth = self.scan.depth_top
            # 최신 몸(가장 뒤) 쪽을 보고, 옆으로 비껴서 지난 장들이 옆으로 줄지어 보이게
            fy = depth * 0.7
            self.target.location = (0.2, fy, 1.4)
            dist = 8.5 + depth * 0.35
            a = -np.pi / 2 - 0.35
            if ORBIT_SEC > 0:
                a += 0.3 * np.sin(2 * np.pi * (time.time() - self.started) / ORBIT_SEC)
            self.cam.location = (dist * np.cos(a), fy + dist * np.sin(a), 1.5 + dist * 0.08)
            self.light.location = (0, depth / 2, 6)
            return
        bottom = max(0.0, self.z_top - KEEP_SEC * Z_PER_SEC)
        mid = (bottom + self.z_top) / 2
        height = self.z_top - bottom
        self.target.location = (0, 0, mid)
        dist = 5 + height * 1.3                      # 높아질수록 카메라가 뒤로 물러남 (위가 안 잘리게)
        # 천천히 도는 카메라: ORBIT_SEC 초에 한 바퀴. 처음 방향은 예전처럼 앞-오른쪽
        if self.mode == "grid":                      # 회로: 정면에서 좌우로만 흔들림 (신호선이 가로로 보이게)
            a = -np.pi / 2 - 0.2
            if ORBIT_SEC > 0:
                a += 0.35 * np.sin(2 * np.pi * (time.time() - self.started) / ORBIT_SEC)
            r = dist * 1.1
            self.cam.location = (r * np.cos(a), r * np.sin(a), mid + dist * 0.12)
            self.light.location = (0, 0, self.z_top + 5)
            return
        a = np.arctan2(-1, 0.6)
        if ORBIT_SEC > 0:
            a += 2 * np.pi * ((time.time() - self.started) % ORBIT_SEC) / ORBIT_SEC
        r = dist * 1.17
        self.cam.location = (r * np.cos(a), r * np.sin(a), mid + dist * 0.35)
        self.light.location = (0, 0, self.z_top + 5)    # 분위기 조명은 조각 꼭대기 위에서 아래로


# ════════════════════════════════════════════
# 2-B. 필름 (Step 4): 15초 동안 카메라가 조각을 감싸며 아래에서 위로 날아오르는 영상 (MP4)
#      시작: 2D 드로잉이 검은 화면에서 떠오름 → 잠깐 머물고 → 3D 조각으로 스르륵 바뀜
#      Blender 에 들어 있는 FFmpeg 로 바로 MP4(H.264) 저장 (따로 설치할 것 없음)
# ════════════════════════════════════════════
FILM_SEC, FILM_FPS = 15, 24
FILM_SIZE = (960, 720)                 # 영상 크기 (클수록 선명하지만 오래 걸림)
FILM_DRAWING = (0.0, 1.0, 2.5, 4.0)    # 초: 드로잉이 떠오르기 시작 / 다 떠오름 / 3D 로 바뀌기 시작 / 다 바뀜
FILM_DRAWING_EXPOSURE = 2.2            # 드로잉 밝기 보정 (stop). 0 이면 흰 종이가 회색(196), 2.2 면 거의 흰색(235)
film = {"state": "idle", "frame": 0, "frames": 0, "path": "", "error": ""}   # 진행 상황 (app.py 가 /film 으로 봄)


def smooth(s):
    """0~1 을 부드럽게 (처음과 끝이 천천히)"""
    return s * s * (3 - 2 * s)


def film_compositor(drawing):
    """영상용 컴포지터: 렌더 → 빛 번짐 → (검정 → 드로잉 페이드인) 과 섞기. 섞는 비율은 키프레임으로"""
    fps = FILM_FPS
    ng = bpy.data.node_groups.new("FilmComp", "CompositorNodeTree")
    ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    render = ng.nodes.new("CompositorNodeRLayers")
    glare = ng.nodes.new("CompositorNodeGlare")
    glare.inputs["Type"].default_value = "Bloom"
    glare.inputs["Threshold"].default_value = BLOOM_THRESHOLD
    glare.inputs["Strength"].default_value = BLOOM_STRENGTH
    pic = ng.nodes.new("CompositorNodeImage")
    pic.image = drawing

    def mix():
        m = ng.nodes.new("ShaderNodeMix")
        m.data_type = "RGBA"
        ins = [i for i in m.inputs if i.enabled]
        rgba = [i for i in ins if i.type == "RGBA"]
        out = [o for o in m.outputs if o.enabled and o.type == "RGBA"][0]
        return ins[0], rgba[0], rgba[1], out          # 비율, A, B, 결과 (비율 0 = A, 1 = B)

    # 3D 용 톤매핑(AgX)이 드로잉의 흰 종이까지 회색으로 눌러버려서 → 드로잉만 미리 밝게 (노출 +)
    bright = ng.nodes.new("CompositorNodeExposure")
    bright.inputs["Exposure"].default_value = FILM_DRAWING_EXPOSURE
    ng.links.new(pic.outputs["Image"], bright.inputs["Image"])
    fade, black, draw_in, faded = mix()               # 검정 → 드로잉
    black.default_value = (0, 0, 0, 1)
    ng.links.new(bright.outputs["Image"], draw_in)
    cross, scene_in, draw_in2, final = mix()          # 3D 조각 ↔ 드로잉
    ng.links.new(render.outputs["Image"], glare.inputs["Image"])
    ng.links.new(glare.outputs["Image"], scene_in)
    ng.links.new(faded, draw_in2)
    out = ng.nodes.new("NodeGroupOutput")
    ng.links.new(final, out.inputs[0])

    t0, t1, t2, t3 = (int(t * fps) + 1 for t in FILM_DRAWING)
    for sock, keys in ((fade, [(t0, 0.0), (t1, 1.0)]), (cross, [(1, 1.0), (t2, 1.0), (t3, 0.0)])):
        for frame, value in keys:
            sock.default_value = value
            sock.keyframe_insert("default_value", frame=frame)
    return ng


def save_sculpture(sculpture, msg):
    """
    완성 (👍): 지금 조각을 아카이브 폴더에 저장
    - snapshot.png : 지금 카메라로 렌더한 사진
    - sculpture.glb: MotionSculpture 컬렉션만 glTF(GLB) 로 → 웹(archive 페이지)에서 돌려 볼 수 있음
    """
    folder = Path(msg["folder"])
    sfx = msg.get("suffix", "")                     # 다시 렌더할 때: snapshot_grid.png 처럼 스타일 이름을 붙임
    folder.mkdir(parents=True, exist_ok=True)
    sculpture.follow_camera()
    render_snapshot()
    (folder / f"snapshot{sfx}.png").write_bytes(latest_png["bytes"])

    # glTF 는 '지금 선택된 컬렉션' 만 내보낼 수 있음 → MotionSculpture 를 잠깐 활성 컬렉션으로
    view_layer = bpy.context.view_layer
    keep = view_layer.active_layer_collection
    target = next((lc for lc in view_layer.layer_collection.children if lc.name == COLLECTION), None)
    if target is not None:
        view_layer.active_layer_collection = target
    # 뼈대 선은 수천 개라 삼각형이 많음 → 내보낼 때만 단면을 8각 → 4각으로 (가늘어서 모양 차이 거의 없음)
    keep_res = sculpture.bones.data.bevel_resolution
    sculpture.bones.data.bevel_resolution = 0
    try:
        bpy.ops.export_scene.gltf(
            filepath=str(folder / f"sculpture{sfx}.glb"), export_format="GLB",
            use_active_collection=True,          # 조각만 (카메라/조명 빼고)
            export_apply=True,                   # 커브(튜브/선)를 실제 모양 그대로 메쉬로
            export_cameras=False, export_lights=False)
    finally:
        view_layer.active_layer_collection = keep
        sculpture.bones.data.bevel_resolution = keep_res
    print(f"[sculpture] 저장: {folder}", flush=True)


def render_film(sculpture, msg):
    """필름 한 편 렌더 (Blender 가 1~2분 동안 바쁨). 끝나면 실시간 설정으로 되돌림"""
    scene = bpy.context.scene
    sculpture.flush()                                 # Scanline 메쉬를 최신으로
    path = Path(msg["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = FILM_SEC * FILM_FPS
    film.update(state="rendering", frame=0, frames=frames, path=str(path), error="")
    made = []                                         # 끝나고 지울 것들
    keep = {"camera": scene.camera, "comp": scene.compositing_node_group,
            "res": (scene.render.resolution_x, scene.render.resolution_y),
            "range": (scene.frame_start, scene.frame_end), "fps": scene.render.fps}
    try:
        # (1) 2D 드로잉 사진 → 영상 크기에 맞춤
        tmp = Path(tempfile.gettempdir()) / "gesture_film_drawing.png"
        tmp.write_bytes(base64.b64decode(msg["drawing"]))
        drawing = bpy.data.images.load(str(tmp))
        drawing.pack()
        tmp.unlink(missing_ok=True)
        drawing.scale(*FILM_SIZE)
        made.append(("image", drawing))

        # (2) 필름 전용 카메라: 아래에서 위로, 나선을 그리며 조각 가까이 지나감
        target = bpy.data.objects.new("FilmTarget", None)
        cam = bpy.data.objects.new("FilmCam", bpy.data.cameras.new("FilmCam"))
        for obj in (target, cam):
            scene.collection.objects.link(obj)
            made.append(("object", obj))
        cam.data.lens = 28                            # 조금 넓게 보이는 렌즈
        track = cam.constraints.new("TRACK_TO")
        track.target = target
        top = max(sculpture.z_top, 2.0)
        bottom = max(0.0, top - KEEP_SEC * Z_PER_SEC)
        start = np.arctan2(-1, 0.6)
        for f in range(1, frames + 1):
            s = (f - 1) / (frames - 1)                # 0 → 1
            z = (bottom - 1.0) + (top + 2.5 - (bottom - 1.0)) * smooth(s)   # 아래 → 꼭대기 위
            r = 7.0 - 4.8 * np.sin(np.pi * min(s * 1.25, 1.0)) + 1.5 * s    # 멀리 → 가까이(통과) → 조금 멀리
            a = start + 2 * np.pi * 1.25 * s          # 1바퀴 + 1/4 돌면서
            cam.location = (r * np.cos(a), r * np.sin(a), z)
            target.location = (0, 0, z + 1.5 - 4.0 * s * s)   # 처음엔 살짝 위를, 끝엔 아래를 내려다봄
            cam.keyframe_insert("location", frame=f)
            target.keyframe_insert("location", frame=f)

        # (3) 영상 설정: MP4 (H.264), 24fps, 드로잉 페이드 컴포지터
        comp = film_compositor(drawing)
        made.append(("group", comp))
        scene.compositing_node_group = comp
        scene.camera = cam
        scene.render.resolution_x, scene.render.resolution_y = FILM_SIZE
        scene.frame_start, scene.frame_end, scene.render.fps = 1, frames, FILM_FPS
        isf = scene.render.image_settings
        isf.media_type = "VIDEO"
        isf.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.ffmpeg.constant_rate_factor = "HIGH"
        scene.render.filepath = str(path)
        bpy.app.handlers.render_post.append(_count_frame)
        t = time.time()
        bpy.ops.render.render(animation=True)
        film.update(state="done")
        print(f"[sculpture] 필름 저장: {path} ({time.time() - t:.0f}초)", flush=True)
    except Exception as e:
        film.update(state="error", error=str(e)[:200])
        print("[sculpture] 필름 실패:", e, flush=True)
    finally:
        # 실시간 모드로 되돌리기
        if _count_frame in bpy.app.handlers.render_post:
            bpy.app.handlers.render_post.remove(_count_frame)
        scene.camera = keep["camera"]
        scene.compositing_node_group = keep["comp"]
        scene.render.resolution_x, scene.render.resolution_y = keep["res"]
        scene.frame_start, scene.frame_end = keep["range"]
        scene.render.fps = keep["fps"]
        scene.frame_set(1)
        scene.render.image_settings.media_type = "IMAGE"
        for kind, thing in made:
            if kind == "object":
                data = thing.data
                bpy.data.objects.remove(thing)
                if data is not None and data.users == 0:
                    bpy.data.cameras.remove(data)
            elif kind == "image":
                bpy.data.images.remove(thing)
            elif kind == "group":
                bpy.data.node_groups.remove(thing)
        sculpture.dirty = True


def _count_frame(scene, *_):
    """렌더된 프레임 수 세기 (진행률 표시용)"""
    film["frame"] += 1


# ════════════════════════════════════════════
# 3. 스냅샷: 카메라로 사진 한 장 렌더해서 PNG 바이트로 보관
#    (app.py 가 /snapshot 으로 가져가면 바로 줄 수 있게 미리 만들어 둠)
# ════════════════════════════════════════════
latest_png = {"bytes": None}      # 가장 최근 사진 (통신 스레드가 읽어감)


def render_snapshot():
    if SCULPTURE_REF:
        SCULPTURE_REF[0].flush()                     # Scanline 메쉬를 최신으로
    scene = bpy.context.scene
    scene.render.filepath = str(SNAPSHOT_FILE)
    scene.render.image_settings.media_type = "IMAGE"
    scene.render.image_settings.file_format = "PNG"
    bpy.ops.render.render(write_still=True)    # 렌더 창은 안 뜨고 파일로만 저장
    latest_png["bytes"] = SNAPSHOT_FILE.read_bytes()


# ════════════════════════════════════════════
# 4. 통신: 다른 스레드에서 받아서 우체통(queue)에 넣고,
#    Blender 메인 스레드가 0.1초마다 꺼내서 조각에 반영
#    (Blender 오브젝트는 메인 스레드에서만 안전하게 바꿀 수 있음)
# ════════════════════════════════════════════
inbox = queue.Queue()
SCULPTURE_REF = []         # 렌더 직전에 flush 하려고 지금 조각을 기억


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, data):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/ping":
            self.reply(200, {"ok": True})
        elif self.path == "/film":
            self.reply(200, film)                    # 필름 진행 상황
        elif self.path == "/snapshot":
            png = latest_png["bytes"]
            if png is None:                          # 아직 렌더한 사진이 없음
                self.send_response(204)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(png)))
            self.end_headers()
            self.wfile.write(png)
        else:
            self.reply(404, {"error": "unknown path"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        try:
            msg = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self.reply(400, {"error": "bad json"})
        if self.path == "/film":
            if film["state"] in ("queued", "rendering"):
                return self.reply(409, {"error": "a film is already being made"})
            film.update(state="queued", frame=0, frames=FILM_SEC * FILM_FPS, path=msg.get("path", ""), error="")
            inbox.put(("film", msg))
            return self.reply(200, {"ok": True})
        if film["state"] in ("queued", "rendering") and self.path in ("/pose", "/gesture", "/style", "/undo", "/meme", "/mode", "/tool", "/scan"):
            return self.reply(200, {"ok": True, "skipped": "film"})   # 필름 만드는 중엔 건너뜀
        if self.path == "/mode":
            inbox.put(("mode", msg))
        elif self.path == "/settings":
            inbox.put(("settings", msg))
        elif self.path == "/tool":
            inbox.put(("tool", msg))
        elif self.path == "/scan":
            inbox.put(("scan", msg))
        elif self.path == "/pose":
            inbox.put(("pose", msg))
        elif self.path == "/clear":
            inbox.put(("clear", None))
        elif self.path == "/style":
            inbox.put(("style", msg))
        elif self.path == "/save":
            inbox.put(("save", msg))
        elif self.path == "/undo":
            inbox.put(("undo", msg))
        elif self.path == "/meme":
            inbox.put(("meme", msg))
        elif self.path == "/gesture":
            inbox.put(("gesture", msg))
        else:
            return self.reply(404, {"error": "unknown path"})
        self.reply(200, {"ok": True})

    def log_message(self, *args):
        pass                                         # 요청마다 콘솔에 찍히는 글 끄기


class OnlyOneServer(ThreadingHTTPServer):
    # 기본값(True)이면 Windows 에서 같은 포트에 서버가 두 개 떠도 오류가 안 나서,
    # 엉뚱한(옛날) 서버가 요청을 받는 문제가 생김 → 끄면 두 번째 서버는 바로 오류
    allow_reuse_address = False


def handle(sculpture, kind, msg):
    if kind in RECORD:                               # 기록해 두고 지금 스타일로 반영
        sculpture.history.append((kind, msg))
        sculpture.apply(kind, msg)
    elif kind == "mode":
        sculpture.set_mode(msg.get("mode"))
    elif kind == "settings":
        sculpture.set_settings(msg)
    elif kind == "clear":
        sculpture.reset()
    elif kind == "save":
        save_sculpture(sculpture, msg)
    elif kind == "film":
        render_film(sculpture, msg)


def viewports():
    """Blender 창 안의 모든 3D 화면 (창 없이 돌 때는 없음)"""
    wm = bpy.context.window_manager
    for window in (wm.windows if wm else []):
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                yield area


def watch_in_viewport():
    """
    Blender 창의 3D 화면을 '조각 카메라로 보기 + 렌더 모드' 로 바꿈
    → 조각이 위로 자라고 카메라가 돌아도 창에서 계속 보임 (안 바꾸면 처음 자리(높이 0)만 보고 있음)
    """
    found = False
    for area in viewports():
        space = area.spaces.active
        space.region_3d.view_perspective = "CAMERA"   # 카메라 시점 (단축키 Numpad 0 과 같음)
        space.shading.type = "RENDERED"               # 빛나는 선/조명이 보이는 렌더 모드
        if hasattr(space.shading, "use_compositor"):
            space.shading.use_compositor = "ALWAYS"   # 빛 번짐(bloom)도 창에서 보이게
        space.overlay.show_overlays = False           # 격자/선택 표시 끄기 → 작품만
        area.tag_redraw()
        found = True
    if not found:
        return 0.5                                    # 창이 아직 준비 안 됐으면 0.5초 뒤 다시
    print("[sculpture] Blender 창: 조각 카메라 + 렌더 모드로 보는 중 (Z 키로 모드 바꿀 수 있음)", flush=True)
    return None                                       # 한 번 성공하면 끝


def redraw_viewports():
    for area in viewports():
        area.tag_redraw()


def start_server(sculpture):
    # 스크립트를 다시 실행하면 이전 서버/타이머부터 끄기 (포트가 이미 사용 중 오류 방지)
    ns = bpy.app.driver_namespace
    old = ns.pop("gesture_server", None)
    if old is not None:
        old.shutdown()
        old.server_close()
    old_tick = ns.pop("gesture_tick", None)
    if old_tick is not None and bpy.app.timers.is_registered(old_tick):
        bpy.app.timers.unregister(old_tick)

    try:
        server = OnlyOneServer((HOST, PORT), Handler)
    except OSError:
        print(f"[sculpture] 포트 {PORT} 를 이미 다른 프로그램이 쓰고 있음. "
              "다른 Blender 창에서 이 스크립트가 돌고 있으면 그 창을 닫고 다시 실행!", flush=True)
        return None
    threading.Thread(target=server.serve_forever, daemon=True).start()

    last_render = [0.0]

    def tick():
        changed = False
        for _ in range(50):                          # 한 번에 너무 많이 처리하지 않게
            try:
                kind, msg = inbox.get_nowait()
            except queue.Empty:
                break
            try:
                handle(sculpture, kind, msg)
                changed = True
            except Exception as e:                   # 이상한 데이터 하나 때문에 멈추지 않게
                print("[sculpture] 처리 실패:", e, flush=True)
        if changed or not bpy.app.background:
            sculpture.follow_camera()                # 창이 있으면 매번 → 카메라가 부드럽게 돎
        if not bpy.app.background:
            redraw_viewports()                       # Blender 창도 바로 다시 그리기
        # 바뀐 게 있고, 마지막 렌더 후 RENDER_SEC 초가 지났으면 사진 새로 찍기
        if (sculpture.dirty or ORBIT_SEC > 0) and time.time() - last_render[0] > RENDER_SEC:
            sculpture.follow_camera()                # 카메라를 지금 각도로
            last_render[0] = time.time()
            sculpture.dirty = False
            try:
                render_snapshot()
            except Exception as e:
                print("[sculpture] 렌더 실패:", e, flush=True)
        return 0.1                                   # 0.1초 뒤에 또 실행

    ns["gesture_server"], ns["gesture_tick"] = server, tick
    print(f"[sculpture] http://{HOST}:{PORT} 에서 뼈대를 기다리는 중", flush=True)
    return tick


# ════════════════════════════════════════════
# 5. 시작
# ════════════════════════════════════════════
def run_demo(out_path):
    """화면 없이 테스트: test_send.py 의 가짜 사람으로 15초치 조각을 만들고 렌더해서 저장"""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_send import fake_pose, W, H
    sculpture = Sculpture()
    styles = {50: {"mood": "agitation", "thickness": 0.02, "left_color": "#e04020", "right_color": "#f0a020"},
              100: {"mood": "elation", "thickness": 0.09, "left_color": "#ffb000", "right_color": "#ff4fa0"}}
    fossils = {20: "wink", 45: "hands together", 70: "hands up", 95: "arms open", 120: "hand near face"}
    memes = sorted((DATA_ROOT / "pinterest_gestures").rglob("*.jpg"))[::40][:5]
    pics = {k: base64.b64encode(p.read_bytes()).decode() for k, p in zip(fossils, memes)}
    for k in range(150):                             # 15초 x 1초에 10번 (5초, 10초에 분위기 바뀜)
        t = k / 10
        if k in styles:
            sculpture.set_style(styles[k])
        sculpture.add_pose({"t": t, "w": W, "h": H, "kp": fake_pose(t)})
        if k in fossils:                             # 2.5초마다 제스처 화석 하나씩 (5가지 전부)
            sculpture.add_gesture({"gesture": fossils[k], "t": t, "w": W, "h": H, "kp": fake_pose(t),
                                   "image": pics.get(k, ""), "meme": "demo"})
    sculpture.follow_camera()
    render_snapshot()
    Path(out_path).write_bytes(latest_png["bytes"])
    print("[sculpture] 데모 렌더 저장:", Path(out_path).resolve(), flush=True)


def run_film_demo(out_path):
    """확인용: 데모 조각(15초, 화석 5개 + 밈 사진) 으로 필름 한 편. 드로잉은 gesture_drawings 의 PNG 하나"""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_send import fake_pose, W, H
    sculpture = Sculpture()
    memes = sorted((DATA_ROOT / "pinterest_gestures").rglob("*.jpg"))[::40][:5]
    fossils = dict(zip((20, 45, 70, 95, 120), ("wink", "hands together", "hands up", "arms open", "hand near face")))
    for k in range(150):
        t = k / 10
        sculpture.add_pose({"t": t, "w": W, "h": H, "kp": fake_pose(t)})
        if k in fossils:
            pic = base64.b64encode(memes[len(sculpture.fossils) // 2].read_bytes()).decode()
            sculpture.add_gesture({"gesture": fossils[k], "t": t, "w": W, "h": H, "kp": fake_pose(t),
                                   "image": pic, "meme": "demo"})
    drawing = sorted((DATA_ROOT / "gesture_drawings" / "giphy").rglob("*.png"))[0]
    render_film(sculpture, {"drawing": base64.b64encode(drawing.read_bytes()).decode(), "path": out_path})
    print("[sculpture] 필름 데모:", film, flush=True)


def run_rerender(msgs_path, folder, mode):
    """
    저장된 조각을 다른 스타일로 다시 짓기 (archive 세부 패널의 버튼 → 앱이 창 없는 Blender 로 부름)
    앱이 motion.json 에서 만든 메시지 [[종류, 내용], ...] 를 시간 순서대로 넣고 → snapshot_<mode>.png + sculpture_<mode>.glb
    """
    sculpture = Sculpture()
    handle(sculpture, "mode", {"mode": mode})        # 스타일 먼저 → 메시지마다 바로 그 스타일로 쌓임
    msgs = json.loads(Path(msgs_path).read_text(encoding="utf-8"))
    for kind, msg in msgs:
        if kind != "mode":
            handle(sculpture, kind, msg)
    save_sculpture(sculpture, {"folder": folder, "suffix": f"_{mode}"})
    print(f"[sculpture] 다시 렌더 끝: {mode} ({len(msgs)} messages)", flush=True)


def run_fossil_sheet(out_path):
    """확인용: 제스처 화석 5개를 나란히 가까이서 렌더 (뼈대 없이)"""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_send import fake_pose, W, H
    sculpture = Sculpture()
    order = ["wink", "hands together", "hands up", "arms open", "hand near face"]
    for i, g in enumerate(order):
        kp = [[x + (i - 2) * 400, y, c] for x, y, c in fake_pose(1.0 + i)]   # 옆으로 나란히
        sculpture.add_gesture({"gesture": g, "t": 0.0, "w": W, "h": H, "kp": kp})
    sculpture.target.location = (0, 0.6, 0.3)
    sculpture.cam.location = (0, -15, 7)
    render_snapshot()
    Path(out_path).write_bytes(latest_png["bytes"])
    print("[sculpture] 화석 견본 저장:", Path(out_path).resolve(), flush=True)


args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if "--film-demo" in args:
    run_film_demo(args[args.index("--film-demo") + 1])
    sys.exit(0)
if "--rerender" in args:                             # 예: -- --rerender msgs.json --out <폴더> --mode grid
    run_rerender(args[args.index("--rerender") + 1], args[args.index("--out") + 1], args[args.index("--mode") + 1])
    sys.exit(0)
if "--fossil-sheet" in args:
    run_fossil_sheet(args[args.index("--fossil-sheet") + 1])
    sys.exit(0)
if "--port" in args:                                 # 예: -- --headless --port 8801 (테스트용)
    PORT = int(args[args.index("--port") + 1])
if "--demo" in args:
    run_demo(args[args.index("--demo") + 1])
elif "--headless" in args or bpy.app.background:
    # 창 없는 모드에서는 Blender 타이머가 안 돌아서, 직접 0.1초마다 tick 을 부름 (Ctrl+C 로 종료)
    tick = start_server(Sculpture())
    while tick is not None:
        time.sleep(tick())
else:
    tick = start_server(Sculpture())
    if tick is not None:
        bpy.app.timers.register(tick, persistent=True)
        bpy.app.timers.register(watch_in_viewport, first_interval=0.5)   # 창이 뜬 뒤에 시점 바꾸기
