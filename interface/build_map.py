"""
Step 6: 조각 지도 만들기 (Blender 안에서, 창 없이 실행)
- sculptures\\<폴더>\\sculpture.glb 를 전부 불러와서 넓은 바닥 위에 세움
- 배치: 가로 = 박수 횟수 (색을 많이 바꿀수록 오른쪽), 세로 = 손하트 횟수 (굵기를 많이 바꿀수록 위쪽)
  → 비슷하게 그린 조각끼리 모임. 겹치면 서로 밀어서 간격을 둠
- 조각은 사람이 걸어 들어갈 크기로 (높이 HEIGHT m)
- 결과 (map 페이지가 읽음):
    map_top.png  : 위에서 내려다본 지도
    map_walk.mp4 : 눈높이 1.6m 카메라가 조각 사이를 걸어가는 영상 (Blender 내장 FFmpeg)
    map.json     : 조각마다 위치/번호 (나중에 지도에서 고르기용)

실행 (PowerShell):
    & "C:\\Program Files\\Blender Foundation\\Blender 5.2\\blender.exe" -b --python build_map.py -- --out "C:/yolo_tmp/map"
옵션:
    --sculptures <폴더>   조각 폴더 (기본: gesture_drawings\\sculptures, 또는 GESTURE_SCULPTURES)
    --out <폴더>          결과 폴더 (기본: 조각 폴더 옆의 map)
    --top-only            위에서 본 지도만 (영상 없이, 몇 초)
    --walk-sec 40         걷는 영상 길이 (초)
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import bpy
from mathutils import Vector

HEIGHT = 4.0               # 조각 높이 (m). 사람이 옆에 서면 올려다보는 크기
MAX_WIDTH = 6.0            # 너무 넓적한 조각은 이 폭까지만
SPACING = 7.0              # 박수/손하트 한 번 차이 = 이 거리 (m)
GAP = 2.5                  # 조각 사이 최소 빈 공간 (m) → 사람이 지나갈 길
EYE = 1.6                  # 걷는 카메라 눈높이 (m)
LENS = 26                  # 걷는 카메라 렌즈 (mm, 넓게)
WALK_FPS = 24
WALK_SIZE = (960, 540)
TOP_SIZE = (1600, 1000)
TOP_TILT = 50              # 지도 카메라 기울기 (도). 0 = 똑바로 아래 (세운 판이 안 보임), 50 = 비스듬히 내려다봄
BACKGROUND = (0.0, 0.0, 0.0)
FLOOR = (0.025, 0.025, 0.028)  # 바닥: 배경보다 아주 조금 밝게
LINE = (0.929, 0.929, 0.929)   # 글씨/격자 #EDEDED
BLOOM_THRESHOLD, BLOOM_STRENGTH = 0.6, 0.5


# ════════════════════════════════════════════
# 1. 장면: 비우기, Eevee, 어두운 배경, 빛 번짐
# ════════════════════════════════════════════
def setup_scene():
    for obj in list(bpy.data.objects):                 # 기본 큐브/조명/카메라 치우기
        bpy.data.objects.remove(obj)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 16
    scene.view_settings.view_transform = "AgX"
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    scene.world.color = BACKGROUND
    bg = scene.world.node_tree.nodes.get("Background") if scene.world.node_tree else None
    if bg is not None:
        bg.inputs["Color"].default_value = (*BACKGROUND, 1)
    # 빛 번짐 (blender_sculpture.py 와 같은 Glare → Bloom)
    ng = bpy.data.node_groups.new("MapBloom", "CompositorNodeTree")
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
    return scene


def material(name, rgb, glow=0.0, rough=0.7):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*rgb, 1)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*rgb, 1)
    bsdf.inputs["Roughness"].default_value = rough
    if glow:
        bsdf.inputs["Emission Color"].default_value = (*rgb, 1)
        bsdf.inputs["Emission Strength"].default_value = glow
    return mat


# ════════════════════════════════════════════
# 2. 조각 불러오기 + 크기 맞추기
# ════════════════════════════════════════════
def pick_glb(folder):
    """저장 때 조각(sculpture.glb), 없으면 다시 렌더한 것 아무거나 (tube → grid → scanline 순)"""
    for name in ("sculpture.glb", "sculpture_tube.glb", "sculpture_grid.glb", "sculpture_scanline.glb"):
        if (folder / name).exists():
            return folder / name
    return None


def world_bbox(objs):
    pts = [o.matrix_world @ Vector(c) for o in objs if o.type == "MESH" for c in o.bound_box]
    if not pts:
        return None
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi


def load_sculpture(folder, glb, col):
    """glb 하나 → 빈 오브젝트(부모) 아래에 묶고, 높이 HEIGHT 로 키우고, 바닥 가운데(0,0) 에 세움. 반지름을 돌려줌"""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb))
    objs = [o for o in bpy.data.objects if o not in before]
    root = bpy.data.objects.new(f"sculpture_{folder.name}", None)
    col.objects.link(root)
    for o in objs:
        for c in o.users_collection:                   # 지도 컬렉션으로 옮기기
            c.objects.unlink(o)
        col.objects.link(o)
        if o.parent is None:
            o.parent = root
    bpy.context.view_layer.update()
    box = world_bbox(objs)
    if box is None:
        return root, 1.0
    lo, hi = box
    size = hi - lo
    s = HEIGHT / max(size.z, 1e-3)
    s = min(s, MAX_WIDTH / max(size.x, size.y, 1e-3))  # 넓적하면 폭 기준으로
    centre = (lo + hi) / 2
    root.scale = (s, s, s)
    root.location = (-centre.x * s, -centre.y * s, -lo.z * s)   # 바닥 가운데로
    return root, max(size.x, size.y) * s / 2


# ════════════════════════════════════════════
# 3. 배치: 박수(가로) × 손하트(세로), 겹치면 밀어내기
# ════════════════════════════════════════════
def layout(items):
    golden = math.pi * (3 - math.sqrt(5))
    for k, it in enumerate(items):                       # 같은 칸이면 조금씩 다른 방향으로 흩어 놓고 시작
        it["x"] = it["clap"] * SPACING + 0.5 * math.cos(k * golden)
        it["y"] = it["heart"] * SPACING + 0.5 * math.sin(k * golden)
    for _ in range(300):                                 # 겹치면 서로 밀기 (가까운 쌍마다 반씩)
        moved = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                dx, dy = b["x"] - a["x"], b["y"] - a["y"]
                d = math.hypot(dx, dy) or 1e-3
                need = a["r"] + b["r"] + GAP
                if d < need:
                    push = (need - d) / 2
                    a["x"] -= dx / d * push
                    a["y"] -= dy / d * push
                    b["x"] += dx / d * push
                    b["y"] += dy / d * push
                    moved = True
        if not moved:
            break
    cx = (min(it["x"] for it in items) + max(it["x"] for it in items)) / 2
    cy = (min(it["y"] for it in items) + max(it["y"] for it in items)) / 2
    for it in items:                                     # 지도 가운데 = (0, 0)
        it["x"] -= cx
        it["y"] -= cy


def add_text(col, body, loc, size, mat, rot_z=0.0, align="CENTER"):
    cu = bpy.data.curves.new(f"label_{body}", "FONT")
    cu.body, cu.size, cu.align_x = body, size, align
    obj = bpy.data.objects.new(f"label_{body}", cu)
    obj.location, obj.rotation_euler = loc, (0, 0, rot_z)
    obj.data.materials.append(mat)
    col.objects.link(obj)
    return obj


def add_floor(col, half_x, half_y):
    """어두운 바닥 + 5m 마다 아주 흐린 격자선 (위에서 볼 때 거리 감)"""
    bpy.ops.mesh.primitive_plane_add(size=1)
    floor = bpy.context.active_object
    floor.scale = (half_x * 2 + 40, half_y * 2 + 40, 1)
    floor.data.materials.append(material("map_floor", FLOOR, rough=0.5))
    for c in floor.users_collection:
        c.objects.unlink(floor)
    col.objects.link(floor)
    grid = material("map_grid", LINE, glow=0.08)
    step = 5.0
    n_x, n_y = int(half_x / step) + 3, int(half_y / step) + 3
    verts, faces = [], []
    for k in range(-n_x, n_x + 1):                       # 세로선 (아주 얇은 띠)
        x = k * step
        v = len(verts)
        verts += [(x - 0.015, -n_y * step, 0.002), (x + 0.015, -n_y * step, 0.002),
                  (x + 0.015, n_y * step, 0.002), (x - 0.015, n_y * step, 0.002)]
        faces.append((v, v + 1, v + 2, v + 3))
    for k in range(-n_y, n_y + 1):                       # 가로선
        y = k * step
        v = len(verts)
        verts += [(-n_x * step, y - 0.015, 0.002), (n_x * step, y - 0.015, 0.002),
                  (n_x * step, y + 0.015, 0.002), (-n_x * step, y + 0.015, 0.002)]
        faces.append((v, v + 1, v + 2, v + 3))
    me = bpy.data.meshes.new("map_grid")
    me.from_pydata(verts, [], faces)
    me.materials.append(grid)
    obj = bpy.data.objects.new("map_grid", me)
    col.objects.link(obj)


# ════════════════════════════════════════════
# 4. 렌더: 위에서 본 지도 / 걷는 영상
# ════════════════════════════════════════════
def render_top(scene, items, path):
    xs = [it["x"] + s * it["r"] for it in items for s in (-1, 1)]
    ys = [it["y"] + s * it["r"] for it in items for s in (-1, 1)]
    tilt = math.radians(TOP_TILT)
    w = max(xs) - min(xs) + 10
    h = (max(ys) - min(ys) + 12) * math.cos(tilt) + HEIGHT * math.sin(tilt)   # 기울이면 세로가 줄어 보임
    cam = bpy.data.objects.new("MapTopCam", bpy.data.cameras.new("MapTopCam"))
    scene.collection.objects.link(cam)
    cam.data.type = "ORTHO"                             # 멀리 있어도 같은 크기 (지도처럼)
    cam.data.ortho_scale = max(w, h * TOP_SIZE[0] / TOP_SIZE[1])
    cam.data.clip_end = 500
    centre = Vector(((max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2 - 1.5, HEIGHT * 0.3))
    cam.location = centre + Vector((0, -math.sin(tilt), math.cos(tilt))) * 100   # 앞(아래쪽)에서 비스듬히
    cam.rotation_euler = (tilt, 0, 0)
    scene.camera = cam
    scene.render.resolution_x, scene.render.resolution_y = TOP_SIZE
    scene.render.image_settings.media_type = "IMAGE"
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def catmull(points, u):
    """점들을 지나는 매끈한 곡선 위 u 번째 (0 ~ len-1)"""
    n = len(points)
    i = min(int(u), n - 2)
    t = u - i
    p0, p1, p2, p3 = (points[max(i - 1, 0)], points[i], points[i + 1], points[min(i + 2, n - 1)])
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * t * t * t)


def walk_order(items):
    """앞쪽(아래) 왼쪽에서 시작해서 가장 가까운 조각으로 차례로 (한 번씩만)"""
    left = sorted(items, key=lambda it: it["y"] + 0.3 * it["x"])
    path = [left.pop(0)]
    while left:
        last = path[-1]
        left.sort(key=lambda it: math.hypot(it["x"] - last["x"], it["y"] - last["y"]))
        path.append(left.pop(0))
    return path


def render_walk(scene, items, path, seconds):
    """눈높이 카메라: 조각마다 옆을 지나가며 그 조각을 바라봄 (번갈아 왼쪽/오른쪽으로 비켜 지나감)"""
    order = walk_order(items)
    centres = [Vector((it["x"], it["y"], 0)) for it in order]
    way, look = [], []
    start = centres[0] + Vector((0, -(order[0]["r"] + 8), 0))       # 첫 조각 앞에서 출발
    way.append(Vector((start.x, start.y, EYE)))
    look.append(Vector((centres[0].x, centres[0].y, HEIGHT * 0.45)))
    for k, (c, it) in enumerate(zip(centres, order)):
        nxt = centres[k + 1] if k + 1 < len(centres) else c + (c - centres[k - 1] if k else Vector((0, 1, 0)))
        d = (nxt - c)
        d = d.normalized() if d.length > 1e-3 else Vector((0, 1, 0))
        side = Vector((-d.y, d.x, 0)) * (1 if k % 2 == 0 else -1)
        p = c + side * (it["r"] + GAP)
        way.append(Vector((p.x, p.y, EYE)))
        look.append(Vector((c.x, c.y, HEIGHT * 0.45)))
    # 끝: 마지막 조각 너머로 조금 더 걸어가서 → 뒤돌아 지도 전체를 바라봄
    end = centres[-1] + (centres[-1] - (centres[-2] if len(centres) > 1 else start)).normalized() * 10
    way.append(Vector((end.x, end.y, EYE + 1.0)))
    mid = sum(centres, Vector()) / len(centres)
    look.append(Vector((mid.x, mid.y, HEIGHT * 0.4)))

    cam = bpy.data.objects.new("MapWalkCam", bpy.data.cameras.new("MapWalkCam"))
    cam.data.lens = LENS
    cam.data.clip_end = 500
    scene.collection.objects.link(cam)
    target = bpy.data.objects.new("MapWalkTarget", None)
    scene.collection.objects.link(target)
    track = cam.constraints.new("TRACK_TO")
    track.target = target
    scene.camera = cam
    frames = int(seconds * WALK_FPS)
    span = len(way) - 1
    for f in range(frames):                              # 한 프레임마다 곡선 위 위치 + 바라볼 곳 (조금 앞을 봄)
        u = span * f / max(frames - 1, 1)
        cam.location = catmull(way, u)
        target.location = catmull(look, min(u + 0.25, span))
        cam.keyframe_insert("location", frame=f + 1)
        target.keyframe_insert("location", frame=f + 1)
    scene.frame_start, scene.frame_end, scene.render.fps = 1, frames, WALK_FPS
    scene.render.resolution_x, scene.render.resolution_y = WALK_SIZE
    isf = scene.render.image_settings
    isf.media_type = "VIDEO"
    isf.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "HIGH"
    scene.render.filepath = str(path)
    bpy.ops.render.render(animation=True)


# ════════════════════════════════════════════
# 5. 실행
# ════════════════════════════════════════════
def main(args):
    default = os.environ.get("GESTURE_SCULPTURES") or str(
        Path(os.environ.get("GESTURE_DATA") or Path.home() / "Downloads") / "gesture_drawings" / "sculptures")
    root = Path(args[args.index("--sculptures") + 1] if "--sculptures" in args else default)
    out = Path(args[args.index("--out") + 1]) if "--out" in args else root.parent / "map"
    walk_sec = float(args[args.index("--walk-sec") + 1]) if "--walk-sec" in args else 40.0
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    scene = setup_scene()
    col = bpy.data.collections.new("SculptureMap")
    scene.collection.children.link(col)
    items, skipped = [], []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []:
        glb = pick_glb(folder)
        if glb is None:
            skipped.append(folder.name)
            continue
        try:
            motion = json.loads((folder / "motion.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            motion = {}
        obj, r = load_sculpture(folder, glb, col)
        counts = motion.get("counts", {})
        items.append({"name": folder.name, "number": motion.get("number"), "obj": obj, "r": r,
                      "clap": counts.get("clap", 0), "heart": counts.get("heart", 0), "glb": glb.name})
    if not items:
        print(f"[map] 불러올 조각(glb)이 없음: {root}", flush=True)
        sys.exit(1)

    layout(items)
    for it in items:
        it["obj"].location.x += it["x"]
        it["obj"].location.y += it["y"]
    half_x = max(abs(it["x"]) + it["r"] for it in items)
    half_y = max(abs(it["y"]) + it["r"] for it in items)
    add_floor(col, half_x, half_y)
    ink = material("map_label", LINE, glow=1.0)
    for it in items:                                     # 조각 앞 바닥에 번호
        add_text(col, f"#{it['number'] or it['name']}", (it["x"], it["y"] - it["r"] - 1.2, 0.01), 0.9, ink)
    add_text(col, "more claps (colour changes)  →", (0, -half_y - 4.5, 0.01), 1.1, ink)
    add_text(col, "more hearts (thickness changes)  →", (-half_x - 4.5, 0, 0.01), 1.1, ink, rot_z=math.pi / 2)

    render_top(scene, items, out / "map_top.png")
    print(f"[map] map_top.png ({len(items)} sculptures, {time.time() - t0:.0f} s)", flush=True)
    (out / "map.json").write_text(json.dumps({
        "built": time.strftime("%Y-%m-%d %H:%M:%S"), "skipped_no_glb": skipped,
        "sculptures": [{k: it[k] for k in ("name", "number", "x", "y", "r", "clap", "heart", "glb")}
                       for it in items]}, indent=1), encoding="utf-8")
    if "--top-only" not in args:
        render_walk(scene, items, out / "map_walk.mp4", walk_sec)
        print(f"[map] map_walk.mp4 ({walk_sec:.0f} s video, {time.time() - t0:.0f} s total)", flush=True)
    print("[map] done:", out, flush=True)


main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
