# ─────────────────────────────────────────────────────────────────────
# TouchDesigner — Gesture Collage 네트워크 자동 생성 스크립트
#
# 사용법
#   1. TouchDesigner를 열고 /project1 안에서 Tab → DAT → Text 로 Text DAT 하나 만들기
#   2. 이 파일 내용을 전부 Text DAT 안에 붙여넣기 (Text DAT 더블클릭 → 편집기)
#   3. Text DAT 우클릭 → Run Script
#   → /project1/gesture_collage 안에 전체 네트워크가 만들어져요.
#     다시 실행하면 지우고 새로 만들어요.
#
# 동작
#   gesture_live.py 가 OSC 주소 /burst 로 [포즈 이름, 배경 영상, 조각1, 조각2, ...] 를 보내면
#   배경 영상이 바뀌고, 조각들이 화면 가운데에서 사방으로 터져 나왔다가 사라져요.
# ─────────────────────────────────────────────────────────────────────

N = 12          # 조각 슬롯 수 (gesture_live.py의 PIECES_PER_BURST와 같게)
W, H = 1280, 720
PORT = 7000

root = op('/project1')
old = root.op('gesture_collage')
if old is not None:
    old.destroy()
base = root.create(baseCOMP, 'gesture_collage')


def setp(o, name, value):
    """파라미터 설정. 버전 차이로 이름이 없으면 경고만 출력."""
    p = getattr(o.par, name, None)
    if p is None:
        print('[gesture_collage] {}: parameter "{}" not found'.format(o.name, name))
        return
    p.val = value


def place(o, x, y):
    o.nodeX, o.nodeY = x, y
    return o


def canvas(o):
    setp(o, 'outputresolution', 'custom')
    setp(o, 'resolutionw', W)
    setp(o, 'resolutionh', H)


# 1) 배경 영상 → 화면 크기에 꽉 차게
background = place(base.create(moviefileinTOP, 'background'), 0, 0)
background_fit = place(base.create(fitTOP, 'background_fit'), 200, 0)
canvas(background_fit)
setp(background_fit, 'fit', 'outside')
background.outputConnectors[0].connect(background_fit)

# 2) 조각 슬롯: movie file in (PNG) → transform (위치·크기·회전)
for i in range(N):
    piece = place(base.create(moviefileinTOP, 'piece{}'.format(i)), 0, -160 - i * 130)
    move = place(base.create(transformTOP, 'move{}'.format(i)), 200, -160 - i * 130)
    canvas(move)
    setp(move, 'prefit', 'nativeres')   # 조각을 원래 픽셀 크기로 캔버스 가운데에
    setp(move, 'extend', 'zero')        # 조각 바깥은 투명하게
    setp(move, 'sx', 0)
    setp(move, 'sy', 0)
    piece.outputConnectors[0].connect(move)

# 3) 합치기: 조각들 위, 배경 맨 아래
collage = place(base.create(compositeTOP, 'collage'), 500, -600)
canvas(collage)
setp(collage, 'operand', 'over')
for i in range(N - 1, -1, -1):
    base.op('move{}'.format(i)).outputConnectors[0].connect(collage)
background_fit.outputConnectors[0].connect(collage)
out = place(base.create(nullTOP, 'OUT'), 700, -600)
collage.outputConnectors[0].connect(out)

# 4) OSC 받기
callbacks = place(base.create(textDAT, 'osc_callbacks'), -300, 300)
callbacks.text = '''import math
import random
N = {N}

def onReceiveOSC(dat, rowIndex, message, byteData, timeStamp, address, args, peer):
    if address != '/burst' or len(args) < 2:
        return
    base = parent()
    folder, video, pieces = str(args[0]), str(args[1]), [str(a) for a in args[2:N + 2]]
    if video:
        op('background').par.file = video
    for i, path in enumerate(pieces):
        op('piece{{}}'.format(i)).par.file = path
    plan = []
    for i in range(len(pieces)):
        angle = random.uniform(0, 6.283)
        distance = random.uniform(0.15, 0.48)
        plan.append({{
            'tx': distance * 1.6 * math.cos(angle),
            'ty': distance * math.sin(angle),
            's': random.uniform(0.35, 0.9),
            'r': random.uniform(-40, 40),
            'spin': random.uniform(-25, 25),
            'delay': i * 0.06,
        }})
    base.store('burst', {{'t0': absTime.seconds, 'pieces': plan, 'folder': folder}})
    print('burst', folder, len(pieces))
'''.format(N=N)

osc_in = place(base.create(oscinDAT, 'osc_in'), -300, 150)
setp(osc_in, 'port', PORT)
setp(osc_in, 'callbacks', callbacks)

# 5) 매 프레임 애니메이션: 가운데에서 튀어나와 → 머물다 → 줄어들며 사라짐
animate = place(base.create(executeDAT, 'animate'), -300, 0)
animate.text = '''N = {N}
FLY = 0.6     # 튀어나오는 시간(초)
LIFE = 2.5    # 머무는 시간(초)

def ease(x):
    x = max(0.0, min(1.0, x))
    return 1 - (1 - x) ** 3

def onFrameStart(frame):
    state = parent().fetch('burst', None, search=False)
    now = absTime.seconds
    for i in range(N):
        move = op('move{{}}'.format(i))
        if state is None or i >= len(state['pieces']):
            move.par.sx = 0
            move.par.sy = 0
            continue
        p = state['pieces'][i]
        age = now - state['t0'] - p['delay']
        grow = ease(age / FLY)
        fade = 1 - ease((age - LIFE) / FLY) if age > LIFE else 1.0
        scale = p['s'] * grow * fade
        move.par.tx = p['tx'] * grow
        move.par.ty = p['ty'] * grow
        move.par.sx = scale
        move.par.sy = scale
        move.par.rotate = p['r'] * grow + p['spin'] * max(age, 0)
    return
'''.format(N=N)
setp(animate, 'framestart', True)
setp(animate, 'active', True)

# 6) 결과 창 (window 노드 → Open Window 누르면 별도 창으로 크게)
window = place(base.create(windowCOMP, 'window'), 900, -600)
setp(window, 'winop', out.path)
setp(window, 'winw', W)
setp(window, 'winh', H)

out.viewer = True
print('[gesture_collage] 완성: {} — OSC 포트 {}, 조각 슬롯 {}개'.format(base.path, PORT, N))
