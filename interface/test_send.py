"""
Blender 연결 테스트용: 웹캠 없이 '팔을 흔드는 가짜 사람' 뼈대를 Blender 로 보내기
1) 먼저 Blender 에서 blender_sculpture.py 를 실행해 두고
2) 다른 터미널에서:  python test_send.py
→ Blender 화면에 뼈대 층이 위로 쌓이고, 손목 튜브(빨강/파랑)가 생기면 성공!
"""
import json
import math
import time
import urllib.request

URL = "http://127.0.0.1:8800"   # blender_sculpture.py 와 같은 주소/포트
W, H = 640, 480                 # 가짜 카메라 화면 크기 (웹캠과 비슷하게)


def fake_pose(t):
    """시간 t(초)에 맞춰 움직이는 가짜 사람 뼈대 17점 [x, y, 확신도] (YOLO 와 같은 순서)"""
    cx = W / 2 + 40 * math.sin(0.5 * t)          # 몸이 좌우로 천천히 흔들림
    kp = [[0, 0, 0.9] for _ in range(17)]
    kp[0][:2] = cx, 120                           # 코
    kp[1][:2], kp[2][:2] = (cx + 10, 110), (cx - 10, 110)   # 눈
    kp[3][:2], kp[4][:2] = (cx + 20, 115), (cx - 20, 115)   # 귀
    kp[5][:2], kp[6][:2] = (cx + 60, 200), (cx - 60, 200)   # 어깨 (5 = 왼쪽, 6 = 오른쪽)
    kp[11][:2], kp[12][:2] = (cx + 40, 330), (cx - 40, 330)  # 엉덩이
    kp[13][:2], kp[14][:2] = (cx + 45, 400), (cx - 45, 400)  # 무릎
    kp[15][:2], kp[16][:2] = (cx + 50, 470), (cx - 50, 470)  # 발목

    # 팔: 어깨 → 팔꿈치 → 손목. 각도가 시간에 따라 바뀌어서 팔을 흔드는 것처럼 보임
    for shoulder, elbow, wrist, side, phase in ((5, 7, 9, +1, 0.0), (6, 8, 10, -1, 1.5)):
        up = 0.9 * math.sin(2 * t + phase)        # 위팔 각도
        bend = up + 0.7 * math.sin(3 * t + phase)  # 아래팔 각도
        sx, sy = kp[shoulder][:2]
        ex, ey = sx + side * 70 * math.cos(up), sy - 70 * math.sin(up)
        kp[elbow][:2] = ex, ey
        kp[wrist][:2] = ex + side * 65 * math.cos(bend), ey - 65 * math.sin(bend)
    return kp


def send(path, data):
    """Blender 로 JSON 한 묶음 보내기"""
    req = urllib.request.Request(URL + path, data=json.dumps(data).encode(),
                                 headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=2).read()


if __name__ == "__main__":
    try:
        send("/clear", {})                        # 이전에 쌓인 조각 지우기
    except OSError:
        raise SystemExit("Blender 에 연결 안 됨. blender_sculpture.py 를 먼저 실행했는지 확인!")
    print("20초 동안 가짜 뼈대를 보내는 중... (Ctrl+C 로 중지)")
    start = time.time()
    while time.time() - start < 20:
        t = time.time() - start
        send("/pose", {"t": t, "w": W, "h": H, "kp": fake_pose(t)})
        time.sleep(0.1)                           # 1초에 10번 = app.py 가 보낼 속도와 비슷
    print("끝!")
