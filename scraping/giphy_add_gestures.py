# GIPHY 제스처 밈 스크래퍼 (워크숍 2 노트북용 버전)
# 제스처 키워드별로 GIF를 검색해서
#   1) 가운데 장면을 .jpg로 저장  -> 워크숍 2 노트북의 CLIP / YOLO / SAM 분석용
#   2) 같은 움짤을 .mp4로 저장    -> 노트북 6번 포즈(Pose) 분석, 나중에 인터페이스용
# 그리고 전체 목록을 metadata.csv로 남겨요.

import requests          # 인터넷에서 데이터를 가져오는 도구
import os                # 폴더/파일을 만드는 도구
import csv               # 표(csv) 파일을 쓰는 도구
import time              # 잠깐 쉬게 하는 도구 (서버에 부담 안 주려고)
from io import BytesIO   # 다운받은 GIF를 파일로 저장하지 않고 바로 열기 위한 도구
from PIL import Image    # 이미지를 다루는 도구

# ===== 여기만 바꾸면 돼요 =====
API_KEY = os.environ.get("GIPHY_API_KEY", "")   # 내 GIPHY 키는 환경변수로 (코드에 적지 않기)
if not API_KEY:
    raise SystemExit('GIPHY API 키가 없어요. PowerShell 에서: $env:GIPHY_API_KEY = "<내 키>"')
GESTURES = ["heart hands", "finger heart"]   # 새로 추가할 제스처만 적기
PER_GESTURE = 60
SAVE_DIR = "giphy_gestures"
# ==============================

FRAMES_DIR = os.path.join(SAVE_DIR, "frames")   # 노트북에 넣을 jpg 폴더
VIDEOS_DIR = os.path.join(SAVE_DIR, "videos")   # mp4 폴더
rows = []  # csv에 들어갈 정보 모으는 리스트

for gesture in GESTURES:
    slug = gesture.replace(" ", "_")             # "thumbs up" -> "thumbs_up"
    frame_folder = os.path.join(FRAMES_DIR, slug)
    video_folder = os.path.join(VIDEOS_DIR, slug)
    os.makedirs(frame_folder, exist_ok=True)
    os.makedirs(video_folder, exist_ok=True)

    count = 0
    offset = 0  # 검색 결과 몇 번째부터 가져올지

    while count < PER_GESTURE:
        params = {
            "api_key": API_KEY,
            "q": gesture,
            "limit": 50,       # 한 번에 최대 50개
            "offset": offset,
            "rating": "pg-13",
        }
        res = requests.get("https://api.giphy.com/v1/gifs/search", params=params, timeout=30)

        # 키가 틀렸거나 문제가 있으면 알려주고 멈추기
        if res.status_code != 200:
            print("에러가 났어요:", res.status_code, res.text[:200])
            raise SystemExit

        data = res.json()["data"]
        if not data:  # 더 이상 결과가 없으면 다음 제스처로
            break

        for item in data:
            if count >= PER_GESTURE:
                break

            gif_id = item["id"]
            images = item["images"]["fixed_height"]   # 높이 200px짜리 버전
            gif_url = images["url"]
            mp4_url = images.get("mp4", "")

            # 파일 이름에 제스처를 붙여두면 노트북에서 title이 "wink_abc123"처럼 보여요
            jpg_path = os.path.join(frame_folder, f"{slug}_{gif_id}.jpg")
            mp4_path = os.path.join(video_folder, f"{slug}_{gif_id}.mp4")

            try:
                # 1) GIF를 받아서 가운데 장면 한 장을 jpg로 저장
                gif_bytes = requests.get(gif_url, timeout=20).content
                gif = Image.open(BytesIO(gif_bytes))
                middle = getattr(gif, "n_frames", 1) // 2
                gif.seek(middle)
                gif.convert("RGB").save(jpg_path, quality=90)

                # 2) mp4도 저장 (포즈 분석 / 인터페이스용)
                if mp4_url:
                    with open(mp4_path, "wb") as f:
                        f.write(requests.get(mp4_url, timeout=20).content)
                else:
                    mp4_path = ""
            except Exception as e:
                print("건너뜀:", gif_id, e)
                continue

            rows.append([
                f"giphy_{gif_id}", gesture, item.get("title", ""),
                item.get("url", ""), gif_url, mp4_url, jpg_path, mp4_path,
            ])
            count += 1

        offset += 50
        time.sleep(1)

    print(f"{gesture}: {count}개 저장 완료")

# 전체 목록을 csv로 저장 (GitHub에는 이 파일 + 코드만 올리면 돼요)
# 기존 metadata.csv는 지우지 않고, 맨 아래에 새 줄만 덧붙여요
csv_path = os.path.join(SAVE_DIR, "metadata.csv")
is_new = not os.path.exists(csv_path)
with open(csv_path, "a", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    if is_new:
        writer.writerow(["id", "gesture", "title", "source_url", "gif_url", "mp4_url", "frame_path", "video_path"])
    writer.writerows(rows)

print(f"끝! 새로 {len(rows)}개 추가됨")
print("노트북의 MY_IMAGES_DIR에 넣을 폴더:", os.path.abspath(FRAMES_DIR))
