# Pinterest 제스처 밈 스크래퍼 (Selenium, 워크숍 1 방식)
# 제스처 키워드로 Pinterest를 검색하고, 스크롤을 내리면서 이미지를 모아 .jpg로 저장해요.
# 결과 폴더(pinterest_gestures)를 워크숍 2 노트북의 MY_IMAGES_DIR에 넣으면 바로 분석할 수 있어요.

from selenium import webdriver                 # 크롬을 자동으로 조종하는 도구
from selenium.webdriver.common.by import By    # 화면에서 요소를 찾는 방법
from urllib.parse import quote                 # 검색어를 주소에 넣을 수 있게 바꾸는 도구
from io import BytesIO
from PIL import Image
import requests, os, csv, time, re

# ===== 여기만 바꾸면 돼요 =====
GESTURES = ["heart hands", "finger heart"]   # 새로 추가할 제스처만 적기
SEARCH_SUFFIX = "meme"     # 실제 검색어는 "wink meme"처럼 돼요
PER_GESTURE = 60
MAX_SCROLLS = 30           # 스크롤을 최대 몇 번 내릴지
SAVE_DIR = "pinterest_gestures"
# ==============================

headers = {"User-Agent": "Mozilla/5.0 (educational coursework project)"}

driver = webdriver.Chrome()
driver.get("https://www.pinterest.com/")
input("크롬 창이 열렸어요. 로그인 창이 뜨면 로그인하고(안 떠도 괜찮아요), 여기로 돌아와서 Enter를 눌러주세요 → ")

rows = []

for gesture in GESTURES:
    slug = gesture.replace(" ", "_")
    folder = os.path.join(SAVE_DIR, slug)
    os.makedirs(folder, exist_ok=True)

    query = f"{gesture} {SEARCH_SUFFIX}"
    driver.get("https://www.pinterest.com/search/pins/?q=" + quote(query))
    time.sleep(5)  # 페이지가 뜰 때까지 기다리기

    found = {}  # 이미지 주소 -> (핀 링크, 설명)
    for scroll in range(MAX_SCROLLS):
        for img in driver.find_elements(By.CSS_SELECTOR, "img[src*='i.pinimg.com']"):
            try:
                src = img.get_attribute("src")
                # 핀 이미지만 고르기 (프로필 사진 같은 작은 것 제외)
                if not re.search(r"/\d+x/", src):
                    continue
                big = re.sub(r"/\d+x/", "/736x/", src)   # 더 큰 사이즈 주소로 바꾸기
                if big in found:
                    continue
                try:
                    link = img.find_element(By.XPATH, "./ancestor::a[1]").get_attribute("href")
                except Exception:
                    link = ""
                found[big] = (link, img.get_attribute("alt") or "", src)
            except Exception:
                continue  # 스크롤 중에 사라진 이미지는 그냥 넘어가기

        print(f"  {gesture}: 스크롤 {scroll + 1}번, 지금까지 {len(found)}개 찾음")
        if len(found) >= PER_GESTURE + 10:   # 다운로드 실패 대비 10개 여유
            break
        driver.execute_script("window.scrollBy(0, window.innerHeight * 2);")
        time.sleep(2.5)

    # 찾은 이미지 다운로드
    count = 0
    for big, (link, alt, small) in found.items():
        if count >= PER_GESTURE:
            break
        path = os.path.join(folder, f"{slug}_{count:03d}.jpg")
        try:
            res = requests.get(big, headers=headers, timeout=20)
            if res.status_code != 200:                      # 큰 사이즈가 없으면 원래 사이즈로
                res = requests.get(small, headers=headers, timeout=20)
            Image.open(BytesIO(res.content)).convert("RGB").save(path, quality=90)
        except Exception as e:
            print("  건너뜀:", e)
            continue
        rows.append([f"pin_{slug}_{count:03d}", gesture, alt, link, big, path])
        count += 1
        time.sleep(0.3)

    print(f"{gesture}: {count}개 저장 완료")

driver.quit()

# 기존 metadata.csv는 지우지 않고, 맨 아래에 새 줄만 덧붙여요
csv_path = os.path.join(SAVE_DIR, "metadata.csv")
is_new = not os.path.exists(csv_path)
with open(csv_path, "a", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    if is_new:
        writer.writerow(["id", "gesture", "description", "pin_url", "image_url", "file"])
    writer.writerows(rows)

print(f"끝! 새로 {len(rows)}개 추가됨")
print("노트북의 MY_IMAGES_DIR에 넣을 폴더:", os.path.abspath(SAVE_DIR))
