import sys
import subprocess
import importlib

def ensure_packages():
    packages = {"mediapipe": "mediapipe", "opencv-contrib-python": "cv2"}
    for pkg, mod in packages.items():
        try:
            importlib.import_module(mod)
        except ImportError:
            print(f"Installing {pkg}... (อาจใช้เวลา 1-2 นาที)")
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])
            print(f"{pkg} installed!")

ensure_packages()

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import random
import math
import time
import os
import urllib.request

# --- ดาวน์โหลดโมเดล (ถ้ายังไม่มี) ---
# ต้องเก็บไว้ใน path ที่ไม่มีตัวอักษรพิเศษ เพราะ MediaPipe C++ อ่าน path ภาษาไทยไม่ได้
MODEL_PATH = os.path.join(os.path.expanduser('~'), 'hand_landmarker.task')
if not os.path.exists(MODEL_PATH):
    url = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
    print("Downloading hand landmarker model (~25MB)...")
    urllib.request.urlretrieve(url, MODEL_PATH)
    print("Download complete!")

# เส้นเชื่อมข้อมือสำหรับวาดโครงกระดูกมือ
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),       # นิ้วโป้ง
    (0,5),(5,6),(6,7),(7,8),       # นิ้วชี้
    (5,9),(9,10),(10,11),(11,12),  # นิ้วกลาง
    (9,13),(13,14),(14,15),(15,16),# นิ้วนาง
    (13,17),(17,18),(18,19),(19,20),# นิ้วก้อย
    (0,17)                         # ฝ่ามือ
]

# --- การตั้งค่า MediaPipe Tasks API ---
base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7,
    running_mode=vision.RunningMode.VIDEO
)

# --- ตัวแปรสำหรับเกม ---
score = 0
lives = 5
balls = []       # เก็บข้อมูลลูกบอลแต่ละลูก
spawn_rate = 30  # สร้างลูกบอลใหม่ทุกๆ X เฟรม
frame_count = 0

# เปิดกล้อง
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

with vision.HandLandmarker.create_from_options(options) as landmarker:
    while True:
        success, img = cap.read()
        if not success:
            break

        # พลิกภาพซ้ายขวาให้เหมือนกระจก
        img = cv2.flip(img, 1)
        h, w, c = img.shape

        # แปลงสีภาพจาก BGR (OpenCV) เป็น RGB (MediaPipe)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # ส่งเฟรมเข้า MediaPipe Tasks API
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        timestamp_ms = int(time.time() * 1000)
        results = landmarker.detect_for_video(mp_image, timestamp_ms)

        # --- ระบบสร้างลูกบอล ---
        frame_count += 1
        if frame_count % spawn_rate == 0:
            new_ball = {
                'x': random.randint(50, w - 50),
                'y': -50,
                'r': random.randint(30, 50),
                'speed': random.randint(5, 12),
                'color': (random.randint(50, 255), random.randint(50, 255), random.randint(50, 255))
            }
            balls.append(new_ball)

        # เก็บตำแหน่งของปลายนิ้วชี้ทั้งสองมือ (ถ้ามี)
        index_finger_tips = []

        if results.hand_landmarks:
            for hand_landmarks in results.hand_landmarks:
                # คำนวณพิกเซลของ landmark ทุกจุด
                pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]

                # วาดเส้นโครงกระดูกมือ
                for (a, b) in HAND_CONNECTIONS:
                    cv2.line(img, pts[a], pts[b], (0, 255, 0), 2)
                for pt in pts:
                    cv2.circle(img, pt, 4, (255, 0, 0), cv2.FILLED)

                # ดึงตำแหน่งปลายนิ้วชี้ (Landmark ที่ 8)
                cx, cy = pts[8]
                index_finger_tips.append((cx, cy))

                # วาดวงกลมไฮไลท์ที่ปลายนิ้วชี้
                cv2.circle(img, (cx, cy), 15, (255, 255, 255), cv2.FILLED)

        # --- อัปเดตตำแหน่งลูกบอลและเช็คการชน ---
        for ball in balls[:]:
            ball['y'] += ball['speed']

            # วาดลูกบอล
            cv2.circle(img, (ball['x'], ball['y']), ball['r'], ball['color'], cv2.FILLED)

            # ตรวจสอบว่าลูกบอลชนกับปลายนิ้วชี้หรือไม่
            hit = False
            for (fx, fy) in index_finger_tips:
                distance = math.hypot(fx - ball['x'], fy - ball['y'])
                if distance < ball['r'] + 15:
                    hit = True
                    break

            if hit:
                score += 10
                balls.remove(ball)
            elif ball['y'] > h + ball['r']:
                lives -= 1
                balls.remove(ball)

        # --- แสดงผล UI (คะแนน และ หัวใจ) ---
        cv2.putText(img, f"SCORE: {score}", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 0), 4)

        lives_text = "LIVES: " + "O" * lives + "X" * (5 - lives)
        cv2.putText(img, lives_text, (w - 400, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)

        # ตรวจสอบ Game Over
        if lives <= 0:
            cv2.putText(img, "GAME OVER", (w//2 - 200, h//2), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 255), 10)
            cv2.imshow("Hand Tracker Game", img)
            cv2.waitKey(3000)
            break

        cv2.imshow("Hand Tracker Game", img)

        # กด 'q' เพื่อออก
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
