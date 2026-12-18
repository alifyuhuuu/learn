import os, time, math, random, urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

BASE = "https://storage.googleapis.com/mediapipe-models/"
HAND = BASE + "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
SEG = BASE + "image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"

def model(url):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), url.split("/")[-1])
    if not os.path.exists(path):
        print("Download model...", url)
        urllib.request.urlretrieve(url, path)
    with open(path, "rb") as f:
        return BaseOptions(model_asset_buffer=f.read())

hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=model(HAND), num_hands=2, running_mode=vision.RunningMode.VIDEO))
segmenter = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
    base_options=model(SEG), running_mode=vision.RunningMode.VIDEO,
    output_confidence_masks=True))

def dist(a, b):
    return np.linalg.norm(a - b)

def gesture(p):
    thumb = dist(p[4], p[17]) > dist(p[3], p[17]) * 1.1
    index, middle, ring, pinky = [dist(p[t], p[0]) > dist(p[t - 2], p[0]) * 1.15
                                  for t in (8, 12, 16, 20)]
    if thumb and index and pinky and not middle and not ring:
        return "Spiderman"
    if (thumb and not any([index, middle, ring, pinky])
            and p[4][1] - p[2][1] > dist(p[0], p[9]) * 0.5):
        return "Jempol bawah"
    return ""

def is_love(a, b):  # dua tangan membentuk hati
    size = dist(a[0], a[9])
    return (dist(a[8], b[8]) < size * 0.7 and dist(a[4], b[4]) < size * 0.7
            and a[8][1] + b[8][1] < a[4][1] + b[4][1])

def heart(img, x, y, s, color):
    t = np.linspace(0, 2 * math.pi, 30)
    px = x + s * 16 * np.sin(t) ** 3 / 16
    py = y - s * (13*np.cos(t) - 5*np.cos(2*t) - 2*np.cos(3*t) - np.cos(4*t)) / 16
    pts = np.stack([px, py], 1).astype(np.int32)
    cv2.fillPoly(img, [pts], color, cv2.LINE_AA)
    cv2.polylines(img, [pts], True, (255, 255, 255), 1, cv2.LINE_AA)

def disco(w, h, t):
    bg = np.zeros((h // 4, w // 4, 3), np.uint8)
    sh, sw = bg.shape[:2]
    def color(i):
        hsv = np.uint8([[[int(t * 90 + i * 37) % 180, 255, 255]]])
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].tolist()
    bg[:] = color(0)
    for i in range(7):  # bola warna
        c = (int((math.sin(t + i * 2) + 1) / 2 * sw), int((math.cos(t * 1.3 + i) + 1) / 2 * sh))
        cv2.circle(bg, c, sh // 4, color(i + 1), -1)
    bg = cv2.GaussianBlur(bg, (31, 31), 0)
    for i in range(14):  # laser
        top = (int(sw * (i % 5) / 4), 0)
        end = (int(sw / 2 + math.sin(t * 2 + i) * sw * 0.8), sh)
        cv2.line(bg, top, end, color(i * 3), 1 + i % 3, cv2.LINE_AA)
    return cv2.resize(bg, (w, h))

def label(img, text, pos, color=(255, 255, 255), size=0.6):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

cam = 0
cap = cv2.VideoCapture(cam)
WIN = "Efek Gestur"
cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WIN, 960, 720)
rain, hearts = [], []
until = {"rain": 0, "love": 0, "disco": 0}
start, last_ts, full = time.time(), 0, False

while True:
    ok, frame = cap.read()
    if not ok:
        print("Kamera tidak terbaca")
        break
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    now = time.time()
    last_ts = max(last_ts + 1, int((now - start) * 1000))
    image = mp.Image(image_format=mp.ImageFormat.SRGB,
                     data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    found = hands.detect_for_video(image, last_ts).hand_landmarks
    pts = [np.array([(l.x * w, l.y * h) for l in hand]) for hand in found]
    names = [gesture(p) for p in pts]

    if "Jempol bawah" in names:
        until["rain"] = now + 1
    if "Spiderman" in names:
        until["disco"] = now + 0.7
    if len(pts) == 2 and is_love(*pts):
        until["love"] = now + 0.7
        center = (pts[0][8] + pts[1][8] + pts[0][4] + pts[1][4]) / 4
        for _ in range(4):  # [x, y, vx, vy, ukuran]
            hearts.append([*center, random.uniform(-7, 7), random.uniform(-10, 2),
                           random.randint(8, 28)])

    if now < until["disco"]:
        mask = segmenter.segment_for_video(image, last_ts).confidence_masks[0].numpy_view()
        mask = mask.reshape(h, w, 1)
        frame = (frame * mask + disco(w, h, now) * (1 - mask)).astype(np.uint8)

    if now < until["rain"]:
        frame = cv2.convertScaleAbs(frame, alpha=0.65)
        rain += [[random.randint(0, w), random.randint(-40, 0)] for _ in range(25)]
        if random.random() < 0.07:  # petir
            bolt = [(random.randint(0, w), 0)]
            while bolt[-1][1] < h * 0.7:
                bolt.append((bolt[-1][0] + random.randint(-40, 40), bolt[-1][1] + 40))
            frame = cv2.convertScaleAbs(frame, alpha=1.3, beta=70)
            cv2.polylines(frame, [np.array(bolt)], False, (255, 255, 255), 4, cv2.LINE_AA)
    for d in rain:
        cv2.line(frame, (d[0], d[1]), (d[0] - 3, d[1] + 22), (255, 220, 180), 1, cv2.LINE_AA)
        d[0] -= 3
        d[1] += 25
    rain = [d for d in rain if d[1] < h]

    for p in hearts:
        p[0] += p[2]
        p[1] += p[3]
        p[3] += 0.3
        heart(frame, p[0], p[1], p[4], (150, 80 + p[4] * 3, 255))
    hearts = [p for p in hearts if p[1] < h + 30]

    for p, name in zip(pts, names):
        for c in vision.HandLandmarksConnections.HAND_CONNECTIONS:
            cv2.line(frame, tuple(p[c.start].astype(int)), tuple(p[c.end].astype(int)),
                     (255, 255, 255), 1, cv2.LINE_AA)
        for point in p.astype(int):
            cv2.circle(frame, tuple(point), 4, (80, 40, 255), -1)
        if name:
            label(frame, name, tuple(p[0].astype(int)), (0, 255, 0), 0.8)

    label(frame, "Jempol bawah=Hujan+Petir | Love=Spam love | Spiderman=Disko", (10, h - 35), size=0.5)
    label(frame, "f=layar penuh | c=ganti kamera | q=keluar", (10, h - 12), size=0.45)
    cv2.imshow(WIN, frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q") or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
        break
    if key == ord("f"):
        full = not full
        cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
    if key == ord("c"):
        cap.release()
        cam = 1 - cam
        cap = cv2.VideoCapture(cam)

cap.release()
cv2.destroyAllWindows()
