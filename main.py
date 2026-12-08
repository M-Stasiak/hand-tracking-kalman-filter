import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path="hand_landmarker.task"),
    num_hands=1,
    running_mode=vision.RunningMode.IMAGE,
)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture("ARM_lab09_draw.webm")  # kamera: cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # OpenCV daje BGR, MediaPipe oczekuje RGB
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if result.hand_landmarks:
        # współrzędne punktów są znormalizowane do [0, 1], przeliczamy je na piksele
        points = np.array([[lm.x * w, lm.y * h] for lm in result.hand_landmarks[0]])  # 21 x 2
        for x, y in points:
            cv2.circle(frame, (int(x), int(y)), 3, (0, 255, 0), -1)
    cv2.imshow("Lab 09", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break