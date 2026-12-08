import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


class PointKalman:
    """Filtr Kalmana jednego punktu: stan [x, y, vx, vy], pomiar [x, y]."""

    def __init__(self, xy, sigma_acc, sigma_meas, sigma_vel0=1000.0):
        self.kf = cv2.KalmanFilter(4, 2, 0, cv2.CV_64F)
        self.sigma_acc = sigma_acc

        self.kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float64)
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float64) * sigma_meas**2
        self.kf.statePost = np.array([[xy[0]], [xy[1]], [0], [0]], dtype=np.float64)
        self.kf.errorCovPost = np.diag([sigma_meas**2, sigma_meas**2, sigma_vel0**2, sigma_vel0**2])

    def predict(self, dt):
        self.kf.transitionMatrix = np.array([
            [1, 0, dt, 0], 
            [0, 1, 0, dt],
            [0, 0, 1, 0], 
            [0, 0, 0, 1]
        ], dtype=np.float64)

        self.kf.processNoiseCov = self.sigma_acc**2 * np.array([
            [dt**4 / 4, 0, dt**3 / 2, 0],
            [0, dt**4 / 4, 0, dt**3 / 2],
            [dt**3 / 2, 0, dt**2, 0],
            [0, dt**3 / 2, 0, dt**2]
        ], dtype=np.float64)

        return self.kf.predict()[:2, 0].copy()

    def correct(self, xy):
        z = np.array(xy, dtype=np.float64).reshape(2, 1)
        return self.kf.correct(z)[:2, 0].copy()


def main():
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

if __name__ == '__main__':
    main()