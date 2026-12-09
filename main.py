import time
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


SOURCE = 0

SIGMA_ACC = 1200.0
SIGMA_MEAS = 10.0
MAX_GAP = 0.5

PEN_DOWN_THRESHOLD = 0.3
PEN_UP_THRESHOLD = 0.5
PEN_MAX_GAP = 0.5

RAW = (0, 255, 0)
FILTERED = (255, 120, 0)
PREDICTED = (0, 165, 255)
INK = (255, 255, 255)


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


def draw_hand(frame, points, connections, color, radius, thickness):
    if points is None: return
    pts = [tuple(int(round(v)) for v in p) for p in points]
    for a, b in connections: cv2.line(frame, pts[a], pts[b], color, 1, cv2.LINE_AA)
    for p in pts: cv2.circle(frame, p, radius, color, thickness, cv2.LINE_AA)

def draw_hud(frame, status, pen_down):
    labels = [
        ("RAW", RAW),
        ("FILTERED", FILTERED),
        ("PREDICTED", PREDICTED),
        (f"Status: {status}", INK),
        (f"Pen: {'DOWN' if pen_down else 'UP'}", INK)
    ]

    for i, (label, color) in enumerate(labels):
        cv2.putText(frame, label, (10, 25 + i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

def main():
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path="hand_landmarker.task"),
        num_hands=1,
        running_mode=vision.RunningMode.IMAGE,
    )
    detector = vision.HandLandmarker.create_from_options(options)
    connections = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]
    cap = cv2.VideoCapture(SOURCE)

    filters = []
    previous_time = None
    last_detection_time = None

    canvas = None
    pen_down = False
    pen_up_time = None
    last_point = None

    while True:
        ok, frame = cap.read()
        if not ok: break
        frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]
        t = time.monotonic() if isinstance(SOURCE, int) else cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if canvas is None: canvas = np.zeros_like(frame)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # OpenCV daje BGR, MediaPipe oczekuje RGB
        result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

        points = None
        filtered_points = None

        if result.hand_landmarks:
            # współrzędne punktów są znormalizowane do [0, 1], przeliczamy je na piksele
            points = np.array([[lm.x * w, lm.y * h] for lm in result.hand_landmarks[0]])  # 21 x 2

        if filters and t - last_detection_time > MAX_GAP:
            filters = []
            pen_down = False
            pen_up_time = None
            last_point = None

        status = "LOST"
        if filters:
            dt = t-previous_time
            filtered_points = np.array([kf.predict(dt) for kf in filters])
            status = "PREDICTION"

            if points is not None:
                filtered_points = np.array([kf.correct(point) for kf, point in zip(filters, points)])
                status = "CORRECTED"

        elif points is not None:
            filters = [PointKalman(point, SIGMA_ACC, SIGMA_MEAS) for point in points]
            filtered_points = points.copy()
            status = "INITIALIZED"

        previous_time = t
        if points is not None: last_detection_time = t

        if points is not None:
            thumb = filtered_points[4]
            index = filtered_points[8]

            distance = np.linalg.norm(thumb - index)
            hand_size = np.linalg.norm(filtered_points[0] - filtered_points[9])

            if pen_down and distance >= PEN_UP_THRESHOLD * hand_size:
                pen_down = False
                pen_up_time = t

            elif not pen_down and hand_size > 0 and distance <= PEN_DOWN_THRESHOLD * hand_size:
                pen_down = True
                if pen_up_time is not None and t - pen_up_time >= PEN_MAX_GAP: last_point = None
                pen_up_time = None

            if pen_down:
                current_point = tuple(int(round(v)) for v in thumb)
                if last_point is not None: cv2.line(canvas, last_point, current_point, INK, 3, cv2.LINE_AA)
                else: cv2.circle(canvas, current_point, 2, INK, -1)
                last_point = current_point

        frame = cv2.add(frame, canvas)
        draw_hand(frame, points, connections, RAW, 5, 1)
        color = FILTERED if points is not None else PREDICTED
        draw_hand(frame, filtered_points, connections, color, 3, -1)

        draw_hud(frame, status, pen_down)

        cv2.imshow("Lab 09", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"): break

    cap.release()
    detector.close()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()