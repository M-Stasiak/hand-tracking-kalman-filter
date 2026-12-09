# Hand Tracking Kalman Filter

Real-time hand tracking and gesture-based drawing using MediaPipe, OpenCV and Kalman filtering. The application visualizes raw, filtered and predicted hand landmarks.

## Installation and usage

```bash
pip install -r requirements.txt
python main.py
```

The webcam is used by default. Pinch your thumb and index finger to draw. Press `Q` to quit.


## Configuration

Edit the following values in `main.py`:

- `SOURCE` – input video or camera index.
- `OUTPUT` – output video path.
- `SIGMA_ACC` – process noise.
- `SIGMA_MEAS` – measurement noise.
- `MAX_GAP` – maximum prediction time.
- `PEN_DOWN_THRESHOLD` – start drawing threshold.
- `PEN_UP_THRESHOLD` – stop drawing threshold.
- `PEN_MAX_GAP` – maximum gap between connected strokes.

## 📜 License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

The included `hand_landmarker.task` model is developed by Google
as part of [MediaPipe](https://github.com/google-ai-edge/mediapipe)
and is licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
