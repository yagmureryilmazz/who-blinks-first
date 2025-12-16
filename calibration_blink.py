import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque

# -----------------------------
# Eye landmark indices
# -----------------------------
LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [263, 387, 385, 362, 380, 373]

def dist(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def ear_from_landmarks(landmarks, eye_idx, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_idx]
    p1, p2, p3, p4, p5, p6 = pts
    return (dist(p2, p6) + dist(p3, p5)) / (2.0 * dist(p1, p4) + 1e-6)

def compute_threshold(open_mean, closed_mean, alpha=0.70):
    return closed_mean + alpha * (open_mean - closed_mean)

# -----------------------------
# MediaPipe Face Mesh
# -----------------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=False,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# -----------------------------
# Camera
# -----------------------------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# -----------------------------
# Filtering (noise reduction)
# -----------------------------
WINDOW = 5
ear_window = deque(maxlen=WINDOW)

USE_EMA = True
EMA_BETA = 0.20
ema = None

# -----------------------------
# Calibration settings
# -----------------------------
CALIB_OPEN_SEC = 2.0
CALIB_CLOSED_SEC = 2.0

open_vals = []
closed_vals = []

open_mean = None
closed_mean = None
THRESHOLD = None

# -----------------------------
# Blink detection settings
# -----------------------------
CONSEC_FRAMES = 3
COOLDOWN_FRAMES = 10

below_count = 0
cooldown = 0
blink_count = 0
blink_flash = 0

# -----------------------------
# States
# -----------------------------
CALIB_OPEN, CALIB_CLOSED, RUN = range(3)
state = CALIB_OPEN
state_start = time.time()

# FPS
prev_time = time.time()
fps = 0.0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Kamera açılamadı")
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    # FPS
    now = time.time()
    dt = now - prev_time
    prev_time = now
    fps = 1.0 / dt if dt > 0 else 0.0

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    # UI panel
    cv2.rectangle(frame, (10, 10), (430, 150), (0, 0, 0), -1)

    if results.multi_face_landmarks:
        lm = results.multi_face_landmarks[0].landmark

        ear_raw = (ear_from_landmarks(lm, LEFT_EYE, w, h) +
                   ear_from_landmarks(lm, RIGHT_EYE, w, h)) / 2.0

        # Moving average
        ear_window.append(ear_raw)
        ear_ma = float(np.mean(ear_window))

        # EMA
        if USE_EMA:
            if ema is None:
                ema = ear_ma
            ema = (1.0 - EMA_BETA) * ema + EMA_BETA * ear_ma
            ear = float(ema)
        else:
            ear = ear_ma

        elapsed = time.time() - state_start

        # -----------------------------
        # CALIBRATION: OPEN EYES
        # -----------------------------
        if state == CALIB_OPEN:
            open_vals.append(ear)
            cv2.putText(frame, "CALIBRATION 1/2: Keep eyes OPEN", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(frame, f"Time left: {max(0.0, CALIB_OPEN_SEC - elapsed):.1f}s", (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

            if elapsed >= CALIB_OPEN_SEC:
                open_mean = float(np.mean(open_vals))
                state = CALIB_CLOSED
                state_start = time.time()

        # -----------------------------
        # CALIBRATION: CLOSED EYES
        # -----------------------------
        elif state == CALIB_CLOSED:
            closed_vals.append(ear)
            cv2.putText(frame, "CALIBRATION 2/2: Close eyes gently", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(frame, f"Time left: {max(0.0, CALIB_CLOSED_SEC - elapsed):.1f}s", (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

            if elapsed >= CALIB_CLOSED_SEC:
                closed_mean = float(np.mean(closed_vals))
                THRESHOLD = compute_threshold(open_mean, closed_mean, alpha=0.70)

                below_count = 0
                cooldown = 0
                blink_count = 0
                blink_flash = 0

                state = RUN
                state_start = time.time()

        # -----------------------------
        # RUN: BLINK DETECTION
        # -----------------------------
        else:
            if cooldown > 0:
                cooldown -= 1

            if ear < THRESHOLD:
                below_count += 1
            else:
                below_count = 0

            if below_count >= CONSEC_FRAMES and cooldown == 0:
                blink_count += 1
                cooldown = COOLDOWN_FRAMES
                below_count = 0
                blink_flash = 10

            if blink_flash > 0:
                blink_flash -= 1
                cv2.putText(frame, "Blink Detected", (w - 250, 85),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.putText(frame, f"EAR: {ear:.3f}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
            cv2.putText(frame, f"TH: {THRESHOLD:.3f}", (20, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            cv2.putText(frame, f"Blinks: {blink_count}", (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    else:
        cv2.putText(frame, "NO FACE", (20, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 110, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    cv2.imshow("Calibration + Blink Detection (Optimized)", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
