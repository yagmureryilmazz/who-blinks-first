import cv2
import mediapipe as mp
import numpy as np
import time

# -------------------------------
# Eye landmark indices (MediaPipe)
# -------------------------------
LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [263, 387, 385, 362, 380, 373]

def dist(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def ear_from_landmarks(landmarks, eye_idx, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_idx]
    p1, p2, p3, p4, p5, p6 = pts
    ear = (dist(p2, p6) + dist(p3, p5)) / (2.0 * dist(p1, p4) + 1e-6)
    return ear

# -------------------------------
# MediaPipe Face Mesh
# -------------------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=False,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# -------------------------------
# Camera
# -------------------------------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# -------------------------------
# Blink detection parameters
# -------------------------------
THRESHOLD = 0.0            # kalibrasyon sonrası atanacak
CONSEC_FRAMES = 1          # bariz blinkleri kaçırmamak için
COOLDOWN_FRAMES = 6

below_count = 0
cooldown = 0
blink_count = 0
blink_flash = 0

# -------------------------------
# Calibration
# -------------------------------
calib_start = time.time()
calib_vals = []
calibrated = False

# -------------------------------
# FPS
# -------------------------------
prev_time = time.time()
fps = 0.0

# -------------------------------
# Main loop
# -------------------------------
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

    # Face Mesh
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    # Üst panel
    cv2.rectangle(frame, (10, 10), (300, 120), (0, 0, 0), -1)

    if results.multi_face_landmarks:
        lm = results.multi_face_landmarks[0].landmark

        left_ear = ear_from_landmarks(lm, LEFT_EYE, w, h)
        right_ear = ear_from_landmarks(lm, RIGHT_EYE, w, h)
        ear = (left_ear + right_ear) / 2.0

        # -------------------------------
        # Calibration step (2 seconds)
        # -------------------------------
        if not calibrated:
            calib_vals.append(ear)
            cv2.putText(frame, "Calibrating... keep eyes OPEN", (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

            if time.time() - calib_start >= 2.0:
                mean_ear = float(np.mean(calib_vals))
                THRESHOLD = 0.75 * mean_ear
                calibrated = True
        else:
            # -------------------------------
            # Blink detection
            # -------------------------------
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
                blink_flash = 6

        # BLINK text
        if blink_flash > 0:
            blink_flash -= 1
            cv2.putText(frame, "BLINK!", (w - 140, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Texts (small)
        cv2.putText(frame, f"EAR: {ear:.3f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
        if calibrated:
            cv2.putText(frame, f"TH: {THRESHOLD:.3f}", (20, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        cv2.putText(frame, f"Blinks: {blink_count}", (20, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    else:
        cv2.putText(frame, "NO FACE", (20, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # FPS
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 110, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow("Blink Detection (Final)", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
