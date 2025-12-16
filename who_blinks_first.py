import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque

# =============================
# GAME STATES
# =============================
ENTER_P1, ENTER_P2, COUNTDOWN, PLAYING, GAME_OVER = range(5)
state = ENTER_P1

player1_name = ""
player2_name = ""

scores = {1: 0, 2: 0}

# =============================
# EXIT BUTTON
# =============================
exit_clicked = False

def mouse_callback(event, x, y, flags, param):
    global exit_clicked
    if event == cv2.EVENT_LBUTTONDOWN:
        if 560 <= x <= 635 and 10 <= y <= 45:
            exit_clicked = True

# =============================
# Eye landmark indices
# =============================
LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [263, 387, 385, 362, 380, 373]

def dist(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def ear_from_landmarks(landmarks, eye_idx, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_idx]
    p1, p2, p3, p4, p5, p6 = pts
    return (dist(p2, p6) + dist(p3, p5)) / (2.0 * dist(p1, p4) + 1e-6)

# =============================
# Adaptive threshold
# =============================
def adaptive_threshold(base_th, brightness):
    if brightness < 80:
        return base_th * 0.90
    elif brightness > 160:
        return base_th * 1.05
    return base_th

# =============================
# MediaPipe Face Mesh
# =============================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=2,
    refine_landmarks=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# =============================
# Camera
# =============================
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# =============================
# Game parameters
# =============================
BASE_THRESHOLD = 0.22
CONSEC_FRAMES = 3
COOLDOWN = 10

# =============================
# Filters
# =============================
ear_buffers = {1: deque(maxlen=5), 2: deque(maxlen=5)}
ema_ear = {1: None, 2: None}

# =============================
# Player reset
# =============================
def reset_players():
    return {
        1: {"below": 0, "cool": 0, "blinked": False},
        2: {"below": 0, "cool": 0, "blinked": False}
    }

players = reset_players()
winner_name = None
draw = False

# =============================
# Countdown
# =============================
COUNTDOWN_TIME = 3
countdown_start = None

# =============================
# Window
# =============================
cv2.namedWindow("Who Blinks First?")
cv2.setMouseCallback("Who Blinks First?", mouse_callback)

# =============================
# MAIN LOOP
# =============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    key = cv2.waitKey(1) & 0xFF

    # ---------- TOP UI PANEL ----------
    cv2.rectangle(frame, (0, 0), (640, 80), (25, 25, 25), -1)

    cv2.putText(frame, f"{player1_name}  | Score: {scores[1]}",
                (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2)

    cv2.putText(frame, f"{player2_name}  | Score: {scores[2]}",
                (350, 50), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2)

    # EXIT button
    cv2.rectangle(frame, (560, 10), (635, 45), (0, 0, 255), -1)
    cv2.putText(frame, "EXIT", (575, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # =============================
    # NAME INPUT
    # =============================
    if state in [ENTER_P1, ENTER_P2]:
        cv2.rectangle(frame, (80, 160), (560, 320), (0, 0, 0), -1)

        prompt = "Enter Player 1 Name:" if state == ENTER_P1 else "Enter Player 2 Name:"
        text = player1_name if state == ENTER_P1 else player2_name

        cv2.putText(frame, prompt, (110, 210),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(frame, text + "_", (110, 260),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

        if key == 13:
            if state == ENTER_P1 and player1_name:
                state = ENTER_P2
            elif state == ENTER_P2 and player2_name:
                state = COUNTDOWN
                countdown_start = time.time()

        elif key == 8:
            if state == ENTER_P1:
                player1_name = player1_name[:-1]
            else:
                player2_name = player2_name[:-1]

        elif 32 <= key <= 126:
            if state == ENTER_P1 and len(player1_name) < 12:
                player1_name += chr(key)
            elif state == ENTER_P2 and len(player2_name) < 12:
                player2_name += chr(key)

    # =============================
    # COUNTDOWN
    # =============================
    elif state == COUNTDOWN:
        elapsed = int(time.time() - countdown_start)
        if elapsed < COUNTDOWN_TIME:
            cv2.putText(frame, str(COUNTDOWN_TIME - elapsed),
                        (w // 2 - 30, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 255, 255), 6)
        else:
            cv2.putText(frame, "START!",
                        (w // 2 - 160, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 255, 0), 6)
            if elapsed >= COUNTDOWN_TIME + 1:
                players = reset_players()
                state = PLAYING

    # =============================
    # PLAYING
    # =============================
    elif state == PLAYING:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = np.mean(gray)
        adaptive_th = adaptive_threshold(BASE_THRESHOLD, brightness)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        if results.multi_face_landmarks and len(results.multi_face_landmarks) == 2:
            face_data = []

            for face_landmarks in results.multi_face_landmarks:
                lm = face_landmarks.landmark
                ear_raw = (ear_from_landmarks(lm, LEFT_EYE, w, h) +
                           ear_from_landmarks(lm, RIGHT_EYE, w, h)) / 2.0
                cx = np.mean([pt.x for pt in lm])
                face_data.append((cx, ear_raw))

            face_data.sort(key=lambda x: x[0])

            for i, (_, ear_raw) in enumerate(face_data):
                pid = i + 1
                p = players[pid]

                ear_buffers[pid].append(ear_raw)
                ear_avg = np.mean(ear_buffers[pid])

                if ema_ear[pid] is None:
                    ema_ear[pid] = ear_avg
                ema_ear[pid] = 0.8 * ema_ear[pid] + 0.2 * ear_avg
                ear = ema_ear[pid]

                if p["cool"] > 0:
                    p["cool"] -= 1

                if ear < adaptive_th:
                    p["below"] += 1
                else:
                    p["below"] = 0

                if p["below"] >= CONSEC_FRAMES and p["cool"] == 0:
                    p["blinked"] = True
                    p["cool"] = COOLDOWN

                name = player1_name if pid == 1 else player2_name
                cv2.putText(frame, f"{name} EAR: {ear:.3f}",
                            (20, 100 + pid * 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

            if players[1]["blinked"] and players[2]["blinked"]:
                draw = True
                state = GAME_OVER
            elif players[1]["blinked"]:
                winner_name = player2_name
                scores[2] += 1
                state = GAME_OVER
            elif players[2]["blinked"]:
                winner_name = player1_name
                scores[1] += 1
                state = GAME_OVER

        else:
            cv2.putText(frame, "Waiting for TWO players...",
                        (20, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # =============================
    # GAME OVER
    # =============================
    elif state == GAME_OVER:
        result_text = "DRAW!" if draw else f"WINNER: {winner_name}"
        cv2.putText(frame, result_text,
                    (140, 260),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3)

        cv2.putText(frame, "Press R to Restart",
                    (200, 310),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if key in [ord('r'), ord('R')]:
            players = reset_players()
            draw = False
            winner_name = None
            state = COUNTDOWN
            countdown_start = time.time()

    cv2.imshow("Who Blinks First?", frame)

    if key == 27 or exit_clicked:
        break

cap.release()
cv2.destroyAllWindows()
