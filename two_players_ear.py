import cv2
import mediapipe as mp
import numpy as np

# =============================
# GAME STATES
# =============================
ENTER_P1, ENTER_P2, PLAYING, GAME_OVER = range(4)
state = ENTER_P1

player1_name = ""
player2_name = ""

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

# -----------------------------
# MediaPipe Face Mesh
# -----------------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=2,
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
# Game parameters
# -----------------------------
THRESHOLD = 0.22
CONSEC_FRAMES = 2
COOLDOWN = 10

players = {
    1: {"below": 0, "cool": 0, "blinked": False},
    2: {"below": 0, "cool": 0, "blinked": False}
}

winner_name = None
draw = False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    key = cv2.waitKey(1) & 0xFF

    # =============================
    # NAME INPUT STATES
    # =============================
    if state in [ENTER_P1, ENTER_P2]:
        cv2.rectangle(frame, (50, 180), (590, 300), (0, 0, 0), -1)

        if state == ENTER_P1:
            prompt = "Enter Player 1 Name:"
            current_text = player1_name
        else:
            prompt = "Enter Player 2 Name:"
            current_text = player2_name

        cv2.putText(frame, prompt, (80, 220),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, current_text + "_", (80, 260),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # ENTER
        if key == 13:
            if state == ENTER_P1 and player1_name != "":
                state = ENTER_P2
            elif state == ENTER_P2 and player2_name != "":
                state = PLAYING

        # BACKSPACE
        elif key == 8:
            if state == ENTER_P1:
                player1_name = player1_name[:-1]
            else:
                player2_name = player2_name[:-1]

        # LETTERS
        elif 32 <= key <= 126:
            if state == ENTER_P1 and len(player1_name) < 12:
                player1_name += chr(key)
            elif state == ENTER_P2 and len(player2_name) < 12:
                player2_name += chr(key)

    # =============================
    # PLAYING STATE
    # =============================
    elif state == PLAYING:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        if results.multi_face_landmarks and len(results.multi_face_landmarks) == 2:
            face_data = []

            for face_landmarks in results.multi_face_landmarks:
                lm = face_landmarks.landmark
                left_ear = ear_from_landmarks(lm, LEFT_EYE, w, h)
                right_ear = ear_from_landmarks(lm, RIGHT_EYE, w, h)
                ear = (left_ear + right_ear) / 2.0
                cx = np.mean([pt.x for pt in lm])
                face_data.append((cx, ear))

            face_data.sort(key=lambda x: x[0])

            for i, (_, ear) in enumerate(face_data):
                pid = i + 1
                p = players[pid]

                if p["cool"] > 0:
                    p["cool"] -= 1

                if ear < THRESHOLD:
                    p["below"] += 1
                else:
                    p["below"] = 0

                if p["below"] >= CONSEC_FRAMES and p["cool"] == 0:
                    p["blinked"] = True
                    p["cool"] = COOLDOWN

                name = player1_name if pid == 1 else player2_name
                cv2.putText(frame, f"{name} EAR: {ear:.3f}",
                            (20, 40 + pid * 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

            p1_blink = players[1]["blinked"]
            p2_blink = players[2]["blinked"]

            if p1_blink and p2_blink:
                draw = True
                state = GAME_OVER
            elif p1_blink:
                winner_name = player2_name
                state = GAME_OVER
            elif p2_blink:
                winner_name = player1_name
                state = GAME_OVER

        else:
            cv2.putText(frame, "Waiting for TWO players...",
                        (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # =============================
    # GAME OVER STATE
    # =============================
    elif state == GAME_OVER:
        if draw:
            text = "DRAW! Both blinked"
        else:
            text = f"Winner: {winner_name}"

        cv2.putText(frame, text,
                    (80, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)

    cv2.imshow("Who Blinks First?", frame)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()
