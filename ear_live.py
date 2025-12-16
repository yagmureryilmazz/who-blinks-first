import cv2
import mediapipe as mp
import numpy as np

LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [263, 387, 385, 362, 380, 373]

def dist(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def ear_from_landmarks(landmarks, eye_idx, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_idx]
    p1, p2, p3, p4, p5, p6 = pts
    ear = (dist(p2, p6) + dist(p3, p5)) / (2.0 * dist(p1, p4) + 1e-6)
    return ear, pts

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Kamera açılamadı")
        break

    frame = cv2.flip(frame, 1)  # ayna gibi olsun (opsiyonel)
    h, w = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    # Yazı arka plan kutusu
    cv2.rectangle(frame, (10, 10), (260, 70), (0, 0, 0), -1)

    if not results.multi_face_landmarks:
        cv2.putText(frame, "NO FACE", (20, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    else:
        lm = results.multi_face_landmarks[0].landmark
        left_ear, left_pts = ear_from_landmarks(lm, LEFT_EYE, w, h)
        right_ear, right_pts = ear_from_landmarks(lm, RIGHT_EYE, w, h)
        ear = (left_ear + right_ear) / 2.0

        # göz noktalarını çiz
        for (x, y) in left_pts + right_pts:
            cv2.circle(frame, (int(x), int(y)), 2, (0, 255, 255), -1)

        cv2.putText(frame, f"EAR: {ear:.3f}", (20, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

    cv2.imshow("EAR Live", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
