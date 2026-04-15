import cv2
import dlib
from scipy.spatial import distance
from playsound import playsound
import threading

# ===== Hàm tính EAR =====
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# ===== Hàm phát âm thanh =====
def play_music():
    playsound("music.wav")

# ===== Load model =====
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# ===== Chỉ số mắt =====
LEFT_EYE = list(range(42, 48))
RIGHT_EYE = list(range(36, 42))

# ===== Ngưỡng =====
EAR_THRESHOLD = 0.25
FRAME_LIMIT = 15

counter = 0
music_on = False

# ===== Mở webcam =====
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)

    for face in faces:
        landmarks = predictor(gray, face)

        left_eye = [(landmarks.part(i).x, landmarks.part(i).y) for i in LEFT_EYE]
        right_eye = [(landmarks.part(i).x, landmarks.part(i).y) for i in RIGHT_EYE]

        left_ear = eye_aspect_ratio(left_eye)
        right_ear = eye_aspect_ratio(right_eye)

        ear = (left_ear + right_ear) / 2.0

        # ===== Vẽ điểm mắt =====
        for (x, y) in left_eye + right_eye:
            cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

        # ===== Kiểm tra ngủ gật =====
        if ear < EAR_THRESHOLD:
            counter += 1

            if counter >= FRAME_LIMIT:
                cv2.putText(frame, "NGU GAT !!!", (50, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

                # 🔊 Chỉ phát 1 lần
                if not music_on:
                    music_on = True
                    threading.Thread(target=play_music).start()
        else:
            counter = 0
            music_on = False

        # ===== Hiển thị EAR =====
        cv2.putText(frame, f"EAR: {ear:.2f}", (400, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    cv2.imshow("Driver Monitor", frame)

    # Nhấn ESC để thoát
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()