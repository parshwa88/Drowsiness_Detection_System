import cv2
import dlib
import os
from scipy.spatial import distance
from imutils import face_utils
import threading
import time
import pygame   # better than playsound

# Initialize sound system
pygame.mixer.init()

# ---------------- EAR CALCULATION ----------------
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

# ---------------- ALARM FUNCTION ----------------
def sound_alarm():
    base_path = os.path.dirname(os.path.abspath(__file__))
    sound_path = os.path.join(base_path, "mixkit-classic-alarm-995.wav")
    
    pygame.mixer.music.load(sound_path)
    pygame.mixer.music.play()

# ---------------- CONSTANTS ----------------
EYE_AR_THRESHOLD = 0.25
EYE_AR_CONSEC_FRAMES = 20

COUNTER = 0
ALARM_ON = False

# ---------------- LOAD MODELS ----------------
print("[INFO] Loading the facial landmark predictor...")
detector = dlib.get_frontal_face_detector()

base_path = os.path.dirname(os.path.abspath(__file__))
predictor_path = os.path.join(base_path, "shape_predictor_68_face_landmarks.dat")
predictor = dlib.shape_predictor(predictor_path)

(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)
time.sleep(1.0)

# ---------------- MAIN LOOP ----------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray, 0)

    for face in faces:
        shape = predictor(gray, face)
        shape = face_utils.shape_to_np(shape)

        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]

        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)
        ear = (leftEAR + rightEAR) / 2.0

        # Draw eye contours
        leftHull = cv2.convexHull(leftEye)
        rightHull = cv2.convexHull(rightEye)
        cv2.drawContours(frame, [leftHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [rightHull], -1, (0, 255, 0), 1)

        # ---------------- DROWSINESS DETECTION ----------------
        if ear < EYE_AR_THRESHOLD:
            COUNTER += 1

            if COUNTER >= EYE_AR_CONSEC_FRAMES:
                if not ALARM_ON:
                    ALARM_ON = True
                    threading.Thread(target=sound_alarm, daemon=True).start()

                cv2.putText(frame, "DROWSINESS ALERT!", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            COUNTER = 0
            ALARM_ON = False
            pygame.mixer.music.stop()  # stop alarm when eyes open

        # Show EAR value
        cv2.putText(frame, f"EAR: {ear:.2f}", (500, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    cv2.imshow("Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ---------------- CLEANUP ----------------
cap.release()
cv2.destroyAllWindows()