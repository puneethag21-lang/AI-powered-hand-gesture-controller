import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

cap = cv2.VideoCapture(0)

def fingers_up(lm):
    tip_ids = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky

    fingers = []

    # Thumb (compare x value)
    if lm[tip_ids[0]][0] > lm[tip_ids[0] - 2][0]:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other fingers (compare y value)
    for i in range(1, 5):
        if lm[tip_ids[i]][1] < lm[tip_ids[i] - 2][1]:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers


while True:

    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    action = "NO HAND"

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

            h, w, c = frame.shape
            lmList = []

            for lm in handLms.landmark:
                lmList.append((int(lm.x * w), int(lm.y * h)))

            fingers = fingers_up(lmList)

            # --------------------------------------
            #           GESTURE LOGIC
            # --------------------------------------

            if fingers == [1,1,1,1,1]:
                action = "STOP"

            elif fingers == [0,0,0,0,0]:
                action = "MOVE"

            elif fingers == [1,0,0,0,0]:
                action = "RIGHT"     # Thumb only

            elif fingers == [0,1,0,0,0]:
                action = "LEFT"      # Index only

            elif fingers == [0,0,0,1,0]:
                action = "REVERSE"   # Ring finger only (ladies finger)

            else:
                action = "UNKNOWN"


            cv2.putText(frame, action, (20, 60), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0,255,0), 3)

    cv2.imshow("Gesture Control", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
