import cv2
import mediapipe as mp

# Initialize webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Error: Cannot access webcam")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Initialize MediaPipe
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

print("Gesture recognition started")
print("Press Q to exit")

try:
    while True:

        success, frame = cap.read()

        if not success:
            print("Error: Cannot read webcam frame")
            break

        frame = cv2.flip(frame, 1)

        h, w, c = frame.shape

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb_frame)

        mode = "No Hand Detected"
        color = (0, 0, 255)

        if results.multi_hand_landmarks:

            for hand_landmarks in results.multi_hand_landmarks:

                landmarks = []

                # Extract landmark coordinates
                for lm in hand_landmarks.landmark:

                    cx = int(lm.x * w)
                    cy = int(lm.y * h)

                    landmarks.append((cx, cy))

                # Draw hand skeleton
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                # Check raised fingers
                index_up = landmarks[8][1] < landmarks[6][1]

                middle_up = landmarks[12][1] < landmarks[10][1]

                ring_up = landmarks[16][1] < landmarks[14][1]

                pinky_up = landmarks[20][1] < landmarks[18][1]

                # Store finger states
                fingers = [
                    int(index_up),
                    int(middle_up),
                    int(ring_up),
                    int(pinky_up)
                ]

                # Index fingertip coordinates
                x1, y1 = landmarks[8]

                # Middle fingertip coordinates
                x2, y2 = landmarks[12]

                # Drawing mode
                if fingers == [1, 0, 0, 0]:

                    mode = "Drawing Mode"
                    color = (255, 0, 255)

                    cv2.circle(
                        frame, (x1, y1),
                        15, color, cv2.FILLED
                    )

                # Selection mode
                elif fingers == [1, 1, 0, 0]:

                    mode = "Selection Mode"
                    color = (0, 255, 0)

                    cv2.line(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        color, 5
                    )

                # Pause mode
                elif fingers == [0, 0, 0, 0]:

                    mode = "Pause Mode"
                    color = (0, 0, 255)

                # Navigation mode
                elif fingers == [1, 1, 1, 1]:

                    mode = "Navigation Mode"
                    color = (255, 255, 0)

                else:

                    mode = "Unknown Gesture"
                    color = (255, 255, 255)

                # Display finger states
                cv2.putText(
                    frame,
                    f"Fingers: {fingers}",
                    (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2
                )

        # Display current mode
        cv2.putText(
            frame,
            mode,
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            color,
            3
        )

        cv2.imshow(
            "Air Canvas - Gesture Recognition",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:

    cap.release()
    hands.close()
    cv2.destroyAllWindows()

    print("Gesture recognition stopped")