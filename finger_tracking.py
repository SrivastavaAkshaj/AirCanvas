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

print("Finger tracking started")
print("Press Q to exit")

try:
    while True:

        success, frame = cap.read()

        if not success:
            print("Error: Cannot read webcam frame")
            break

        # Mirror the webcam feed
        frame = cv2.flip(frame, 1)

        # Get image dimensions
        h, w, c = frame.shape

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        # Detect hand
        results = hands.process(rgb_frame)

        if results.multi_hand_landmarks:

            for hand_landmarks in results.multi_hand_landmarks:

                # Store all 21 landmark coordinates
                landmarks = []

                for id, lm in enumerate(hand_landmarks.landmark):

                    cx = int(lm.x * w)
                    cy = int(lm.y * h)

                    landmarks.append((cx, cy))

                # Draw hand skeleton
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                # Extract index fingertip coordinates
                x1, y1 = landmarks[8]

                # Extract middle fingertip coordinates
                x2, y2 = landmarks[12]

                # Draw circle on index fingertip
                cv2.circle(
                    frame,
                    (x1, y1),
                    15,
                    (255, 0, 255),
                    cv2.FILLED
                )

                # Draw circle on middle fingertip
                cv2.circle(
                    frame,
                    (x2, y2),
                    10,
                    (0, 255, 0),
                    cv2.FILLED
                )

                # Display index fingertip coordinates
                cv2.putText(
                    frame,
                    f"Index: ({x1}, {y1})",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 0, 255),
                    2
                )

                # Display middle fingertip coordinates
                cv2.putText(
                    frame,
                    f"Middle: ({x2}, {y2})",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

        cv2.imshow("Air Canvas - Finger Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    cap.release()
    hands.close()
    cv2.destroyAllWindows()

    print("Finger tracking stopped")