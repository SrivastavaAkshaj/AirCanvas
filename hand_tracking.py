import cv2
import mediapipe as mp

# Initialize webcam using Windows DirectShow
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Check whether webcam is connected
if not cap.isOpened():
    print("Error: Cannot access webcam")
    exit()

print("Webcam connected successfully")

# Set webcam resolution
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

# Initialize drawing utilities
mp_draw = mp.solutions.drawing_utils

print("Hand tracking started")
print("Press Q to exit")

try:
    while True:

        # Capture webcam frame
        success, frame = cap.read()

        # Check whether frame was captured
        if not success:
            print("Error: Cannot read webcam frame")
            break

        # Mirror the webcam feed
        frame = cv2.flip(frame, 1)

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        # Detect hands
        results = hands.process(rgb_frame)

        # Check whether a hand is detected
        if results.multi_hand_landmarks:

            for hand_landmarks in results.multi_hand_landmarks:

                # Draw all 21 landmarks and connections
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

            # Display hand detection status
            cv2.putText(
                frame,
                "Hand Detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

        else:

            cv2.putText(
                frame,
                "No Hand Detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        # Display webcam feed
        cv2.imshow("Air Canvas - Hand Tracking", frame)

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:

    # Release resources
    cap.release()
    hands.close()
    cv2.destroyAllWindows()

    print("Hand tracking stopped")