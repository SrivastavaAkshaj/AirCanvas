import cv2

# Access the webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

while True:

    # Capture an image from the webcam
    success, frame = cap.read()

    if not success:
        break

    # Mirror the image
    frame = cv2.flip(frame, 1)

    # Display the webcam feed
    cv2.imshow("Air Canvas - Webcam Test", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam
cap.release()
cv2.destroyAllWindows()