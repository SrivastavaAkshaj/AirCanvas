
import cv2
import numpy as np

from digit_recognition import DigitRecognizer


recognizer = DigitRecognizer()

canvas = np.zeros(
    (720, 1280, 3),
    dtype=np.uint8
)

# Create a sample digit
cv2.putText(
    canvas,
    "7",
    (400, 450),
    cv2.FONT_HERSHEY_SIMPLEX,
    10,
    (255, 0, 255),
    20,
    cv2.LINE_AA
)

result = recognizer.predict(canvas)

if result is not None:

    print("Predicted digit:", result["digit"])

    print(
        f"Confidence: "
        f"{result['confidence'] * 100:.2f}%"
    )

    print(
        "Top predictions:",
        result["top_predictions"]
    )

    preview = cv2.resize(
        result["image"],
        (280, 280),
        interpolation=cv2.INTER_NEAREST
    )

    cv2.imshow("Original Digit", canvas)

    cv2.imshow("CNN Input", preview)

    cv2.waitKey(0)

    cv2.destroyAllWindows()

else:

    print("No digit detected")
