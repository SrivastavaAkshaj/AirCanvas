
import cv2
import numpy as np
import tensorflow as tf

from pathlib import Path


class DigitRecognizer:

    # ==============================
    # 1. LOAD TRAINED CNN
    # ==============================

    def __init__(self):

        model_path = (
            Path(__file__).resolve().parent
            / "digit_model.keras"
        )

        if not model_path.exists():

            raise FileNotFoundError(
                "digit_model.keras not found. "
                "Run train_digit_model.py first."
            )

        self.model = tf.keras.models.load_model(
            model_path,
            compile=False
        )

        self.confidence_threshold = 0.70

        # Warm up the model
        self.model(
            np.zeros(
                (1, 28, 28, 1),
                dtype=np.float32
            ),
            training=False
        )

        print("Digit recognition model loaded")

    # ==============================
    # 2. PREPROCESS CANVAS
    # ==============================

    def preprocess(self, canvas):

        # Extract all non-black drawing pixels
        mask = (
            np.any(canvas != 0, axis=2)
            .astype(np.uint8) * 255
        )

        # Find foreground pixels
        points = cv2.findNonZero(mask)

        if points is None:

            return None

        # Reject very small drawings
        if cv2.countNonZero(mask) < 50:

            return None

        # ==============================
        # 3. BOUNDING BOX
        # ==============================

        x, y, w, h = cv2.boundingRect(
            points
        )

        if max(w, h) < 15:

            return None

        digit = mask[
            y:y + h,
            x:x + w
        ]

        # ==============================
        # 4. PRESERVE ASPECT RATIO
        # ==============================

        # MNIST digits usually fit inside
        # a 20 x 20 region of a 28 x 28 image

        scale = 20.0 / max(w, h)

        new_width = max(
            1, int(round(w * scale))
        )

        new_height = max(
            1, int(round(h * scale))
        )

        interpolation = (
            cv2.INTER_AREA
            if scale < 1
            else cv2.INTER_LINEAR
        )

        digit = cv2.resize(
            digit,
            (new_width, new_height),
            interpolation=interpolation
        )

        # ==============================
        # 5. CREATE 28 x 28 IMAGE
        # ==============================

        image = np.zeros(
            (28, 28),
            dtype=np.uint8
        )

        x_offset = (28 - new_width) // 2
        y_offset = (28 - new_height) // 2

        image[
            y_offset:y_offset + new_height,
            x_offset:x_offset + new_width
        ] = digit

        # ==============================
        # 6. IMPROVE THIN STROKES
        # ==============================

        if np.count_nonzero(image > 100) < 45:

            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (2, 2)
            )

            image = cv2.dilate(
                image,
                kernel,
                iterations=1
            )

        # ==============================
        # 7. CENTER OF MASS
        # ==============================

        moments = cv2.moments(image)

        if moments["m00"] != 0:

            cx = (
                moments["m10"]
                / moments["m00"]
            )

            cy = (
                moments["m01"]
                / moments["m00"]
            )

            shift_x = 13.5 - cx
            shift_y = 13.5 - cy

            matrix = np.float32([
                [1, 0, shift_x],
                [0, 1, shift_y]
            ])

            image = cv2.warpAffine(
                image,
                matrix,
                (28, 28)
            )

        return image

    # ==============================
    # 8. CNN PREDICTION
    # ==============================

    def predict(self, canvas):

        image = self.preprocess(canvas)

        if image is None:

            return None

        # Normalize pixel values
        normalized = (
            image.astype(np.float32)
            / 255.0
        )

        # CNN input shape:
        # Batch, Height, Width, Channels

        model_input = normalized.reshape(
            1, 28, 28, 1
        )

        probabilities = self.model(
            model_input,
            training=False
        ).numpy()[0]

        predicted_digit = int(
            np.argmax(probabilities)
        )

        confidence = float(
            np.max(probabilities)
        )

        accepted = (
            confidence
            >= self.confidence_threshold
        )

        # Get three highest predictions
        top_indices = np.argsort(
            probabilities
        )[::-1][:3]

        top_predictions = [

            (
                int(i),
                float(probabilities[i])
            )

            for i in top_indices

        ]

        return {

            "digit": predicted_digit,

            "confidence": confidence,

            "accepted": accepted,

            "probabilities": probabilities,

            "top_predictions": top_predictions,

            "image": image

        }
