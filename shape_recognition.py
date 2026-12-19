
import cv2
import numpy as np


class ShapeRecognizer:

    def __init__(self):

        self.min_area = 300
        self.epsilon_factor = 0.025

    # ==============================
    # 1. CREATE BINARY MASK
    # ==============================

    def preprocess(self, canvas):

        mask = (
            np.any(canvas != 0, axis=2)
            .astype(np.uint8) * 255
        )

        kernel = np.ones(
            (5, 5), dtype=np.uint8
        )

        # Close small gaps in outlines
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            kernel
        )

        return mask

    # ==============================
    # 2. RECOGNIZE SHAPE
    # ==============================

    def recognize(self, canvas):

        mask = self.preprocess(canvas)

        contours, hierarchy = cv2.findContours(
            mask,
            cv2.RETR_CCOMP,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:

            return None

        hierarchy = hierarchy[0]

        external = [
            i for i in range(len(contours))
            if hierarchy[i][3] == -1
        ]

        # Find largest external contour
        index = max(
            external,
            key=lambda i: cv2.contourArea(
                contours[i]
            )
        )

        contour = contours[index]

        area = cv2.contourArea(contour)

        perimeter = cv2.arcLength(
            contour, True
        )

        if perimeter == 0:

            return None

        # Reject multiple substantial objects
        for i in external:

            if i != index:

                other_area = cv2.contourArea(
                    contours[i]
                )

                if other_area > max(50, area * 0.05):

                    return None

        # ==============================
        # 3. STRAIGHT LINE DETECTION
        # ==============================

        rect = cv2.minAreaRect(contour)

        rw, rh = rect[1]

        short_side = max(
            min(rw, rh), 1
        )

        long_side = max(rw, rh)

        elongation = long_side / short_side

        if elongation > 7 and long_side > 30:

            points = contour.reshape(
                -1, 2
            ).astype(np.float32)

            center = points.mean(axis=0)

            _, _, vectors = np.linalg.svd(
                points - center,
                full_matrices=False
            )

            direction = vectors[0]

            projection = (
                points - center
            ) @ direction

            start = (
                center
                + projection.min() * direction
            )

            end = (
                center
                + projection.max() * direction
            )

            return {
                "name": "Line",
                "contour": contour,
                "start": tuple(start.astype(int)),
                "end": tuple(end.astype(int))
            }

        if area < self.min_area:

            return None

        # Closed outlines should contain a hole
        has_hole = hierarchy[index][2] != -1

        if not has_hole:

            return None

        # ==============================
        # 4. POLYGON APPROXIMATION
        # ==============================

        approx = cv2.approxPolyDP(
            contour,
            self.epsilon_factor * perimeter,
            True
        )

        vertices = len(approx)

        circularity = (
            4 * np.pi * area
            / (perimeter ** 2)
        )

        # ==============================
        # 5. SHAPE CLASSIFICATION
        # ==============================

        name = "Unknown"

        if vertices == 3:

            name = "Triangle"

        elif vertices == 4:

            ratio = short_side / max(
                long_side, 1
            )

            name = (
                "Square"
                if ratio >= 0.85
                else "Rectangle"
            )

        elif vertices == 5:

            name = "Pentagon"

        elif vertices == 6:

            name = "Hexagon"

        elif vertices >= 7:

            if len(contour) >= 5:

                ellipse = cv2.fitEllipse(
                    contour
                )

                axis1, axis2 = ellipse[1]

                ratio = min(
                    axis1, axis2
                ) / max(axis1, axis2, 1)

                if (
                    circularity >= 0.75
                    and ratio >= 0.85
                ):

                    name = "Circle"

                elif circularity >= 0.45:

                    name = "Ellipse"

        if name == "Unknown":

            return None

        return {
            "name": name,
            "contour": contour,
            "approx": approx,
            "vertices": vertices,
            "circularity": circularity,
            "rect": rect
        }

    # ==============================
    # 6. DRAW CORRECTED SHAPE
    # ==============================

    def correct(
        self,
        canvas,
        color,
        thickness=4
    ):

        result = self.recognize(canvas)

        if result is None:

            return canvas, "No shape recognized"

        name = result["name"]

        contour = result["contour"]

        corrected = np.zeros_like(canvas)

        if name == "Line":

            cv2.line(
                corrected,
                result["start"],
                result["end"],
                color,
                thickness,
                cv2.LINE_AA
            )

        elif name == "Circle":

            (x, y), radius = (
                cv2.minEnclosingCircle(contour)
            )

            cv2.circle(
                corrected,
                (int(x), int(y)),
                max(1, int(radius)),
                color,
                thickness,
                cv2.LINE_AA
            )

        elif name == "Ellipse":

            ellipse = cv2.fitEllipse(contour)

            cv2.ellipse(
                corrected,
                ellipse,
                color,
                thickness,
                cv2.LINE_AA
            )

        elif name in ["Square", "Rectangle"]:

            center, size, angle = result["rect"]

            if name == "Square":

                side = sum(size) / 2

                size = (side, side)

            box = cv2.boxPoints(
                (center, size, angle)
            ).astype(np.int32)

            cv2.polylines(
                corrected,
                [box],
                True,
                color,
                thickness,
                cv2.LINE_AA
            )

        else:

            cv2.polylines(
                corrected,
                [result["approx"]],
                True,
                color,
                thickness,
                cv2.LINE_AA
            )

        return corrected, name
