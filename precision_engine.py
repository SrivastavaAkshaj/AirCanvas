
import cv2
import numpy as np
import time


# ==============================
# 1. PINCH GESTURE CONTROLLER
# ==============================

class PinchController:

    def __init__(self):

        self.pen_down = False

        self.close_threshold = 0.30
        self.open_threshold = 0.48

        self.required_frames = 2
        self.counter = 0

    def update(self, landmarks):

        thumb = np.array(landmarks[4], dtype=float)
        index = np.array(landmarks[8], dtype=float)

        wrist = np.array(landmarks[0], dtype=float)
        middle_base = np.array(
            landmarks[9], dtype=float
        )

        # Normalize using palm size
        palm_size = np.linalg.norm(
            wrist - middle_base
        )

        palm_size = max(palm_size, 1.0)

        pinch_distance = np.linalg.norm(
            thumb - index
        )

        ratio = pinch_distance / palm_size

        # Hysteresis
        if self.pen_down:

            target = ratio < self.open_threshold

        else:

            target = ratio < self.close_threshold

        # Gesture debouncing
        if target != self.pen_down:

            self.counter += 1

            if self.counter >= self.required_frames:

                self.pen_down = target
                self.counter = 0

        else:

            self.counter = 0

        # Virtual pen position
        midpoint = (thumb + index) / 2

        point = (
            int(midpoint[0]),
            int(midpoint[1])
        )

        return self.pen_down, point, ratio

    def reset(self):

        self.pen_down = False
        self.counter = 0


# ==============================
# 2. ADAPTIVE KALMAN FILTER
# ==============================

class AdaptiveKalmanFilter:

    def __init__(self):

        self.kalman = cv2.KalmanFilter(4, 2)

        self.kalman.measurementMatrix = np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0]
            ],
            dtype=np.float32
        )

        self.kalman.measurementNoiseCov = (
            np.eye(2, dtype=np.float32) * 9
        )

        self.initialized = False
        self.previous_time = None
        self.previous_raw = None
        self.speed = 0.0

    def update(self, point):

        x, y = point

        now = time.perf_counter()

        if not self.initialized:

            self.kalman.statePost = np.array(
                [[x], [y], [0], [0]],
                dtype=np.float32
            )

            self.kalman.errorCovPost = np.diag(
                [9, 9, 10000, 10000]
            ).astype(np.float32)

            self.previous_time = now
            self.previous_raw = np.array(
                point, dtype=float
            )

            self.initialized = True

            return point

        dt = np.clip(
            now - self.previous_time,
            0.001,
            0.1
        )

        self.previous_time = now

        raw = np.array(point, dtype=float)

        # Estimate movement speed
        instantaneous_speed = (
            np.linalg.norm(
                raw - self.previous_raw
            ) / dt
        )

        self.previous_raw = raw

        self.speed = (
            0.6 * self.speed
            + 0.4 * instantaneous_speed
        )

        # Adaptive process noise
        process_noise = np.interp(
            self.speed,
            [0, 1500],
            [3000, 150000]
        )

        # State transition matrix
        self.kalman.transitionMatrix = np.array(
            [
                [1, 0, dt, 0],
                [0, 1, 0, dt],
                [0, 0, 1, 0],
                [0, 0, 0, 1]
            ],
            dtype=np.float32
        )

        # Process noise covariance
        self.kalman.processNoiseCov = (
            process_noise * np.array(
                [
                    [dt**3/3, 0, dt**2/2, 0],
                    [0, dt**3/3, 0, dt**2/2],
                    [dt**2/2, 0, dt, 0],
                    [0, dt**2/2, 0, dt]
                ],
                dtype=np.float32
            )
        ).astype(np.float32)

        measurement = np.array(
            [[x], [y]],
            dtype=np.float32
        )

        self.kalman.predict()

        corrected = self.kalman.correct(
            measurement
        )

        return (
            int(corrected[0, 0]),
            int(corrected[1, 0])
        )

    def reset(self):

        self.initialized = False
        self.previous_time = None
        self.previous_raw = None
        self.speed = 0.0


# ==============================
# 3. PRECISION STROKE ENGINE
# ==============================

class PrecisionStrokeEngine:

    def __init__(self):

        self.filter = AdaptiveKalmanFilter()

        self.previous_point = None
        self.previous_raw = None
        self.previous_time = None

        self.dead_zone = 1.5
        self.maximum_speed = 3500

    def update(self, point, smoothing=True):

        now = time.perf_counter()

        # Reject sudden tracking jumps
        if self.previous_raw is not None:

            distance = np.hypot(
                point[0] - self.previous_raw[0],
                point[1] - self.previous_raw[1]
            )

            dt = max(
                now - self.previous_time,
                0.001
            )

            jump_limit = max(
                35,
                self.maximum_speed * dt
            )

            if distance > jump_limit:

                self.reset()

                return None

        self.previous_raw = point
        self.previous_time = now

        if smoothing:

            point = self.filter.update(point)

        # Ignore very small movements
        if self.previous_point is not None:

            movement = np.hypot(
                point[0] - self.previous_point[0],
                point[1] - self.previous_point[1]
            )

            if movement < self.dead_zone:

                return self.previous_point

        self.previous_point = point

        return point

    def draw(
        self,
        canvas,
        start,
        end,
        color,
        thickness
    ):

        distance = np.hypot(
            end[0] - start[0],
            end[1] - start[1]
        )

        # Interpolate between tracked points
        steps = max(
            1,
            int(np.ceil(distance / 3))
        )

        last = start

        for i in range(1, steps + 1):

            t = i / steps

            current = (
                int(start[0] + t * (end[0] - start[0])),
                int(start[1] + t * (end[1] - start[1]))
            )

            line_type = (
                cv2.LINE_8
                if color == (0, 0, 0)
                else cv2.LINE_AA
            )

            cv2.line(
                canvas,
                last,
                current,
                color,
                thickness,
                line_type
            )

            last = current

        cv2.circle(
            canvas,
            end,
            max(1, thickness // 2),
            color,
            cv2.FILLED,
            cv2.LINE_8 if color == (0, 0, 0)
            else cv2.LINE_AA
        )

    def reset(self):

        self.previous_point = None
        self.previous_raw = None
        self.previous_time = None

        self.filter.reset()
