import cv2
import numpy as np
import time


class FingerKalmanFilter:

    def __init__(self):

        # 4 state variables, 2 measurement variables
        self.kalman = cv2.KalmanFilter(4, 2)

        # Measurement matrix H
        self.kalman.measurementMatrix = np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0]
            ],
            dtype=np.float32
        )

        # Initial state transition matrix F
        self.kalman.transitionMatrix = np.eye(
            4, dtype=np.float32
        )

        # Measurement noise covariance R
        self.kalman.measurementNoiseCov = (
            np.eye(2, dtype=np.float32) * 25
        )

        # Initial estimation error covariance P
        self.kalman.errorCovPost = (
            np.eye(4, dtype=np.float32) * 100
        )

        # Process noise parameter
        self.process_noise = 5000.0

        self.initialized = False
        self.previous_time = None

    def update(self, x, y):

        current_time = time.perf_counter()

        # Initialize using the first measurement
        if not self.initialized:

            self.kalman.statePost = np.array(
                [
                    [x],
                    [y],
                    [0],
                    [0]
                ],
                dtype=np.float32
            )

            self.kalman.errorCovPost = np.diag(
                [25, 25, 10000, 10000]
            ).astype(np.float32)

            self.previous_time = current_time
            self.initialized = True

            return int(x), int(y)

        # Calculate time between frames
        dt = current_time - self.previous_time

        dt = max(0.001, min(dt, 0.1))

        self.previous_time = current_time

        # Update state transition matrix
        self.kalman.transitionMatrix = np.array(
            [
                [1, 0, dt, 0],
                [0, 1, 0, dt],
                [0, 0, 1, 0],
                [0, 0, 0, 1]
            ],
            dtype=np.float32
        )

        # Process noise covariance matrix Q
        self.kalman.processNoiseCov = (
            self.process_noise * np.array(
                [
                    [dt**3 / 3, 0, dt**2 / 2, 0],
                    [0, dt**3 / 3, 0, dt**2 / 2],
                    [dt**2 / 2, 0, dt, 0],
                    [0, dt**2 / 2, 0, dt]
                ],
                dtype=np.float32
            )
        )

        # Convert measurement into matrix
        measurement = np.array(
            [[x], [y]],
            dtype=np.float32
        )

        # Prediction step
        self.kalman.predict()

        # Correction step
        corrected = self.kalman.correct(measurement)

        # Extract filtered coordinates
        filtered_x = int(corrected[0, 0])
        filtered_y = int(corrected[1, 0])

        return filtered_x, filtered_y

    def reset(self):

        self.initialized = False
        self.previous_time = None