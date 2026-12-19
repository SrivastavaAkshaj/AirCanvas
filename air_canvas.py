
import cv2
import mediapipe as mp
import numpy as np

from datetime import datetime
from canvas_history import CanvasHistory
from shape_recognition import ShapeRecognizer

from precision_engine import (
    PinchController,
    PrecisionStrokeEngine
)

# ==============================
# 1. WEBCAM INITIALIZATION
# ==============================

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Error: Cannot access webcam")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# ==============================
# 2. MEDIAPIPE INITIALIZATION
# ==============================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ==============================
# 3. DRAWING SETTINGS
# ==============================

palette = {
    "Red": (0, 0, 255),
    "Green": (0, 255, 0),
    "Blue": (255, 0, 0),
    "Yellow": (0, 255, 255),
    "Purple": (255, 0, 255),
    "Ink": (35, 35, 35),
    "Eraser": (0, 0, 0),
    "Clear": (100, 100, 100),
    "Undo": (100, 70, 40),
    "Redo": (100, 70, 40),
    "Shape": (140, 80, 30)
}

tools = list(palette.keys())

selected_tool = "Purple"
draw_color = palette[selected_tool]

brush_thickness = 8
pen_thickness = 4
eraser_thickness = 50

toolbar_height = 80

canvas = None
previous_point = None

stroke_active = False
last_action = None

# ==============================
# 4. PRECISION ENGINE
# ==============================

pinch = PinchController()
engine = PrecisionStrokeEngine()

history = CanvasHistory(max_history=20)

# Shape recognition
shape_recognizer = ShapeRecognizer()
recognized_shape = "None"

# ==============================
# 5. APPLICATION SETTINGS
# ==============================

writing_mode = True
kalman_enabled = True

whiteboard = False
show_landmarks = True
show_guides = False

wait_for_release = False

print("AI Air Canvas started")
print("W: Writing | D: Drawing")
print("B: Whiteboard | G: Guidelines")
print("L: Landmarks | K: Kalman")
print("Z: Undo | Y: Redo")
print("H: Shape Recognition")
print("C: Clear | S: Save | Q: Quit")


# ==============================
# 6. HELPER FUNCTIONS
# ==============================

def get_active_size():

    if selected_tool == "Eraser":
        return eraser_thickness

    if writing_mode:
        return pen_thickness

    return brush_thickness


def recognize_and_correct_shape(canvas):

    shape_color = (
        (35, 35, 35)
        if selected_tool == "Eraser"
        else draw_color
    )

    thickness = (
        pen_thickness
        if selected_tool == "Eraser"
        else get_active_size()
    )

    corrected_canvas, shape_name = (
        shape_recognizer.correct(
            canvas,
            shape_color,
            thickness=thickness
        )
    )

    if shape_name != "No shape recognized":

        history.save_state(canvas)

        corrected_canvas[:toolbar_height] = 0

        print(f"Recognized shape: {shape_name}")

        return corrected_canvas, shape_name

    print("Could not recognize shape")

    return canvas, shape_name


# ==============================
# 7. MAIN LOOP
# ==============================

try:

    while True:

        success, frame = cap.read()

        if not success:
            print("Cannot read webcam frame")
            break

        frame = cv2.flip(frame, 1)

        h, w, _ = frame.shape

        if canvas is None:
            canvas = np.zeros_like(frame)

        button_width = max(1, w // len(tools))

        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb_frame)

        mode = "No Hand Detected"

        cursor = None
        raw_point = None
        filtered_point = None
        adjustment_points = None

        current_action = None
        drawing_this_frame = False

        pinch_ratio = None
        pen_down = False

        # ==============================
        # 8. HAND TRACKING
        # ==============================

        if results.multi_hand_landmarks:

            hand_landmarks = (
                results.multi_hand_landmarks[0]
            )

            landmarks = [
                (int(lm.x * w), int(lm.y * h))
                for lm in hand_landmarks.landmark
            ]

            if show_landmarks and not whiteboard:

                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

            index_up = landmarks[8][1] < landmarks[6][1]

            middle_up = landmarks[12][1] < landmarks[10][1]

            ring_up = landmarks[16][1] < landmarks[14][1]

            pinky_up = landmarks[20][1] < landmarks[18][1]

            fingers = [
                int(index_up),
                int(middle_up),
                int(ring_up),
                int(pinky_up)
            ]

            x1, y1 = landmarks[8]
            x2, y2 = landmarks[12]
            xt, yt = landmarks[4]

            # Update pinch controller

            pen_down, pen_point, pinch_ratio = (
                pinch.update(landmarks)
            )

            selection_gesture = (
                fingers == [1, 1, 0, 0]
                and not pen_down
            )

            adjustment_gesture = (
                fingers == [1, 1, 1, 0]
                and not pen_down
            )

            # ==============================
            # 9. TOOL SELECTION
            # ==============================

            if selection_gesture:

                mode = "Selection Mode"
                cursor = (x1, y1)

                wait_for_release = False

                if (
                    0 <= y1 < toolbar_height
                    and 0 <= x1 < w
                ):

                    button_index = min(
                        x1 // button_width,
                        len(tools) - 1
                    )

                    tool = tools[button_index]

                    if tool in [
                        "Clear",
                        "Undo",
                        "Redo",
                        "Shape"
                    ]:

                        current_action = tool

                        # Execute once per hover

                        if current_action != last_action:

                            if tool == "Clear":

                                if np.any(canvas):

                                    history.save_state(canvas)
                                    canvas[:] = 0

                                recognized_shape = "None"

                                print("Canvas cleared")

                            elif tool == "Undo":

                                canvas = history.undo(canvas)

                                recognized_shape = "None"

                            elif tool == "Redo":

                                canvas = history.redo(canvas)

                                recognized_shape = "None"

                            elif tool == "Shape":

                                canvas, recognized_shape = (
                                    recognize_and_correct_shape(
                                        canvas
                                    )
                                )

                            engine.reset()

                            previous_point = None
                            stroke_active = False

                    else:

                        selected_tool = tool
                        draw_color = palette[tool]

                cv2.line(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA
                )

            # ==============================
            # 10. BRUSH SIZE ADJUSTMENT
            # ==============================

            elif adjustment_gesture:

                mode = "Size Adjustment"

                wait_for_release = False

                distance = np.hypot(
                    x1 - xt,
                    y1 - yt
                )

                if selected_tool == "Eraser":

                    eraser_thickness = int(
                        np.interp(
                            distance,
                            [25, 180],
                            [15, 100]
                        )
                    )

                elif writing_mode:

                    pen_thickness = int(
                        np.interp(
                            distance,
                            [25, 180],
                            [2, 12]
                        )
                    )

                else:

                    brush_thickness = int(
                        np.interp(
                            distance,
                            [25, 180],
                            [3, 50]
                        )
                    )

                adjustment_points = (
                    (xt, yt),
                    (x1, y1)
                )

            # ==============================
            # 11. WRITING AND DRAWING
            # ==============================

            else:

                if writing_mode:

                    wants_to_draw = (
                        pen_down
                        and fingers != [0, 0, 0, 0]
                    )

                    target_point = pen_point

                    mode = (
                        "Pen Down"
                        if wants_to_draw
                        else "Pen Up"
                    )

                else:

                    wants_to_draw = (
                        fingers == [1, 0, 0, 0]
                    )

                    target_point = (x1, y1)

                    mode = (
                        "Drawing Mode"
                        if wants_to_draw
                        else "Navigation Mode"
                    )

                if not wants_to_draw:

                    wait_for_release = False

                cursor = target_point

                px, py = target_point

                inside_canvas = (
                    0 <= px < w
                    and toolbar_height <= py < h - 55
                )

                if (
                    wants_to_draw
                    and inside_canvas
                    and not wait_for_release
                ):

                    raw_point = target_point

                    point = engine.update(
                        target_point,
                        smoothing=kalman_enabled
                    )

                    if point is not None:

                        point = (
                            int(np.clip(
                                point[0],
                                0,
                                w - 1
                            )),

                            int(np.clip(
                                point[1],
                                toolbar_height,
                                h - 56
                            ))
                        )

                        drawing_this_frame = True

                        filtered_point = point
                        cursor = point

                        if not stroke_active:

                            history.save_state(canvas)

                            stroke_active = True

                            recognized_shape = "None"

                        if previous_point is None:

                            previous_point = point

                        thickness = get_active_size()

                        if selected_tool == "Eraser":

                            mode = "Erasing Mode"

                        elif writing_mode:

                            mode = "Precision Writing"

                        else:

                            mode = "Drawing Mode"

                        engine.draw(
                            canvas,
                            previous_point,
                            point,
                            draw_color,
                            thickness
                        )

                        previous_point = point

                    else:

                        mode = "Tracking Jump Rejected"

        else:

            pinch.reset()
            wait_for_release = False

        # ==============================
        # 12. END CURRENT STROKE
        # ==============================

        if not drawing_this_frame:

            previous_point = None
            stroke_active = False

            engine.reset()

        last_action = current_action

        # Protect toolbar and footer

        canvas[:toolbar_height] = 0
        canvas[h - 55:] = 0

        # ==============================
        # 13. BACKGROUND
        # ==============================

        if whiteboard:

            frame = np.full_like(frame, 255)

            if show_guides:

                for y in range(
                    toolbar_height + 100,
                    h - 55,
                    55
                ):

                    cv2.line(
                        frame,
                        (0, y),
                        (w, y),
                        (220, 220, 220),
                        1
                    )

        # ==============================
        # 14. CANVAS COMPOSITING
        # ==============================

        mask = np.any(
            canvas != 0,
            axis=2
        )

        frame[mask] = canvas[mask]

        # ==============================
        # 15. DRAW TOOLBAR
        # ==============================

        for i, tool in enumerate(tools):

            start_x = i * button_width

            end_x = (
                w - 1
                if i == len(tools) - 1
                else (i + 1) * button_width - 1
            )

            cv2.rectangle(
                frame,
                (start_x, 0),
                (end_x, toolbar_height - 1),
                palette[tool],
                cv2.FILLED
            )

            if tool == selected_tool:

                cv2.rectangle(
                    frame,
                    (start_x + 3, 3),
                    (end_x - 3, toolbar_height - 4),
                    (255, 255, 255),
                    3
                )

            elif tool == current_action:

                cv2.rectangle(
                    frame,
                    (start_x + 3, 3),
                    (end_x - 3, toolbar_height - 4),
                    (0, 255, 255),
                    3
                )

            text_color = (
                (0, 0, 0)
                if tool in ["Green", "Yellow"]
                else (255, 255, 255)
            )

            font_scale = min(
                0.6,
                button_width / 125
            )

            text_size = cv2.getTextSize(
                tool,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                2
            )[0]

            text_x = start_x + (
                end_x - start_x - text_size[0]
            ) // 2

            cv2.putText(
                frame,
                tool,
                (text_x, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                text_color,
                2,
                cv2.LINE_AA
            )

        # ==============================
        # 16. ACTIVE BRUSH SIZE
        # ==============================

        active_size = get_active_size()

        preview_color = (
            (255, 255, 255)
            if selected_tool == "Eraser"
            else draw_color
        )

        # ==============================
        # 17. ADJUSTMENT VISUALIZATION
        # ==============================

        if adjustment_points is not None:

            thumb_point, index_point = (
                adjustment_points
            )

            cv2.line(
                frame,
                thumb_point,
                index_point,
                (255, 0, 255),
                2,
                cv2.LINE_AA
            )

            cv2.circle(
                frame,
                thumb_point,
                5,
                (255, 0, 255),
                cv2.FILLED
            )

            cv2.circle(
                frame,
                index_point,
                5,
                (255, 0, 255),
                cv2.FILLED
            )

        # ==============================
        # 18. PRECISION CURSOR
        # ==============================

        if cursor is not None:

            cursor_color = (
                (0, 180, 0)
                if drawing_this_frame
                else (0, 0, 255)
            )

            cv2.circle(
                frame,
                cursor,
                max(4, active_size // 2),
                cursor_color,
                2,
                cv2.LINE_AA
            )

            if drawing_this_frame:

                cv2.circle(
                    frame,
                    cursor,
                    2,
                    preview_color,
                    cv2.FILLED
                )

        # ==============================
        # 19. STATUS PANEL
        # ==============================

        cv2.rectangle(
            frame,
            (10, toolbar_height + 10),
            (min(390, w - 10), toolbar_height + 140),
            (35, 35, 35),
            cv2.FILLED
        )

        active_mode = (
            "Writing"
            if writing_mode
            else "Freehand"
        )

        status_lines = [

            f"{active_mode} | {mode}",

            f"Tool: {selected_tool} | Size: {active_size}px",

            f"Kalman: {'ON' if kalman_enabled else 'OFF'}",

            f"Undo: {history.undo_count()} | "
            f"Redo: {history.redo_count()}",

            f"Shape: {recognized_shape}"
        ]

        for i, text in enumerate(status_lines):

            text_color = (
                (0, 255, 0)
                if (
                    i == 4
                    and recognized_shape not in [
                        "None",
                        "No shape recognized"
                    ]
                )
                else (255, 255, 255)
            )

            cv2.putText(
                frame,
                text,
                (20, toolbar_height + 32 + i * 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                text_color,
                1,
                cv2.LINE_AA
            )

        # ==============================
        # 20. PINCH INDICATOR
        # ==============================

        if pinch_ratio is not None:

            cv2.putText(
                frame,
                f"Pinch: {pinch_ratio:.2f}",
                (
                    max(10, w - 160),
                    toolbar_height + 30
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 180, 0)
                if pen_down
                else (0, 0, 255),
                2,
                cv2.LINE_AA
            )

        # ==============================
        # 21. KEYBOARD INSTRUCTIONS
        # ==============================

        cv2.rectangle(
            frame,
            (0, h - 55),
            (w, h - 1),
            (35, 35, 35),
            cv2.FILLED
        )

        cv2.putText(
            frame,
            "W: Write | D: Draw | B: Board | "
            "G: Guides | L: Landmarks",
            (15, h - 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            "Z: Undo | Y: Redo | K: Kalman | "
            "H: Shape | C: Clear | S: Save | Q: Quit",
            (15, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        # ==============================
        # 22. DISPLAY WINDOWS
        # ==============================

        cv2.imshow("Air Canvas", frame)

        clean_canvas = np.full_like(
            canvas,
            255
        )

        clean_canvas[mask] = canvas[mask]

        cv2.imshow(
            "Virtual Canvas",
            clean_canvas
        )

        # ==============================
        # 23. KEYBOARD CONTROLS
        # ==============================

        key = cv2.waitKey(1) & 0xFF

        # Quit

        if key == ord('q'):

            break

        # Precision writing mode

        elif key == ord('w'):

            writing_mode = True

            engine.reset()
            previous_point = None
            stroke_active = False
            wait_for_release = True

            print("Precision Writing Mode")

        # Freehand drawing mode

        elif key == ord('d'):

            writing_mode = False

            engine.reset()
            previous_point = None
            stroke_active = False
            wait_for_release = True

            print("Freehand Drawing Mode")

        # Whiteboard mode

        elif key == ord('b'):

            whiteboard = not whiteboard

        # Writing guidelines

        elif key == ord('g'):

            show_guides = not show_guides

        # Toggle hand landmarks

        elif key == ord('l'):

            show_landmarks = not show_landmarks

        # Toggle Kalman filtering

        elif key == ord('k'):

            kalman_enabled = not kalman_enabled

            engine.reset()
            previous_point = None
            stroke_active = False
            wait_for_release = True

            print(
                "Kalman:",
                "ON" if kalman_enabled else "OFF"
            )

        # Undo

        elif key == ord('z'):

            canvas = history.undo(canvas)

            recognized_shape = "None"

            engine.reset()
            previous_point = None
            stroke_active = False
            wait_for_release = True

        # Redo

        elif key == ord('y'):

            canvas = history.redo(canvas)

            recognized_shape = "None"

            engine.reset()
            previous_point = None
            stroke_active = False
            wait_for_release = True

        # Clear canvas

        elif key == ord('c'):

            if np.any(canvas):

                history.save_state(canvas)

                canvas[:] = 0

            recognized_shape = "None"

            engine.reset()
            previous_point = None
            stroke_active = False
            wait_for_release = True

            print("Canvas cleared")

        # ==============================
        # SHAPE RECOGNITION
        # ==============================

        elif key == ord('h'):

            canvas, recognized_shape = (
                recognize_and_correct_shape(
                    canvas
                )
            )

            engine.reset()
            previous_point = None
            stroke_active = False
            wait_for_release = True

        # Save painting

        elif key == ord('s'):

            filename = datetime.now().strftime(
                "painting_%Y%m%d_%H%M%S_%f.png"
            )

            if cv2.imwrite(
                filename,
                clean_canvas
            ):

                print(f"Saved: {filename}")

            else:

                print("Could not save painting")

# ==============================
# 24. RELEASE RESOURCES
# ==============================

finally:

    cap.release()

    hands.close()

    cv2.destroyAllWindows()

    print("Air Canvas stopped")
