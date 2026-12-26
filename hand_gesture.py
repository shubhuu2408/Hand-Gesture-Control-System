
import cv2
import mediapipe as mp
import pyautogui
import time
import math
import os
import numpy as np

# =====================================================
# SETTINGS
# =====================================================

pyautogui.PAUSE = 0

SCREEN_WIDTH, SCREEN_HEIGHT = pyautogui.size()

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

SOUND_ENABLED = False

# Cursor settings
MOUSE_SENSITIVITY = 2.6
MOUSE_MOVEMENT_THRESHOLD = 2.0
MOUSE_SMOOTHING = 0.40

# Volume settings
PINCH_THRESHOLD = 0.055
VOLUME_STEP_DISTANCE = 0.025
VOLUME_COOLDOWN = 0.15
VOLUME_SMOOTHING = 0.35

# Click settings
DOUBLE_CLICK_HOLD = 3.5
GESTURE_STABILITY_TIME = 0.15

# Zoom settings
ZOOM_STEP_THRESHOLD = 0.025
ZOOM_SMOOTHING = 0.30
ZOOM_COOLDOWN = 0.12
MAX_ZOOM_STEPS_PER_FRAME = 2

# Notifications
NOTIFICATION_DURATION = 1.2

SCREENSHOT_FOLDER = "Screenshots"
os.makedirs(SCREENSHOT_FOLDER, exist_ok=True)

WINDOW_NAME = "HAND GESTURE CONTROL SYSTEM"

# =====================================================
# MEDIAPIPE
# =====================================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    model_complexity=0,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# =====================================================
# CAMERA
# =====================================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

# =====================================================
# VARIABLES
# =====================================================

# Cursor
previous_mouse_x = None
previous_mouse_y = None
cursor_target_x = None
cursor_target_y = None
filtered_mouse_dx = 0.0
filtered_mouse_dy = 0.0

# Volume
previous_volume_y = None
volume_anchor_y = None
last_volume_action = 0

# Clicking
one_finger_start_time = None
one_finger_clicked = False
right_click_active = False
click_release_candidate_time = None

# Gesture stability
candidate_gesture = None
candidate_start_time = 0

# Zoom
zoom_reference_distance = None
smoothed_zoom_distance = None
last_zoom_action = 0

# Notifications
notification_text = ""
notification_time = 0

# Animation
scan_angle = 0

# =====================================================
# HELPER FUNCTIONS
# =====================================================

def distance(p1, p2):
    return math.hypot(
        p1.x - p2.x,
        p1.y - p2.y
    )


def notify(message):

    global notification_text, notification_time

    notification_text = message
    notification_time = time.time()

    if SOUND_ENABLED:
        try:
            import winsound
            winsound.MessageBeep(winsound.MB_OK)
        except Exception:
            pass


def get_finger_states(landmarks):

    return (
        landmarks[8].y < landmarks[6].y,
        landmarks[12].y < landmarks[10].y,
        landmarks[16].y < landmarks[14].y,
        landmarks[20].y < landmarks[18].y
    )


def finger_count(landmarks):
    return sum(get_finger_states(landmarks))


def is_pinching(landmarks, threshold=PINCH_THRESHOLD):

    return distance(
        landmarks[4],
        landmarks[8]
    ) < threshold


def is_three_fingers(landmarks):

    index, middle, ring, pinky = get_finger_states(landmarks)

    return index and middle and ring and not pinky


# =====================================================
# HOLOGRAPHIC HAND INTERFACE
# =====================================================

def draw_holographic_hand(frame, hand_landmarks):

    global scan_angle

    height, width = frame.shape[:2]

    for connection in mp_hands.HAND_CONNECTIONS:

        start = hand_landmarks.landmark[connection[0]]
        end = hand_landmarks.landmark[connection[1]]

        x1 = int(start.x * width)
        y1 = int(start.y * height)

        x2 = int(end.x * width)
        y2 = int(end.y * height)

        cv2.line(
            frame,
            (x1, y1),
            (x2, y2),
            (255, 180, 40),
            5
        )

        cv2.line(
            frame,
            (x1, y1),
            (x2, y2),
            (255, 255, 120),
            2
        )

    for landmark in hand_landmarks.landmark:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        cv2.circle(
            frame,
            (x, y),
            7,
            (255, 180, 40),
            -1
        )

        cv2.circle(
            frame,
            (x, y),
            3,
            (255, 255, 255),
            -1
        )

    palm = hand_landmarks.landmark[9]

    center = (
        int(palm.x * width),
        int(palm.y * height)
    )

    scan_angle = (scan_angle + 5) % 360

    cv2.ellipse(
        frame,
        center,
        (65, 65),
        0,
        scan_angle,
        scan_angle + 100,
        (255, 220, 50),
        2
    )

    cv2.circle(
        frame,
        center,
        75,
        (180, 100, 20),
        1
    )


# =====================================================
# NOTIFICATION DISPLAY
# =====================================================

def draw_notification(frame):

    if not notification_text:
        return

    if time.time() - notification_time > NOTIFICATION_DURATION:
        return

    height, width = frame.shape[:2]

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (width // 2 - 230, 35),
        (width // 2 + 230, 100),
        (35, 25, 5),
        -1
    )

    cv2.addWeighted(
        overlay,
        0.75,
        frame,
        0.25,
        0,
        frame
    )

    cv2.rectangle(
        frame,
        (width // 2 - 230, 35),
        (width // 2 + 230, 100),
        (255, 200, 40),
        2
    )

    cv2.putText(
        frame,
        notification_text,
        (width // 2 - 200, 77),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )


# =====================================================
# NORMAL WINDOW DISPLAY
# =====================================================

def display_fullscreen(frame):

    cv2.imshow(
        WINDOW_NAME,
        frame
    )


# =====================================================
# CURSOR CONTROL
# =====================================================

def move_mouse(landmarks):

    global previous_mouse_x, previous_mouse_y
    global cursor_target_x, cursor_target_y
    global filtered_mouse_dx, filtered_mouse_dy

    tip = landmarks[8]

    target_x = tip.x * CAMERA_WIDTH
    target_y = tip.y * CAMERA_HEIGHT

    if cursor_target_x is None:

        cursor_target_x = target_x
        cursor_target_y = target_y

        previous_mouse_x, previous_mouse_y = pyautogui.position()

        filtered_mouse_dx = 0.0
        filtered_mouse_dy = 0.0

        return

    dx = target_x - cursor_target_x
    dy = target_y - cursor_target_y

    cursor_target_x = target_x
    cursor_target_y = target_y

    movement = math.hypot(dx, dy)

    if movement < MOUSE_MOVEMENT_THRESHOLD:

        filtered_mouse_dx *= 0.55
        filtered_mouse_dy *= 0.55

        return

    filtered_mouse_dx = (
        (1 - MOUSE_SMOOTHING) * filtered_mouse_dx
        + MOUSE_SMOOTHING * dx
    )

    filtered_mouse_dy = (
        (1 - MOUSE_SMOOTHING) * filtered_mouse_dy
        + MOUSE_SMOOTHING * dy
    )

    new_x = (
        previous_mouse_x
        + filtered_mouse_dx * MOUSE_SENSITIVITY
    )

    new_y = (
        previous_mouse_y
        + filtered_mouse_dy * MOUSE_SENSITIVITY
    )

    new_x = max(
        0,
        min(SCREEN_WIDTH - 1, int(new_x))
    )

    new_y = max(
        0,
        min(SCREEN_HEIGHT - 1, int(new_y))
    )

    pyautogui.moveTo(new_x, new_y)

    previous_mouse_x = new_x
    previous_mouse_y = new_y


# =====================================================
# VOLUME CONTROL
# =====================================================

def handle_volume(landmarks):

    global previous_volume_y
    global volume_anchor_y
    global last_volume_action

    current_y = (
        landmarks[4].y + landmarks[8].y
    ) / 2

    if previous_volume_y is None or volume_anchor_y is None:

        previous_volume_y = current_y
        volume_anchor_y = current_y

        return

    smoothed_y = (
        previous_volume_y * VOLUME_SMOOTHING
        + current_y * (1 - VOLUME_SMOOTHING)
    )

    previous_volume_y = smoothed_y

    movement = volume_anchor_y - smoothed_y

    current_time = time.time()

    if (
        abs(movement) >= VOLUME_STEP_DISTANCE
        and current_time - last_volume_action >= VOLUME_COOLDOWN
    ):

        if movement > 0:
            pyautogui.press("volumeup")
        else:
            pyautogui.press("volumedown")

        volume_anchor_y = smoothed_y
        last_volume_action = current_time


# =====================================================
# TWO-HAND ZOOM CONTROL
# =====================================================

def get_pinch_center(hand_landmarks):

    thumb = hand_landmarks[4]
    index = hand_landmarks[8]

    return (
        (thumb.x + index.x) / 2,
        (thumb.y + index.y) / 2
    )


def handle_zoom(hand_data):

    global zoom_reference_distance
    global smoothed_zoom_distance
    global last_zoom_action

    if len(hand_data) != 2:

        zoom_reference_distance = None
        smoothed_zoom_distance = None

        return

    first = hand_data[0]["landmarks"]
    second = hand_data[1]["landmarks"]

    if (
        not is_pinching(first, 0.075)
        or not is_pinching(second, 0.075)
    ):

        zoom_reference_distance = None
        smoothed_zoom_distance = None

        return

    center_one = get_pinch_center(first)
    center_two = get_pinch_center(second)

    current_distance = math.hypot(
        center_one[0] - center_two[0],
        center_one[1] - center_two[1]
    )

    if smoothed_zoom_distance is None:

        smoothed_zoom_distance = current_distance
        zoom_reference_distance = current_distance

        return

    smoothed_zoom_distance = (
        smoothed_zoom_distance * (1 - ZOOM_SMOOTHING)
        + current_distance * ZOOM_SMOOTHING
    )

    difference = (
        smoothed_zoom_distance - zoom_reference_distance
    )

    if abs(difference) < ZOOM_STEP_THRESHOLD:
        return

    current_time = time.time()

    if current_time - last_zoom_action < ZOOM_COOLDOWN:
        return

    steps = int(
        abs(difference) / ZOOM_STEP_THRESHOLD
    )

    steps = max(
        1,
        min(steps, MAX_ZOOM_STEPS_PER_FRAME)
    )

    pyautogui.keyDown("ctrl")

    try:

        if difference > 0:

            pyautogui.press("=", presses=steps)

            zoom_reference_distance += (
                steps * ZOOM_STEP_THRESHOLD
            )

            notify("ZOOM IN")

        else:

            pyautogui.press("-", presses=steps)

            zoom_reference_distance -= (
                steps * ZOOM_STEP_THRESHOLD
            )

            notify("ZOOM OUT")

    finally:

        pyautogui.keyUp("ctrl")

    last_zoom_action = current_time


# =====================================================
# RIGHT HAND GESTURE DETECTION
# =====================================================

def detect_right_gesture(landmarks):

    index, middle, ring, pinky = get_finger_states(landmarks)

    # Three fingers = RIGHT CLICK
    if index and middle and ring and not pinky:
        return "RIGHT_CLICK"

    # Two fingers = CURSOR MOVEMENT
    if index and middle and not ring and not pinky:
        return "CURSOR"

    # One finger = LEFT CLICK
    if index and not middle and not ring and not pinky:
        return "LEFT_CLICK"

    # Thumb + index pinch = VOLUME
    if is_pinching(landmarks):
        return "VOLUME"

    return "NEUTRAL"


# =====================================================
# LEFT HAND GESTURE DETECTION
# =====================================================

def detect_left_gesture(landmarks):

    index, middle, ring, pinky = get_finger_states(landmarks)

    # One finger = NEXT SLIDE
    if index and not middle and not ring and not pinky:
        return "NEXT"

    # Two fingers = PREVIOUS SLIDE
    if index and middle and not ring and not pinky:
        return "PREVIOUS"

    return "NEUTRAL"


# =====================================================
# MAIN PROGRAM
# =====================================================

print("HAND GESTURE CONTROL SYSTEM 2.0")
print("Starting camera...")

if not cap.isOpened():

    print("ERROR: Camera could not be opened.")

    hands.close()
    raise SystemExit

# Create normal minimizable window
cv2.namedWindow(
    WINDOW_NAME,
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    WINDOW_NAME,
    960,
    540
)

print("Camera ready.")
print("Show your hands to begin.")
print("Press Q to exit.")

previous_left_gesture = None

try:

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            continue

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb)

        hand_data = []

        detected_right = False
        detected_left = False

        # =============================================
        # DETECT HANDS
        # =============================================

        if results.multi_hand_landmarks:

            for i, hand_landmarks in enumerate(
                results.multi_hand_landmarks
            ):

                label = (
                    results.multi_handedness[i]
                    .classification[0].label
                )

                draw_holographic_hand(
                    frame,
                    hand_landmarks
                )

                hand_data.append({
                    "label": label,
                    "landmarks": hand_landmarks.landmark
                })

        # =============================================
        # TRACKING INDICATOR
        # =============================================

        if hand_data:

            cv2.circle(
                frame,
                (35, 35),
                8,
                (0, 255, 100),
                -1
            )

            cv2.putText(
                frame,
                "TRACKING ACTIVE",
                (55, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (100, 255, 180),
                2
            )

        else:

            cv2.circle(
                frame,
                (35, 35),
                8,
                (100, 100, 255),
                -1
            )

            cv2.putText(
                frame,
                "SHOW YOUR HAND",
                (55, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

        # =============================================
        # TWO-HAND ZOOM DETECTION
        # =============================================

        both_hands_pinching = False

        if len(hand_data) == 2:

            first = hand_data[0]["landmarks"]
            second = hand_data[1]["landmarks"]

            both_hands_pinching = (
                is_pinching(first, 0.075)
                and is_pinching(second, 0.075)
            )

        if both_hands_pinching:

            handle_zoom(hand_data)

            previous_volume_y = None
            volume_anchor_y = None

            candidate_gesture = None

            cursor_target_x = None
            cursor_target_y = None

        else:

            zoom_reference_distance = None
            smoothed_zoom_distance = None

        # =============================================
        # RIGHT HAND CONTROLS
        # =============================================

        for hand in hand_data:

            label = hand["label"]
            landmarks = hand["landmarks"]

            if label == "Right":

                detected_right = True

                if both_hands_pinching:
                    continue

                gesture = detect_right_gesture(landmarks)

                current_time = time.time()

                # -------------------------------------
                # LEFT CLICK AND RIGHT CLICK
                # -------------------------------------

                if gesture == "LEFT_CLICK":

                    if candidate_gesture != "LEFT_CLICK":

                        candidate_gesture = "LEFT_CLICK"
                        candidate_start_time = current_time

                    click_release_candidate_time = None
                    right_click_active = False

                    if (
                        current_time - candidate_start_time
                        >= GESTURE_STABILITY_TIME
                    ):

                        if one_finger_start_time is None:

                            one_finger_start_time = current_time
                            one_finger_clicked = False

                        if (
                            current_time - one_finger_start_time
                            >= DOUBLE_CLICK_HOLD
                            and not one_finger_clicked
                        ):

                            pyautogui.doubleClick(
                                interval=0.15
                            )

                            notify("DOUBLE CLICK")

                            one_finger_clicked = True

                elif gesture == "RIGHT_CLICK":

                    if candidate_gesture != "RIGHT_CLICK":

                        candidate_gesture = "RIGHT_CLICK"
                        candidate_start_time = current_time

                    if one_finger_start_time is not None:

                        if not one_finger_clicked:

                            if click_release_candidate_time is None:

                                click_release_candidate_time = current_time

                            elif (
                                current_time - click_release_candidate_time
                                >= 0.12
                            ):

                                pyautogui.click()

                                notify("SINGLE CLICK")

                                one_finger_start_time = None
                                one_finger_clicked = False

                                click_release_candidate_time = None

                    if (
                        current_time - candidate_start_time
                        >= GESTURE_STABILITY_TIME
                        and not right_click_active
                    ):

                        pyautogui.rightClick()

                        notify("RIGHT CLICK")

                        right_click_active = True

                else:

                    if gesture != "LEFT_CLICK":
                        right_click_active = False

                    if one_finger_start_time is not None:

                        if click_release_candidate_time is None:

                            click_release_candidate_time = current_time

                        elif (
                            current_time - click_release_candidate_time
                            >= 0.12
                        ):

                            if not one_finger_clicked:

                                pyautogui.click()

                                notify("SINGLE CLICK")

                            one_finger_start_time = None
                            one_finger_clicked = False

                            click_release_candidate_time = None

                    else:

                        candidate_gesture = None

                # -------------------------------------
                # CURSOR MOVEMENT
                # -------------------------------------

                if gesture == "CURSOR":

                    move_mouse(landmarks)

                else:

                    cursor_target_x = None
                    cursor_target_y = None

                    filtered_mouse_dx = 0.0
                    filtered_mouse_dy = 0.0

                # -------------------------------------
                # VOLUME CONTROL
                # -------------------------------------

                if gesture == "VOLUME":

                    handle_volume(landmarks)

                else:

                    previous_volume_y = None
                    volume_anchor_y = None

        # =============================================
        # LEFT HAND CONTROLS
        # =============================================

        for hand in hand_data:

            if hand["label"] != "Left":
                continue

            detected_left = True

            gesture = detect_left_gesture(
                hand["landmarks"]
            )

            if gesture != previous_left_gesture:

                if gesture == "NEXT":

                    pyautogui.press("right")
                    notify("NEXT SLIDE")

                elif gesture == "PREVIOUS":

                    pyautogui.press("left")
                    notify("PREVIOUS SLIDE")

            previous_left_gesture = gesture

        # =============================================
        # RESET WHEN RIGHT HAND DISAPPEARS
        # =============================================

        if not detected_right:

            if one_finger_start_time is not None:

                if not one_finger_clicked:

                    pyautogui.click()
                    notify("SINGLE CLICK")

            one_finger_start_time = None
            one_finger_clicked = False

            candidate_gesture = None
            right_click_active = False

            click_release_candidate_time = None

            previous_volume_y = None
            volume_anchor_y = None

            cursor_target_x = None
            cursor_target_y = None

        if not detected_left:

            previous_left_gesture = None

        # =============================================
        # DISPLAY
        # =============================================

        draw_notification(frame)

        # Fullscreen, aspect-ratio-preserving display
        display_fullscreen(frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()
    hands.close()
    cv2.destroyAllWindows()

    print("HAND GESTURE CONTROL SYSTEM CLOSED.")
