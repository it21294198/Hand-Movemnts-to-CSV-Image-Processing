import cv2
import mediapipe as mp
import numpy as np
import csv
import time
import os
import math


# ============================================================
# Configuration
# ============================================================

CAMERA_ID = 0

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

MAX_HANDS = 2

MIN_HAND_DETECTION_CONFIDENCE = 0.5
MIN_HAND_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

MODEL_PATH = "models/hand_landmarker.task"

CSV_PATH = "hand_landmarks.csv"


# ============================================================
# MediaPipe
# ============================================================

BaseOptions = mp.tasks.BaseOptions

HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions

VisionRunningMode = mp.tasks.vision.RunningMode


# ============================================================
# Hand landmark connections
# ============================================================

HAND_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),

    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),

    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),

    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),

    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),

    (0, 17),
]


# ============================================================
# Finger definitions
# ============================================================

FINGER_NAMES = [
    "thumb",
    "index",
    "middle",
    "ring",
    "pinky",
]


# ============================================================
# Utility functions
# ============================================================

def distance_2d(p1, p2):

    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]

    return math.sqrt(dx * dx + dy * dy)


def distance_3d(p1, p2):

    dx = p1.x - p2.x
    dy = p1.y - p2.y
    dz = p1.z - p2.z

    return math.sqrt(dx * dx + dy * dy + dz * dz)


def calculate_bounding_box(landmarks, width, height):

    xs = []
    ys = []

    for landmark in landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        xs.append(x)
        ys.append(y)

    x_min = max(0, min(xs))
    y_min = max(0, min(ys))

    x_max = min(width - 1, max(xs))
    y_max = min(height - 1, max(ys))

    return x_min, y_min, x_max, y_max


def calculate_finger_states(landmarks):

    states = {}

    # --------------------------------------------------------
    # Index
    # --------------------------------------------------------

    states["index"] = (
        landmarks[8].y < landmarks[6].y
    )

    # --------------------------------------------------------
    # Middle
    # --------------------------------------------------------

    states["middle"] = (
        landmarks[12].y < landmarks[10].y
    )

    # --------------------------------------------------------
    # Ring
    # --------------------------------------------------------

    states["ring"] = (
        landmarks[16].y < landmarks[14].y
    )

    # --------------------------------------------------------
    # Pinky
    # --------------------------------------------------------

    states["pinky"] = (
        landmarks[20].y < landmarks[18].y
    )

    # --------------------------------------------------------
    # Thumb
    #
    # This is a simplified camera-space test.
    # --------------------------------------------------------

    states["thumb"] = (
        abs(landmarks[4].x - landmarks[5].x)
        >
        abs(landmarks[3].x - landmarks[5].x)
    )

    return states


def calculate_hand_opening(landmarks):

    # Distance between thumb tip and pinky tip

    return distance_3d(
        landmarks[4],
        landmarks[20]
    )


def calculate_palm_size(landmarks):

    # Wrist to middle MCP

    return distance_3d(
        landmarks[0],
        landmarks[9]
    )


def calculate_normalized_opening(landmarks):

    palm = calculate_palm_size(landmarks)

    if palm == 0:
        return 0

    opening = calculate_hand_opening(landmarks)

    return opening / palm


# ============================================================
# CSV
# ============================================================

def create_csv():

    if os.path.exists(CSV_PATH):
        return

    header = [
        "timestamp",
        "hand",
        "handedness",
    ]

    for i in range(21):

        header.append(f"lm{i}_x")
        header.append(f"lm{i}_y")
        header.append(f"lm{i}_z")

    header += [
        "index_extended",
        "middle_extended",
        "ring_extended",
        "pinky_extended",
        "thumb_extended",
        "hand_opening",
    ]

    with open(
        CSV_PATH,
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow(header)


def save_landmarks(
    timestamp,
    hand_index,
    handedness,
    landmarks
):

    row = [
        timestamp,
        hand_index,
        handedness,
    ]

    for landmark in landmarks:

        row.append(landmark.x)
        row.append(landmark.y)
        row.append(landmark.z)

    states = calculate_finger_states(landmarks)

    row += [
        int(states["index"]),
        int(states["middle"]),
        int(states["ring"]),
        int(states["pinky"]),
        int(states["thumb"]),
        calculate_normalized_opening(landmarks),
    ]

    with open(
        CSV_PATH,
        "a",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow(row)


# ============================================================
# Drawing
# ============================================================

def draw_hand(
    frame,
    landmarks,
    width,
    height
):

    points = []

    # --------------------------------------------------------
    # Convert normalized coordinates to pixels
    # --------------------------------------------------------

    for landmark in landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))

    # --------------------------------------------------------
    # Draw connections
    # --------------------------------------------------------

    for start, end in HAND_CONNECTIONS:

        p1 = points[start]
        p2 = points[end]

        cv2.line(
            frame,
            p1,
            p2,
            (0, 255, 0),
            2
        )

    # --------------------------------------------------------
    # Draw landmarks
    # --------------------------------------------------------

    for index, point in enumerate(points):

        cv2.circle(
            frame,
            point,
            5,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            frame,
            str(index),
            (
                point[0] + 5,
                point[1] - 5
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1
        )

    # --------------------------------------------------------
    # Bounding box
    # --------------------------------------------------------

    x1, y1, x2, y2 = calculate_bounding_box(
        landmarks,
        width,
        height
    )

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (255, 0, 0),
        2
    )

    return frame


# ============================================================
# Information panel
# ============================================================

def draw_information(
    frame,
    hand_index,
    handedness,
    landmarks
):

    states = calculate_finger_states(landmarks)

    opening = calculate_normalized_opening(
        landmarks
    )

    x = 20
    y = 40

    cv2.putText(
        frame,
        f"Hand: {handedness}",
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    y += 30

    cv2.putText(
        frame,
        f"Index: {states['index']}",
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1
    )

    y += 25

    cv2.putText(
        frame,
        f"Middle: {states['middle']}",
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1
    )

    y += 25

    cv2.putText(
        frame,
        f"Ring: {states['ring']}",
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1
    )

    y += 25

    cv2.putText(
        frame,
        f"Pinky: {states['pinky']}",
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1
    )

    y += 25

    cv2.putText(
        frame,
        f"Opening: {opening:.3f}",
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1
    )


# ============================================================
# Main
# ============================================================

def main():

    # --------------------------------------------------------
    # Check model
    # --------------------------------------------------------

    if not os.path.exists(MODEL_PATH):

        print()
        print("ERROR:")
        print(
            f"Model not found: {MODEL_PATH}"
        )
        print()
        print(
            "Download hand_landmarker.task "
            "and place it inside the models folder."
        )
        print()

        return

    # --------------------------------------------------------
    # Create CSV
    # --------------------------------------------------------

    create_csv()

    # --------------------------------------------------------
    # MediaPipe configuration
    # --------------------------------------------------------

    options = HandLandmarkerOptions(

        base_options=BaseOptions(
            model_asset_path=MODEL_PATH
        ),

        running_mode=VisionRunningMode.VIDEO,

        num_hands=MAX_HANDS,

        min_hand_detection_confidence=MIN_HAND_DETECTION_CONFIDENCE,

        min_hand_presence_confidence=MIN_HAND_PRESENCE_CONFIDENCE,

        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )

    # --------------------------------------------------------
    # Camera
    # --------------------------------------------------------

    cap = cv2.VideoCapture(
        CAMERA_ID
    )

    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        FRAME_WIDTH
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        FRAME_HEIGHT
    )

    if not cap.isOpened():

        print("ERROR: Cannot open camera.")

        return

    # --------------------------------------------------------
    # FPS
    # --------------------------------------------------------

    previous_time = time.time()

    frame_timestamp_ms = 0

    # --------------------------------------------------------
    # Hand detector
    # --------------------------------------------------------

    with HandLandmarker.create_from_options(
        options
    ) as detector:

        while True:

            # ------------------------------------------------
            # Read camera frame
            # ------------------------------------------------

            success, frame = cap.read()

            if not success:

                print(
                    "ERROR: Cannot read camera frame."
                )

                break

            # ------------------------------------------------
            # Mirror camera
            # ------------------------------------------------

            frame = cv2.flip(
                frame,
                1
            )

            height, width = frame.shape[:2]

            # ------------------------------------------------
            # Convert OpenCV → MediaPipe
            # ------------------------------------------------

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            # ------------------------------------------------
            # Timestamp
            # ------------------------------------------------

            frame_timestamp_ms += 33

            # ------------------------------------------------
            # Detect
            # ------------------------------------------------

            result = detector.detect_for_video(
                mp_image,
                frame_timestamp_ms
            )

            # ------------------------------------------------
            # Process hands
            # ------------------------------------------------

            if result.hand_landmarks:

                for hand_index, landmarks in enumerate(
                    result.hand_landmarks
                ):

                    # ----------------------------------------
                    # Handedness
                    # ----------------------------------------

                    handedness = "Unknown"

                    if (
                        result.handedness
                        and
                        hand_index <
                        len(result.handedness)
                    ):

                        category = (
                            result.handedness[
                                hand_index
                            ][0]
                        )

                        handedness = category.display_name

                        if not handedness:

                            handedness = (
                                category.category_name
                            )

                    # ----------------------------------------
                    # Draw
                    # ----------------------------------------

                    draw_hand(
                        frame,
                        landmarks,
                        width,
                        height
                    )

                    # ----------------------------------------
                    # Information
                    # ----------------------------------------

                    draw_information(
                        frame,
                        hand_index,
                        handedness,
                        landmarks
                    )

                    # ----------------------------------------
                    # Save
                    # ----------------------------------------

                    save_landmarks(
                        time.time(),
                        hand_index,
                        handedness,
                        landmarks
                    )

            # ------------------------------------------------
            # FPS calculation
            # ------------------------------------------------

            current_time = time.time()

            elapsed = (
                current_time -
                previous_time
            )

            fps = 0

            if elapsed > 0:

                fps = 1 / elapsed

            previous_time = current_time

            # ------------------------------------------------
            # FPS display
            # ------------------------------------------------

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (20, height - 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            # ------------------------------------------------
            # Instructions
            # ------------------------------------------------

            cv2.putText(
                frame,
                "Q / ESC = Quit",
                (20, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1
            )

            # ------------------------------------------------
            # Display
            # ------------------------------------------------

            cv2.imshow(
                "ARAT Hand Tracker",
                frame
            )

            # ------------------------------------------------
            # Keyboard
            # ------------------------------------------------

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):

                break

            if key == 27:

                break

    # --------------------------------------------------------
    # Cleanup
    # --------------------------------------------------------

    cap.release()

    cv2.destroyAllWindows()

    print()
    print("Camera stopped.")
    print(
        f"Landmark data saved to: {CSV_PATH}"
    )


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":

    main()
