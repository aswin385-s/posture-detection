import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from collections import deque

# --------------------------------------------------
# LOAD POSE MODEL (VIDEO MODE)
# --------------------------------------------------
base_options = python.BaseOptions(
    model_asset_path="pose_landmarker.task"
)

options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1
)

pose_landmarker = vision.PoseLandmarker.create_from_options(options)

# --------------------------------------------------
# POSTURE STABILITY (REDUCE FLICKER)
# --------------------------------------------------
BUFFER_SIZE = 7
posture_buffer = deque(maxlen=BUFFER_SIZE)

# --------------------------------------------------
# FULL BODY VISIBILITY CHECK
# --------------------------------------------------
REQUIRED_JOINTS = [0, 11, 12, 23, 24, 25, 26, 27, 28]

def full_body_visible(lm):
    for idx in REQUIRED_JOINTS:
        if lm[idx].visibility < 0.6:
            return False
    return True

# --------------------------------------------------
# POSTURE CLASSIFICATION (SIMPLE RULES)
# --------------------------------------------------
def classify_posture(lm):
    shoulder_y = (lm[11].y + lm[12].y) / 2
    hip_y = (lm[23].y + lm[24].y) / 2
    knee_y = (lm[25].y + lm[26].y) / 2

    left_wrist_y = lm[15].y
    right_wrist_y = lm[16].y
    left_shoulder_y = lm[11].y
    right_shoulder_y = lm[12].y

    SIT_THR = 0.07
    HAND_THR = 0.05

    if left_wrist_y < left_shoulder_y - HAND_THR and right_wrist_y < right_shoulder_y - HAND_THR:
        return "Hands Up"

    if left_wrist_y < left_shoulder_y - HAND_THR:
        return "Left Hand Up"

    if right_wrist_y < right_shoulder_y - HAND_THR:
        return "Right Hand Up"

    if abs(hip_y - knee_y) < SIT_THR:
        return "Sitting"

    return "Standing"

# --------------------------------------------------
# STICK MAN CONNECTIONS
# --------------------------------------------------
SKELETON = [
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24),
    (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28)
]

# --------------------------------------------------
# CAMERA SETUP (WIDE VIEW)
# --------------------------------------------------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

frame_id = 0

# --------------------------------------------------
# LIVE LOOP
# --------------------------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1
    h, w, _ = frame.shape

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=frame
    )

    result = pose_landmarker.detect_for_video(mp_image, frame_id)

    label = "No Person"

    if result.pose_landmarks:
        lm = result.pose_landmarks[0]

        if not full_body_visible(lm):
            label = "Body Not Fully Visible"
        else:
            posture = classify_posture(lm)
            posture_buffer.append(posture)
            label = max(set(posture_buffer), key=posture_buffer.count)

        # Convert landmarks to pixel points
        points = [(int(p.x * w), int(p.y * h)) for p in lm]

        # Draw skeleton lines
        for a, b in SKELETON:
            cv2.line(frame, points[a], points[b], (255, 0, 0), 2)

        # Draw joints
        for x, y in points:
            cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

        # Bounding box
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        cv2.rectangle(
            frame,
            (min(xs), min(ys)),
            (max(xs), max(ys)),
            (0, 255, 0),
            2
        )

    # Display posture label
    cv2.putText(
        frame,
        label,
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Live Posture Detection with Stick Man", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()