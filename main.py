import cv2
import mediapipe as mp
import numpy as np
import time

from adversarial_mask import apply_adversarial_mask
from camera_detector import detect_camera

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "models/blaze_face_short_range.tflite"
MODE = "live"   # change to "image" for test

# -----------------------
# Create Face Detector
# -----------------------

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)

if MODE == "live":
    running_mode = vision.RunningMode.VIDEO
else:
    running_mode = vision.RunningMode.IMAGE

options = vision.FaceDetectorOptions(
    base_options=base_options,
    running_mode=running_mode
)

face_detector = vision.FaceDetector.create_from_options(options)

# -----------------------
# IMAGE MODE
# -----------------------

def run_image_mode():
    img = cv2.imread("test.jpg")

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=img
    )

    result = face_detector.detect(mp_image)

    if result.detections:
        for detection in result.detections:
            bbox = detection.bounding_box
            x, y, w, h = bbox.origin_x, bbox.origin_y, bbox.width, bbox.height

            face = img[y:y+h, x:x+w]
            masked = apply_adversarial_mask(face, threat=False)
            img[y:y+h, x:x+w] = masked

    cv2.imshow("Image Result", img)
    cv2.waitKey(0)

# -----------------------
# LIVE MODE
# -----------------------

def run_live_mode():
    cap = cv2.VideoCapture(0)
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        frame, threat = detect_camera(frame)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int(time.time() * 1000)
        result = face_detector.detect_for_video(mp_image, timestamp)

        if result.detections:
            for detection in result.detections:
                bbox = detection.bounding_box
                x, y, w, h = bbox.origin_x, bbox.origin_y, bbox.width, bbox.height

                if x < 0 or y < 0:
                    continue

                face = frame[y:y+h, x:x+w]

                if face.size == 0:
                    continue

                masked = apply_adversarial_mask(face, threat=threat)
                frame[y:y+h, x:x+w] = masked

        cv2.imshow("Dynamic Privacy Shield", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# -----------------------
# MAIN
# -----------------------

if MODE == "image":
    run_image_mode()
else:
    run_live_mode()