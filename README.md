# Dynamic Privacy Shield

AI-powered privacy protection against facial recognition systems.

## Problem
CCTV and facial recognition systems are increasingly common, raising privacy concerns.

## Solution
Dynamic Privacy Shield detects facial landmarks and distorts key recognition features in real-time.


Real-time face distortion system using:
- MediaPipe BlazeFace
- YOLOv8 camera detection
- Dynamic adversarial masking

Modes:
- Live webcam
- Image testing

Press Q to quit live mode.

## Tech Stack
- Python
- OpenCV
- MediaPipe
- NumPy

## Run

pip install -r requirements.txt
python privacy_shield.py

## Live Loop 
- If fails: Add
- result = face_detector.detect_for_video(mp_image, timestamp)

print("Faces detected:", 
      len(result.detections) if result.detections else 0)

if result.detections:
    for detection in result.detections:






