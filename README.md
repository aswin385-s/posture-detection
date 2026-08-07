# Human Posture Detection Using MediaPipe

A real-time human posture detection system developed using Python, MediaPipe, and OpenCV to identify body poses from a live webcam feed.

The system uses MediaPipe Pose Landmarker to extract human body landmarks and applies simple rule-based joint-position comparisons to classify different postures without custom model training.

## Features

- Real-time human posture detection
- Live webcam processing
- MediaPipe Pose Landmarker
- 33 body landmark detection
- Rule-based posture classification
- Standing detection
- Sitting detection
- Left hand up detection
- Right hand up detection
- Both hands up detection
- Stick-man skeleton visualization
- Body joint tracking
- Temporal smoothing to reduce label flickering
- Lightweight real-time processing

## Architecture

```text
Live Webcam
     ↓
Video Frame Capture
     ↓
MediaPipe Pose Landmarker
     ↓
33 Body Landmarks
     ↓
Extract Required Joints
(Shoulders, Wrists, Hips, Knees)
     ↓
Joint Position Comparison
     ↓
Rule-Based Posture Classification
     ↓
Temporal Smoothing
     ↓
Posture Label + Skeleton Visualization


Technologies
Python
MediaPipe
MediaPipe Tasks API
OpenCV
Pose Landmarker
Rule-Based Classification
Computer Vision
