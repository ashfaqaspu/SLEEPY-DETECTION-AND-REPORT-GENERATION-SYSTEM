💤 Advanced Sleepy Detector (Multi-Face, Re-ID, 3-State Alert System)

An advanced real-time sleepy and alertness detection system using Computer Vision + Deep Learning, capable of handling multiple faces, persistent identity tracking, and accurate time-based state classification.

This project is designed for driver monitoring, classroom attention analysis, workplace safety, and human behavior research.

🚀 Key Features

✔ Multi-Face Detection using MediaPipe Face Mesh
✔ Persistent Person Identification using DeepFace (FaceNet embeddings)
✔ Three Alert States

🟢 Green – Alert

🟠 Orange – Drowsy (short duration)

🔴 Red – Sleepy (prolonged duration)

✔ Accurate Time Tracking

Orange time counts as alert

Red time counts as sleepy

✔ Automatic Session Management

Hourly session rotation

Per-session image storage

✔ CSV Logging

Total alert time

Total sleepy time

Last seen timestamp per person

✔ Graceful Exit

Press q or Ctrl + C

🧠 Detection Logic
Eye Aspect Ratio (EAR)

Used to detect eye closure.

Mouth Aspect Ratio (MAR)

Used to detect yawning.

A person is considered:

Orange (Drowsy) if sleepy indicators last < 5 seconds

Red (Sleepy) if sleepy indicators last ≥ 5 seconds

🗂️ Project Structure
advanced_sleepy_detector/
│
├── advanced_sleepy_detector.py
├── sessions/
│   ├── session_1/
│   │   ├── alert/
│   │   ├── sleepy/
│   │   └── sleepy_alert_summary_HHMMSS.csv
│   ├── session_2/
│   │   └── ...
│
└── README.md

📦 Requirements

Install dependencies using:

pip install opencv-python mediapipe deepface tensorflow numpy


⚠️ Python 3.8+ recommended

▶️ How to Run
python advanced_sleepy_detector.py


Uses webcam by default

Press q to stop execution safely

CSV summary is saved automatically on exit

⚙️ Configuration Parameters

You can tweak these inside the script:

EAR_THRESHOLD = 0.21
MAR_THRESHOLD = 0.6
SLEEPY_HOLD_TIME = 5.0
SESSION_DURATION = 3600
CAPTURE_INTERVAL = 1.0

Parameter	Description
EAR_THRESHOLD	Eye closure sensitivity
MAR_THRESHOLD	Yawning sensitivity
SLEEPY_HOLD_TIME	Time before marking sleepy
SESSION_DURATION	Length of one session
CAPTURE_INTERVAL	Face capture frequency
🧾 CSV Output Format

Each session generates a summary CSV:

Person_ID	Total_Alert(s)	Total_Sleepy(s)	Last_seen

Useful for:

Behavioral analysis

Driver monitoring reports

Attendance & alertness tracking

🛡️ Identity Tracking

This model combines:

DeepFace embeddings (FaceNet)

Spatial matching fallback

This ensures:

Stable IDs

Minimal ID switching

Robust multi-person tracking

🧪 Tested With

Single & multiple faces

Occlusions & movement

Long-running sessions

CPU-only environments

📌 Use Cases

✔ Driver Drowsiness Detection
✔ Classroom Attention Monitoring
✔ Workplace Safety Systems
✔ Behavioral Research
✔ Human-Computer Interaction (HCI)

⚠️ Disclaimer

This project is for research and educational purposes.
It should not be used as a standalone safety-critical system without further validation.

🤝 Contributions

Pull requests are welcome!
For major changes, please open an issue first.

⭐ If You Like This Project

Give it a ⭐ on GitHub and feel free to fork it!
