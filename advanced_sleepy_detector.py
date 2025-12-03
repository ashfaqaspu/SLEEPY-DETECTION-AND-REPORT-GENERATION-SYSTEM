"""
advanced_sleepy_detector.py
Enhanced version with:
 - Multi-face detection (MediaPipe)
 - DeepFace re-identification (persistent IDs)
 - Three color states: Green, Orange, Red
 - Correct time tracking (orange counts as alert)
 - CSV logging of alert/sleepy times
 - Graceful stop with 'q' or Ctrl+C
"""

import os
import time
import cv2
import numpy as np
import csv
from datetime import datetime
import tensorflow as tf

# -------------------------------------------------------------
# ✅ Fix DeepFace import issue with TensorFlow (__version__)
# -------------------------------------------------------------
if not hasattr(tf, "__version__"):
    try:
        import importlib.metadata
        tf.__version__ = importlib.metadata.version("tensorflow")
    except Exception:
        tf.__version__ = "2.0.0"

from deepface import DeepFace
import mediapipe as mp

# -------------------------------------------------------------
# CONFIG
# -------------------------------------------------------------
VIDEO_SOURCE = 0 # Webcam
SESSION_DURATION = 3600        # 1 hour per session
CAPTURE_INTERVAL = 1.0         # seconds per capture
EMBEDDING_MODEL = "Facenet"
EMBEDDING_UPDATE_ALPHA = 0.6
EMBEDDING_SIM_THRESHOLD = 0.6
EAR_THRESHOLD = 0.21
MAR_THRESHOLD = 0.6
EAR_SMOOTH_ALPHA = 0.5
SLEEPY_HOLD_TIME = 5.0         # <5s orange, ≥5s red
ID_EXPIRY = 300
SPATIAL_MATCH_MAX_TIME = 10.0
OUTPUT_ROOT = "sessions"

# -------------------------------------------------------------
# INIT
# -------------------------------------------------------------
os.makedirs(OUTPUT_ROOT, exist_ok=True)
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=50, refine_landmarks=True)
cap = cv2.VideoCapture(VIDEO_SOURCE)
cv2.namedWindow("Advanced Sleepy-Alert Detector", cv2.WINDOW_NORMAL)

session_idx = 1
def new_session_dir(idx):
    base = os.path.join(OUTPUT_ROOT, f"session_{idx}")
    alert_dir = os.path.join(base, "alert")
    sleepy_dir = os.path.join(base, "sleepy")
    os.makedirs(alert_dir, exist_ok=True)
    os.makedirs(sleepy_dir, exist_ok=True)
    return base, alert_dir, sleepy_dir

session_base, alert_dir, sleepy_dir = new_session_dir(session_idx)
session_start = time.time()
frame_counter = 0

persons = {}
next_person_id = 1
per_face_last_capture = {}

# -------------------------------------------------------------
# HELPERS
# -------------------------------------------------------------
def compute_ear(landmarks):
    left_inds = [33, 160, 158, 133, 153, 144]
    right_inds = [362, 385, 387, 263, 373, 380]
    def ear_for(inds):
        p = np.array([[landmarks[i].x, landmarks[i].y] for i in inds])
        v1 = np.linalg.norm(p[1] - p[5])
        v2 = np.linalg.norm(p[2] - p[4])
        h = np.linalg.norm(p[0] - p[3])
        return (v1 + v2) / (2.0 * h) if h > 1e-6 else 0.0
    return (ear_for(left_inds) + ear_for(right_inds)) / 2.0

def compute_mar(landmarks):
    top = np.array([landmarks[13].x, landmarks[13].y])
    bottom = np.array([landmarks[14].x, landmarks[14].y])
    left = np.array([landmarks[78].x, landmarks[78].y])
    right = np.array([landmarks[308].x, landmarks[308].y])
    vertical = np.linalg.norm(top - bottom)
    horizontal = np.linalg.norm(left - right)
    return (vertical / horizontal) if horizontal > 1e-6 else 0.0

def get_embedding(face_bgr):
    try:
        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        rep = DeepFace.represent(face_rgb, model_name=EMBEDDING_MODEL,
                                 enforce_detection=False, detector_backend='opencv')
        if isinstance(rep, list) and len(rep) > 0 and 'embedding' in rep[0]:
            emb = np.array(rep[0]['embedding'], dtype=np.float32)
        elif isinstance(rep, dict) and 'embedding' in rep:
            emb = np.array(rep['embedding'], dtype=np.float32)
        else:
            emb = np.array(rep, dtype=np.float32)
        emb /= (np.linalg.norm(emb) + 1e-9)
        return emb
    except Exception as e:
        print("Embedding error:", e)
        return None

def _center_of_bbox(bbox):
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

def _norm_center_distance(c1, c2, frame_shape):
    h, w = frame_shape[:2]
    diag = (w * w + h * h) ** 0.5
    dx, dy = c1[0] - c2[0], c1[1] - c2[1]
    return ((dx * dx + dy * dy) ** 0.5) / (diag + 1e-9)

# -------------------------------------------------------------
# IDENTITY MATCHING
# -------------------------------------------------------------
def match_identity(emb, bbox, frame_shape, now, used_ids_in_frame):
    global next_person_id
    cx, cy = _center_of_bbox(bbox)

    # Embedding match
    if emb is not None and persons:
        best_id, best_sim = None, -1.0
        for pid, info in persons.items():
            if pid in used_ids_in_frame:
                continue
            stored = info.get('embedding')
            if stored is None:
                continue
            sim = float(np.dot(emb, stored))
            if sim > best_sim:
                best_sim, best_id = sim, pid
        if best_id is not None and best_sim >= EMBEDDING_SIM_THRESHOLD:
            return best_id, best_sim, 'embed'

    # Spatial match fallback
    best_spatial_id, best_dist = None, 1e9
    for pid, info in persons.items():
        if pid in used_ids_in_frame:
            continue
        last_seen = info.get('last_seen', 0)
        if now - last_seen > SPATIAL_MATCH_MAX_TIME:
            continue
        last_center = info.get('last_center')
        if last_center is None:
            continue
        dist = _norm_center_distance((cx, cy), last_center, frame_shape)
        if dist < best_dist:
            best_dist, best_spatial_id = dist, pid
    if best_spatial_id is not None and best_dist <= 0.05:
        return best_spatial_id, 1.0 - best_dist, 'spatial'

    # New ID
    pid = next_person_id
    next_person_id += 1
    return pid, None, 'new'

# -------------------------------------------------------------
# CSV + UTILITIES
# -------------------------------------------------------------
def save_session_csv(session_base_path):
    fname = os.path.join(session_base_path, f"sleepy_alert_summary_{datetime.now().strftime('%H%M%S')}.csv")
    with open(fname, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Person_ID', 'Total_Alert(s)', 'Total_Sleepy(s)', 'Last_seen'])
        for pid, info in persons.items():
            alert = round(info.get('alert', 0.0), 2)
            sleepy = round(info.get('sleepy', 0.0), 2)
            last_seen = datetime.fromtimestamp(info.get('last_seen', 0)).strftime('%Y-%m-%d %H:%M:%S') if info.get('last_seen') else ''
            w.writerow([pid, alert, sleepy, last_seen])
    print("✅ Saved CSV:", fname)

def expire_old_persons():
    now = time.time()
    for pid in [p for p, i in persons.items() if now - i.get('last_seen', 0) > ID_EXPIRY]:
        print(f"Expiring person id {pid}")
        del persons[pid]

def update_embedding(pid, emb):
    if emb is None:
        return
    info = persons.setdefault(pid, {})
    prev = info.get('embedding')
    if prev is None:
        info['embedding'] = emb
    else:
        merged = EMBEDDING_UPDATE_ALPHA * emb + (1 - EMBEDDING_UPDATE_ALPHA) * prev
        info['embedding'] = merged / (np.linalg.norm(merged) + 1e-9)

# -------------------------------------------------------------
# MAIN LOOP
# -------------------------------------------------------------
print("🚀 Starting 3-Color Advanced Sleepy Detector (press 'q' to quit)")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("No frame from source — exiting.")
            break

        now = time.time()

        # Rotate session hourly
        if now - session_start >= SESSION_DURATION:
            save_session_csv(session_base)
            persons.clear()
            next_person_id = 1
            session_idx += 1
            session_base, alert_dir, sleepy_dir = new_session_dir(session_idx)
            session_start = time.time()
            print("🆕 New session started:", session_base)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mesh_result = face_mesh.process(rgb)
        used_ids_in_frame = set()

        if mesh_result and mesh_result.multi_face_landmarks:
            for mesh_landmarks in mesh_result.multi_face_landmarks:
                lm = mesh_landmarks.landmark
                ear = compute_ear(lm)
                mar = compute_mar(lm)
                h, w, _ = frame.shape
                xs = [int(p.x * w) for p in lm]
                ys = [int(p.y * h) for p in lm]
                x_min, x_max = max(min(xs)-10, 0), min(max(xs)+10, w-1)
                y_min, y_max = max(min(ys)-10, 0), min(max(ys)+10, h-1)
                if x_max <= x_min or y_max <= y_min:
                    continue

                face_crop = frame[y_min:y_max, x_min:x_max].copy()
                emb = get_embedding(face_crop)
                pid, sim, method = match_identity(emb, (x_min, y_min, x_max, y_max), frame.shape, now, used_ids_in_frame)
                used_ids_in_frame.add(pid)

                info = persons.setdefault(pid, {
                    'alert': 0.0, 'sleepy': 0.0,
                    'last_seen': now, 'last_time': now,
                    'sleep_start': None, 'embedding': emb
                })

                # Time tracking
                delta = now - info.get('last_time', now)
                info['last_time'] = now
                info['last_seen'] = now

                raw_sleepy = (ear < EAR_THRESHOLD or mar > MAR_THRESHOLD)
                if raw_sleepy:
                    if info.get('sleep_start') is None:
                        info['sleep_start'] = now
                    sleep_duration = now - info['sleep_start']
                    if sleep_duration < SLEEPY_HOLD_TIME:
                        state, color = 'orange', (0,140,255)
                        info['alert'] += delta
                    else:
                        state, color = 'red', (0,0,255)
                        info['sleepy'] += delta
                else:
                    info['sleep_start'] = None
                    state, color = 'green', (0,255,0)
                    info['alert'] += delta

                info['last_center'] = _center_of_bbox((x_min, y_min, x_max, y_max))

                # Save cropped face
                if (now - info.get('last_capture_ts', 0)) >= CAPTURE_INTERVAL:
                    folder = sleepy_dir if state == 'red' else alert_dir
                    fname = os.path.join(folder, f"{datetime.now().strftime('%H%M%S')}_P{pid}_{state}.jpg")
                    cv2.imwrite(fname, face_crop)
                    info['last_capture_ts'] = now
                    update_embedding(pid, emb)

                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)
                label = f"ID:{pid} {state.upper()} EAR:{ear:.2f} MAR:{mar:.2f}"
                cv2.putText(frame, label, (x_min, y_min - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)

        if frame_counter % 300 == 0:
            expire_old_persons()

        cv2.imshow("Advanced Sleepy-Alert Detector", frame)
        frame_counter += 1

        # ✅ Proper quit
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("🛑 'q' pressed — stopping...")
            break

except KeyboardInterrupt:
    print("🛑 KeyboardInterrupt — exiting...")
finally:
    save_session_csv(session_base)
    cap.release()
    cv2.destroyAllWindows()
    print("✅ Exit complete.")
