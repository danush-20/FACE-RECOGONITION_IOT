"""
AWS Rekognition -- Live Webcam Test v2
Continuous pipeline: local face detect -> async cloud identify -> live overlay.
No keypress needed. Stream never pauses.

Setup:
    pip install boto3 opencv-python mediapipe

Usage:
    python aws_webcam_test_v2.py
"""

import cv2
import boto3
import numpy as np
import time
import threading
import urllib.request
import os

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from dotenv import load_dotenv

load_dotenv()

# --- CONFIGURE THESE ---------------------------------------------------
AWS_ACCESS_KEY       = os.getenv("AWS_ACCESS_KEY")
AWS_SECRET_KEY       = os.getenv("AWS_SECRET_KEY")
AWS_REGION           = os.getenv("AWS_REGION")
COLLECTION_ID        = "side_face_collection"
CONFIDENCE_THRESHOLD = 70.0   # Minimum % to accept as known

CALL_COOLDOWN        = 4.0    # Seconds before re-querying the same face area
MIN_FACE_RATIO       = 0.05   # Ignore faces smaller than 5% of frame width
DETECTION_CONFIDENCE = 0.6    # MediaPipe minimum detection confidence

MODEL_PATH = "blaze_face_short_range.tflite"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_detector/blaze_face_short_range/float16/1/"
    "blaze_face_short_range.tflite"
)
# -----------------------------------------------------------------------

rekognition = boto3.client(
    "rekognition",
    aws_access_key_id     = AWS_ACCESS_KEY,
    aws_secret_access_key = AWS_SECRET_KEY,
    region_name           = AWS_REGION
)

# Download model on first run
if not os.path.exists(MODEL_PATH):
    print("Downloading MediaPipe BlazeFace model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Done.\n")

_mp_detector = mp_vision.FaceDetector.create_from_options(
    mp_vision.FaceDetectorOptions(
        base_options             = mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        min_detection_confidence = DETECTION_CONFIDENCE
    )
)


# --- SHARED STATE (main thread writes bbox, worker writes result) -------
class PipelineState:
    def __init__(self):
        self.lock        = threading.Lock()
        self.name        = ""
        self.confidence  = 0.0
        self.result_bbox = None   # (x, y, w, h) of identified face
        self.result_time = 0.0
        self.busy        = False  # True while cloud call in-flight
        self.last_sent   = 0.0

state = PipelineState()


# --- CLOUD WORKER (background thread) ----------------------------------
def rekognition_worker(frame_crop, bbox):
    _, buf     = cv2.imencode(".jpg", frame_crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
    img_bytes  = buf.tobytes()

    name       = "Unknown"
    confidence = 0.0

    try:
        response = rekognition.search_faces_by_image(
            CollectionId       = COLLECTION_ID,
            Image              = {"Bytes": img_bytes},
            MaxFaces           = 1,
            FaceMatchThreshold = CONFIDENCE_THRESHOLD
        )
        matches = response.get("FaceMatches", [])
        if matches:
            best       = matches[0]
            name       = best["Face"]["ExternalImageId"].split("_")[0]
            confidence = best["Similarity"]

    except rekognition.exceptions.InvalidParameterException:
        name = "Unknown"
    except Exception as e:
        name = f"Err: {str(e)[:30]}"

    with state.lock:
        state.name        = name
        state.confidence  = confidence
        state.result_bbox = bbox
        state.result_time = time.time()
        state.busy        = False

    if name not in ("Unknown",) and "Err" not in name:
        print(f"  [+] {name.upper()}  ({confidence:.1f}%)")
    else:
        print(f"  [?] Unknown")


# --- LOCAL FACE DETECTION (MediaPipe) ----------------------------------
def detect_faces(frame):
    """Returns list of (x, y, w, h) using MediaPipe BlazeFace."""
    H, W = frame.shape[:2]
    mp_image = mp.Image(
        image_format = mp.ImageFormat.SRGB,
        data         = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    )
    results = _mp_detector.detect(mp_image)
    found   = []

    if not results.detections:
        return found

    for det in results.detections:
        bb = det.bounding_box
        x, y, w, h = bb.origin_x, bb.origin_y, bb.width, bb.height

        if w < W * MIN_FACE_RATIO:
            continue

        # Clamp to frame bounds
        x = max(0, x)
        y = max(0, y)
        w = min(w, W - x)
        h = min(h, H - y)
        found.append((x, y, w, h))

    return found


def largest_face(faces):
    return max(faces, key=lambda f: f[2] * f[3])


def pad_crop(frame, x, y, w, h, pad=0.3):
    H_f, W_f = frame.shape[:2]
    px = int(w * pad)
    py = int(h * pad)
    x1 = max(0, x - px)
    y1 = max(0, y - py)
    x2 = min(W_f, x + w + px)
    y2 = min(H_f, y + h + py)
    return frame[y1:y2, x1:x2]


# --- DRAWING -----------------------------------------------------------
def draw_overlay(frame, faces, s):
    H, W = frame.shape[:2]
    now  = time.time()

    # Top bar
    bar = frame.copy()
    cv2.rectangle(bar, (0, 0), (W, 52), (10, 10, 10), -1)
    cv2.addWeighted(bar, 0.72, frame, 0.28, 0, frame)
    cv2.putText(frame, "AWS Rekognition v2 -- Continuous", (10, 20),
                cv2.FONT_HERSHEY_DUPLEX, 0.6, (200, 200, 200), 1)
    cv2.putText(frame, "Q = quit", (10, 44),
                cv2.FONT_HERSHEY_DUPLEX, 0.45, (110, 110, 110), 1)

    # Local detection boxes (cyan)
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 255), 2)

    with s.lock:
        busy        = s.busy
        name        = s.name
        confidence  = s.confidence
        result_bbox = s.result_bbox
        result_age  = now - s.result_time if s.result_time else 999

    if busy:
        cv2.putText(frame, "Querying AWS...", (10, H - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2)

    # Result overlay
    if name and result_age < CALL_COOLDOWN + 1.0:
        if name == "Unknown" or "Err" in name:
            color = (0, 100, 255)
            label = "UNKNOWN"
        else:
            color = (0, 255, 120)
            label = name.upper()

        if result_bbox:
            rx, ry, rw, rh = result_bbox
            cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), color, 3)
            tag_y = max(ry - 10, 20)
            cv2.putText(frame, label, (rx, tag_y),
                        cv2.FONT_HERSHEY_DUPLEX, 0.9, color, 2)
            if confidence > 0:
                cv2.putText(frame, f"{confidence:.1f}%", (rx, tag_y + 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)

        # Bottom result bar
        bot = frame.copy()
        cv2.rectangle(bot, (0, H - 70), (W, H), (10, 10, 10), -1)
        cv2.addWeighted(bot, 0.72, frame, 0.28, 0, frame)
        mark = "OK" if color == (0, 255, 120) else "??"
        cv2.putText(frame, f"[{mark}]  {label}", (15, H - 38),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2)
        if confidence > 0:
            cv2.putText(frame, f"{confidence:.1f}% similarity", (15, H - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
            bar_w = int((confidence / 100) * (W - 30))
            cv2.rectangle(frame, (15, H - 6), (15 + bar_w, H - 1), color, -1)

    return frame


# --- MAIN LOOP ---------------------------------------------------------
def run():
    print("\n" + "="*52)
    print("  AWS Rekognition v2 -- Continuous Pipeline")
    print("="*52)

    try:
        rekognition.create_collection(CollectionId=COLLECTION_ID)
        print(f"[+] Collection '{COLLECTION_ID}' created.")
    except rekognition.exceptions.ResourceAlreadyExistsException:
        print(f"[i] Collection '{COLLECTION_ID}' exists.")
    except Exception as e:
        print(f"[!] {e}")

    resp       = rekognition.describe_collection(CollectionId=COLLECTION_ID)
    face_count = resp["FaceCount"]
    print(f"[i] Enrolled faces: {face_count}")
    if face_count == 0:
        print("[!] No faces enrolled -- run aws_enroll.py first.\n")
    else:
        print("[+] Ready.\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[!] Cannot open webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("Stream running. Press Q to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        now   = time.time()
        faces = detect_faces(frame)

        with state.lock:
            busy      = state.busy
            last_sent = state.last_sent

        if faces and not busy and now - last_sent >= CALL_COOLDOWN:
            bbox = largest_face(faces)
            crop = pad_crop(frame, *bbox)

            with state.lock:
                state.busy      = True
                state.last_sent = now

            threading.Thread(
                target  = rekognition_worker,
                args    = (crop.copy(), bbox),
                daemon  = True
            ).start()
            print(f"[>] Dispatched -- face at {bbox}")

        display = draw_overlay(frame.copy(), faces, state)
        cv2.imshow("AWS Rekognition v2", display)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\nQuit.")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()