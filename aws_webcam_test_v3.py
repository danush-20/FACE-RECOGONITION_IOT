"""
Face Recognition Pipeline
ESP32-S3 MJPEG → AWS Rekognition → ESP32 OLED

Setup:
    pip install boto3 opencv-python requests numpy

Usage:
    python face_recognition.py --esp <ESP32_IP>
    python face_recognition.py --esp 192.168.1.42
"""

import cv2
import boto3
import numpy as np
import time
import threading
import requests
import argparse
from urllib.parse import quote_plus
from dotenv import load_dotenv
import os

load_dotenv()


# ── CONFIG ────────────────────────────────────────────────────
AWS_ACCESS_KEY       = os.getenv("AWS_ACCESS_KEY")
AWS_SECRET_KEY       = os.getenv("AWS_SECRET_KEY")
AWS_REGION           = os.getenv("AWS_REGION")
COLLECTION_ID        = "side_face_collection"
CONFIDENCE_THRESHOLD = 70.0   # Minimum % to accept as known
CALL_COOLDOWN        = 2.0    # Seconds between AWS calls
# ──────────────────────────────────────────────────────────────

rekognition = boto3.client(
    "rekognition",
    aws_access_key_id     = AWS_ACCESS_KEY,
    aws_secret_access_key = AWS_SECRET_KEY,
    region_name           = AWS_REGION,
)


# ── Shared state ──────────────────────────────────────────────
class State:
    def __init__(self):
        self.lock       = threading.Lock()
        self.name       = ""
        self.confidence = 0.0
        self.busy       = False
        self.last_sent  = 0.0
        self.esp_ip     = ""

state = State()


# ── AWS worker (runs in background thread) ────────────────────
def aws_worker(frame_jpg: bytes):
    name       = "Unknown"
    confidence = 0.0

    try:
        response = rekognition.search_faces_by_image(
            CollectionId       = COLLECTION_ID,
            Image              = {"Bytes": frame_jpg},
            MaxFaces           = 1,
            FaceMatchThreshold = CONFIDENCE_THRESHOLD,
        )
        matches = response.get("FaceMatches", [])
        if matches:
            best       = matches[0]
            name       = best["Face"]["ExternalImageId"].split("_")[0]
            confidence = best["Similarity"]

    except rekognition.exceptions.InvalidParameterException:
        name = "Unknown"
    except Exception as e:
        name = "Error"
        print(f"[AWS Error] {e}")

    with state.lock:
        state.name       = name
        state.confidence = confidence
        state.busy       = False

    if confidence > 0:
        print(f"  [+] {name.upper()}  ({confidence:.1f}%)")
    else:
        print(f"  [?] Unknown")

    # POST result back to ESP32
    esp_ip = state.esp_ip
    if esp_ip:
        try:
            payload = f"name={quote_plus(name)}&conf={confidence:.1f}"
            requests.post(
                f"http://{esp_ip}/result",
                data    = payload,
                headers = {"Content-Type": "application/x-www-form-urlencoded"},
                timeout = 1.5,
            )
        except Exception as e:
            print(f"  [ESP POST failed] {e}")


# ── MJPEG stream reader ───────────────────────────────────────
def mjpeg_frames(url: str):
    """Generator — yields raw JPEG bytes. Auto-reconnects on error."""
    while True:
        try:
            print(f"[Stream] Connecting to {url}")
            r   = requests.get(url, stream=True, timeout=10)
            buf = bytes()
            for chunk in r.iter_content(chunk_size=4096):
                buf += chunk
                a = buf.find(b'\xff\xd8')  # JPEG start
                b = buf.find(b'\xff\xd9')  # JPEG end
                if a != -1 and b != -1 and b > a:
                    yield buf[a:b+2]
                    buf = buf[b+2:]
        except Exception as e:
            print(f"[Stream] Error: {e} — reconnecting in 2s")
            time.sleep(2)


# ── Draw overlay on OpenCV frame ──────────────────────────────
def draw_overlay(frame, name: str, confidence: float, busy: bool):
    H, W = frame.shape[:2]

    # Top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (W, 46), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    cv2.putText(frame, "AWS Rekognition — Face Recognition",
                (10, 17), cv2.FONT_HERSHEY_DUPLEX, 0.55, (0, 255, 136), 1)
    cv2.putText(frame, "Q = quit",
                (10, 38), cv2.FONT_HERSHEY_DUPLEX, 0.4, (80, 80, 80), 1)

    if busy:
        cv2.putText(frame, "Querying AWS...",
                    (W - 195, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1)

    # Bottom result bar
    if name:
        if name in ("Unknown", "Error"):
            color = (0, 80, 255)
            label = "UNKNOWN"
        else:
            color = (0, 255, 136)
            label = name.upper()

        bot = frame.copy()
        cv2.rectangle(bot, (0, H - 70), (W, H), (10, 10, 10), -1)
        cv2.addWeighted(bot, 0.75, frame, 0.25, 0, frame)

        mark = "OK" if color == (0, 255, 136) else "??"
        cv2.putText(frame, f"[{mark}]  {label}",
                    (14, H - 38), cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2)
        if confidence > 0:
            cv2.putText(frame, f"{confidence:.1f}% similarity",
                        (14, H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
            bar_w = int((confidence / 100.0) * (W - 28))
            cv2.rectangle(frame, (14, H - 7), (14 + bar_w, H - 2), color, -1)

    return frame


# ── Main ──────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="ESP32-S3 Face Recognition")
    parser.add_argument("--esp", required=True,
                        help="ESP32 IP address e.g. 192.168.1.42")
    args = parser.parse_args()

    esp_ip = args.esp.strip()
    state.esp_ip = esp_ip

    stream_url = f"http://{esp_ip}:81/stream"

    print(f"\n{'='*52}")
    print(f"  Face Recognition Pipeline")
    print(f"{'='*52}")
    print(f"  ESP32  : {esp_ip}")
    print(f"  Stream : {stream_url}")
    print(f"  AWS    : {AWS_REGION} / {COLLECTION_ID}")
    print(f"{'='*52}\n")

    # Check collection
    try:
        rekognition.create_collection(CollectionId=COLLECTION_ID)
        print(f"[+] Collection '{COLLECTION_ID}' created.")
    except rekognition.exceptions.ResourceAlreadyExistsException:
        pass
    except Exception as e:
        print(f"[!] Collection error: {e}")

    resp = rekognition.describe_collection(CollectionId=COLLECTION_ID)
    face_count = resp["FaceCount"]
    print(f"[i] Enrolled faces: {face_count}")
    if face_count == 0:
        print("[!] WARNING: No faces enrolled!\n")
    else:
        print(f"[+] Ready — {face_count} face(s) in collection.\n")

    print("Press Q in the window to quit.\n")

    for jpg_bytes in mjpeg_frames(stream_url):
        now = time.time()

        # Decode for display
        arr   = np.frombuffer(jpg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            continue

        with state.lock:
            busy      = state.busy
            last_sent = state.last_sent
            name      = state.name
            conf      = state.confidence

        # Fire AWS if not busy and cooldown passed
        if not busy and (now - last_sent) >= CALL_COOLDOWN:
            with state.lock:
                state.busy      = True
                state.last_sent = now
            print(f"[>] Sending to AWS...")
            threading.Thread(
                target = aws_worker,
                args   = (jpg_bytes,),
                daemon = True,
            ).start()

        # Show live window
        display_frame = draw_overlay(frame.copy(), name, conf, busy)
        cv2.imshow("Face Recognition", display_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\nQuit.")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()