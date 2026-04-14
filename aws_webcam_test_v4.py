"""
Face Recognition Pipeline — Multi-Face
ESP32-S3 MJPEG → AWS Rekognition (up to 2 faces) → ESP32 OLED

Setup:
    pip install boto3 opencv-python requests numpy python-dotenv

Usage:
    python aws_webcam_test_v4.py --esp <ESP32_IP>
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
CONFIDENCE_THRESHOLD = 70.0
CALL_COOLDOWN        = 2.0
MAX_FACES            = 2
FACE_PADDING         = 0.20   # 20% padding around each face crop
PIR_POLL_INTERVAL    = 0.5    # seconds between PIR polls
FORCE_MOTION = True   # set True to always process regardless of PIR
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
        self.results    = []    # list of (name, conf) tuples
        self.busy       = False
        self.last_sent  = 0.0
        self.esp_ip     = ""
        self.motion     = False
        self.pir_ts     = 0.0

state = State()


# ── PIR poller — background thread ───────────────────────────
def pir_poller():
    while True:
        if FORCE_MOTION:
            with state.lock:
                state.motion = True
        else:
            esp_ip = state.esp_ip
            if esp_ip:
                try:
                    r = requests.get(f"http://{esp_ip}/pir", timeout=1.5)
                    if r.status_code == 200:
                        with state.lock:
                            state.motion = r.json().get("motion", False)
                except Exception:
                    pass
        time.sleep(PIR_POLL_INTERVAL)


# ── Crop face from frame with padding ────────────────────────
def crop_face(frame, box):
    H, W = frame.shape[:2]
    pad_w = box["Width"]  * FACE_PADDING
    pad_h = box["Height"] * FACE_PADDING
    left   = int((box["Left"]   - pad_w) * W)
    top    = int((box["Top"]    - pad_h) * H)
    right  = int((box["Left"]   + box["Width"]  + pad_w) * W)
    bottom = int((box["Top"]    + box["Height"] + pad_h) * H)
    left, top     = max(0, left),  max(0, top)
    right, bottom = min(W, right), min(H, bottom)
    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        return None
    _, jpg = cv2.imencode(".jpg", crop)
    return jpg.tobytes()


# ── Search one face crop ──────────────────────────────────────
def search_face(crop_jpg):
    """Returns (name, confidence) or ("Unknown", 0.0)"""
    try:
        response = rekognition.search_faces_by_image(
            CollectionId       = COLLECTION_ID,
            Image              = {"Bytes": crop_jpg},
            MaxFaces           = 1,
            FaceMatchThreshold = CONFIDENCE_THRESHOLD,
        )
        matches = response.get("FaceMatches", [])
        if matches:
            best = matches[0]
            name = best["Face"]["ExternalImageId"].split("_")[0]
            conf = best["Similarity"]
            return name, conf
    except rekognition.exceptions.InvalidParameterException:
        pass
    except Exception as e:
        print(f"[AWS Error] {e}")
    return "Unknown", 0.0


# ── AWS worker ────────────────────────────────────────────────
def aws_worker(frame_jpg: bytes):
    results = []

    try:
        # Step 1 — detect all face bounding boxes in frame
        arr   = np.frombuffer(frame_jpg, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)

        detect_resp = rekognition.detect_faces(
            Image      = {"Bytes": frame_jpg},
            Attributes = ["DEFAULT"]
        )
        face_details = detect_resp.get("FaceDetails", [])

        if not face_details:
            print("  [?] No faces detected in frame")
            results = []
        else:
            # Step 2 — search each face in parallel
            face_details = face_details[:MAX_FACES]  # cap at 2
            threads  = []
            outcomes = [None] * len(face_details)

            def search_worker(idx, crop_jpg):
                outcomes[idx] = search_face(crop_jpg)

            for i, fd in enumerate(face_details):
                box      = fd["BoundingBox"]
                crop_jpg = crop_face(frame, box)
                if crop_jpg is None:
                    outcomes[i] = ("Unknown", 0.0)
                    continue
                t = threading.Thread(target=search_worker, args=(i, crop_jpg), daemon=True)
                threads.append(t)
                t.start()

            for t in threads:
                t.join(timeout=5.0)

            results = [o for o in outcomes if o is not None]

            # Print results
            for name, conf in results:
                if conf > 0:
                    print(f"  [+] {name.upper()}  ({conf:.1f}%)")
                else:
                    print(f"  [?] Unknown")

    except Exception as e:
        print(f"[AWS Error] {e}")
        results = []

    with state.lock:
        state.results = results
        state.busy    = False

    # POST results back to ESP32
    esp_ip = state.esp_ip
    if esp_ip and results:
        try:
            name1 = results[0][0] if len(results) > 0 else ""
            conf1 = results[0][1] if len(results) > 0 else 0.0
            name2 = results[1][0] if len(results) > 1 else ""
            conf2 = results[1][1] if len(results) > 1 else 0.0

            payload = (
                f"name1={quote_plus(name1)}&conf1={conf1:.1f}"
                f"&name2={quote_plus(name2)}&conf2={conf2:.1f}"
            )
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
    while True:
        try:
            print(f"[Stream] Connecting to {url}")
            r   = requests.get(url, stream=True, timeout=10)
            buf = bytes()
            for chunk in r.iter_content(chunk_size=4096):
                buf += chunk
                a = buf.find(b'\xff\xd8')
                b = buf.find(b'\xff\xd9')
                if a != -1 and b != -1 and b > a:
                    yield buf[a:b+2]
                    buf = buf[b+2:]
        except Exception as e:
            print(f"[Stream] Error: {e} — reconnecting in 2s")
            time.sleep(2)


# ── Draw overlay ──────────────────────────────────────────────
def draw_overlay(frame, results, busy, motion):
    H, W = frame.shape[:2]

    # Top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (W, 46), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    cv2.putText(frame, "Face Recognition",
                (10, 17), cv2.FONT_HERSHEY_DUPLEX, 0.55, (0, 255, 136), 1)
    cv2.putText(frame, "Q = quit",
                (10, 38), cv2.FONT_HERSHEY_DUPLEX, 0.4, (80, 80, 80), 1)

    # PIR indicator
    pir_color = (0, 255, 100) if motion else (60, 60, 60)
    cv2.putText(frame, "PIR: ON" if motion else "PIR: idle",
                (W - 130, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, pir_color, 1)

    if busy:
        cv2.putText(frame, "Querying AWS...",
                    (W - 195, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1)

    # Bottom result bar
    if results:
        bot = frame.copy()
        cv2.rectangle(bot, (0, H - 80), (W, H), (10, 10, 10), -1)
        cv2.addWeighted(bot, 0.75, frame, 0.25, 0, frame)

        if len(results) == 1:
            # Single person
            name, conf = results[0]
            color = (0, 255, 136) if name not in ("Unknown", "Error") else (0, 80, 255)
            cv2.putText(frame, name.upper(),
                        (14, H - 48), cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2)
            if conf > 0:
                cv2.putText(frame, f"{conf:.1f}% similarity",
                            (14, H - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
                bar_w = int((conf / 100.0) * (W - 28))
                cv2.rectangle(frame, (14, H - 14), (14 + bar_w, H - 6), color, -1)

        else:
            # Two people — side by side
            half = W // 2
            for i, (name, conf) in enumerate(results[:2]):
                color  = (0, 255, 136) if name not in ("Unknown", "Error") else (0, 80, 255)
                x_base = 14 if i == 0 else half + 14
                cv2.putText(frame, name.upper(),
                            (x_base, H - 48), cv2.FONT_HERSHEY_DUPLEX, 0.75, color, 2)
                if conf > 0:
                    cv2.putText(frame, f"{conf:.1f}%",
                                (x_base, H - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                    bar_w = int((conf / 100.0) * (half - 28))
                    cv2.rectangle(frame, (x_base, H - 16),
                                  (x_base + bar_w, H - 8), color, -1)
            # Divider
            cv2.line(frame, (half, H - 80), (half, H), (80, 80, 80), 1)

    return frame


# ── Main ──────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--esp", required=True, help="ESP32 IP e.g. 192.168.1.42")
    args = parser.parse_args()

    esp_ip = args.esp.strip()
    state.esp_ip = esp_ip
    stream_url   = f"http://{esp_ip}:81/stream"

    print(f"\n{'='*52}")
    print(f"  Face Recognition Pipeline  (Multi-Face + PIR)")
    print(f"{'='*52}")
    print(f"  ESP32  : {esp_ip}")
    print(f"  Stream : {stream_url}")
    print(f"  AWS    : {AWS_REGION} / {COLLECTION_ID}")
    print(f"{'='*52}\n")

    # Collection check
    try:
        rekognition.create_collection(CollectionId=COLLECTION_ID)
        print(f"[+] Collection '{COLLECTION_ID}' created.")
    except rekognition.exceptions.ResourceAlreadyExistsException:
        pass
    except Exception as e:
        print(f"[!] Collection error: {e}")

    resp       = rekognition.describe_collection(CollectionId=COLLECTION_ID)
    face_count = resp["FaceCount"]
    if face_count == 0:
        print("[!] WARNING: No faces enrolled!\n")
    else:
        print(f"[+] Ready — {face_count} face(s) in collection.\n")

    # Start PIR poller thread
    threading.Thread(target=pir_poller, daemon=True).start()

    print("Press Q in the window to quit.\n")

    for jpg_bytes in mjpeg_frames(stream_url):
        now = time.time()

        arr   = np.frombuffer(jpg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            continue

        with state.lock:
            busy      = state.busy
            last_sent = state.last_sent
            results   = list(state.results)
            motion    = state.motion

        # Fire AWS only when PIR active + cooldown passed + not busy
        if motion and not busy and (now - last_sent) >= CALL_COOLDOWN:
            with state.lock:
                state.busy      = True
                state.last_sent = now
            print(f"[>] Motion active — sending to AWS...")
            threading.Thread(
                target = aws_worker,
                args   = (jpg_bytes,),
                daemon = True,
            ).start()

        display_frame = draw_overlay(frame.copy(), results, busy, motion)
        cv2.imshow("Face Recognition", display_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\nQuit.")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()