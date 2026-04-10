"""
AWS Rekognition — Live Webcam Test
Press SPACE to capture and identify face instantly.

Setup:
    pip install boto3 opencv-python

Usage:
    python aws_webcam_test.py
"""

import cv2
import boto3
import numpy as np
import time

# ─── CONFIGURE THESE ────────────────────────────────────────────
AWS_ACCESS_KEY    = os.getenv("AWS_ACCESS_KEY")
AWS_SECRET_KEY    = os.getenv("AWS_SECRET_KEY")
AWS_REGION        = os.getenv("AWS_REGION") # Mumbai — closest to India
COLLECTION_ID     = "side_face_collection" # We'll create this
CONFIDENCE_THRESHOLD = 70.0               # Minimum % to accept as known
# ────────────────────────────────────────────────────────────────

# Connect to AWS Rekognition
rekognition = boto3.client(
    "rekognition",
    aws_access_key_id     = AWS_ACCESS_KEY,
    aws_secret_access_key = AWS_SECRET_KEY,
    region_name           = AWS_REGION
)

def create_collection():
    """Create face collection if it doesn't exist."""
    try:
        rekognition.create_collection(CollectionId=COLLECTION_ID)
        print(f"✅ Collection '{COLLECTION_ID}' created.")
    except rekognition.exceptions.ResourceAlreadyExistsException:
        print(f"ℹ️  Collection '{COLLECTION_ID}' already exists.")
    except Exception as e:
        print(f"❌ Collection error: {e}")

def identify_face(frame):
    """
    Send frame to AWS Rekognition and identify face.
    Returns (name, confidence) or ("Unknown", 0)
    """
    _, buf     = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    img_bytes  = buf.tobytes()

    try:
        response = rekognition.search_faces_by_image(
            CollectionId       = COLLECTION_ID,
            Image              = {"Bytes": img_bytes},
            MaxFaces           = 1,
            FaceMatchThreshold = CONFIDENCE_THRESHOLD
        )

        matches = response.get("FaceMatches", [])
        if not matches:
            return "Unknown", 0.0

        best       = matches[0]
        name       = best["Face"]["ExternalImageId"].split("_")[0]  # "danush_001" → "danush"
        confidence = best["Similarity"]
        return name, confidence

    except rekognition.exceptions.InvalidParameterException:
        return "No face detected", 0.0
    except Exception as e:
        return f"Error: {str(e)[:50]}", 0.0

def draw_overlay(frame, state, name, confidence):
    H, W = frame.shape[:2]

    # Top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (W, 55), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    cv2.putText(frame, "AWS Rekognition — Live Test", (10, 20),
                cv2.FONT_HERSHEY_DUPLEX, 0.6, (200, 200, 200), 1)
    cv2.putText(frame, "SPACE = capture & identify  |  Q = quit", (10, 44),
                cv2.FONT_HERSHEY_DUPLEX, 0.48, (120, 120, 120), 1)

    if state == "processing":
        cv2.putText(frame, "⏳ Sending to AWS...", (10, H - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)

    elif state == "result":
        # Result box
        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (0, H - 80), (W, H), (10, 10, 10), -1)
        cv2.addWeighted(overlay2, 0.75, frame, 0.25, 0, frame)

        if name == "Unknown" or name == "No face detected":
            color       = (0, 100, 255)
            result_text = f"❓  {name.upper()}"
        elif "Error" in name:
            color       = (0, 0, 255)
            result_text = f"❌  {name}"
        else:
            color       = (0, 255, 120)
            result_text = f"✅  {name.upper()}"

        cv2.putText(frame, result_text, (15, H - 45),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2)

        if confidence > 0:
            conf_text = f"{confidence:.1f}% confidence"
            cv2.putText(frame, conf_text, (15, H - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)

            # Confidence bar
            bar_w = int((confidence / 100) * (W - 30))
            cv2.rectangle(frame, (15, H - 10), (15 + bar_w, H - 4), color, -1)

    return frame

def run():
    print("\n" + "="*50)
    print("  AWS Rekognition — Webcam Test")
    print("="*50)

    create_collection()

    # Check if collection has any faces
    response = rekognition.describe_collection(CollectionId=COLLECTION_ID)
    face_count = response["FaceCount"]
    print(f"\n📊 Faces enrolled in collection: {face_count}")

    if face_count == 0:
        print("⚠️  No faces enrolled yet!")
        print("   Run aws_enroll.py first to add people to the collection.")
        print("   Continuing anyway so you can test the connection...\n")
    else:
        print("✅ Collection ready!\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot open webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    state        = "idle"
    name         = ""
    confidence   = 0.0
    frozen_frame = None
    result_time  = 0
    RESULT_HOLD  = 5.0

    print("📷 Webcam open! Press SPACE to test.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        now = time.time()

        # Auto reset after holding result
        if state == "result" and now - result_time > RESULT_HOLD:
            state        = "idle"
            frozen_frame = None

        display = frozen_frame.copy() if frozen_frame is not None and state in ["processing", "result"] else frame.copy()
        display = draw_overlay(display, state, name, confidence)
        cv2.imshow("AWS Rekognition — Webcam Test", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord(' ') and state == "idle":
            frozen_frame = frame.copy()
            state        = "processing"

            # Show processing immediately
            tmp = draw_overlay(frozen_frame.copy(), "processing", "", 0)
            cv2.imshow("AWS Rekognition — Webcam Test", tmp)
            cv2.waitKey(1)

            print("📸 Captured — sending to AWS Rekognition...")
            name, confidence = identify_face(frozen_frame)

            if "Error" not in name:
                if name == "Unknown" or name == "No face detected":
                    print(f"   ❓ Result: {name}")
                else:
                    print(f"   ✅ Result: {name.upper()} ({confidence:.1f}%)")
            else:
                print(f"   ❌ {name}")

            state       = "result"
            result_time = time.time()

        elif key == ord('q'):
            print("\n👋 Quit.")
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run()
