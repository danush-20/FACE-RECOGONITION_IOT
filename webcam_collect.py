"""
PHASE 1 — Live Webcam Data Collector
Captures side-profile frames directly from your laptop webcam.
No video file needed.

Usage:
    python phase1_webcam_collect.py --person john

Controls (shown in window):
    SPACE  → manually save current frame
    Q      → quit and finish session

Requirements:
    pip install opencv-python numpy
"""

import cv2
import os
import time
import argparse
import numpy as np
from datetime import datetime

# ─── CONFIG ─────────────────────────────────────────────────────
OUTPUT_DIR          = "./dataset"
SHARPNESS_THRESHOLD = 20.0    # Lowered — laptop webcams are softer lenses
AUTO_SAVE_INTERVAL  = 0.5     # Auto-save at most once every N seconds
MIN_FACE_SIZE       = (50, 50) # Smaller minimum — webcam resolution varies
TARGET_FRAMES       = 80      # Stop auto-saving after this many frames
# ────────────────────────────────────────────────────────────────

CASCADE_PROFILE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")
CASCADE_FRONTAL = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def laplacian_sharpness(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def detect_any_face(frame):
    """Returns list of (x,y,w,h,type) — checks profile + frontal + flipped profile."""
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray  = cv2.equalizeHist(gray)
    found = []

    # Left profile
    for (x, y, w, h) in CASCADE_PROFILE.detectMultiScale(gray, 1.1, 5, minSize=MIN_FACE_SIZE):
        found.append((x, y, w, h, "profile_L"))

    # Right profile (flip, detect, mirror back)
    flipped = cv2.flip(gray, 1)
    W = frame.shape[1]
    for (x, y, w, h) in CASCADE_PROFILE.detectMultiScale(flipped, 1.1, 5, minSize=MIN_FACE_SIZE):
        found.append((W - x - w, y, w, h, "profile_R"))

    # Frontal
    for (x, y, w, h) in CASCADE_FRONTAL.detectMultiScale(gray, 1.1, 5, minSize=MIN_FACE_SIZE):
        found.append((x, y, w, h, "frontal"))

    return found

def draw_ui(frame, person_name, saved_count, sharpness, faces, status_msg, phase):
    """Draw overlay UI on the preview frame."""
    H, W = frame.shape[:2]
    overlay = frame.copy()

    # Semi-transparent top bar
    cv2.rectangle(overlay, (0, 0), (W, 60), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Person name + count
    cv2.putText(frame, f"Person: {person_name}", (10, 22),
                cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 1)
    cv2.putText(frame, f"Saved: {saved_count}/{TARGET_FRAMES}", (10, 48),
                cv2.FONT_HERSHEY_DUPLEX, 0.65, (100, 255, 100), 1)

    # Sharpness meter
    sharp_color = (0, 255, 100) if sharpness >= SHARPNESS_THRESHOLD else (0, 100, 255)
    cv2.putText(frame, f"Sharpness: {sharpness:.0f}", (W - 210, 22),
                cv2.FONT_HERSHEY_DUPLEX, 0.6, sharp_color, 1)

    # Phase instruction
    instructions = {
        "center":    "LOOK STRAIGHT  →  turn slowly LEFT",
        "left":      "Hold LEFT profile  →  now turn RIGHT",
        "right":     "Hold RIGHT profile  →  back to CENTER",
        "done":      f"✓ Target reached! Press Q to finish or keep going."
    }
    inst = instructions.get(phase, "Turn your head slowly left and right")
    cv2.putText(frame, inst, (10, H - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 220, 50), 1)
    cv2.putText(frame, "SPACE=save manually  |  Q=quit", (10, H - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)

    # Status flash
    if status_msg:
        cv2.putText(frame, status_msg, (W//2 - 100, H//2),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 255, 180), 2)

    # Draw face boxes
    for (x, y, w, h, ftype) in faces:
        color = (0, 255, 100) if "profile" in ftype else (0, 200, 255)
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, ftype, (x, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    return frame

def collect(person_name):
    person_dir = os.path.join(OUTPUT_DIR, person_name)
    os.makedirs(person_dir, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam.")
        return

    # Set webcam resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print(f"\n{'='*55}")
    print(f"  DATA COLLECTOR — Person: {person_name}")
    print(f"  Target: {TARGET_FRAMES} frames → saved to {person_dir}")
    print(f"{'='*55}")
    print("  Instructions:")
    print("  1. Sit with good lighting on your face")
    print("  2. Position yourself so your SIDE PROFILE is visible")
    print("  3. Slowly turn head: LEFT → CENTER → RIGHT → repeat")
    print("  4. Script auto-saves sharp frames — just move naturally")
    print("  5. Press Q when done\n")

    saved_count    = 0
    last_save_time = 0
    status_msg     = ""
    status_until   = 0
    phase          = "center"
    phase_times    = {"center": 0, "left": 5, "right": 10}

    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        elapsed = time.time() - start_time

        # Update phase guidance
        if saved_count >= TARGET_FRAMES:
            phase = "done"
        elif elapsed < 5:
            phase = "center"
        elif elapsed < 12:
            phase = "left"
        else:
            phase = "right"

        # Detect faces
        faces     = detect_any_face(frame)
        sharpness = laplacian_sharpness(frame)
        now       = time.time()

        # ── Auto-save logic ──────────────────────────────────────
        # Save when sharp enough + interval passed — face detection is a bonus
        # Laptop webcams often miss side profiles, so we don't gate on it
        auto_saved = False
        if (sharpness >= SHARPNESS_THRESHOLD
                and now - last_save_time >= AUTO_SAVE_INTERVAL
                and saved_count < TARGET_FRAMES):

            fname = f"{person_name}_{saved_count:04d}.jpg"
            fpath = os.path.join(person_dir, fname)
            cv2.imwrite(fpath, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved_count   += 1
            last_save_time = now
            status_msg     = f"AUTO SAVED ({saved_count})"
            status_until   = now + 0.5
            auto_saved     = True
            face_note      = f"faces={len(faces)}" if faces else "no-detection(ok)"
            print(f"  ✓ Auto-saved: {fname}  [sharp={sharpness:.0f}]  {face_note}")

        # Clear status message after timeout
        if now > status_until:
            status_msg = ""

        # ── Draw UI ──────────────────────────────────────────────
        display = draw_ui(frame.copy(), person_name, saved_count,
                          sharpness, faces, status_msg, phase)
        cv2.imshow(f"Data Collector — {person_name}", display)

        key = cv2.waitKey(1) & 0xFF

        # SPACE = manual save
        if key == ord(' '):
            fname = f"{person_name}_manual_{saved_count:04d}.jpg"
            fpath = os.path.join(person_dir, fname)
            cv2.imwrite(fpath, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved_count   += 1
            status_msg     = f"MANUALLY SAVED ({saved_count})"
            status_until   = now + 0.8
            print(f"  ✓ Manual save: {fname}")

        # Q = quit
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    print(f"\n{'='*55}")
    print(f"  Session complete for: {person_name}")
    print(f"  Total frames saved:   {saved_count}")
    print(f"  Saved to:             {person_dir}")
    print(f"{'='*55}")

    if saved_count < 30:
        print(f"\n⚠️  Only {saved_count} frames — aim for 50+ for better Azure accuracy.")
        print("   Run the script again to add more frames for this person.")
    elif saved_count < 50:
        print(f"\n⚠️  {saved_count} frames is borderline. 80+ is ideal.")
        print("   Consider running again for more variety.")
    else:
        print(f"\n✅ Great! {saved_count} frames ready for Phase 2 (Azure enrollment).")

    print(f"\n▶  Next: Run for another person, or move to Phase 2:")
    print(f"   python phase2_enroll_azure.py --dataset ./dataset\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live webcam face data collector")
    parser.add_argument("--person", required=True, help="Person's name (no spaces, e.g. john)")
    args = parser.parse_args()
    collect(args.person.lower().strip())