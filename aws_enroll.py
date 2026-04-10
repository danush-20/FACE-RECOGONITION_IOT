"""
AWS Rekognition — Enroll Faces from Dataset
Indexes all images from dataset folder into AWS Rekognition collection.

Usage:
    python aws_enroll.py --dataset ./dataset

Requirements:
    pip install boto3
"""

import boto3
import os
import argparse
import time
from dotenv import load_dotenv
import os

load_dotenv()

# ─── CONFIGURE THESE ────────────────────────────────────────────
AWS_ACCESS_KEY = os.getenv("AWS_ACCESS_KEY")
AWS_SECRET_KEY = os.getenv("AWS_SECRET_KEY")
AWS_REGION     = os.getenv("AWS_REGION")
COLLECTION_ID  = "side_face_collection"
# ────────────────────────────────────────────────────────────────

rekognition = boto3.client(
    "rekognition",
    aws_access_key_id     = AWS_ACCESS_KEY,
    aws_secret_access_key = AWS_SECRET_KEY,
    region_name           = AWS_REGION
)

def create_collection():
    try:
        rekognition.create_collection(CollectionId=COLLECTION_ID)
        print(f"✅ Collection '{COLLECTION_ID}' created.")
    except rekognition.exceptions.ResourceAlreadyExistsException:
        print(f"ℹ️  Collection '{COLLECTION_ID}' already exists.")

def enroll(dataset_dir):
    print("\n" + "="*50)
    print("  AWS Rekognition — Face Enrollment")
    print("="*50)

    create_collection()

    person_dirs = [
        d for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d))
    ]

    if not person_dirs:
        print(f"❌ No person folders found in {dataset_dir}")
        return

    print(f"\nFound {len(person_dirs)} person(s): {', '.join(person_dirs)}\n")

    total_success = 0
    total_fail    = 0

    for person_name in person_dirs:
        person_folder = os.path.join(dataset_dir, person_name)
        images = [
            f for f in os.listdir(person_folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        print(f"👤 Enrolling: {person_name} ({len(images)} images)")
        success = 0
        fail    = 0

        for i, img_file in enumerate(images):
            img_path = os.path.join(person_folder, img_file)

            with open(img_path, "rb") as f:
                img_bytes = f.read()

            try:
                rekognition.index_faces(
                    CollectionId        = COLLECTION_ID,
                    Image               = {"Bytes": img_bytes},
                    ExternalImageId     = f"{person_name}_{i:04d}",  # "danush_0001"
                    DetectionAttributes = [],
                    QualityFilter       = "AUTO"   # AWS auto-skips bad quality faces
                )
                success += 1
                if success % 10 == 0:
                    print(f"   ... {success} enrolled")
                time.sleep(0.05)  # Avoid rate limiting

            except rekognition.exceptions.InvalidParameterException:
                fail += 1  # No face detected in image — skip silently
            except Exception as e:
                fail += 1
                print(f"   ❌ {img_file}: {str(e)[:60]}")

        total_success += success
        total_fail    += fail
        print(f"   ✅ {success} enrolled | ❌ {fail} skipped (no face detected)\n")

    print("="*50)
    print(f"  Total enrolled: {total_success}")
    print(f"  Total skipped:  {total_fail}")
    print("="*50)
    print("\n✅ Enrollment complete! Run aws_webcam_test.py to test.\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="./dataset", help="Path to dataset folder")
    args = parser.parse_args()
    enroll(args.dataset)
