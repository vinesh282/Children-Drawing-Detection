"""
src/preprocessing.py - Step 2: Data ingestion & preprocessing.
Loads images from data/raw/{mood}/, preprocesses (128x128, denoise, CLAHE),
saves to data/processed/.
"""

import os
import cv2
import numpy as np


def preprocess_image(img):
    """Resize to 128x128, denoise, apply CLAHE on the L channel."""
    img = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
    img = cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return img


def ingest_images(raw_dir, db):
    """Walk data/raw/{mood}/ and insert new images into the images table."""
    moods = ["happy", "angry", "fearful", "sad"]
    added = 0
    for mood in moods:
        mood_dir = os.path.join(raw_dir, mood)
        if not os.path.isdir(mood_dir):
            print(f"  [SKIP] {mood_dir} not found")
            continue
        for fname in sorted(os.listdir(mood_dir)):
            ext = fname.lower().rsplit(".", 1)[-1] if "." in fname else ""
            if ext not in ("jpg", "jpeg", "png", "bmp"):
                continue
            fpath = os.path.join(mood_dir, fname)
            if db.get_image_by_filename(fname):
                continue
            img = cv2.imread(fpath)
            if img is None:
                print(f"  [WARN] Cannot read {fpath}")
                continue
            h, w = img.shape[:2]
            fsize = os.path.getsize(fpath)
            db.add_image(fname, fpath, w, h, fsize, original_mood=mood)
            added += 1
    print(f"  Ingested {added} new images (total in DB: {db.get_image_count()})")
    return added


def preprocess_all(db, processed_dir):
    """Preprocess all un-processed images and save to processed_dir."""
    os.makedirs(processed_dir, exist_ok=True)
    rows = db.get_unprocessed_images()
    count = 0
    for row in rows:
        img = cv2.imread(row["filepath"])
        if img is None:
            print(f"  [WARN] Cannot read {row['filepath']}")
            continue
        proc = preprocess_image(img)
        out_path = os.path.join(processed_dir, row["filename"])
        cv2.imwrite(out_path, proc)
        db.mark_processed(row["image_id"])
        count += 1
    print(f"  Preprocessed {count} images -> {processed_dir}")
    return count
