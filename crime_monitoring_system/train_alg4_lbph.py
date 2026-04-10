"""
Algorithm 4: LBPH Face Recognition Training
  - Detector: cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
  - Extract frames → detect faces → convert to Gray → label unique ID
    (Suspect = person_id with label=1, Law Enforcer = person_id with label=0)
  - Recognizer: cv2.face.LBPHFaceRecognizer_create()
  - Output: models/recognizer.yml  + models/face_labels.json
"""

import os
import cv2
import json
import logging
import numpy as np
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
HAAR_XML = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
RECOGNIZER_OUT = str(BASE_DIR / "models" / "recognizer.yml")
LABELS_OUT = str(BASE_DIR / "models" / "face_labels.json")
os.makedirs(str(BASE_DIR / "models"), exist_ok=True)


# ─────────────────────────────────────────────────────────
# Step 1 – Load Haar Cascade (Algorithm 4 exact spec)
# ─────────────────────────────────────────────────────────
def load_face_detector():
    """
    Load cv2.CascadeClassifier with haarcascade_frontalface_default.xml
    as specified in Algorithm 4.
    """
    if not os.path.exists(HAAR_XML):
        raise FileNotFoundError(
            f"Haar cascade XML not found at {HAAR_XML}. "
            "Ensure opencv-contrib-python is installed."
        )
    cascade = cv2.CascadeClassifier(HAAR_XML)
    if cascade.empty():
        raise RuntimeError("Failed to load Haar cascade classifier.")
    logger.info(f"Haar cascade loaded from {HAAR_XML}")
    return cascade


# ─────────────────────────────────────────────────────────
# Step 2 – Detect face region in a frame (Algorithm 4)
# ─────────────────────────────────────────────────────────
def detect_face_roi(frame_bgr: np.ndarray, cascade: cv2.CascadeClassifier):
    """
    Algorithm 4 steps:
      1. Convert to Gray()
      2. Run CascadeClassifier detectMultiScale
    Returns list of (gray_face_roi, (x,y,w,h)) tuples.
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=8,
        minSize=(60, 60),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    rois = []
    if len(faces) == 0:
        return rois
    for (x, y, w, h) in faces:
        roi_gray = gray[y: y + h, x: x + w]
        roi_gray = cv2.resize(roi_gray, (100, 100))
        rois.append((roi_gray, (x, y, w, h)))
    return rois


# ─────────────────────────────────────────────────────────
# Step 3 – Collect training samples from dataset dir
# ─────────────────────────────────────────────────────────
def collect_face_samples(data_dir: str, cascade: cv2.CascadeClassifier):
    """
    Traverse data_dir/{person_id}/*.jpg
    Read label.txt in each person folder: 1=Suspect, 0=Law Enforcer.
    Returns:
      faces: list of gray ROI arrays
      lbph_ids: list of LBPH integer IDs  (unique per person)
      label_map: dict {lbph_id: {'name': str, 'flag': int (0/1)}}
    """
    faces, lbph_ids = [], []
    label_map = {}   # lbph_id → {'name': str, 'flag': 1|0}

    person_dirs = sorted([d for d in Path(data_dir).iterdir() if d.is_dir()])
    if not person_dirs:
        return faces, lbph_ids, label_map

    for person_dir in person_dirs:
        try:
            person_id_str = person_dir.name
            person_id = int(person_id_str)
        except ValueError:
            continue

        # Read label (Suspect=1, Law=0)
        label_file = person_dir / "label.txt"
        flag = 1  # default to Suspect
        if label_file.exists():
            with open(label_file) as lf:
                flag = int(lf.read().strip())

        role = "Suspect" if flag == 1 else "Law"
        lbph_id = person_id   # unique integer ID per person

        label_map[lbph_id] = {
            "name": f"{role}_{person_id:03d}",
            "flag": flag,
        }

        # Collect face images for this person (support jpg, png, pgm, bmp)
        img_files = (
            list(person_dir.glob("*.jpg")) +
            list(person_dir.glob("*.png")) +
            list(person_dir.glob("*.pgm")) +
            list(person_dir.glob("*.bmp"))
        )
        person_count = 0
        for img_file in img_files:
            img = cv2.imread(str(img_file), cv2.IMREAD_UNCHANGED)
            if img is None:
                continue

            # Ensure we have a BGR version for Haar cascade
            if len(img.shape) == 2:
                # Already grayscale (e.g. .pgm from ORL dataset)
                gray_full = img
                img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            else:
                img_bgr = img
                gray_full = None

            rois = detect_face_roi(img_bgr, cascade)
            if rois:
                for roi_gray, _ in rois:
                    faces.append(roi_gray)
                    lbph_ids.append(lbph_id)
                    person_count += 1
            else:
                # Fallback: use entire image as face ROI
                # (common for pre-cropped datasets like ORL/AT&T)
                if gray_full is None:
                    gray_full = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
                gray_resized = cv2.resize(gray_full, (100, 100))
                faces.append(gray_resized)
                lbph_ids.append(lbph_id)
                person_count += 1

        logger.debug(f"Person {person_id} ({role}): {person_count} samples")

    logger.info(
        f"Collected {len(faces)} face samples for {len(label_map)} identities"
    )
    return faces, lbph_ids, label_map


# ─────────────────────────────────────────────────────────
# Step 4 – Train LBPH recognizer  (Algorithm 4 exact spec)
# ─────────────────────────────────────────────────────────
def train_lbph(faces: list, lbph_ids: list):
    """
    cv2.face.LBPHFaceRecognizer_create() → train → return recognizer.
    """
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(lbph_ids, dtype=np.int32))
    logger.info("LBPH recognizer training complete")
    return recognizer


# ─────────────────────────────────────────────────────────
# Step 5 – Full training pipeline
# ─────────────────────────────────────────────────────────
def train_face_recognizer():
    """End-to-end Algorithm 4 training pipeline."""
    # Ensure dummy face data exists
    face_data_dir = BASE_DIR / "datasets" / "faces"
    if not any(face_data_dir.iterdir()) if face_data_dir.exists() else True:
        logger.info("Generating synthetic face data…")
        from train_alg1_preproc import generate_dummy_face_data
        generate_dummy_face_data(str(face_data_dir), n_faces=200)
    else:
        logger.info(f"Face data directory ready: {face_data_dir}")

    cascade = load_face_detector()
    faces, lbph_ids, label_map = collect_face_samples(str(face_data_dir), cascade)

    if not faces:
        logger.error("No face samples collected – cannot train.")
        return None, {}

    recognizer = train_lbph(faces, lbph_ids)

    # Save recognizer (Algorithm 4: save recognizer.yml)
    recognizer.save(RECOGNIZER_OUT)
    logger.info(f"Recognizer saved → {RECOGNIZER_OUT}")

    # Save label map as JSON for runtime lookup
    label_map_serializable = {str(k): v for k, v in label_map.items()}
    with open(LABELS_OUT, "w") as f:
        json.dump(label_map_serializable, f, indent=2)
    logger.info(f"Label map saved → {LABELS_OUT}")

    return recognizer, label_map


# ─────────────────────────────────────────────────────────
# Step 6 – Inference helpers (used by core_inference.py)
# ─────────────────────────────────────────────────────────
def load_face_recognizer():
    """Load trained LBPH recognizer and label map for runtime use."""
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    if not os.path.exists(RECOGNIZER_OUT):
        logger.warning(f"{RECOGNIZER_OUT} not found – recognizer not trained yet.")
        return None, {}

    recognizer.read(RECOGNIZER_OUT)
    label_map = {}
    if os.path.exists(LABELS_OUT):
        with open(LABELS_OUT) as f:
            raw = json.load(f)
            label_map = {int(k): v for k, v in raw.items()}

    logger.info(f"Loaded LBPH recognizer ({len(label_map)} identities)")
    return recognizer, label_map


def recognize_faces_in_frame(
    frame_bgr: np.ndarray,
    cascade: cv2.CascadeClassifier,
    recognizer,
    label_map: dict,
    conf_threshold: float = 80.0,   # LBPH distance – lower = more confident
):
    """
    Detect and recognise all faces in frame_bgr.
    Returns list of dicts:
      {'bbox': (x,y,w,h), 'lbph_id': int, 'name': str, 'flag': int,
       'confidence': float}
    flag: 1=Suspect, 0=Law Enforcer, -1=Unknown
    """
    results = []
    if cascade is None:
        return results

    rois = detect_face_roi(frame_bgr, cascade)
    for roi_gray, (x, y, w, h) in rois:
        if recognizer is not None and label_map:
            lbph_id, dist = recognizer.predict(roi_gray)
            if dist < conf_threshold:
                info = label_map.get(lbph_id, {"name": "Unknown", "flag": -1})
            else:
                info = {"name": "Unknown", "flag": -1}
                lbph_id = -1
        else:
            info = {"name": "Unknown", "flag": -1}
            lbph_id = -1
            dist = 999.0

        results.append({
            "bbox": (x, y, w, h),
            "lbph_id": lbph_id,
            "name": info.get("name", "Unknown"),
            "flag": info.get("flag", -1),   # 1=Suspect, 0=Law, -1=Unknown
            "confidence": float(dist),
        })

    return results


# ─────────────────────────────────────────────────────────
# CLI Entry
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Algorithm 4: Train LBPH Face Recognizer"
    )
    parser.add_argument("--generate-data", action="store_true",
                        help="Generate synthetic face data before training")
    args = parser.parse_args()

    if args.generate_data:
        from train_alg1_preproc import generate_dummy_face_data
        generate_dummy_face_data(
            str(BASE_DIR / "datasets" / "faces"), n_faces=200
        )

    recognizer, label_map = train_face_recognizer()
    if recognizer:
        logger.info("=== LBPH face recognizer training COMPLETE ===")
        logger.info(f"Known identities: {len(label_map)}")
        suspects = sum(1 for v in label_map.values() if v["flag"] == 1)
        law = sum(1 for v in label_map.values() if v["flag"] == 0)
        logger.info(f"  Suspects: {suspects}  |  Law Enforcers: {law}")
