"""
Algorithm 1: Preprocessing Pipeline
- Weapons images: rescale(416), rotate(±10°), hflip/vflip
- Violence videos: extract frames(every 5th), rescale(128x128),
  random brightness(0.8-1.2), rotate(±15°), flip
- Low-light handling: CLAHE enhancement
- Synthetic dummy data generators for 1000+ weapon images, 500 violence clips
"""

import os
import cv2
import numpy as np
import random
from pathlib import Path
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────
# CLAHE Low-Light Enhancement
# ─────────────────────────────────────────────────────────
def apply_clahe(img_bgr: np.ndarray) -> np.ndarray:
    """Apply CLAHE to LAB L-channel for low-light compensation."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_ch)
    enhanced = cv2.merge([l_enhanced, a_ch, b_ch])
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


# ─────────────────────────────────────────────────────────
# WEAPON IMAGE PREPROCESSING  (Algorithm 1a)
# ─────────────────────────────────────────────────────────
def preprocess_weapon_image(img: np.ndarray, apply_low_light: bool = True) -> np.ndarray:
    """
    Exactly as specified:
      - rescale to 416×416
      - random rotate ±10°
      - random hflip / vflip
      - optional CLAHE for low-light
    """
    # Step 1 – CLAHE low-light enhancement
    if apply_low_light:
        img = apply_clahe(img)

    # Step 2 – Rescale to 416×416
    img = cv2.resize(img, (416, 416), interpolation=cv2.INTER_LINEAR)

    # Step 3 – Random rotation ±10°
    angle = random.uniform(-10, 10)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    # Step 4 – Random horizontal flip
    if random.random() > 0.5:
        img = cv2.flip(img, 1)  # hflip

    # Step 5 – Random vertical flip
    if random.random() > 0.5:
        img = cv2.flip(img, 0)  # vflip

    return img


def augment_weapon_images(src_dir: str, dst_dir: str, n_augments: int = 5) -> None:
    """Augment every image in src_dir and save to dst_dir."""
    os.makedirs(dst_dir, exist_ok=True)
    files = list(Path(src_dir).glob("*.jpg")) + list(Path(src_dir).glob("*.png"))
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            continue
        for i in range(n_augments):
            aug = preprocess_weapon_image(img, apply_low_light=True)
            stem = f.stem
            out_path = os.path.join(dst_dir, f"{stem}_aug{i}.jpg")
            cv2.imwrite(out_path, aug)
    logger.info(f"Weapon image augmentation complete → {dst_dir}")


# ─────────────────────────────────────────────────────────
# VIOLENCE VIDEO PREPROCESSING  (Algorithm 1b)
# ─────────────────────────────────────────────────────────
def extract_every_5th_frame(video_path: str) -> list:
    """Extract every 5th frame from a video file."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if idx % 5 == 0:
            frames.append(frame)
        idx += 1
    cap.release()
    return frames


def preprocess_violence_frame(frame: np.ndarray, apply_low_light: bool = True) -> np.ndarray:
    """
    Exactly as specified:
      - rescale to 128×128
      - random brightness factor (0.8 – 1.2)
      - random rotate ±15°
      - random flip
    """
    # Step 1 – CLAHE low-light
    if apply_low_light:
        frame = apply_clahe(frame)

    # Step 2 – Rescale to 128×128
    frame = cv2.resize(frame, (128, 128), interpolation=cv2.INTER_LINEAR)

    # Step 3 – Random brightness (0.8 – 1.2)
    brightness = random.uniform(0.8, 1.2)
    frame = np.clip(frame.astype(np.float32) * brightness, 0, 255).astype(np.uint8)

    # Step 4 – Random rotation ±15°
    angle = random.uniform(-15, 15)
    M = cv2.getRotationMatrix2D((64, 64), angle, 1.0)
    frame = cv2.warpAffine(frame, M, (128, 128), borderMode=cv2.BORDER_REFLECT)

    # Step 5 – Random flip
    if random.random() > 0.5:
        frame = cv2.flip(frame, random.choice([0, 1]))

    return frame


def preprocess_violence_video(video_path: str, out_dir: str) -> None:
    """Extract and preprocess frames from one violence video clip."""
    os.makedirs(out_dir, exist_ok=True)
    frames = extract_every_5th_frame(video_path)
    for i, frame in enumerate(frames):
        processed = preprocess_violence_frame(frame)
        cv2.imwrite(os.path.join(out_dir, f"frame_{i:04d}.jpg"), processed)


# ─────────────────────────────────────────────────────────
# SYNTHETIC DUMMY DATA GENERATORS
# ─────────────────────────────────────────────────────────
def generate_dummy_weapon_images(out_dir: str, n: int = 1000) -> None:
    """
    Generate n synthetic weapon images (coloured geometric stand-ins)
    and their YOLO-format label files.
    """
    img_dir = os.path.join(out_dir, "images", "train")
    lbl_dir = os.path.join(out_dir, "labels", "train")
    val_img_dir = os.path.join(out_dir, "images", "val")
    val_lbl_dir = os.path.join(out_dir, "labels", "val")
    for d in [img_dir, lbl_dir, val_img_dir, val_lbl_dir]:
        os.makedirs(d, exist_ok=True)

    def _make_one(idx, is_val=False):
        canvas = np.zeros((416, 416, 3), dtype=np.uint8)
        # random dark background
        canvas[:] = (
            random.randint(20, 60),
            random.randint(20, 60),
            random.randint(20, 60),
        )
        # draw a simple "weapon" silhouette (elongated rectangle)
        cx = random.randint(80, 336)
        cy = random.randint(80, 336)
        w = random.randint(80, 160)
        h = random.randint(20, 40)
        x1, y1 = max(0, cx - w // 2), max(0, cy - h // 2)
        x2, y2 = min(415, cx + w // 2), min(415, cy + h // 2)
        color = (random.randint(100, 200), random.randint(100, 200), random.randint(100, 200))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, -1)

        # Apply preprocessing
        aug = preprocess_weapon_image(canvas, apply_low_light=False)

        if is_val:
            img_path = os.path.join(val_img_dir, f"weapon_{idx:05d}.jpg")
            lbl_path = os.path.join(val_lbl_dir, f"weapon_{idx:05d}.txt")
        else:
            img_path = os.path.join(img_dir, f"weapon_{idx:05d}.jpg")
            lbl_path = os.path.join(lbl_dir, f"weapon_{idx:05d}.txt")

        cv2.imwrite(img_path, aug)

        # YOLO label: class cx_norm cy_norm w_norm h_norm
        cx_n = (x1 + x2) / 2 / 416
        cy_n = (y1 + y2) / 2 / 416
        wn = (x2 - x1) / 416
        hn = (y2 - y1) / 416
        with open(lbl_path, "w") as lf:
            lf.write(f"0 {cx_n:.6f} {cy_n:.6f} {wn:.6f} {hn:.6f}\n")

    train_n = int(n * 0.8)
    for i in range(train_n):
        _make_one(i, is_val=False)
    for i in range(n - train_n):
        _make_one(i, is_val=True)

    logger.info(f"Generated {n} synthetic weapon images → {out_dir}")


def generate_dummy_violence_frames(out_dir: str, n_clips: int = 500) -> list:
    """
    Generate n_clips × ~10 synthetic violence frames (128×128).
    Returns list of (frame_array, label) tuples.
    """
    violent_dir = os.path.join(out_dir, "violent")
    nonviol_dir = os.path.join(out_dir, "nonviolent")
    os.makedirs(violent_dir, exist_ok=True)
    os.makedirs(nonviol_dir, exist_ok=True)

    all_data = []
    for clip_i in range(n_clips):
        is_violent = clip_i % 2 == 0
        label = 1 if is_violent else 0
        clip_dir = violent_dir if is_violent else nonviol_dir
        for frame_j in range(10):
            canvas = np.zeros((128, 128, 3), dtype=np.uint8)
            if is_violent:
                # Warm/red tones to simulate violent scene
                canvas[:] = (
                    random.randint(0, 40),
                    random.randint(0, 80),
                    random.randint(100, 200),
                )
                pts = np.array(
                    [[random.randint(10, 118), random.randint(10, 118)] for _ in range(4)],
                    np.int32,
                )
                cv2.fillPoly(canvas, [pts], (0, 0, random.randint(150, 255)))
            else:
                canvas[:] = (
                    random.randint(50, 150),
                    random.randint(80, 180),
                    random.randint(50, 150),
                )

            processed = preprocess_violence_frame(canvas, apply_low_light=False)
            save_path = os.path.join(clip_dir, f"clip{clip_i:04d}_frame{frame_j:03d}.jpg")
            cv2.imwrite(save_path, processed)
            all_data.append((processed, label))

    logger.info(f"Generated {n_clips} synthetic violence clips → {out_dir}")
    return all_data


def generate_dummy_face_data(out_dir: str, n_faces: int = 200) -> None:
    """
    Generate n_faces synthetic face images split between Suspect (label=1)
    and Law Enforcer (label=0). Saved to out_dir/{person_id}/*.jpg
    """
    os.makedirs(out_dir, exist_ok=True)
    for person_id in range(n_faces):
        label = 1 if person_id < n_faces // 2 else 0   # first half = Suspect
        person_dir = os.path.join(out_dir, str(person_id))
        os.makedirs(person_dir, exist_ok=True)
        for img_i in range(5):
            face_img = np.zeros((100, 100, 3), dtype=np.uint8)
            skin = (
                random.randint(150, 220),
                random.randint(100, 180),
                random.randint(80, 160),
            )
            face_img[:] = skin
            # draw rough "face" circle
            cv2.circle(face_img, (50, 50), 40, skin, -1)
            # eyes
            cv2.circle(face_img, (35, 40), 6, (30, 30, 30), -1)
            cv2.circle(face_img, (65, 40), 6, (30, 30, 30), -1)
            # slight variation per image
            noise = np.random.randint(-15, 15, face_img.shape, dtype=np.int16)
            face_img = np.clip(face_img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

            save_path = os.path.join(person_dir, f"face_{img_i}.jpg")
            cv2.imwrite(save_path, face_img)
        # Save label metadata
        with open(os.path.join(person_dir, "label.txt"), "w") as lf:
            lf.write(f"{label}\n")

    logger.info(f"Generated {n_faces} synthetic face identities → {out_dir}")


# ─────────────────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Algorithm 1: Data Preprocessing & Augmentation")
    parser.add_argument("--generate", action="store_true", help="Generate all synthetic dummy data")
    parser.add_argument("--weapon-src", default="", help="Source dir of real weapon images")
    parser.add_argument("--weapon-dst", default="datasets/weapons_aug", help="Augmented output dir")
    parser.add_argument("--weapon-n", type=int, default=5, help="Augmentations per image")
    args = parser.parse_args()

    BASE = os.path.dirname(os.path.abspath(__file__))

    if args.generate:
        logger.info("=== Generating ALL synthetic data ===")
        generate_dummy_weapon_images(os.path.join(BASE, "datasets", "weapons"), n=1000)
        generate_dummy_violence_frames(os.path.join(BASE, "datasets", "violence"), n_clips=500)
        generate_dummy_face_data(os.path.join(BASE, "datasets", "faces"), n_faces=200)
        logger.info("=== Synthetic data generation DONE ===")

    if args.weapon_src:
        augment_weapon_images(args.weapon_src, args.weapon_dst, args.weapon_n)
