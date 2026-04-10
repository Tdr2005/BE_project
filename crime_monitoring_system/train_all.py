"""
train_all.py – Full training pipeline orchestrator
Runs Algorithm 1 → 2 → 3 → 4 in sequence.
Usage:  python train_all.py
"""

import os
import sys
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent


def run():
    logger.info("=" * 60)
    logger.info("  CMS Full Training Pipeline  ")
    logger.info("=" * 60)

    # ── Algorithm 1: Generate synthetic data ──────────────────
    logger.info("\n[Step 1/4] Generating synthetic training data (Algorithm 1)…")
    from train_alg1_preproc import (
        generate_dummy_weapon_images,
        generate_dummy_violence_frames,
        generate_dummy_face_data,
    )
    generate_dummy_weapon_images(str(BASE_DIR / "datasets" / "weapons"), n=1000)
    generate_dummy_violence_frames(str(BASE_DIR / "datasets" / "violence"), n_clips=500)
    generate_dummy_face_data(str(BASE_DIR / "datasets" / "faces"), n_faces=200)
    logger.info("[Step 1/4] ✓ Data generation COMPLETE")

    # ── Algorithm 2: YOLOv5 Weapon Detector ───────────────────
    logger.info("\n[Step 2/4] Training YOLOv5 Weapon Detector (Algorithm 2)…")
    from train_alg2_yolo import build_dataset_yaml, train_yolov5
    build_dataset_yaml()
    train_yolov5()
    logger.info("[Step 2/4] ✓ YOLOv5 training COMPLETE")

    # ── Algorithm 3: MobileNetV2 Violence Detector ────────────
    logger.info("\n[Step 3/4] Training MobileNetV2 Violence Detector (Algorithm 3)…")
    from train_alg3_mobilenet import train_violence_model
    train_violence_model()
    logger.info("[Step 3/4] ✓ MobileNetV2 training COMPLETE")

    # ── Algorithm 4: LBPH Face Recognizer ────────────────────
    logger.info("\n[Step 4/4] Training LBPH Face Recognizer (Algorithm 4)…")
    from train_alg4_lbph import train_face_recognizer
    recognizer, label_map = train_face_recognizer()
    logger.info("[Step 4/4] ✓ LBPH training COMPLETE")

    logger.info("\n" + "=" * 60)
    logger.info("  ALL MODELS TRAINED SUCCESSFULLY")
    logger.info(f"  weapon_detector.pt  → {BASE_DIR / 'models' / 'weapon_detector.pt'}")
    logger.info(f"  violence_model.h5   → {BASE_DIR / 'models' / 'violence_model.h5'}")
    logger.info(f"  recognizer.yml      → {BASE_DIR / 'models' / 'recognizer.yml'}")
    logger.info(f"  face_labels.json    → {BASE_DIR / 'models' / 'face_labels.json'}")
    logger.info("=" * 60)
    logger.info("  Start server: python app.py")
    logger.info("=" * 60)


if __name__ == "__main__":
    run()
