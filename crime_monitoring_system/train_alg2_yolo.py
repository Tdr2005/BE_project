"""
Algorithm 2: YOLOv5 Weapon Detector Training
  - img_size=416, batch=16, augment=True
  - Base model: yolov5s.pt  (downloaded via ultralytics)
  - Hyperparameters: lr0=0.01, lrf=0.01, momentum=0.937, epochs=50
  - Optimizer: SGD
  - Output: models/weapon_detector.pt
"""

import os
import sys
import logging
import yaml
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATASET_YAML = str(BASE_DIR / "datasets" / "weapons" / "dataset.yaml")
MODEL_OUT = str(BASE_DIR / "models" / "weapon_detector.pt")
os.makedirs(str(BASE_DIR / "models"), exist_ok=True)


# ─────────────────────────────────────────────────────────
# Step 1 – Ensure synthetic data exists
# ─────────────────────────────────────────────────────────
def ensure_dummy_data():
    """If the training images don't exist yet, generate them."""
    train_img_dir = BASE_DIR / "datasets" / "weapons" / "images" / "train"
    if not list(train_img_dir.glob("*.jpg")):
        logger.info("No weapon training images found – generating synthetic data…")
        from train_alg1_preproc import generate_dummy_weapon_images
        generate_dummy_weapon_images(str(BASE_DIR / "datasets" / "weapons"), n=1000)
    else:
        logger.info(f"Found existing weapon training images in {train_img_dir}")


# ─────────────────────────────────────────────────────────
# Step 2 – Build / verify dataset YAML
# ─────────────────────────────────────────────────────────
def build_dataset_yaml():
    """Write / overwrite dataset.yaml with absolute paths so YOLOv5 finds them."""
    cfg = {
        "path": str(BASE_DIR / "datasets" / "weapons"),
        "train": "images/train",
        "val": "images/val",
        "nc": 1,
        "names": ["weapon"],
    }
    with open(DATASET_YAML, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)
    logger.info(f"Dataset YAML written to {DATASET_YAML}")


# ─────────────────────────────────────────────────────────
# Step 3 – Train YOLOv5
# ─────────────────────────────────────────────────────────
def train_yolov5():
    """
    Load yolov5s.pt and fine-tune with EXACT hyperparameters specified:
      img_size=416, batch=16, augment=True
      hyp={lr0:0.01, lrf:0.01, momentum:0.937}
      optimizer=SGD, epochs=50
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        logger.error("ultralytics not installed. Run: pip install ultralytics")
        sys.exit(1)

    logger.info("Loading yolov5s base model…")
    last_weights = BASE_DIR / "runs" / "weapon_train" / "weapon_detector" / "weights" / "last.pt"
    if last_weights.exists():
        logger.info(f"Resuming training from {last_weights}")
        model = YOLO(str(last_weights))
        resume_flag = True
    else:
        model = YOLO("yolov5s.pt")   # downloads automatically if absent
        resume_flag = False

    logger.info("Starting YOLOv5 weapon detector training…")
    results = model.train(
        data=DATASET_YAML,
        epochs=50,
        imgsz=416,
        batch=16,
        resume=resume_flag,
        augment=True,
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        project=str(BASE_DIR / "runs" / "weapon_train"),
        name="weapon_detector",
        exist_ok=True,
        verbose=True,
    )

    # ── Save best weights to models/weapon_detector.pt ──
    best_weights = BASE_DIR / "runs" / "weapon_train" / "weapon_detector" / "weights" / "best.pt"
    if best_weights.exists():
        import shutil
        shutil.copy(str(best_weights), MODEL_OUT)
        logger.info(f"Saved weapon_detector.pt → {MODEL_OUT}")
    else:
        logger.warning(
            f"Best weights not found at {best_weights}. "
            "Check training output directory."
        )

    return results


# ─────────────────────────────────────────────────────────
# Step 4 – Inference helper (used by core_inference.py)
# ─────────────────────────────────────────────────────────
def load_weapon_detector(weights_path: str = MODEL_OUT):
    """Load trained YOLOv5 model for inference. Returns YOLO object."""
    try:
        from ultralytics import YOLO
        if not os.path.exists(weights_path):
            logger.warning(
                f"{weights_path} not found – falling back to yolov5s.pt (untrained)"
            )
            weights_path = "yolov5s.pt"
        model = YOLO(weights_path)
        logger.info(f"Weapon detector loaded from {weights_path}")
        return model
    except Exception as e:
        logger.error(f"Failed to load weapon detector: {e}")
        return None


def detect_weapons(model, frame_bgr: "np.ndarray", conf_threshold: float = 0.4):
    """
    Run weapon detection on a single BGR frame.
    Returns: (detected: bool, boxes: list[dict], max_conf: float)
    """
    import numpy as np
    if model is None:
        return False, [], 0.0

    # Resize to 416 for inference
    import cv2
    resized = cv2.resize(frame_bgr, (416, 416))

    results = model.predict(
        source=resized,
        imgsz=416,
        conf=conf_threshold,
        verbose=False,
    )

    boxes = []
    max_conf = 0.0
    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            if conf >= conf_threshold:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "conf": conf})
                max_conf = max(max_conf, conf)

    detected = len(boxes) > 0
    return detected, boxes, max_conf


# ─────────────────────────────────────────────────────────
# CLI Entry
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Algorithm 2: Train YOLOv5 Weapon Detector")
    parser.add_argument("--generate-data", action="store_true",
                        help="Generate synthetic weapon images before training")
    args = parser.parse_args()

    if args.generate_data:
        ensure_dummy_data()

    build_dataset_yaml()
    results = train_yolov5()
    logger.info("=== YOLOv5 weapon detector training COMPLETE ===")
    logger.info(f"Results: {results}")
