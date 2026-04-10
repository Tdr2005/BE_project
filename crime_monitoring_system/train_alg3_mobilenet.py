"""
Algorithm 3: MobileNetV2 Violence Detector Training
  - input_shape=(128, 128, 3), sigmoid output unit
  - Freeze MobileNetV2 base layers
  - loss='categorical_crossentropy', optimizer=Adam(lr=1e-4)
  - metrics=['accuracy']
  - EarlyStopping(patience=10)
  - ModelCheckpoint(monitor='val_accuracy')
  - Train 20 epochs on dummy frames
  - Output: models/violence_model.h5
"""

import os
import sys
import logging
import numpy as np
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_OUT = str(BASE_DIR / "models" / "violence_model.h5")
os.makedirs(str(BASE_DIR / "models"), exist_ok=True)


# ─────────────────────────────────────────────────────────
# Step 1 – Build MobileNetV2 model  (Algorithm 3 exact spec)
# ─────────────────────────────────────────────────────────
def build_violence_model(num_classes: int = 2):
    """
    MobileNetV2 transfer-learning model:
      - input_shape=(128, 128, 3)
      - Freeze base layers
      - GlobalAveragePooling → Dense(128, relu) → Dense(num_classes, sigmoid)
    """
    try:
        import tensorflow as tf
        from tensorflow.keras.applications import MobileNetV2
        from tensorflow.keras import layers, models
        from tensorflow.keras.optimizers import Adam
    except ImportError:
        logger.error("TensorFlow not installed. Run: pip install tensorflow==2.15.0")
        sys.exit(1)

    INPUT_SHAPE = (128, 128, 3)

    # Load MobileNetV2 without top classification layers
    base_model = MobileNetV2(
        input_shape=INPUT_SHAPE,
        include_top=False,
        weights="imagenet",
    )

    # Freeze ALL base layers
    for layer in base_model.layers:
        layer.trainable = False

    logger.info(f"MobileNetV2 base loaded – {len(base_model.layers)} layers frozen")

    # Build classifier head
    x = base_model.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    # sigmoid output (Algorithm 3 spec)
    output = layers.Dense(num_classes, activation="sigmoid")(x)

    model = models.Model(inputs=base_model.input, outputs=output)

    # Compile with exact parameters
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    logger.info("Violence model compiled (Adam lr=1e-4, categorical_crossentropy)")
    return model


# ─────────────────────────────────────────────────────────
# Step 2 – Load / generate training data
# ─────────────────────────────────────────────────────────
def load_violence_data(data_dir: str):
    """
    Load preprocessed 128×128 frames from violent/ and nonviolent/ subdirs.
    Returns (X, y) as numpy arrays with one-hot labels.
    """
    import cv2
    X, y = [], []
    for label_idx, sub in enumerate(["nonviolent", "violent"]):
        sub_dir = os.path.join(data_dir, sub)
        if not os.path.isdir(sub_dir):
            continue
        for img_file in sorted(Path(sub_dir).glob("*.jpg")):
            img = cv2.imread(str(img_file))
            if img is None:
                continue
            img = cv2.resize(img, (128, 128))
            img = img.astype(np.float32) / 255.0
            X.append(img)
            y.append(label_idx)

    if not X:
        return np.array([]), np.array([])

    X = np.array(X, dtype=np.float32)
    y_oh = np.zeros((len(y), 2), dtype=np.float32)
    for i, lbl in enumerate(y):
        y_oh[i, lbl] = 1.0
    return X, y_oh


def ensure_violence_data():
    """Generate dummy violence data if none exists."""
    viol_dir = BASE_DIR / "datasets" / "violence"
    if (
        not (viol_dir / "violent").exists()
        or not list((viol_dir / "violent").glob("*.jpg"))
    ):
        logger.info("Generating synthetic violence frame data…")
        from train_alg1_preproc import generate_dummy_violence_frames
        generate_dummy_violence_frames(str(viol_dir), n_clips=500)
    else:
        logger.info("Violence frame data already present.")


# ─────────────────────────────────────────────────────────
# Step 3 – Train
# ─────────────────────────────────────────────────────────
def train_violence_model():
    """Full training loop with EarlyStopping and ModelCheckpoint."""
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
    from sklearn.model_selection import train_test_split

    ensure_violence_data()

    data_dir = str(BASE_DIR / "datasets" / "violence")
    logger.info(f"Loading violence frame data from {data_dir}…")
    X, y = load_violence_data(data_dir)

    if len(X) == 0:
        logger.error("No training data found in violence dataset directory.")
        sys.exit(1)

    logger.info(f"Loaded {len(X)} frames – splitting 80/20 train/val")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y.argmax(axis=1)
    )

    model = build_violence_model(num_classes=2)

    ckpt_path = str(BASE_DIR / "models" / "violence_best.h5")

    callbacks = [
        # EarlyStopping(patience=10) – Algorithm 3 exact spec
        EarlyStopping(
            monitor="val_accuracy",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        # ModelCheckpoint(monitor='val_accuracy') – Algorithm 3 exact spec
        ModelCheckpoint(
            filepath=ckpt_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    logger.info("Starting violence model training – 20 epochs…")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=20,                # Algorithm 3 exact spec
        batch_size=32,
        callbacks=callbacks,
        verbose=1,
    )

    model.save(MODEL_OUT)
    logger.info(f"Violence model saved → {MODEL_OUT}")

    return model, history


# ─────────────────────────────────────────────────────────
# Step 4 – Inference helper (used by core_inference.py)
# ─────────────────────────────────────────────────────────
def load_violence_model(weights_path: str = MODEL_OUT):
    """Load a saved violence model for real-time inference."""
    try:
        import tensorflow as tf
        if not os.path.exists(weights_path):
            logger.warning(f"{weights_path} not found – model not trained yet.")
            return None
        model = tf.keras.models.load_model(weights_path)
        logger.info(f"Violence model loaded from {weights_path}")
        return model
    except Exception as e:
        logger.error(f"Failed to load violence model: {e}")
        return None


def predict_violence(model, frame_bgr: "np.ndarray", conf_threshold: float = 0.5) -> tuple:
    """
    Predict violence probability for a single BGR frame.
    Returns: (is_violent: bool, confidence: float)
    """
    import cv2
    if model is None:
        return False, 0.0

    frame = cv2.resize(frame_bgr, (128, 128)).astype(np.float32) / 255.0
    frame = np.expand_dims(frame, axis=0)
    probs = model.predict(frame, verbose=0)[0]
    violent_prob = float(probs[1])  # index 1 = violent class
    return violent_prob >= conf_threshold, violent_prob


# ─────────────────────────────────────────────────────────
# CLI Entry
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Algorithm 3: Train MobileNetV2 Violence Detector"
    )
    parser.add_argument("--data-dir", default="",
                        help="Path to violence frame dataset (default: datasets/violence)")
    args = parser.parse_args()

    model, hist = train_violence_model()
    logger.info("=== MobileNetV2 violence detector training COMPLETE ===")
    final_acc = hist.history.get("val_accuracy", [0])[-1]
    logger.info(f"Final val_accuracy: {final_acc:.4f}")
