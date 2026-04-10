"""
Real-Time Inference Pipeline – core_inference.py

Captures video (RTSP / webcam / dummy), runs all 5 algorithms in parallel threads:
  Thread A: YOLOv5 Weapon Detection (Alg 2)
  Thread B: MobileNetV2 Violence Detection (Alg 3)
  Thread C: Haar+LBPH Face Recognition (Alg 4)
  Main: Algorithm 5 Alert Logic → annotated frame → shared buffer for Flask MJPEG
Target: >20 FPS on CPU
"""

import os
import cv2
import time
import json
import logging
import threading
import queue
import numpy as np
from pathlib import Path
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
LOGS_DIR.mkdir(exist_ok=True)
ALERTS_LOG = str(LOGS_DIR / "alerts.json")

# ─────────────────────────────────────────────────────────
# Shared state (thread-safe)
# ─────────────────────────────────────────────────────────
class SystemState:
    def __init__(self, config=None):
        self._lock = threading.Lock()
        self.config = config or {}
        self.weapon_detected = False
        self.weapon_confidence = 0.0
        self.weapon_boxes = []
        self.violence_detected = False      # Abnormal Behavior Detected (ABD)
        self.violence_confidence = 0.0
        self.face_results = []              # list of face dicts from Alg 4
        self.alert_level = "Observe"        # Algorithm 5 output
        self.ipeto = 0                      # Identified Persons Excluding Known Officers
        self.fps = 0.0
        self.frame_count = 0
        self.running = True
        # Latest annotated frame for MJPEG streaming
        self.latest_frame = None

    def update_weapons(self, detected, boxes, conf):
        with self._lock:
            self.weapon_detected = detected
            self.weapon_boxes = boxes
            self.weapon_confidence = conf

    def update_violence(self, detected, conf):
        with self._lock:
            self.violence_detected = detected
            self.violence_confidence = conf

    def update_faces(self, face_results):
        with self._lock:
            self.face_results = face_results

    def get_snapshot(self):
        with self._lock:
            return {
                "weapon_detected": self.weapon_detected,
                "weapon_confidence": self.weapon_confidence,
                "weapon_boxes": self.weapon_boxes,
                "violence_detected": self.violence_detected,
                "violence_confidence": self.violence_confidence,
                "face_results": self.face_results,
                "alert_level": self.alert_level,
                "ipeto": self.ipeto,
                "fps": round(self.fps, 1),
                "frame_count": self.frame_count,
            }


# ─────────────────────────────────────────────────────────
# Algorithm 5 – Alert Decision Logic (EXACT spec)
# ─────────────────────────────────────────────────────────
def algorithm5_alerts(
    WD: bool,          # Weapon Detected
    ABD: bool,         # Abnormal Behavior Detected (violence)
    FD: bool,          # Face Detected
    Fl: str,           # Face label: 'Suspect' | 'Law' | 'Unknown'
    IPETO: int,        # Identified Persons Excluding known Law Officers
) -> str:
    """
    Algorithm 5 – EXACT logic as specified:
      if WD & (FD & Fl=='Suspect' | ABD): Danger
      elif WD | ABD: Caution
      elif FD & Fl=='Suspect' & IPETO>1: Warning
      else: Observe
    """
    if WD and ((FD and Fl == "Suspect") or ABD):
        return "Danger"
    elif WD or ABD:
        return "Caution"
    elif FD and Fl == "Suspect" and IPETO > 1:
        return "Warning"
    else:
        return "Observe"


def compute_ipeto(face_results: list) -> tuple:
    """
    IPETO = total_detected_faces - known_law_enforcers
    Also returns: (FD, Fl, IPETO)
      FD: bool – any face detected
      Fl: str  – worst label ('Suspect' > 'Unknown' > 'Law')
    """
    total = len(face_results)
    FD = total > 0
    law_count = sum(1 for f in face_results if f.get("flag") == 0)
    IPETO = max(0, total - law_count)

    # Determine worst-case face label
    flags = [f.get("flag", -1) for f in face_results]
    if 1 in flags:
        Fl = "Suspect"
    elif -1 in flags:
        Fl = "Unknown"
    elif 0 in flags:
        Fl = "Law"
    else:
        Fl = "Unknown"

    return FD, Fl, IPETO


# ─────────────────────────────────────────────────────────
# Frame Annotation
# ─────────────────────────────────────────────────────────
ALERT_COLORS = {
    "Danger": (0, 0, 220),
    "Caution": (0, 140, 255),
    "Warning": (0, 200, 255),
    "Observe": (0, 200, 0),
}


def annotate_frame(frame: np.ndarray, state: SystemState) -> np.ndarray:
    """Overlay bounding boxes, labels, alert badge, and stats on frame."""
    snap = state.get_snapshot()
    out = frame.copy()
    h, w = out.shape[:2]

    alert = snap["alert_level"]
    color = ALERT_COLORS.get(alert, (255, 255, 255))

    # ── Alert Banner ──
    cv2.rectangle(out, (0, 0), (w, 40), (30, 30, 30), -1)
    cv2.putText(
        out, f"ALERT: {alert}  | FPS: {snap['fps']}  | Frames: {snap['frame_count']}",
        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2,
    )

    # ── Weapon boxes ──
    if snap["weapon_detected"]:
        for box in snap["weapon_boxes"]:
            cv2.rectangle(
                out,
                (box["x1"], box["y1"]), (box["x2"], box["y2"]),
                (0, 0, 255), 2,
            )
            cv2.putText(
                out, f"WEAPON {box['conf']:.2f}",
                (box["x1"], max(box["y1"] - 8, 50)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2,
            )

    # ── Face boxes ──
    for face in snap["face_results"]:
        x, y, fw, fh = face["bbox"]
        flag = face.get("flag", -1)
        face_color = (0, 0, 200) if flag == 1 else (0, 200, 0) if flag == 0 else (200, 200, 0)
        cv2.rectangle(out, (x, y), (x + fw, y + fh), face_color, 2)
        cv2.putText(
            out, face.get("name", "Unknown"),
            (x, max(y - 5, 55)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, face_color, 2,
        )

    # ── Violence indicator ──
    if snap["violence_detected"]:
        cv2.putText(
            out, f"ABD: Violence {snap['violence_confidence']:.2f}",
            (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 140, 255), 2,
        )

    # ── IPETO overlaid bottom-right ──
    ipeto_txt = f"IPETO: {snap['ipeto']}"
    tw, _ = cv2.getTextSize(ipeto_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0], 0
    cv2.putText(
        out, ipeto_txt,
        (w - 160, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 220, 0), 2,
    )

    return out


# ─────────────────────────────────────────────────────────
# Worker Threads
# ─────────────────────────────────────────────────────────
class WeaponDetectorThread(threading.Thread):
    """Background thread: runs YOLO weapon detection on incoming frames."""
    def __init__(self, frame_queue: queue.Queue, state: SystemState, model):
        super().__init__(daemon=True, name="WeaponThread")
        self.frame_queue = frame_queue
        self.state = state
        self.model = model

    def run(self):
        from train_alg2_yolo import detect_weapons
        logger.info("Weapon detector thread started")
        while self.state.running:
            try:
                frame = self.frame_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            # Use a much lower default threshold (0.20) because the 50-epoch YOLO model has low confidence
            conf_thresh = float(self.state.config.get("thresh_weapon", 0.20))
            detected, boxes, conf = detect_weapons(self.model, frame, conf_threshold=conf_thresh)
            self.state.update_weapons(detected, boxes, conf)


class ViolenceDetectorThread(threading.Thread):
    """Background thread: runs MobileNetV2 violence detection on incoming frames."""
    def __init__(self, frame_queue: queue.Queue, state: SystemState, model):
        super().__init__(daemon=True, name="ViolenceThread")
        self.frame_queue = frame_queue
        self.state = state
        self.model = model

    def run(self):
        from train_alg3_mobilenet import predict_violence
        logger.info("Violence detector thread started")
        while self.state.running:
            try:
                frame = self.frame_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            conf_thresh = float(self.state.config.get("thresh_violence", 0.5))
            detected, conf = predict_violence(self.model, frame, conf_threshold=conf_thresh)
            self.state.update_violence(detected, conf)


class FaceRecognizerThread(threading.Thread):
    """Background thread: Haar+LBPH face detection and recognition."""
    def __init__(self, frame_queue: queue.Queue, state: SystemState, cascade, recognizer, label_map):
        super().__init__(daemon=True, name="FaceThread")
        self.frame_queue = frame_queue
        self.state = state
        self.cascade = cascade
        self.recognizer = recognizer
        self.label_map = label_map

    def run(self):
        from train_alg4_lbph import recognize_faces_in_frame
        logger.info("Face recognizer thread started")
        while self.state.running:
            try:
                frame = self.frame_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            conf_thresh = float(self.state.config.get("thresh_face", 80.0))
            results = recognize_faces_in_frame(
                frame, self.cascade, self.recognizer, self.label_map, conf_threshold=conf_thresh
            )
            self.state.update_faces(results)


# ─────────────────────────────────────────────────────────
# Alert Logger
# ─────────────────────────────────────────────────────────
def log_alert(snap: dict):
    """Append alert event to alerts.json log file."""
    entry = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "alert": snap["alert_level"],
        "weapon_detected": snap["weapon_detected"],
        "violence_detected": snap["violence_detected"],
        "ipeto": snap["ipeto"],
        "fps": snap["fps"],
    }
    with open(ALERTS_LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")


# ─────────────────────────────────────────────────────────
# Video Source
# ─────────────────────────────────────────────────────────
def open_video_source(source=0):
    """
    Open a video capture source.
    source: 0 = default webcam, int = other cam index, str = RTSP URL / file path
    Falls back to dummy synthetic frames if no camera is available.
    Returns: (cap, is_dummy)
    """
    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(source)
        
    if cap.isOpened():
        logger.info(f"Video source opened: {source}")
        return cap, False
    logger.warning(f"Could not open source '{source}' – using synthetic dummy frames")
    return None, True


def synthetic_frame(w: int = 640, h: int = 480) -> np.ndarray:
    """Generate a plausible synthetic surveillance frame for testing."""
    import random
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[:] = (20, 20, 20)
    # Simulate people blobs
    for _ in range(random.randint(1, 3)):
        cx = random.randint(50, w - 50)
        cy = random.randint(50, h - 50)
        cv2.ellipse(canvas, (cx, cy), (20, 40), 0, 0, 360, (random.randint(80, 180),) * 3, -1)
    noise = np.random.randint(0, 30, canvas.shape, dtype=np.uint8)
    canvas = cv2.add(canvas, noise)
    return canvas


# ─────────────────────────────────────────────────────────
# CLAHE Real-time Low-Light Preprocessing
# ─────────────────────────────────────────────────────────
def realtime_preprocess(frame_bgr: np.ndarray, apply_clahe_flag: bool = True) -> np.ndarray:
    """Apply CLAHE for low-light compensation during live inference."""
    if not apply_clahe_flag:
        return frame_bgr
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_ch = clahe.apply(l_ch)
    enhanced = cv2.merge([l_ch, a_ch, b_ch])
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


# ─────────────────────────────────────────────────────────
# CMS Engine
# ─────────────────────────────────────────────────────────
class CMSEngine:
    """
    Main real-time Crime Monitoring System engine.
    Manages video capture, threaded detection, Algorithm 5, and frame streaming.
    """

    def __init__(self, source=0, config=None, skip_models: bool = False):
        self.source = source
        self.state = SystemState(config=config)
        self.skip_models = skip_models
        self._cap = None         # set by run(); released in run()'s finally
        self._stop_event = threading.Event()   # signals run() to exit cleanly

        # Queues – each detector gets its own to avoid blocking each other
        self._wq = queue.Queue(maxsize=2)
        self._vq = queue.Queue(maxsize=2)
        self._fq = queue.Queue(maxsize=2)

        self._load_models()
        self._start_threads()

    def _load_models(self):
        """Load models; skip heavy ML models if --skip-models is set."""
        self.weapon_model = None
        self.violence_model = None
        self.cascade = None
        self.recognizer = None
        self.label_map = {}

        # ── 1. Always try loading Haar Cascade + LBPH (Alg 4) ──
        # They are very fast and built-in, so we want face boxes
        # even if heavy models are skipped.
        try:
            from train_alg4_lbph import load_face_detector, load_face_recognizer
            self.cascade = load_face_detector()
            self.recognizer, self.label_map = load_face_recognizer()
        except Exception as e:
            logger.warning(f"Face (Haar/LBPH) load failed: {e}")

        # ── 2. Skip YOLO/MobileNet if requested ──
        if self.skip_models:
            logger.info("Skipping heavy YOLO/MobileNet models (--skip-models).")
            return

        logger.info("Loading heavy ML models for inference…")

        # Weapon detector (Alg 2)
        try:
            from train_alg2_yolo import load_weapon_detector
            self.weapon_model = load_weapon_detector()
        except Exception as e:
            logger.warning(f"Weapon detector (YOLO) load failed: {e}")

        # Violence model (Alg 3)
        try:
            from train_alg3_mobilenet import load_violence_model
            self.violence_model = load_violence_model()
        except Exception as e:
            logger.warning(f"Violence model (MobileNet) load failed: {e}")

    def _start_threads(self):
        """Start all parallel detection worker threads."""
        self._wt = WeaponDetectorThread(self._wq, self.state, self.weapon_model)
        self._vt = ViolenceDetectorThread(self._vq, self.state, self.violence_model)
        self._ft = FaceRecognizerThread(
            self._fq, self.state, self.cascade, self.recognizer, self.label_map
        )
        self._wt.start()
        self._vt.start()
        self._ft.start()
        logger.info("All detection threads started")

    def stop(self):
        """Signal all threads to stop. run() releases VideoCapture from its own thread."""
        self.state.running = False
        self._stop_event.set()   # unblocks any wait() calls in run()
        logger.info("CMSEngine stop() called")

    def run(self, show_window: bool = False):
        """
        Main real-time loop:
          Capture → preprocess → dispatch to threads → Alg5 → annotate → share buffer
        IMPORTANT: releases VideoCapture from THIS thread to avoid Windows cross-thread issues.
        """
        cap, is_dummy = open_video_source(self.source)
        self._cap = cap          # store ref for status checks
        prev_time = time.time()
        last_logged_level = None

        try:
            while self.state.running and not self._stop_event.is_set():
                # ── Capture ──
                if is_dummy:
                    frame = synthetic_frame()
                    # Use event wait instead of sleep so stop() wakes us quickly
                    self._stop_event.wait(timeout=0.03)
                    if self._stop_event.is_set():
                        break
                else:
                    ret, frame = cap.read()
                    # Check stop immediately after cap.read() returns (may have been blocking)
                    if self._stop_event.is_set() or not self.state.running:
                        break
                    if not ret:
                        logger.warning("Frame read failed – switching to dummy")
                        is_dummy = True
                        cap.release()
                        continue

                    # [LAG FIX] Resize high-res camera frames instantly to 640x480 to speed up ML pipelines
                    if frame.shape[0] > 480 or frame.shape[1] > 640:
                        frame = cv2.resize(frame, (640, 480))

                # ── Preprocess (CLAHE, non-blocking) ──
                frame = realtime_preprocess(frame, apply_clahe_flag=True)

                # ── Dispatch to detectors (non-blocking puts, drop if full) ──
                for q in (self._wq, self._vq, self._fq):
                    if not q.full():
                        q.put(frame.copy())

                # ── Algorithm 5 Alert Logic ──
                snap = self.state.get_snapshot()
                WD = snap["weapon_detected"]
                ABD = snap["violence_detected"]
                FD, Fl, IPETO = compute_ipeto(snap["face_results"])

                alert = algorithm5_alerts(WD, ABD, FD, Fl, IPETO)

                with self.state._lock:
                    self.state.alert_level = alert
                    self.state.ipeto = IPETO
                    self.state.frame_count += 1

                # ── FPS ──
                now = time.time()
                self.state.fps = 1.0 / max((now - prev_time), 1e-6)
                prev_time = now

                # ── Log new alert events ──
                snap = self.state.get_snapshot()
                if snap["alert_level"] != "Observe" and alert != last_logged_level:
                    log_alert(snap)
                    last_logged_level = alert

                # ── Annotate and share frame ──
                annotated = annotate_frame(frame, self.state)
                with self.state._lock:
                    self.state.latest_frame = annotated

                # ── Optional local window ──
                if show_window:
                    cv2.imshow("CMS Engine", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

        finally:
            # Release camera from THIS thread — safe on Windows
            if cap is not None and not is_dummy:
                try:
                    cap.release()
                except Exception:
                    pass
            self._cap = None
            self.state.running = False
            if show_window:
                cv2.destroyAllWindows()
            logger.info("CMSEngine run() exited — webcam released")

    def get_latest_frame(self) -> "np.ndarray | None":
        """Return the most recent annotated frame (for MJPEG streaming)."""
        with self.state._lock:
            return self.state.latest_frame

    def get_alert_snapshot(self) -> dict:
        """Return a JSON-serialisable snapshot for the API."""
        return self.state.get_snapshot()


# ─────────────────────────────────────────────────────────
# Standalone CLI
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="CMS Real-Time Inference Engine")
    parser.add_argument("--source", default=0,
                        help="Video source: 0=webcam, RTSP URL, or file path")
    parser.add_argument("--show", action="store_true",
                        help="Show annotated video window")
    args = parser.parse_args()

    try:
        src = int(args.source)
    except ValueError:
        src = args.source

    engine = CMSEngine(source=src)
    try:
        engine.run(show_window=args.show)
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        engine.stop()
