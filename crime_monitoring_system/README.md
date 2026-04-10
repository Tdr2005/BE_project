# Real-Time Crime Monitoring System (CMS)

A production-ready surveillance system implementing 5 algorithms:
**YOLOv5 weapon detection**, **MobileNetV2 violence detection**, **LBPH face recognition**, **CLAHE preprocessing**, and **Algorithm 5 rule-based alerting**.

## Data Flow

```mermaid
graph TD
    A[Video Input<br/>RTSP / Webcam / File] --> B[Alg1 Preprocess<br/>CLAHE · Rescale · Augment]
    B --> C1[Thread A<br/>YOLOv5 Weapons<br/>img_size=416]
    B --> C2[Thread B<br/>MobileNetV2 Violence<br/>128×128]
    B --> C3[Thread C<br/>Haar+LBPH Faces<br/>haarcascade_frontalface]
    C1 --> D[Algorithm 5 Alerts<br/>Danger / Caution / Warning / Observe]
    C2 --> D
    C3 --> D
    D --> E[Flask API + Dashboard<br/>MJPEG · WebSocket · /api/alerts]
```

## Project Structure

```
crime_monitoring_system/
├── train_alg1_preproc.py   # Algorithm 1: Preprocessing & synthetic data
├── train_alg2_yolo.py      # Algorithm 2: YOLOv5 weapon detector
├── train_alg3_mobilenet.py # Algorithm 3: MobileNetV2 violence detector
├── train_alg4_lbph.py      # Algorithm 4: LBPH face recognizer
├── train_all.py            # Full pipeline orchestrator (runs Alg1→4)
├── core_inference.py       # Real-time engine (threaded parallel detection)
├── app.py                  # Flask API + dark-theme dashboard
├── requirements.txt        # Python dependencies
├── Dockerfile              # Multi-stage Docker build
├── docker-compose.yml      # Docker Compose (cms + nginx)
├── nginx.conf              # Nginx reverse proxy (MERN integration)
├── datasets/
│   ├── weapons/            # Weapon images + YOLO labels
│   ├── violence/           # Violence frames
│   └── faces/              # Face images per identity
├── models/                 # Saved model weights (auto-created)
│   ├── weapon_detector.pt
│   ├── violence_model.h5
│   ├── recognizer.yml
│   └── face_labels.json
└── logs/
    └── alerts.json         # Alert event log (NDJSON)
```

## Quick Start (Local)

```bash
cd crime_monitoring_system

# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate synthetic data + train ALL models
python train_all.py

# 3. Start server
python app.py

# Open: http://localhost:5000/dashboard
```

## Docker Deployment

```bash
cd crime_monitoring_system

# Build and start
docker-compose up --build

# Dashboard:  http://localhost:5000/dashboard
# MERN proxy: http://localhost/api/alerts   (via Nginx on port 80)
```

## API Endpoints

| Method | Endpoint              | Description                              |
|--------|-----------------------|------------------------------------------|
| GET    | `/dashboard`          | Live dark-theme dashboard (HTML/JS)      |
| GET    | `/video_feed`         | MJPEG stream                             |
| GET    | `/api/alerts`         | Current state JSON (MERN target)         |
| GET    | `/api/alert_history`  | Past alert log (`?n=50`)                 |
| POST   | `/train`              | Trigger background model training        |
| POST   | `/api/add_suspect`    | Add suspect `{name: string}`             |
| POST   | `/api/toggle_stream`  | Start / stop inference engine            |
| WS     | `/socket.io`          | Real-time alert push (emit: alert_update)|

## Algorithm Parameters (Exact Spec)

### Algorithm 1 – Preprocessing
| Step | Weapons | Violence |
|------|---------|----------|
| Rescale | 416×416 | 128×128 |
| Rotate | ±10° | ±15° |
| Flip | hflip + vflip | random flip |
| Brightness | — | 0.8–1.2× |
| Frame extraction | — | every 5th frame |
| Low-light | CLAHE (clipLimit=2) | CLAHE |

### Algorithm 2 – YOLOv5
```
img_size=416, batch=16, augment=True
optimizer=SGD, momentum=0.937, lr0=0.01, lrf=0.01, epochs=50
base: yolov5s.pt → output: models/weapon_detector.pt
```

### Algorithm 3 – MobileNetV2
```
input_shape=(128,128,3), sigmoid output
loss=categorical_crossentropy, optimizer=Adam(lr=1e-4)
EarlyStopping(patience=10), ModelCheckpoint(monitor='val_accuracy')
epochs=20 → output: models/violence_model.h5
```

### Algorithm 4 – LBPH
```
detector: cv2.CascadeClassifier(haarcascade_frontalface_default.xml)
Gray() → label: Suspect=1, Law=0
cv2.face.LBPHFaceRecognizer_create() → output: models/recognizer.yml
```

### Algorithm 5 – Alert Logic
```python
if WD and ((FD and Fl == 'Suspect') or ABD):   → "Danger"
elif WD or ABD:                                 → "Caution"
elif FD and Fl == 'Suspect' and IPETO > 1:      → "Warning"
else:                                           → "Observe"

IPETO = total_detected_faces - known_law_enforcers
```

## Training Individual Algorithms

```bash
# Algorithm 1 only (generate all synthetic data)
python train_alg1_preproc.py --generate

# Algorithm 2 only
python train_alg2_yolo.py --generate-data

# Algorithm 3 only
python train_alg3_mobilenet.py

# Algorithm 4 only
python train_alg4_lbph.py --generate-data

# Run standalone engine (with window)
python core_inference.py --source 0 --show

# Run with RTSP stream
python app.py --source rtsp://your-camera-ip/stream
```

## MERN Integration

From your React/Node app:

```javascript
// REST polling
const res = await fetch('http://localhost:5000/api/alerts');
const state = await res.json();

// WebSocket real-time
import io from 'socket.io-client';
const socket = io('http://localhost:5000');
socket.on('alert_update', (data) => console.log(data));

// Live video stream
<img src="http://localhost:5000/video_feed" />
```

## Edge Cases Handled

- **No camera**: Falls back to synthetic dummy frames automatically
- **No models trained**: YOLO/violence/LBPH load gracefully with warnings; detection returns safe defaults
- **IPETO=0**: When no non-law faces detected, IPETO=0, alert stays Observe
- **Low-light**: CLAHE applied at both training and inference time
- **GPU/CPU**: torch and TF auto-detect GPU; `--index-url cpu` torch variant in requirements
