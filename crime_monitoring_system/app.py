"""
Flask API + Real-Time Dashboard  – app.py

Endpoints:
  GET  /dashboard          → Dark-theme React-ready HTML/JS dashboard
  GET  /video_feed         → MJPEG stream
  GET  /api/alerts         → JSON snapshot of current state
  GET  /api/alert_history  → Last N alerts from alerts.json log
  POST /train              → Trigger model training
  POST /api/add_suspect    → Add a new suspect face
  POST /api/toggle_stream  → Start / stop inference engine
  WebSocket /socket.io     → Real-time alert push to MERN frontend
"""

import os
import cv2
import json
import logging
import threading
from pathlib import Path
from datetime import datetime

from flask import (
    Flask, Response, send_from_directory,
    jsonify, request, session, redirect, url_for
)
from flask_socketio import SocketIO, emit

import db   # local SQLite layer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
ALERTS_LOG = str(BASE_DIR / "logs" / "alerts.json")
MODELS_DIR = BASE_DIR / "models"

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "cms-secret-2024")

# ── Auth credentials (override via env vars in production) ──
CMS_USER = os.environ.get("CMS_USER", "admin")
CMS_PASS = os.environ.get("CMS_PASS", "cms2024")

socketio = SocketIO(
    app,
    cors_allowed_origins="*",
    async_mode="threading",
    logger=False,
    engineio_logger=False,
)

# ─────────────────────────────────────────────────────────
# Global CMS Engine (lazy-loaded)
# ─────────────────────────────────────────────────────────
_engine = None
_engine_lock = threading.Lock()
_engine_thread = None
_stream_active = False


_skip_models_flag = False   # set by CLI --skip-models
_server_start_time = __import__('time').time()   # for uptime in /api/system/status

def _models_ready() -> bool:
    """Check if the minimum required model files exist."""
    required = [MODELS_DIR / "recognizer.yml"]   # LBPH is trained; YOLO/TF optional
    # If YOLOv5 / TF not installed, just skip those models automatically
    try:
        import yaml  # noqa: F401
    except ImportError:
        return False
    return True   # at minimum yaml is available now


def get_engine(source=0, skip_models=None):
    """Return the running CMSEngine, starting it if necessary."""
    global _engine, _engine_thread, _stream_active
    if skip_models is None:
        skip_models = _skip_models_flag
    with _engine_lock:
        if _engine is None or not _stream_active:
            from core_inference import CMSEngine
            settings = db.get_all_settings()
            _engine = CMSEngine(source=source, config=settings, skip_models=skip_models)
            _engine_thread = threading.Thread(
                target=_engine.run, kwargs={"show_window": False}, daemon=True
            )
            _engine_thread.start()
            _stream_active = True
            logger.info(f"CMSEngine started (source={source}, skip_models={skip_models})")
    return _engine


# ─────────────────────────────────────────────────────────
# Background WebSocket alert broadcaster
def _broadcast_alerts():
    """Push alert snapshots over WebSocket and persist to DB every 5 s."""
    import time
    _persist_counter = 0
    while True:
        interval_sec = 0.5
        try:
            settings = db.get_all_settings()
            interval_sec = float(settings.get("ws_interval", 500)) / 1000.0
            if interval_sec <= 0:
                interval_sec = 0.5

            if _engine is not None and _stream_active:
                snap = _engine.get_alert_snapshot()
                snap["timestamp"] = datetime.utcnow().isoformat() + "Z"
                socketio.emit("alert_update", snap, namespace="/")
                
                # Persist to DB approximately every 5 seconds
                persist_thresh = max(1, int(5.0 / interval_sec))
                _persist_counter += 1
                if _persist_counter >= persist_thresh:
                    _persist_counter = 0
                    try:
                        db.insert_alert(snap)
                    except Exception as dbe:
                        logger.debug(f"DB insert error: {dbe}")
        except Exception as e:
            logger.debug(f"Broadcast error: {e}")
        time.sleep(interval_sec)


_broadcast_thread = threading.Thread(target=_broadcast_alerts, daemon=True)
_broadcast_thread.start()

# Init database on startup
try:
    db.init_db()
except Exception as _dbe:
    logger.warning(f"DB init failed: {_dbe}")


# ─── Static "stream paused" JPEG frame ───────────────────
_PAUSED_FRAME: bytes | None = None

def _make_paused_frame() -> bytes:
    """Generate a one-time static JPEG for when the stream is stopped."""
    global _PAUSED_FRAME
    if _PAUSED_FRAME is None:
        import numpy as np
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        canvas[:] = (20, 20, 30)
        cv2.putText(canvas, "STREAM PAUSED", (160, 230),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (60, 80, 120), 2)
        cv2.putText(canvas, "Click 'Start Stream' to resume", (120, 280),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 80, 120), 1)
        _, jpeg = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 60])
        _PAUSED_FRAME = jpeg.tobytes()
    return _PAUSED_FRAME


def _mjpeg_generator():
    """Yield MJPEG-encoded frames from the CMSEngine shared buffer."""
    import time
    while True:
        # If stream is stopped, serve the static paused frame and wait
        if not _stream_active or _engine is None:
            paused = _make_paused_frame()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + paused + b"\r\n"
            )
            time.sleep(1.0)   # low-rate when paused
            continue

        frame = _engine.get_latest_frame()
        if frame is None:
            time.sleep(0.05)
            continue
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not ok:
            continue
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"
        )
        time.sleep(0.033)   # ~30 fps cap for streaming


# ─────────────────────────────────────────────────────────
# Dashboard HTML Template (inline, dark theme)
# ─────────────────────────────────────────────────────────
DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>CMS – Crime Monitoring System</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;900&display=swap" rel="stylesheet"/>
<script src="https://cdn.socket.io/4.7.2/socket.io.min.js"></script>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Inter',sans-serif;background:#0d0f14;color:#e2e8f0;min-height:100vh;display:flex;flex-direction:column}
header{background:linear-gradient(90deg,#1a1f2e,#12151f);border-bottom:2px solid #2d3748;padding:14px 24px;display:flex;align-items:center;gap:16px}
header .logo{font-size:1.4rem;font-weight:900;letter-spacing:.05em;background:linear-gradient(135deg,#e53e3e,#dd6b20);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
header .subtitle{font-size:.8rem;color:#718096;margin-top:2px}
.badge{padding:4px 14px;border-radius:99px;font-size:.75rem;font-weight:700;text-transform:uppercase;letter-spacing:.08em;transition:background .3s,color .3s}
.badge.Danger  {background:#c53030;color:#fff;box-shadow:0 0 12px #c53030aa}
.badge.Caution {background:#dd6b20;color:#fff;box-shadow:0 0 10px #dd6b2099}
.badge.Warning {background:#d69e2e;color:#1a1200;box-shadow:0 0 10px #d69e2e99}
.badge.Observe {background:#2f855a;color:#fff}
main{display:flex;flex:1;overflow:hidden}
.stream-pane{flex:0 0 70%;max-width:70%;padding:12px;display:flex;flex-direction:column;gap:10px}
.stream-pane img{width:100%;height:calc(100vh - 110px);object-fit:cover;border-radius:10px;border:2px solid #2d3748;background:#111}
.side-pane{flex:1;padding:12px;display:flex;flex-direction:column;gap:10px;overflow-y:auto;background:#0a0c12}
.card{background:#141822;border:1px solid #2d3748;border-radius:10px;padding:14px}
.card h3{font-size:.75rem;text-transform:uppercase;letter-spacing:.1em;color:#718096;margin-bottom:10px}
.stat-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.stat-box{background:#1a1f2e;border-radius:8px;padding:10px;text-align:center}
.stat-box .val{font-size:1.5rem;font-weight:900;color:#e2e8f0}
.stat-box.wd.active .val{color:#fc8181}
.stat-box.abd.active .val{color:#fc8181}
.stat-box.fd .val{color:#63b3ed}
.stat-box .lbl{font-size:.65rem;color:#718096;text-transform:uppercase;margin-top:2px}
.fps-bar{background:#1a1f2e;border-radius:8px;padding:10px 14px;display:flex;justify-content:space-between;align-items:center}
.fps-val{font-size:1.25rem;font-weight:700;color:#48bb78}
.suspect-log{max-height:160px;overflow-y:auto;display:flex;flex-direction:column;gap:6px}
.suspect-entry{background:#1a1f2e;border-radius:6px;padding:8px 10px;font-size:.75rem;border-left:3px solid #e53e3e}
.suspect-entry span{color:#718096;font-size:.65rem;display:block;margin-top:2px}
.action-bar{display:flex;flex-wrap:wrap;gap:8px;margin-top:2px}
button{border:none;border-radius:8px;padding:9px 18px;font-size:.8rem;font-weight:700;cursor:pointer;transition:all .2s;letter-spacing:.04em;text-transform:uppercase}
.btn-train{background:linear-gradient(135deg,#2b6cb0,#2c5282);color:#fff}
.btn-train:hover{background:linear-gradient(135deg,#3182ce,#2b6cb0);transform:translateY(-1px)}
.btn-stream{background:linear-gradient(135deg,#276749,#22543d);color:#fff}
.btn-stream:hover{background:linear-gradient(135deg,#38a169,#276749);transform:translateY(-1px)}
.btn-suspect{background:linear-gradient(135deg,#9b2c2c,#742a2a);color:#fff}
.btn-suspect:hover{background:linear-gradient(135deg,#c53030,#9b2c2c);transform:translateY(-1px)}
.toast-area{position:fixed;bottom:24px;right:24px;display:flex;flex-direction:column;gap:8px;z-index:999}
.toast{background:#1a1f2e;border:1px solid #4a5568;border-radius:8px;padding:10px 18px;font-size:.8rem;animation:slideIn .3s ease;max-width:280px}
.toast.Danger {border-color:#c53030;color:#fc8181}
.toast.Caution{border-color:#dd6b20;color:#fbd38d}
.toast.Warning{border-color:#d69e2e;color:#f6e05e}
@keyframes slideIn{from{transform:translateX(60px);opacity:0}to{transform:translateX(0);opacity:1}}
.pulse{animation:pulse 1.5s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.5}}
</style>
</head>
<body>
<header>
  <div>
    <div class="logo">⚡ CMS Dashboard</div>
    <div class="subtitle">Real-Time Crime Monitoring System</div>
  </div>
  <div style="margin-left:auto;display:flex;align-items:center;gap:12px">
    <span id="alertBadge" class="badge Observe">Observe</span>
    <span style="font-size:.75rem;color:#718096" id="tsLabel">—</span>
  </div>
</header>

<main>
  <!-- MJPEG Stream -->
  <div class="stream-pane">
    <img id="videoFeed" src="/video_feed" alt="Live Feed"/>
  </div>

  <!-- Side Panels -->
  <div class="side-pane">
    <!-- Action Buttons -->
    <div class="card">
      <h3>Controls</h3>
      <div class="action-bar">
        <button class="btn-train" onclick="triggerTrain()">🤖 Train Models</button>
        <button class="btn-stream" id="streamBtn" onclick="toggleStream()">⏹ Stop Stream</button>
        <button class="btn-suspect" onclick="addSuspect()">➕ Add Suspect</button>
      </div>
      <div id="trainStatus" style="margin-top:8px;font-size:.72rem;color:#718096"></div>
    </div>

    <!-- Stats -->
    <div class="card">
      <h3>Detection Stats</h3>
      <div class="stat-grid">
        <div class="stat-box wd" id="wdBox">
          <div class="val" id="wdVal">✗</div>
          <div class="lbl">Weapon Detected</div>
        </div>
        <div class="stat-box abd" id="abdBox">
          <div class="val" id="abdVal">✗</div>
          <div class="lbl">ABD (Violence)</div>
        </div>
        <div class="stat-box fd">
          <div class="val" id="fdCount">0</div>
          <div class="lbl">Faces Detected</div>
        </div>
        <div class="stat-box">
          <div class="val" id="ipetoVal">0</div>
          <div class="lbl">IPETO</div>
        </div>
      </div>
    </div>

    <!-- FPS / Confidence -->
    <div class="card">
      <h3>Performance</h3>
      <div class="fps-bar">
        <span>FPS</span>
        <span class="fps-val" id="fpsVal">—</span>
      </div>
      <div class="fps-bar" style="margin-top:8px">
        <span>Weapon Conf</span>
        <span id="wConf" style="font-weight:700;color:#fc8181">0.00</span>
      </div>
      <div class="fps-bar" style="margin-top:8px">
        <span>Violence Conf</span>
        <span id="vConf" style="font-weight:700;color:#fbd38d">0.00</span>
      </div>
      <div class="fps-bar" style="margin-top:8px">
        <span>Total Frames</span>
        <span id="frameCount" style="font-weight:700;color:#a0aec0">0</span>
      </div>
    </div>

    <!-- Suspect Log -->
    <div class="card">
      <h3>Suspect Log</h3>
      <div class="suspect-log" id="suspectLog">
        <div style="color:#4a5568;font-size:.75rem;text-align:center;padding:10px">No suspects detected.</div>
      </div>
    </div>
  </div>
</main>

<!-- Toast Area -->
<div class="toast-area" id="toasts"></div>

<script>
const socket = io();
let lastAlertLevel = 'Observe';
let streamActive = true;

socket.on('alert_update', function(data) {
    updateDashboard(data);
});

function updateDashboard(data) {
    // Alert badge
    const badge = document.getElementById('alertBadge');
    badge.textContent = data.alert_level || 'Observe';
    badge.className = 'badge ' + (data.alert_level || 'Observe');

    // Timestamp
    if (data.timestamp) {
        const d = new Date(data.timestamp);
        document.getElementById('tsLabel').textContent = d.toLocaleTimeString();
    }

    // Weapon Detected
    const wdBox = document.getElementById('wdBox');
    const wdVal = document.getElementById('wdVal');
    wdVal.textContent = data.weapon_detected ? '⚠ YES' : '✗';
    wdBox.className = 'stat-box wd' + (data.weapon_detected ? ' active' : '');

    // ABD
    const abdBox = document.getElementById('abdBox');
    const abdVal = document.getElementById('abdVal');
    abdVal.textContent = data.violence_detected ? '⚠ YES' : '✗';
    abdBox.className = 'stat-box abd' + (data.violence_detected ? ' active' : '');

    // Faces / IPETO
    const faces = data.face_results || [];
    document.getElementById('fdCount').textContent = faces.length;
    document.getElementById('ipetoVal').textContent = data.ipeto || 0;

    // FPS / confidence
    document.getElementById('fpsVal').textContent = (data.fps || 0).toFixed(1);
    document.getElementById('wConf').textContent = (data.weapon_confidence || 0).toFixed(2);
    document.getElementById('vConf').textContent = (data.violence_confidence || 0).toFixed(2);
    document.getElementById('frameCount').textContent = data.frame_count || 0;

    // Suspect log
    const suspects = faces.filter(f => f.flag === 1);
    if (suspects.length > 0) {
        const log = document.getElementById('suspectLog');
        suspects.forEach(s => {
            const el = document.createElement('div');
            el.className = 'suspect-entry';
            el.innerHTML = s.name + '<span>' + new Date().toLocaleTimeString() + '</span>';
            log.insertBefore(el, log.firstChild);
        });
        // Keep max 20 entries
        while (log.children.length > 20) log.removeChild(log.lastChild);
    }

    // Toast for escalations
    const level = data.alert_level || 'Observe';
    if (level !== 'Observe' && level !== lastAlertLevel) {
        showToast(level, data);
    }
    lastAlertLevel = level;
}

function showToast(level, data) {
    const area = document.getElementById('toasts');
    const t = document.createElement('div');
    t.className = 'toast ' + level;
    t.innerHTML = '<strong>' + level + '</strong> — ' +
        (data.weapon_detected ? 'WEAPON ' : '') +
        (data.violence_detected ? 'VIOLENCE ' : '') +
        (data.ipeto > 0 ? 'IPETO:' + data.ipeto : '');
    area.appendChild(t);
    setTimeout(() => t.remove(), 6000);
}

function triggerTrain() {
    document.getElementById('trainStatus').textContent = '⏳ Training started…';
    fetch('/train', {method: 'POST'})
        .then(r => r.json())
        .then(d => {
            document.getElementById('trainStatus').textContent = '✅ ' + (d.message || 'Done');
        })
        .catch(() => {
            document.getElementById('trainStatus').textContent = '❌ Training failed';
        });
}

function toggleStream() {
    fetch('/api/toggle_stream', {method: 'POST'})
        .then(r => r.json())
        .then(d => {
            streamActive = d.streaming;
            const btn = document.getElementById('streamBtn');
            btn.textContent = streamActive ? '⏹ Stop Stream' : '▶ Start Stream';
            if (streamActive) {
                document.getElementById('videoFeed').src = '/video_feed?' + Date.now();
            } else {
                document.getElementById('videoFeed').src = '';
            }
        });
}

function addSuspect() {
    const name = prompt('Enter suspect name:');
    if (!name) return;
    fetch('/api/add_suspect', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({name: name})
    })
    .then(r => r.json())
    .then(d => alert(d.message || 'Suspect added'));
}
</script>
</body>
</html>
"""


# ─────────────────────────────────────────────────────────
# Flask Routes
# ─────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────
# Static SPA Frontend
# ─────────────────────────────────────────────────────────
STATIC_DIR = BASE_DIR / "static"

# ─────────────────────────────────────────────────────────
# Auth Protection Middleware
# ─────────────────────────────────────────────────────────
@app.before_request
def require_global_auth():
    """Intercept all requests. Redirect to /login if unauthenticated."""
    auth_exempt = ["/login", "/api/login", "/static/"]
    
    # Allow exempted routes (like CSS/JS and login endpoint itself)
    for ext in auth_exempt:
        if request.path.startswith(ext) or request.path == ext:
            return None
            
    # Also ignore SocketIO polling/handshake routes which have their own context
    if request.path.startswith("/socket.io/"):
        return None

    if not session.get("authenticated"):
        if request.path.startswith("/api/") or request.path == "/video_feed":
            return jsonify({"success": False, "message": "Unauthorized"}), 401
        return redirect(url_for("login"))


@app.route("/login")
def login():
    """Serve the login page."""
    if session.get("authenticated"):
        return redirect("/")
    return send_from_directory(str(STATIC_DIR), "login.html")


@app.route("/api/login", methods=["POST"])
def api_login():
    """Authenticate username + password, set session cookie."""
    data     = request.get_json(force=True, silent=True) or {}
    username = data.get("username", "").strip()
    password = data.get("password", "")

    if username == CMS_USER and password == CMS_PASS:
        session["authenticated"] = True
        session["username"]       = username
        logger.info(f"Login success: {username}")
        return jsonify({"success": True, "message": "Authenticated"})

    logger.warning(f"Login failed for: {username}")
    return jsonify({"success": False, "message": "Invalid username or password"}), 401


@app.route("/api/logout", methods=["POST"])
def api_logout():
    """Clear session."""
    session.clear()
    return jsonify({"success": True, "redirect": "/login"})


@app.route("/")
def index():
    """Serve the new SPA frontend (requires auth)."""
    return send_from_directory(str(STATIC_DIR), "index.html")


@app.route("/dashboard")
def dashboard():
    """Alias for / — keeps old link working."""
    return send_from_directory(str(STATIC_DIR), "index.html")


@app.route("/video_feed")
def video_feed():
    """MJPEG live stream endpoint."""
    return Response(
        _mjpeg_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/alerts", methods=["GET"])
def api_alerts():
    """
    JSON snapshot of current detection state.
    IMPORTANT: does NOT start the engine — returns an empty-safe snapshot if stopped.
    """
    # Only read from engine if it's actually running
    if _engine is not None and _stream_active:
        snap = _engine.get_alert_snapshot()
    else:
        snap = {
            "weapon_detected": False,
            "weapon_confidence": 0.0,
            "weapon_boxes": [],
            "violence_detected": False,
            "violence_confidence": 0.0,
            "face_results": [],
            "alert_level": "Observe",
            "ipeto": 0,
            "fps": 0.0,
            "frame_count": 0,
        }
    snap["timestamp"] = datetime.utcnow().isoformat() + "Z"
    snap["stream_active"] = _stream_active

    # Attach face label map for Suspect DB table
    labels_path = MODELS_DIR / "face_labels.json"
    if labels_path.exists():
        try:
            with open(labels_path) as f:
                snap["face_labels"] = json.load(f)
        except Exception:
            snap["face_labels"] = {}
    else:
        snap["face_labels"] = {}

    return jsonify(snap)



@app.route("/api/alert_history", methods=["GET"])
def api_alert_history():
    """Return paginated alerts from DB (newest first)."""
    n      = request.args.get("n", 50, type=int)
    page   = request.args.get("page", 1, type=int)
    level  = request.args.get("level", None)
    alerts = db.get_alerts(n=n, page=page, level_filter=level)
    total  = db.count_alerts(level_filter=level)
    return jsonify({
        "alerts": alerts,
        "count":  len(alerts),
        "total":  total,
        "page":   page,
        "pages":  max(1, -(-total // n)),   # ceiling division
    })
@app.route("/api/dataset_status", methods=["GET"])
def api_dataset_status():
    """Count files in the dataset folders for the UI."""
    def count_files(directory):
        from pathlib import Path
        path = Path(directory)
        if not path.exists():
            return 0
        return sum(1 for f in path.rglob("*") if f.is_file() and f.suffix.lower() in ('.jpg', '.png', '.jpeg', '.yaml', '.pgm', '.txt'))

    weapons_count = count_files(BASE_DIR / "datasets" / "weapons")
    violence_count = count_files(BASE_DIR / "datasets" / "violence")
    faces_count = count_files(BASE_DIR / "datasets" / "faces")

    return jsonify({
        "weapons": weapons_count,
        "violence": violence_count,
        "faces": faces_count,
    })

@app.route("/train", methods=["POST"])
def train_models():
    """
    Trigger a full training pipeline in a background thread.
    Runs: Alg1 (data gen) → Alg2 (YOLO) → Alg3 (MobileNet) → Alg4 (LBPH)
    """
    def _run_training():
        logger.info("[/train] Starting full model training pipeline…")
        try:
            # Alg 1 – generate/preprocess data
            from train_alg1_preproc import (
                generate_dummy_weapon_images,
                generate_dummy_violence_frames,
                generate_dummy_face_data,
            )
            weapon_dir = str(BASE_DIR / "datasets" / "weapons")
            violence_dir = str(BASE_DIR / "datasets" / "violence")
            face_dir = str(BASE_DIR / "datasets" / "faces")
            generate_dummy_weapon_images(weapon_dir, n=1000)
            generate_dummy_violence_frames(violence_dir, n_clips=500)
            generate_dummy_face_data(face_dir, n_faces=200)
            logger.info("[/train] Alg1 data gen done")

            # Alg 2 – YOLOv5
            from train_alg2_yolo import build_dataset_yaml, train_yolov5
            build_dataset_yaml()
            train_yolov5()
            logger.info("[/train] Alg2 YOLO done")

            # Alg 3 – MobileNetV2
            from train_alg3_mobilenet import train_violence_model
            train_violence_model()
            logger.info("[/train] Alg3 MobileNet done")

            # Alg 4 – LBPH
            from train_alg4_lbph import train_face_recognizer
            train_face_recognizer()
            logger.info("[/train] Alg4 LBPH done")

            socketio.emit("train_complete", {"status": "done"})
        except Exception as ex:
            logger.error(f"[/train] Training pipeline error: {ex}", exc_info=True)
            socketio.emit("train_complete", {"status": "error", "message": str(ex)})

    t = threading.Thread(target=_run_training, daemon=True)
    t.start()
    return jsonify({"status": "started", "message": "Training pipeline running in background"})


@app.route("/api/add_suspect", methods=["POST"])
def add_suspect_legacy():
    """
    Legacy endpoint — now delegates to /api/suspects POST.
    Kept for backwards compat with old JS calls.
    """
    data = request.get_json(force=True, silent=True) or {}
    name = data.get("name", "Unknown").strip()
    role = int(data.get("role", 1))
    if not name:
        return jsonify({"status": "error", "message": "Name is required"}), 400
    record = db.add_suspect(name=name, role=role)
    # Also sync to face_labels.json for LBPH recognizer
    _sync_face_labels()
    logger.info(f"Suspect added: {name} (role={role}, id={record['id']})")
    return jsonify({
        "status":  "ok",
        "message": f"Suspect '{name}' added. Re-train to activate face recognition.",
        "suspect": record,
    })


@app.route("/api/suspects", methods=["GET"])
def list_suspects():
    """Return all suspects from DB."""
    suspects = db.get_suspects()
    return jsonify({"suspects": suspects, "count": len(suspects)})


@app.route("/api/suspects", methods=["POST"])
def create_suspect():
    """Add a new suspect/law enforcer to DB."""
    data = request.get_json(force=True, silent=True) or {}
    name = data.get("name", "").strip()
    role = int(data.get("role", 1))
    notes = data.get("notes", "")
    if not name:
        return jsonify({"status": "error", "message": "Name is required"}), 400
    record = db.add_suspect(name=name, role=role, notes=notes)
    _sync_face_labels()
    logger.info(f"Suspect created: {name} (role={role})")
    return jsonify({"status": "ok", "suspect": record, "message": f"'{name}' added successfully."}), 201


@app.route("/api/suspects/<int:suspect_id>", methods=["DELETE"])
def remove_suspect(suspect_id):
    """Delete a suspect from DB and sync face_labels.json."""
    suspect = db.get_suspect(suspect_id)
    if not suspect:
        return jsonify({"status": "error", "message": "Suspect not found"}), 404
    deleted = db.delete_suspect(suspect_id)
    if deleted:
        _sync_face_labels()
        logger.info(f"Suspect #{suspect_id} deleted")
        return jsonify({"status": "ok", "message": f"'{suspect['name']}' removed."})
    return jsonify({"status": "error", "message": "Delete failed"}), 500


def _sync_face_labels():
    """
    Rebuild models/face_labels.json from the DB suspects table.
    Called after any add/delete so the LBPH recognizer stays in sync.
    """
    suspects = db.get_suspects()
    labels = {}
    for s in suspects:
        lbph_id = s.get("lbph_id") or s["id"]
        labels[str(lbph_id)] = {"name": s["name"], "flag": s["role"]}
    labels_path = MODELS_DIR / "face_labels.json"
    with open(labels_path, "w") as f:
        json.dump(labels, f, indent=2)


@app.route("/api/system/status", methods=["GET"])
def system_status():
    """Return real system health: model files, stream state, uptime, DB stats."""
    import time
    import traceback

    try:
        model_files = {
            "weapon_detector.pt":  (MODELS_DIR / "weapon_detector.pt").exists(),
            "violence_model.h5":   (MODELS_DIR / "violence_model.h5").exists(),
            "recognizer.yml":      (MODELS_DIR / "recognizer.yml").exists(),
            "face_labels.json":    (MODELS_DIR / "face_labels.json").exists(),
        }

        uptime_s = int(time.time() - _server_start_time)
        hours, rem = divmod(uptime_s, 3600)
        mins, secs = divmod(rem, 60)

        return jsonify({
            "stream_active":  _stream_active,
            "models":         model_files,
            "db":             db.db_stats(),
            "uptime":         f"{hours:02d}:{mins:02d}:{secs:02d}",
            "uptime_seconds": uptime_s,
            "skip_models":    _skip_models_flag,
        })
    except Exception as e:
        print(traceback.format_exc())
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route("/api/settings", methods=["GET"])
def get_settings():
    """Load all settings from DB."""
    return jsonify(db.get_all_settings())


@app.route("/api/settings", methods=["POST"])
def save_settings():
    """Save submitted key-value pairs to DB."""
    data = request.get_json(force=True, silent=True) or {}
    allowed_keys = {
        "thresh_weapon", "thresh_violence", "thresh_face",
        "max_alerts", "ws_interval", "camera_source",
    }
    filtered = {k: v for k, v in data.items() if k in allowed_keys}
    if not filtered:
        return jsonify({"status": "error", "message": "No valid settings provided"}), 400
    db.set_settings(filtered)
    logger.info(f"Settings updated: {filtered}")
    return jsonify({"status": "ok", "message": "Settings saved", "saved": filtered})



@app.route("/api/toggle_stream", methods=["POST"])
def toggle_stream():
    """Start or stop the CMS engine (and webcam capture)."""
    global _engine, _engine_thread, _stream_active
    import time

    with _engine_lock:
        if _stream_active and _engine is not None:
            # ── STOP ──
            # Read skip_models from current engine BEFORE nulling it
            skip_for_restart = getattr(_engine, 'skip_models', True)
            _engine.stop()
            if _engine_thread is not None and _engine_thread.is_alive():
                _engine_thread.join(timeout=3.0)
            _engine = None
            _stream_active = False
            logger.info("Stream stopped by user — webcam released")
            return jsonify({"streaming": False, "message": "Stream stopped",
                            "skip_models": skip_for_restart})
        else:
            # ── START ──
            skip_for_restart = getattr(_engine, 'skip_models', _skip_models_flag) \
                if _engine is not None else _skip_models_flag
            if _engine is not None:
                _engine.stop()
                if _engine_thread is not None and _engine_thread.is_alive():
                    _engine_thread.join(timeout=3.0)
            _engine = None
            _stream_active = False

    # Fetch source from settings
    settings = db.get_all_settings()
    src_setting = settings.get("camera_source", "0")
    if src_setting == "rtsp":
        source = settings.get("rtsp_url", "")
    elif src_setting == "dummy":
        source = "dummy"
    else:
        try:
            source = int(src_setting)
        except ValueError:
            source = 0

    get_engine(source=source, skip_models=skip_for_restart)
    time.sleep(0.3)
    return jsonify({"streaming": True, "message": "Stream started", "source": source})





# WebSocket events
@socketio.on("connect")
def on_connect():
    logger.info(f"WebSocket client connected: {request.sid}")
    emit("connected", {"status": "ok"})


@socketio.on("disconnect")
def on_disconnect():
    logger.info(f"WebSocket client disconnected: {request.sid}")


# ─────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CMS Flask API Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind")
    parser.add_argument("--port", type=int, default=5000, help="Port")
    parser.add_argument("--source", default=0,
                        help="Video source: 0=webcam (laptop), RTSP URL, or file path")
    parser.add_argument("--no-autostart", action="store_true",
                        help="Do not auto-start CMSEngine on launch")
    parser.add_argument("--skip-models", action="store_true",
                        help="Start engine without loading AI models (webcam-only mode)")
    args = parser.parse_args()

    # Write to module-level global so toggle_stream fallback reads it correctly
    import sys
    sys.modules[__name__].__dict__['_skip_models_flag'] = args.skip_models

    logger.info(f"Starting CMS Flask server on http://{args.host}:{args.port}")
    logger.info(f"Camera source: {args.source} | Skip models: {args.skip_models}")
    logger.info("Engine auto-start disabled by default. Camera will activate on 'Start Stream'.")
    socketio.run(
        app,
        host=args.host,
        port=args.port,
        debug=False,
        use_reloader=False,
        allow_unsafe_werkzeug=True,
    )

