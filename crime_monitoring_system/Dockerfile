# ─── Multi-stage Dockerfile ────────────────────────────────────────────────────
# Stage 1: Build – install heavy ML deps
FROM python:3.10-slim AS builder

WORKDIR /build
COPY requirements.txt .

# Install system deps for OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps into /install for copy to final stage
RUN pip install --no-cache-dir --prefix=/install \
    flask==3.0.0 \
    flask-socketio==5.3.6 \
    opencv-python==4.9.0.80 \
    opencv-contrib-python==4.9.0.80 \
    ultralytics==8.2.0 \
    torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cpu \
    tensorflow==2.15.0 \
    scikit-learn==1.4.0 \
    numpy==1.26.4 \
    pandas==2.2.0 \
    Pillow==10.2.0 \
    python-socketio==5.11.0 \
    eventlet==0.35.2 \
    pyyaml==6.0.1

# ─── Stage 2: Runtime ──────────────────────────────────────────────────────────
FROM python:3.10-slim AS runtime

# System libs for OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy installed Python packages from builder
COPY --from=builder /install /usr/local

# Copy source code
COPY . .

# Create runtime directories
RUN mkdir -p models logs datasets/weapons/images/train datasets/weapons/images/val \
    datasets/weapons/labels/train datasets/weapons/labels/val \
    datasets/faces datasets/violence

# Expose Flask port
EXPOSE 5000

# Environment
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FLASK_ENV=production

# Entry: start Flask with eventlet
CMD ["python", "app.py", "--host", "0.0.0.0", "--port", "5000"]
