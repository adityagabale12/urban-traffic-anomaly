# ============================================================
# Dockerfile — Urban Traffic Anomaly Detection
# Multi-stage build: lightweight production image
# ============================================================

# ── Build stage ────────────────────────────────────────────────
FROM python:3.10-slim AS builder

WORKDIR /app

# System dependencies for OpenCV and PyTorch
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── Production stage ───────────────────────────────────────────
FROM python:3.10-slim AS production

WORKDIR /app

# Copy system libraries from builder
COPY --from=builder /usr/lib/x86_64-linux-gnu /usr/lib/x86_64-linux-gnu
COPY --from=builder /usr/local/lib/python3.10/site-packages /usr/local/lib/python3.10/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy project source
COPY . .

# Create output directories
RUN mkdir -p outputs/videos outputs/csv outputs/reports outputs/plots logs \
             models/pretrained models/custom data/raw data/processed

# ── Environment ────────────────────────────────────────────────
ENV PYTHONPATH=/app
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Streamlit dashboard port
EXPOSE 8501

# Default: launch dashboard
CMD ["streamlit", "run", "src/visualization/dashboard.py", \
     "--server.port=8501", "--server.address=0.0.0.0", \
     "--browser.gatherUsageStats=false"]
