# Reproducible environment for the Vision Mamba purification pipeline.
# CPU-friendly by default; for GPU, use an nvidia/cuda base image and the matching
# CUDA torch build, then run with `--gpus all`.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
        git build-essential && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install torch torchvision numpy pyyaml matplotlib

COPY . .

# Default: run the end-to-end smoke test.
CMD ["bash", "scripts/run_smoke.sh"]
