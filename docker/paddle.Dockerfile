# GPU image for pass 1 (PP-OCRv5 detection with two detectors and PP-DocLayout) and for the
# PP-OCRv5 bakeoff baseline. Uses the CUDA 12.9 build of PaddlePaddle, which supports Blackwell
# GPUs (sm_120, e.g. RTX 5080). Paddle's package index is missing some NVIDIA packages
# (e.g. nvidia-nccl-cu12==2.28.3), so PyPI is added as a fallback. The pip cache mount keeps the
# downloaded wheels (about 5 GB) between builds.
FROM nvidia/cuda:12.9.1-cudnn-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN python3.12 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install paddlepaddle-gpu==3.4.0 \
        -i https://www.paddlepaddle.org.cn/packages/stable/cu129/ \
        --extra-index-url https://pypi.org/simple
COPY docker/paddle-requirements.txt /tmp/req.txt
RUN --mount=type=cache,target=/root/.cache/pip pip install -r /tmp/req.txt
ENV PYTHONPATH=/app PYTHONUNBUFFERED=1 \
    PADDLE_PDX_MODEL_SOURCE=huggingface \
    PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True \
    FLAGS_allocator_strategy=auto_growth
WORKDIR /app
