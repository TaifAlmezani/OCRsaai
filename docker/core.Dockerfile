# CPU-only image for ingest, the VLM passes (HTTP clients), voting, writing, push and QA.
FROM python:3.12.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY docker/core-requirements.txt /tmp/req.txt
RUN pip install --no-cache-dir -r /tmp/req.txt
ENV PYTHONPATH=/app PYTHONUNBUFFERED=1
WORKDIR /app
