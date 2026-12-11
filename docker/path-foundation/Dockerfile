FROM python:3.12-slim

ARG PATH_FOUNDATION_SOURCE_REVISION=8d414244d17b9fd524b834a5abd4db5f28b59ed3

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH_FOUNDATION_CHECKPOINT_PATH=/data/checkpoints/path-foundation \
    PATH_FOUNDATION_CHECKPOINT_REVISION=not-provisioned \
    PATH_FOUNDATION_DEVICE=cpu

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --shell /bin/bash ordin
WORKDIR /opt/path-foundation
RUN git init /opt/path-foundation \
    && git -C /opt/path-foundation remote add origin https://github.com/Google-Health/path-foundation.git \
    && git -C /opt/path-foundation fetch --depth 1 origin "${PATH_FOUNDATION_SOURCE_REVISION}" \
    && git -C /opt/path-foundation checkout --detach FETCH_HEAD

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN python -m pip install --no-cache-dir -r /app/requirements.txt
COPY path_foundation_worker.py /app/path_foundation_worker.py
RUN mkdir -p /data/checkpoints /data/cache /data/artifacts \
    && chown -R ordin:ordin /app /data /opt/path-foundation

USER ordin
EXPOSE 8785
CMD ["python", "/app/path_foundation_worker.py"]
