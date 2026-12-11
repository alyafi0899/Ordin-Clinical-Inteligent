FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ARG MEDSAM2_SOURCE_REVISION=332f30d420f1d1b08e2a79b3ae6a602458808383

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MEDSAM2_CHECKPOINT_PATH=/data/checkpoints/medsam2 \
    MEDSAM2_CHECKPOINT_REVISION=not-provisioned \
    MEDSAM2_DEVICE=cuda \
    MEDSAM2_2D_ENABLED=false

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --shell /bin/bash ordin
WORKDIR /opt/medsam2
RUN git init /opt/medsam2 \
    && git -C /opt/medsam2 remote add origin https://github.com/bowang-lab/MedSAM2.git \
    && git -C /opt/medsam2 fetch --depth 1 origin "${MEDSAM2_SOURCE_REVISION}" \
    && git -C /opt/medsam2 checkout --detach FETCH_HEAD

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN python -m pip install --timeout=120 --retries=5 --no-cache-dir -r /app/requirements.txt
ENV PYTHONPATH=/opt/medsam2 \
    MEDSAM2_CHECKPOINT_PATH=/data/checkpoints/medsam2/MedSAM2_latest.pt
RUN python -c "from sam2.build_sam import build_sam2_video_predictor_npz; print('MedSAM2 predictor import ready')"
COPY medsam2_worker.py /app/medsam2_worker.py
RUN mkdir -p /data/checkpoints /data/cache /data/artifacts \
    && chown -R ordin:ordin /app /data /opt/medsam2

USER ordin
EXPOSE 8782
CMD ["python", "/app/medsam2_worker.py"]
