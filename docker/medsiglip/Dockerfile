FROM pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime

ARG MEDSIGLIP_SOURCE_REVISION=56b1447e925bb2307a680c1f82d3e34655627208

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MEDSIGLIP_CHECKPOINT_PATH=/data/checkpoints/medsiglip/google-medsiglip-448 \
    MEDSIGLIP_CHECKPOINT_REVISION=not-provisioned \
    MEDSIGLIP_DEVICE=cuda

RUN useradd --create-home --shell /bin/bash ordin
WORKDIR /app
COPY model_requirements.txt /app/model_requirements.txt
RUN python -m pip install --no-cache-dir --require-hashes -r /app/model_requirements.txt
COPY medsiglip_worker.py /app/medsiglip_worker.py
RUN mkdir -p /data/checkpoints /data/cache && chown -R ordin:ordin /app /data

USER ordin
EXPOSE 8781
CMD ["python", "/app/medsiglip_worker.py"]
