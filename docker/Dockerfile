FROM python:3.9-slim

ARG BIOMEDPARSE_REVISION=db5c10782dab2377db4f68bbc03f71c54572e51b

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CUDA_VISIBLE_DEVICES="" \
    BIOMEDPARSE_CPU_THREADS=8 \
    BIOMEDPARSE_HOME=/opt/BiomedParse \
    HF_HOME=/data/huggingface \
    HUGGINGFACE_HUB_CACHE=/data/huggingface/hub

RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential gcc g++ \
    libglib2.0-0 libgl1 libgomp1 \
    libjpeg62-turbo-dev zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

RUN git init /opt/BiomedParse \
    && git -C /opt/BiomedParse remote add origin https://github.com/microsoft/BiomedParse.git \
    && git -C /opt/BiomedParse fetch --depth 1 --filter=blob:none origin "${BIOMEDPARSE_REVISION}" \
    && git -C /opt/BiomedParse sparse-checkout init --cone \
    && git -C /opt/BiomedParse sparse-checkout set \
        configs datasets inference_utils modeling pipeline trainer utilities \
    && git -C /opt/BiomedParse checkout --detach FETCH_HEAD

WORKDIR /opt/BiomedParse

RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel

RUN python -m pip install --no-cache-dir \
    torch==2.4.0 torchvision==0.19.0 \
    --index-url https://download.pytorch.org/whl/cpu

RUN python -m pip install --no-cache-dir \
    accelerate==0.23.0 \
    antlr4-python3-runtime==4.9.3 \
    appdirs==1.4.4 \
    open-clip-torch==2.26.1 \
    cloudpickle==3.0.0 \
    cython==3.0.2 \
    einops==0.8.0 \
    ftfy==6.1.1 \
    fvcore==0.1.5.post20221221 \
    hjson==3.1.0 \
    huggingface-hub==0.17.3 \
    hydra-core==1.3.2 \
    imageio==2.35.1 \
    iopath==0.1.9 \
    json-tricks==3.17.3 \
    kornia==0.7.0 \
    mup==1.0.0 \
    ninja==1.11.1.1 \
    nltk==3.8.1 \
    numpy==1.23.1 \
    omegaconf==2.3.0 \
    opencv-python-headless==4.8.1.78 \
    pandas==2.0.3 \
    pillow==9.4.0 \
    portalocker==2.10.1 \
    pycocotools==2.0.7 \
    pydantic==1.10.18 \
    pydot==3.0.1 \
    regex==2023.10.3 \
    scipy \
    scikit-image==0.21.0 \
    scikit-learn==1.3.1 \
    sentencepiece==0.1.99 \
    tabulate==0.9.0 \
    termcolor==2.4.0 \
    timm==0.4.12 \
    tokenizers==0.14.1 \
    transformers==4.34.0 \
    vision-datasets==0.2.2 \
    yacs==0.1.8 \
    mpi4py-mpich==3.1.5

RUN python -m pip install --no-cache-dir --no-build-isolation \
    git+https://github.com/MaureenZOU/detectron2-xyz.git

RUN python -m pip install --no-cache-dir \
    git+https://github.com/cocodataset/panopticapi.git \
    git+https://github.com/openai/CLIP.git

WORKDIR /app
COPY biomedparse_worker.py /app/biomedparse_worker.py

CMD ["python", "/app/biomedparse_worker.py"]
