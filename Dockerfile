# Code and pinned dependencies. Data, caches and results go to a mounted volume at /data/door01.
FROM pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime
# build-essential: triton compiles kernels at run time
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt ./
# the base image's system Python is marked externally managed (PEP 668); this container has no other use for it
RUN pip install --no-cache-dir --break-system-packages -r requirements.txt
COPY *.py run_all.sh ./
ENV PYTHONUNBUFFERED=1 \
    IN_DOCKER=1 \
    DATA_DIR=/data/door01/data \
    RESULTS_DIR=/data/door01/results \
    TABPFN_MODEL_CACHE_DIR=/data/door01/cache/tabpfn \
    HF_HOME=/data/door01/cache/hf
