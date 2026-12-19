# Exact reproducible container matching Modal eval_image for Motion-o (arXiv:2603.18856)
FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    VLLM_WORKER_MULTIPROC_METHOD=spawn \
    TOKENIZERS_PARALLELISM=false

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY modal_app/ /app/modal_app/
COPY src/ /app/src/
COPY scripts/ /app/scripts/
COPY run.sh /app/run.sh
RUN chmod +x /app/run.sh

ENTRYPOINT ["./run.sh"]
