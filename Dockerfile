# CPU by default. For an NVIDIA GPU:
#   --build-arg BASE_IMAGE=ghcr.io/ggml-org/llama.cpp:server-cuda@sha256:10d74142ccd8580406e68b1da47d449abec619627e80fb1cce10fc75734fdc3a
ARG BASE_IMAGE=ghcr.io/ggml-org/llama.cpp:server@sha256:f4f011fbe563d864a1cac994d9f12962c58ce6b2cc62eaf75da758a85e2fb6b2
FROM ${BASE_IMAGE}

# Models come first: they are large and rarely change. Nothing is downloaded at run time;
# the OCR models are inside the rapidocr package.
ADD --checksum=sha256:00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4 \
    https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf /models/
ADD --checksum=sha256:bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517 \
    https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-Q4_K_M.gguf /models/
ADD --checksum=sha256:06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439 \
    https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/370f27d7550e0def9b39c1f16d3fbaa13aa67728/Qwen3-Embedding-0.6B-Q8_0.gguf /models/

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 \
    LLAMA_SERVER=/app/llama-server MODEL_DIR=/models

WORKDIR /resume
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

# llama-server only looks for its libraries in the current folder, which is not /app here.
ENV LD_LIBRARY_PATH=/app
HEALTHCHECK NONE
ENTRYPOINT []
CMD ["python", "run.py", "--help"]
