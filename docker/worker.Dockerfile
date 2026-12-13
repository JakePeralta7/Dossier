FROM python:3.14-slim@sha256:38252129834048ebaf378a26f982717f92dc6328708291e8638eb3d9c5940e58 AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# CUDA 12 runtime libraries for onnxruntime-gpu (pip nvidia-* wheels);
# the ASD CUDA provider dlopens these at session creation.
ENV LD_LIBRARY_PATH=/app/.venv/lib/python3.14/site-packages/nvidia/cublas/lib:/app/.venv/lib/python3.14/site-packages/nvidia/cudnn/lib:/app/.venv/lib/python3.14/site-packages/nvidia/cuda_runtime/lib:/app/.venv/lib/python3.14/site-packages/nvidia/curand/lib:/app/.venv/lib/python3.14/site-packages/nvidia/cufft/lib:/app/.venv/lib/python3.14/site-packages/nvidia/cusparse/lib:/app/.venv/lib/python3.14/site-packages/nvidia/cusolver/lib:/app/.venv/lib/python3.14/site-packages/nvidia/nvjitlink/lib
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
# Local onnxruntime shim (path source in the lock) must be present
# before any uv sync below builds it.
COPY third_party ./third_party

FROM base AS dev
RUN uv sync --frozen --extra dev --extra worker --extra asr
COPY app ./app
# Match the runtime user so dev workers write the same owner as production and
# as the filmcraft image (which has no separate dev target).
RUN groupadd --gid 10001 dossier \
    && useradd --uid 10001 --gid dossier --create-home --shell /usr/sbin/nologin dossier \
    && mkdir -p /data/uploads /data/datasets /data/models /data/runs /data/exports /data/resources /config \
    && chown -R dossier:dossier /app /data /config
USER dossier
ENV HOME=/tmp UV_CACHE_DIR=/tmp/uv-cache \
    XDG_CACHE_HOME=/tmp/.cache \
    XDG_CONFIG_HOME=/tmp/.config \
    XDG_DATA_HOME=/tmp/.local/share \
    XDG_STATE_HOME=/tmp/.local/state
CMD ["uv", "run", "arq", "app.queue.settings.WorkerSettings"]

# Dev GPU worker: the dev extras plus the worker-gpu CUDA runtime
# libraries. The dev overlay's worker-gpu service targets this stage so
# local ASD runs keep the CUDA provider the prod gpu stage ships; the
# plain dev target (cpu worker) is unchanged and carries no CUDA libs.
FROM base AS dev-gpu
RUN uv sync --frozen --extra dev --extra worker --extra asr --extra worker-gpu
COPY app ./app
RUN groupadd --gid 10001 dossier \
    && useradd --uid 10001 --gid dossier --create-home --shell /usr/sbin/nologin dossier \
    && mkdir -p /data/uploads /data/datasets /data/models /data/runs /data/exports /data/resources /config \
    && chown -R dossier:dossier /app /data /config
USER dossier
ENV HOME=/tmp UV_CACHE_DIR=/tmp/uv-cache \
    XDG_CACHE_HOME=/tmp/.cache \
    XDG_CONFIG_HOME=/tmp/.config \
    XDG_DATA_HOME=/tmp/.local/share \
    XDG_STATE_HOME=/tmp/.local/state
CMD ["uv", "run", "arq", "app.queue.settings.WorkerSettings"]

FROM base AS runtime
RUN uv sync --frozen --no-dev --extra worker --extra asr
COPY app ./app
# Runtime user. The /data directories must exist in the image: a named volume
# inherits their ownership on first use, so the non-root user can write them.
RUN groupadd --gid 10001 dossier \
    && useradd --uid 10001 --gid dossier --create-home --shell /usr/sbin/nologin dossier \
    && mkdir -p /data/uploads /data/datasets /data/models /data/runs /data/exports /data/resources /config \
    && chown -R dossier:dossier /app /data /config
USER dossier
# The runtime container is read-only apart from /tmp: uv must not sync (the
# image is built from the lock) and its cache belongs on the tmpfs.
ENV UV_NO_SYNC=1 UV_CACHE_DIR=/tmp/uv-cache
CMD ["uv", "run", "arq", "app.queue.settings.WorkerSettings"]

# GPU runtime: same worker+asr extras as runtime, plus the worker-gpu
# extra (CUDA 12 runtime libraries). The onnxruntime distribution is
# identical in both images (shim -> onnxruntime-gpu); only this stage
# carries the multi-GB CUDA libs the provider dlopens. The cpu
# runtime image therefore falls back to CPU sessions everywhere.
FROM base AS gpu
RUN uv sync --frozen --no-dev --extra worker --extra asr --extra worker-gpu
COPY app ./app
RUN groupadd --gid 10001 dossier \
    && useradd --uid 10001 --gid dossier --create-home --shell /usr/sbin/nologin dossier \
    && mkdir -p /data/uploads /data/datasets /data/models /data/runs /data/exports /data/resources /config \
    && chown -R dossier:dossier /app /data /config
USER dossier
ENV UV_NO_SYNC=1 UV_CACHE_DIR=/tmp/uv-cache
CMD ["uv", "run", "arq", "app.queue.settings.WorkerSettings"]
