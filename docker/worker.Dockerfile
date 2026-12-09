FROM python:3.14-slim@sha256:38252129834048ebaf378a26f982717f92dc6328708291e8638eb3d9c5940e58 AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./

FROM base AS dev
RUN uv sync --frozen --extra dev --extra worker
COPY app ./app
CMD ["uv", "run", "arq", "app.queue.settings.WorkerSettings"]

FROM base AS runtime
RUN uv sync --frozen --no-dev --extra worker
COPY app ./app
CMD ["uv", "run", "arq", "app.queue.settings.WorkerSettings"]
