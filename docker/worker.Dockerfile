FROM python:3.14-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv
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
