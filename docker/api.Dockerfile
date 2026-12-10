FROM node:24-alpine@sha256:c20202e30389495313c0525dea9595a486ff2b09dda6bdf40bf95706e2498a54 AS web-builder
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/tsconfig.json web/vite.config.ts web/index.html ./
COPY web/public ./public
COPY web/src ./src
COPY web/ui-components ./ui-components
COPY web/icons ./icons
RUN npm run build

FROM python:3.14-slim@sha256:38252129834048ebaf378a26f982717f92dc6328708291e8638eb3d9c5940e58 AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock alembic.ini README.md ./

FROM base AS dev
RUN uv sync --frozen --extra dev
COPY app ./app
COPY migrations ./migrations
COPY tools ./tools
COPY tests ./tests
COPY .importlinter ./
COPY --from=web-builder /web/dist ./app/ui
ENV DOSSIER_UI_DIR=/app/app/ui
# The dev target keeps a writable layer, but it runs as the same dossier user
# as the runtime image: a root dev API with cap_drop ALL cannot write the
# 10001-owned workspace files the worker creates (editor saves would 500).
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
CMD ["uv", "run", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS runtime
RUN uv sync --frozen --no-dev
COPY app ./app
COPY migrations ./migrations
COPY --from=web-builder /web/dist ./app/ui
ENV DOSSIER_UI_DIR=/app/app/ui
# Runtime user. The /data directories and /config must exist in the image: a
# named volume inherits their ownership on first use, so the non-root user
# can write them (the API is the only writer of the persisted settings).
RUN groupadd --gid 10001 dossier \
    && useradd --uid 10001 --gid dossier --create-home --shell /usr/sbin/nologin dossier \
    && mkdir -p /data/uploads /data/datasets /data/models /data/runs /data/exports /data/resources /config \
    && chown -R dossier:dossier /app /data /config
USER dossier
# The runtime container is read-only apart from /tmp: uv must not sync (the
# image is built from the lock) and its cache belongs on the tmpfs.
ENV UV_NO_SYNC=1 UV_CACHE_DIR=/tmp/uv-cache
CMD ["uv", "run", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
