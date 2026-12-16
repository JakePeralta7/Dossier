FROM node:24-alpine@sha256:0b019592717d952c939500c73f855a8441f7b6d0b9ad4b4cdcaf086c7de477c4 AS web-builder
# The pnpm pin must match packageManager in web/package.json.
RUN npm i -g pnpm@12.21.0
WORKDIR /web
COPY web/package.json web/pnpm-lock.yaml web/pnpm-workspace.yaml ./
RUN pnpm install --frozen-lockfile
COPY web/tsconfig.json web/vite.config.ts web/index.html ./
COPY web/public ./public
COPY web/src ./src
COPY web/ui-components ./ui-components
COPY web/icons ./icons
RUN pnpm run build

# The pinned FilmCraft 0.21.1 web build, served by the API at /editor/. The
# release is downloaded by BuildKit at build time and verified against its
# published sha256 (`ADD --checksum`), so the binary is never committed and an
# unpinned or tampered build fails the build. GitHub intermittently 504s the
# download: retry the build until the checksum matches, never weaken the pin.
FROM nginxinc/nginx-unprivileged:1.31-alpine@sha256:b5047b9b76845eac124358373c6852377c52e4b05834a47647e955dd91cb8f1e AS filmcraft-assets

# The base image runs as nginx (uid 101); the remote ADD lands root-owned mode
# 600, so this build-only stage needs root to unpack it.
USER root

ADD --checksum=sha256:76ac2218397c3a1452dd3b9c7f434be1040820e9d4eff0d6c25f272276200854 \
    https://github.com/storytold/filmcraft/releases/download/v0.21.1/filmcraft-web-0.21.1.zip \
    /tmp/web.zip

RUN unzip -q /tmp/web.zip -d /tmp/extract \
    && mv /tmp/extract/*/ /tmp/web-assets \
    && test -f /tmp/web-assets/index.html \
    && test -f /tmp/web-assets/filmcraft_web.js \
    && test -f /tmp/web-assets/filmcraft_web_bg.wasm \
    && test "$(stat -c %s /tmp/web-assets/filmcraft_web_bg.wasm)" = "69985540" \
    && gzip -9 -k /tmp/web-assets/filmcraft_web_bg.wasm /tmp/web-assets/filmcraft_web.js /tmp/web-assets/index.html \
    && rm -rf /tmp/web.zip /tmp/extract

FROM python:3.14-slim@sha256:38252129834048ebaf378a26f982717f92dc6328708291e8638eb3d9c5940e58 AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock alembic.ini README.md ./
# Local onnxruntime shim (path source in the lock) must be present before
# any uv sync below builds it (same as docker/worker.Dockerfile).
COPY third_party ./third_party

FROM base AS dev
RUN uv sync --frozen --extra dev
COPY app ./app
COPY migrations ./migrations
COPY tools ./tools
COPY tests ./tests
COPY .importlinter ./
COPY --from=web-builder /web/dist ./app/ui
COPY --from=filmcraft-assets /tmp/web-assets ./app/filmcraft-ui
ENV DOSSIER_UI_DIR=/app/app/ui DOSSIER_FILMCRAFT_UI_DIR=/app/app/filmcraft-ui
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
COPY --from=filmcraft-assets /tmp/web-assets ./app/filmcraft-ui
ENV DOSSIER_UI_DIR=/app/app/ui DOSSIER_FILMCRAFT_UI_DIR=/app/app/filmcraft-ui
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
