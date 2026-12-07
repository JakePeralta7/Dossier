FROM node:24-alpine AS web-builder
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/tsconfig.json web/vite.config.ts web/index.html ./
COPY web/public ./public
COPY web/src ./src
COPY web/ui-components ./ui-components
COPY web/icons ./icons
RUN npm run build

FROM python:3.14-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv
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
CMD ["uv", "run", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS runtime
RUN uv sync --frozen --no-dev
COPY app ./app
COPY migrations ./migrations
COPY --from=web-builder /web/dist ./app/ui
ENV DOSSIER_UI_DIR=/app/app/ui
CMD ["uv", "run", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
