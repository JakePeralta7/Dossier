# FilmCraft `edit` worker: the pinned FilmCraft headless CLI on the same Python
# base as the other workers, plus ffmpeg/fontconfig/fonts for media and text.
FROM python:3.15-slim@sha256:0f67aa500f18586fe4e9bb124c4431661e28e5254fddab76027fc8b8fc751b8a AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg fontconfig fonts-noto-core \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./

# Official Linux release of the headless CLI. The 100+ MB archive is downloaded
# at build time (never vendored in git), verified against the published digest,
# and only the CLI plus its licence/notice files are kept. curl and
# ca-certificates live in this stage only; the runtime never downloads.
FROM base AS cli
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
ARG FILMCRAFT_VERSION=0.21.1
ARG FILMCRAFT_SHA256=899e882e0b09ecbb7f3903b3babc61e774fb9c517074e3f0c47afb1b91b9a172
RUN curl -fsSL --retry 3 -o /tmp/filmcraft.tar.gz \
        "https://github.com/storytold/filmcraft/releases/download/v${FILMCRAFT_VERSION}/filmcraft-${FILMCRAFT_VERSION}-linux-x86_64.tar.gz" \
    && echo "${FILMCRAFT_SHA256}  /tmp/filmcraft.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/filmcraft.tar.gz -C /tmp \
        "filmcraft-${FILMCRAFT_VERSION}-linux-x86_64/bin/filmcraft-cli" \
        "filmcraft-${FILMCRAFT_VERSION}-linux-x86_64/share/doc/filmcraft" \
    && install -m 0755 "/tmp/filmcraft-${FILMCRAFT_VERSION}-linux-x86_64/bin/filmcraft-cli" /usr/local/bin/filmcraft-cli \
    && mkdir -p /usr/local/share/filmcraft \
    && cp -a "/tmp/filmcraft-${FILMCRAFT_VERSION}-linux-x86_64/share/doc/filmcraft/." /usr/local/share/filmcraft/ \
    && test -x /usr/local/bin/filmcraft-cli \
    && test -f /usr/local/share/filmcraft/NOTICE \
    && test -f /usr/local/share/filmcraft/LICENSE-MIT \
    && test -f /usr/local/share/filmcraft/LICENSE-APACHE \
    && ls /usr/local/share/filmcraft/OFL-* \
    && rm -rf /tmp/filmcraft.tar.gz "/tmp/filmcraft-${FILMCRAFT_VERSION}-linux-x86_64"

# Test target for real-CLI verification. It carries the same Linux CLI as the
# runtime image, so integration tests exercise the deployed binary rather than
# a host install. Build it with
# ``docker build -f docker/filmcraft.Dockerfile --target test -t dossier-filmcraft-test .``
# and point DOSSIER_TEST_DATABASE_URL at a disposable database. It stays before
# the runtime stage so `runtime` remains the default (last) target.
FROM base AS test
RUN uv sync --frozen --extra dev
COPY app ./app
COPY tests ./tests
COPY tools ./tools
COPY alembic ./alembic
COPY alembic.ini ./
COPY contracts ./contracts
COPY --from=cli /usr/local/bin/filmcraft-cli /usr/local/bin/filmcraft-cli
COPY --from=cli /usr/local/share/filmcraft /usr/local/share/filmcraft
ENV UV_NO_SYNC=1 UV_CACHE_DIR=/tmp/uv-cache
CMD ["uv", "run", "pytest", "-q"]

FROM base AS runtime
# Base dependencies only: app.queue.tasks imports the services at module import,
# so the worker extra (inference libraries) is not needed to run the worker.
RUN uv sync --frozen --no-dev
COPY app ./app
COPY --from=cli /usr/local/bin/filmcraft-cli /usr/local/bin/filmcraft-cli
COPY --from=cli /usr/local/share/filmcraft /usr/local/share/filmcraft
# Runtime user. The /data mount points must exist in the image: a named volume
# inherits their ownership on first use, so the non-root user can write them.
RUN groupadd --gid 10001 dossier \
    && useradd --uid 10001 --gid dossier --create-home --shell /usr/sbin/nologin dossier \
    && mkdir -p /data/datasets /data/exports /data/resources /config \
    && chown -R dossier:dossier /app /data /config
USER dossier
# The runtime container is read-only apart from /tmp: uv must not sync, and the
# CLI, fontconfig and Python caches all write under the tmpfs. FONTCONFIG_PATH
# puts the writable tmp directory first while /etc/fonts stays the readable
# configuration (an empty /tmp/fontconfig must not hide the system fonts.conf).
ENV UV_NO_SYNC=1 UV_CACHE_DIR=/tmp/uv-cache \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    XDG_CONFIG_HOME=/tmp/.config \
    XDG_DATA_HOME=/tmp/.local/share \
    XDG_STATE_HOME=/tmp/.local/state \
    FONTCONFIG_PATH=/tmp/fontconfig:/etc/fonts \
    FILMCRAFT_DATA_DIR=/tmp/filmcraft
CMD ["uv", "run", "arq", "app.queue.settings.WorkerSettings"]
