# syntax=docker/dockerfile:1
# Build from the Dossier repo root:
#   docker build -f docker/dossier-mcp.Dockerfile -t dossier-mcp:dev .
# The context must include clients/python: dossier-mcp pins the shared
# dossier-client as a path dependency (../../clients/python).
#
# Both base images are digest-pinned and reuse the exact digests already
# pinned by docker/api.Dockerfile in this repository (python:3.14-slim) and by
# the Dispatch MCP Dockerfile (uv). Never replace a digest with a floating tag.

FROM python:3.15-slim@sha256:0f67aa500f18586fe4e9bb124c4431661e28e5254fddab76027fc8b8fc751b8a AS builder
# Mirror the monorepo layout: the path dependency is ../../clients/python
# relative to mcp/dossier-mcp.
WORKDIR /repo/mcp/dossier-mcp

# Install uv (pinned by digest for reproducibility).
COPY --from=ghcr.io/astral-sh/uv:0.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af /uv /uvx /bin/

# The path-source client must exist before the lock is exported.
COPY clients/python/pyproject.toml clients/python/README.md clients/python/LICENSE /repo/clients/python/
COPY clients/python/src /repo/clients/python/src

# Dependencies layer (cached independently of app source).
COPY mcp/dossier-mcp/pyproject.toml mcp/dossier-mcp/uv.lock mcp/dossier-mcp/README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv export --frozen --no-dev --no-emit-project -o requirements.txt && \
    uv pip install --target=/install -r requirements.txt

# App layer.
COPY mcp/dossier-mcp/src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --no-deps --target=/install .


FROM python:3.15-slim@sha256:0f67aa500f18586fe4e9bb124c4431661e28e5254fddab76027fc8b8fc751b8a
LABEL org.opencontainers.image.title="dossier-mcp" \
      org.opencontainers.image.description="MCP server (stdio) for the Dossier REST API." \
      org.opencontainers.image.licenses="MIT"
RUN groupadd --system app && useradd --system --gid app --home-dir /nonexistent app
COPY --from=builder /install/ /opt/deps/
ENV PYTHONPATH=/opt/deps
RUN python -c "import dossier_mcp.server"
ENV PYTHONUNBUFFERED=1
USER app
ENTRYPOINT ["python", "-m", "dossier_mcp"]