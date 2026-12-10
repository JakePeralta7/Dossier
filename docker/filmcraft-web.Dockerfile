# FilmCraft 0.21.1 web editor and the Dossier host page on unprivileged nginx.
#
# The 23 MB web release is downloaded by BuildKit at build time and verified
# against its published sha256 (`ADD --checksum`), so the binary is never
# committed and an unpinned or tampered build fails the build. The wasm is
# single-threaded; this container deliberately sends no COOP/COEP headers.
#
#   docker build -f docker/filmcraft-web.Dockerfile -t dossier-filmcraft-web .
FROM nginxinc/nginx-unprivileged:1.29-alpine@sha256:0c79d56aee561a1d81c63f00eee5fb5fe29279560cdc55e91425133104c7fbe6 AS release

# The base image runs as nginx (uid 101); the remote ADD lands root-owned mode
# 600, so this build-only stage needs root to unpack it. The runtime stage
# keeps the image's unprivileged user.
USER root

# The exact release asset and digest are also recorded in docs/infra.md.
# Changing either one means changing both lines together.
ADD --checksum=sha256:76ac2218397c3a1452dd3b9c7f434be1040820e9d4eff0d6c25f272276200854 \
    https://github.com/storytold/filmcraft/releases/download/v0.21.1/filmcraft-web-0.21.1.zip \
    /tmp/web.zip

RUN unzip -q /tmp/web.zip -d /tmp/web \
    && cd /tmp/web/filmcraft-web-0.21.1 \
    && test -f index.html \
    && test -f filmcraft_web.js \
    && test -f filmcraft_web_bg.wasm \
    && test "$(stat -c %s filmcraft_web_bg.wasm)" = "69985540" \
    && gzip -9 -k filmcraft_web_bg.wasm filmcraft_web.js index.html \
    && rm -rf /tmp/web.zip

FROM nginxinc/nginx-unprivileged:1.29-alpine@sha256:0c79d56aee561a1d81c63f00eee5fb5fe29279560cdc55e91425133104c7fbe6 AS runtime

# The unprivileged image already runs as uid 101 and listens on 8080; the
# server config replaces the stock default.conf.
COPY docker/filmcraft-web/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=release /tmp/web/filmcraft-web-0.21.1 /usr/share/nginx/html/editor
# Only the served host files: the node test beside them is not a web asset.
COPY docker/filmcraft-web/host/index.html \
     docker/filmcraft-web/host/host.css \
     docker/filmcraft-web/host/host.js \
     docker/filmcraft-web/host/host-logic.js \
     /usr/share/nginx/html/host/

EXPOSE 8080
