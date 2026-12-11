"""Static contract checks for the FilmCraft web editor container and host page.

The browser bridge itself (iframe messages, wasm file imports) needs a real
browser and is verified manually; these tests guard what is plain text or
Compose YAML: the narrow proxy, the pinned release asset, the hardened service,
and the host page's token rules. The pure host logic has its own node:test file,
run here when Node is available.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOST_DIR = ROOT / "docker" / "filmcraft-web" / "host"
NGINX_CONF = ROOT / "docker" / "filmcraft-web" / "nginx.conf"
DOCKERFILE = ROOT / "docker" / "filmcraft-web.Dockerfile"
COMPOSE = ROOT / "compose.yaml"
INFRA_DOC = ROOT / "docs" / "infra.md"

FILMCRAFT_WEB_URL = (
    "https://github.com/storytold/filmcraft/releases/download/"
    "v0.21.1/filmcraft-web-0.21.1.zip"
)
FILMCRAFT_WEB_SHA256 = (
    "76ac2218397c3a1452dd3b9c7f434be1040820e9d4eff0d6c25f272276200854"
)


def compose_block(name: str) -> str:
    """The indented YAML body of one top-level service (no YAML dependency)."""

    text = COMPOSE.read_text(encoding="utf-8")
    match = re.search(
        rf"^  {re.escape(name)}:\s*$\n(.*?)(?=^  [a-z][a-z0-9-]*:\s*$|\Z)",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert match is not None, f"service {name} not found in compose.yaml"
    return match.group(1)


def proxy_blocks(config: str) -> list[str]:
    """The bodies of the two API proxy locations (four-space closing brace)."""

    return re.findall(
        r"location ~ \^/api/[^{]+\{(.*?)\n {4}\}", config, flags=re.DOTALL
    )


def test_filmcraft_web_service_removed_api_serves_editor() -> None:
    # The dedicated filmcraft-web container is gone: the API image embeds the
    # pinned web build and the API serves it at /editor/ (single-port). The
    # docker/filmcraft-web sources themselves are removed in a later task.
    compose = COMPOSE.read_text(encoding="utf-8")

    # No service definition and no published editor port remain. (A comment
    # may still mention the name until the final cleanup.)
    assert not re.search(r"^  filmcraft-web:\s*$", compose, flags=re.MULTILINE)
    assert "127.0.0.1:8001:8080" not in compose

    api_dockerfile = (ROOT / "docker" / "api.Dockerfile").read_text(
        encoding="utf-8"
    )
    copy_line = (
        "COPY --from=filmcraft-web-builder "
        "/tmp/web/filmcraft-web-0.21.1 ./app/filmcraft-ui"
    )
    assert api_dockerfile.count(copy_line) == 2  # dev and runtime targets
    assert (
        api_dockerfile.count("DOSSIER_FILMCRAFT_UI_DIR=/app/app/filmcraft-ui") == 2
    )

    main_py = (ROOT / "app" / "main.py").read_text(encoding="utf-8")
    assert '"/editor/{path:path}"' in main_py


def test_worker_runtime_image_creates_the_resources_dir() -> None:
    """A fresh resources volume inherits the image dir's dossier ownership."""

    text = (ROOT / "docker" / "worker.Dockerfile").read_text(encoding="utf-8")
    runtime = text.split("FROM base AS runtime", 1)[1]

    assert "/data/resources" in runtime.split("USER dossier", 1)[0]


def test_editor_token_env_is_forwarded_by_compose_and_documented() -> None:
    compose = COMPOSE.read_text(encoding="utf-8")
    app_env = compose.split("x-app-env:", 1)[1].split("\nx-db-secrets:", 1)[0]

    assert 'DOSSIER_EDITOR_TOKEN_SECRET: "${DOSSIER_EDITOR_TOKEN_SECRET:-}"' in app_env
    assert 'DOSSIER_EDITOR_TOKEN_TTL_S: "${DOSSIER_EDITOR_TOKEN_TTL_S:-43200}"' in app_env

    infra = INFRA_DOC.read_text(encoding="utf-8")
    assert "DOSSIER_EDITOR_TOKEN_SECRET" in infra
    assert "DOSSIER_EDITOR_TOKEN_TTL_S" in infra


def test_feature_extraction_settings_are_forwarded_by_compose() -> None:
    compose = COMPOSE.read_text(encoding="utf-8")
    app_env = compose.split("x-app-env:", 1)[1].split("\nx-db-secrets:", 1)[0]

    # Defaults mirror app/config.py exactly; the optional gates forward a
    # blank default, which config.py reads back as None (unset).
    expected = {
        "DOSSIER_VOICE_WINDOW_S": "4.0",
        "DOSSIER_VOICE_MIN_WINDOW_S": "1.0",
        "DOSSIER_VOICE_MAX_WINDOWS": "24",
        "DOSSIER_VOICE_CROSSTALK_GATE_DB": "",
        "DOSSIER_VOICE_ASNORM": "false",
        "DOSSIER_VOICE_QMF_K": "0.0",
        "DOSSIER_ASD_AGGREGATION": "max",
        "DOSSIER_ASD_SMOOTHING_FRAMES": "1",
        "DOSSIER_ASD_COMPETITION": "false",
        "DOSSIER_ASD_TRACKED_CROPS": "false",
        "DOSSIER_FACE_MATCH_FLOOR": "",
        "DOSSIER_FACE_MATCH_MARGIN": "",
    }
    for name, default in expected.items():
        assert f'{name}: "${{{name}:-{default}}}"' in app_env, name


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker is not installed")
def test_compose_config_renders_feature_extraction_env() -> None:
    env = dict(os.environ)
    env.update(
        {
            "DOSSIER_VOICE_CROSSTALK_GATE_DB": "6.0",
            "DOSSIER_FACE_MATCH_FLOOR": "0.9",
            "DOSSIER_ASD_TRACKED_CROPS": "true",
        }
    )
    result = subprocess.run(
        ["docker", "compose", "-f", "compose.yaml", "config", "--format", "json"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    rendered = json.loads(result.stdout)["services"]["api"]["environment"]
    # Defaults land as configured...
    assert rendered["DOSSIER_VOICE_WINDOW_S"] == "4.0"
    assert rendered["DOSSIER_VOICE_MAX_WINDOWS"] == "24"
    assert rendered["DOSSIER_VOICE_ASNORM"] == "false"
    assert rendered["DOSSIER_VOICE_QMF_K"] == "0.0"
    assert rendered["DOSSIER_ASD_AGGREGATION"] == "max"
    assert rendered["DOSSIER_ASD_SMOOTHING_FRAMES"] == "1"
    assert rendered["DOSSIER_ASD_COMPETITION"] == "false"
    assert rendered["DOSSIER_FACE_MATCH_MARGIN"] == ""
    # ...and host overrides win over the defaults.
    assert rendered["DOSSIER_VOICE_CROSSTALK_GATE_DB"] == "6.0"
    assert rendered["DOSSIER_FACE_MATCH_FLOOR"] == "0.9"
    assert rendered["DOSSIER_ASD_TRACKED_CROPS"] == "true"


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker is not installed")
def test_compose_config_renders_without_filmcraft_web() -> None:
    result = subprocess.run(
        ["docker", "compose", "-f", "compose.yaml", "-f", "compose.dev.yaml",
         "config", "--format", "json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    services = json.loads(result.stdout)["services"]
    # The editor is served by the API now; no separate container or port.
    assert "filmcraft-web" not in services
    assert "api" in services
    published = {
        str(port.get("published"))
        for service in services.values()
        for port in service.get("ports", [])
    }
    assert "8001" not in published


def test_nginx_proxies_only_the_editor_and_resource_routes() -> None:
    config = NGINX_CONF.read_text(encoding="utf-8")

    assert "location ~ ^/api/episodes/[^/]+/edit/ {" in config
    assert "location ~ ^/api/shows/[^/]+/resources/ {" in config
    assert config.count("proxy_pass http://api:8000;") == 2
    # No general /api/ proxy and no Dossier SPA behind the editor container.
    assert "location /api/" not in config
    assert "location /ui/" not in config
    assert "location / {" in config
    assert "return 404;" in config


def test_nginx_proxy_locations_stream_and_disable_access_log() -> None:
    config = NGINX_CONF.read_text(encoding="utf-8")
    blocks = proxy_blocks(config)

    assert len(blocks) == 2
    for block in blocks:
        # Media importUrl URLs carry ?token=: nothing about them may be logged,
        # in the access log or in the error log (upstream failures include the
        # request line and upstream URL at error level).
        assert "access_log off;" in block
        assert "error_log /dev/null crit;" in block
        assert "proxy_buffering off;" in block
        assert "proxy_request_buffering off;" in block
    assert config.count("access_log off;") == 2
    assert config.count("error_log /dev/null crit;") == 2


def test_nginx_sends_no_isolation_headers_and_frames_only_same_origin() -> None:
    config = NGINX_CONF.read_text(encoding="utf-8")

    assert not re.search(
        r"add_header\s+(Cross-Origin-Opener-Policy|Cross-Origin-Embedder-Policy)",
        config,
        flags=re.IGNORECASE,
    )
    assert "frame-ancestors 'self'" in config
    assert "frame-ancestors 'none'" in config
    assert 'add_header X-Content-Type-Options "nosniff" always;' in config
    assert 'add_header Referrer-Policy "no-referrer" always;' in config
    assert "application/wasm" in config
    assert "gzip_static on;" in config
    assert "client_max_body_size 65m;" in config


def test_dockerfile_pins_the_web_release_by_checksum() -> None:
    text = DOCKERFILE.read_text(encoding="utf-8")

    assert f"ADD --checksum=sha256:{FILMCRAFT_WEB_SHA256}" in text
    assert FILMCRAFT_WEB_URL in text
    # The unprivileged nginx base is digest-pinned and listens on 8080.
    assert (
        "nginxinc/nginx-unprivileged:1.29-alpine@"
        "sha256:0c79d56aee561a1d81c63f00eee5fb5fe29279560cdc55e91425133104c7fbe6"
    ) in text
    assert "EXPOSE 8080" in text
    # The wasm size is asserted, so a substituted build fails the image build.
    assert '69985540' in text
    # Only the served host files are copied; the node test is not a web asset.
    for name in ("index.html", "host.css", "host.js", "host-logic.js"):
        assert f"docker/filmcraft-web/host/{name}" in text
    assert "host-logic.test.mjs" not in text


def test_infra_docs_record_the_pinned_asset() -> None:
    docs = INFRA_DOC.read_text(encoding="utf-8")

    assert FILMCRAFT_WEB_URL in docs
    assert FILMCRAFT_WEB_SHA256 in docs


def test_host_page_keeps_the_token_out_of_urls_storage_and_dom() -> None:
    host_js = (HOST_DIR / "host.js").read_text(encoding="utf-8")
    logic_js = (HOST_DIR / "host-logic.js").read_text(encoding="utf-8")

    for forbidden in ("localStorage", "sessionStorage", "history.pushState",
                      "history.replaceState", "eval("):
        assert forbidden not in host_js
        assert forbidden not in logic_js
    # The token never becomes a URL or document location.
    assert "location.href =" not in host_js
    assert "location.hash" not in host_js
    # Everything shown in the error area is scrubbed first.
    assert "elements.error.textContent = scrubToken(text);" in host_js
    assert "withToken(item.url, state.token)" in host_js
    assert "withToken(state.session.project.url, state.token)" in host_js
    # Both virtual-file lists are imported through the shared namespace helper.
    assert "collectImports(state.session)" in host_js
    assert "session.media" in logic_js
    assert "session.resources" in logic_js
    # Nothing malformed is dropped silently.
    assert "invalid > 0" in host_js
    assert "without file bytes; nothing was written." in host_js
    assert "missingMediaCount(result)" in host_js


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_host_logic_unit_tests() -> None:
    result = subprocess.run(
        ["node", "--test", str(HOST_DIR / "host-logic.test.mjs")],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
