"""Static contract checks for the FilmCraft web editor handoff.

The browser bridge itself (iframe messages, wasm file imports) needs a real
browser and is verified manually and by the web suite; these tests guard what
is plain text or Compose YAML: the pinned release asset embedded in the API
image, the single-port topology, and the editor bridge's token rules in
``web/src/features/editor/``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ROOT / "compose.yaml"
INFRA_DOC = ROOT / "docs" / "infra.md"
API_DOCKERFILE = ROOT / "docker" / "api.Dockerfile"

FILMCRAFT_WEB_URL = (
    "https://github.com/storytold/filmcraft/releases/download/"
    "v0.21.1/filmcraft-web-0.21.1.zip"
)
FILMCRAFT_WEB_SHA256 = (
    "76ac2218397c3a1452dd3b9c7f434be1040820e9d4eff0d6c25f272276200854"
)


def test_api_image_embeds_and_serves_the_editor() -> None:
    # The editor is served by the API on the main origin (single-port): the
    # API image embeds the pinned web build and the API serves it at
    # /editor/. There is no separate editor container (see the rendered
    # Compose test below for the exact service/port sets).
    api_dockerfile = API_DOCKERFILE.read_text(encoding="utf-8")
    assert (
        api_dockerfile.count("DOSSIER_FILMCRAFT_UI_DIR=/app/app/filmcraft-ui") == 2
    )

    main_py = (ROOT / "app" / "main.py").read_text(encoding="utf-8")
    assert '"/editor/{path:path}"' in main_py
    # Bookmark compatibility: /host/ is only a redirect into the SPA route.
    assert '"/host/"' in main_py
    assert "app.include_router(api_router)" in main_py


def test_deleted_editor_container_sources_are_gone() -> None:
    # The former nginx editor tree (its Dockerfile and served sources) was
    # deleted once the API took over serving: only the CLI worker's
    # Dockerfile (filmcraft.Dockerfile, dot not hyphen) remains under
    # docker/ with a filmcraft name.
    entries = {path.name for path in (ROOT / "docker").iterdir()}
    assert not [name for name in entries if name.startswith("filmcraft-")]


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
    # The exact sets are the absence assertion: any editor service or
    # published editor port would change them.
    assert set(services) == {
        "api",
        "filmcraft",
        "migrate",
        "postgres",
        "valkey",
        "worker",
        "worker-gpu",
    }
    published = {
        str(port.get("published"))
        for service in services.values()
        for port in service.get("ports", [])
    }
    assert published == {"8000"}


def test_api_dockerfile_pins_the_web_release_by_checksum() -> None:
    text = API_DOCKERFILE.read_text(encoding="utf-8")

    assert f"ADD --checksum=sha256:{FILMCRAFT_WEB_SHA256}" in text
    assert FILMCRAFT_WEB_URL in text
    # The unprivileged nginx base is digest-pinned (build stage only; the
    # runtime API image is python).
    assert (
        "nginxinc/nginx-unprivileged:1.29-alpine@"
        "sha256:0c79d56aee561a1d81c63f00eee5fb5fe29279560cdc55e91425133104c7fbe6"
    ) in text
    assert "AS filmcraft-assets" in text
    # The wasm size is asserted, so a substituted build fails the image build.
    assert '69985540' in text
    # Both image targets embed the extracted assets; no host-page files are
    # copied from a served tree any more.
    copy_line = "COPY --from=filmcraft-assets /tmp/web-assets ./app/filmcraft-ui"
    assert text.count(copy_line) == 2  # dev and runtime targets
    assert "host-logic.test" not in text
    assert "docker/filmcraft" not in text


def test_infra_docs_record_the_pinned_asset() -> None:
    docs = INFRA_DOC.read_text(encoding="utf-8")

    assert FILMCRAFT_WEB_URL in docs
    assert FILMCRAFT_WEB_SHA256 in docs


def test_editor_bridge_keeps_the_token_out_of_urls_storage_and_dom() -> None:
    editor_dir = ROOT / "web" / "src" / "features" / "editor"
    hook = (editor_dir / "useEditorSession.ts").read_text(encoding="utf-8")
    logic = (editor_dir / "hostLogic.ts").read_text(encoding="utf-8")

    for forbidden in ("localStorage", "sessionStorage", "history.pushState",
                      "history.replaceState", "eval("):
        assert forbidden not in hook
        assert forbidden not in logic
    # The token never becomes a document location.
    assert "location.href =" not in hook
    assert "location.hash" not in hook
    # Everything shown in the error/status area is scrubbed first.
    assert "error: scrubToken(messageOf(error))" in hook
    assert "withToken(item.url, control.capabilityToken ?? '')" in hook
    assert "withToken(session.project.url, control.capabilityToken ?? '')" in hook
    # Both virtual-file lists are imported through the shared namespace helper.
    assert "collectImports(session)" in hook
    assert "session && session.media" in logic
    assert "session && session.resources" in logic
    # Nothing malformed is dropped silently.
    assert "invalid > 0" in hook
    assert "sent an empty save. Nothing was written." in hook
    assert "missingMediaCount(result)" in hook
