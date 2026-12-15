"""Static contract checks for the FilmCraft web editor handoff.

The browser bridge itself (iframe messages, wasm file imports) needs a real
browser and is verified by the web suite; editor *serving* is covered by
``test_editor_assets.py`` through TestClient. What remains here is what only
rendered Compose config and the pinned release asset can prove: the
single-port topology, the env defaults/forwarding the API container actually
receives, the checksum-pinned editor build embedded in the API image, and the
negative rule that the bridge source never touches storage/DOM token sinks.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from app.config import Settings

ROOT = Path(__file__).resolve().parents[1]
API_DOCKERFILE = ROOT / "docker" / "api.Dockerfile"

FILMCRAFT_WEB_URL = (
    "https://github.com/storytold/filmcraft/releases/download/v0.21.1/filmcraft-web-0.21.1.zip"
)
FILMCRAFT_WEB_SHA256 = "76ac2218397c3a1452dd3b9c7f434be1040820e9d4eff0d6c25f272276200854"

# Feature-extraction settings whose Compose forwarding is pinned by the
# rendered-config test below: env var name -> Settings field name.
FEATURE_EXTRACTION_ENV = {
    "DOSSIER_VOICE_WINDOW_S": "voice_window_s",
    "DOSSIER_VOICE_MIN_WINDOW_S": "voice_min_window_s",
    "DOSSIER_VOICE_MAX_WINDOWS": "voice_max_windows",
    "DOSSIER_VOICE_CROSSTALK_GATE_DB": "voice_crosstalk_gate_db",
    "DOSSIER_VOICE_ASNORM": "voice_asnorm",
    "DOSSIER_VOICE_QMF_K": "voice_qmf_k",
    "DOSSIER_ASD_AGGREGATION": "asd_aggregation",
    "DOSSIER_ASD_SMOOTHING_FRAMES": "asd_smoothing_frames",
    "DOSSIER_ASD_COMPETITION": "asd_competition",
    "DOSSIER_ASD_TRACKED_CROPS": "asd_tracked_crops",
    "DOSSIER_FACE_MATCH_FLOOR": "face_match_floor",
    "DOSSIER_FACE_MATCH_MARGIN": "face_match_margin",
}


def _compose_env_value(value: object) -> str:
    """How a Settings default renders as a Compose ``environment`` string.

    ``None`` renders blank (config.py reads a blank optional gate back as
    ``None``) and bools render lower-case, matching ``compose.yaml``.
    """

    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _render_api_environment(env: dict[str, str]) -> dict[str, str]:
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
    assert isinstance(rendered, dict)
    return rendered


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker is not installed")
def test_compose_config_renders_feature_extraction_env() -> None:
    env = dict(os.environ)
    # Start from a clean slate for every key pinned below so host values
    # cannot leak in; the three overrides then prove forwarding wins.
    for name in (
        *FEATURE_EXTRACTION_ENV,
        "DOSSIER_EDITOR_TOKEN_SECRET",
        "DOSSIER_EDITOR_TOKEN_TTL_S",
    ):
        env.pop(name, None)
    env.update(
        {
            "DOSSIER_VOICE_CROSSTALK_GATE_DB": "6.0",
            "DOSSIER_FACE_MATCH_FLOOR": "0.9",
            "DOSSIER_ASD_TRACKED_CROPS": "true",
        }
    )
    rendered = _render_api_environment(env)

    defaults = Settings(_env_file=None)
    overrides = {
        "DOSSIER_VOICE_CROSSTALK_GATE_DB": "6.0",
        "DOSSIER_FACE_MATCH_FLOOR": "0.9",
        "DOSSIER_ASD_TRACKED_CROPS": "true",
    }
    for name, field in FEATURE_EXTRACTION_ENV.items():
        expected = overrides.get(name, _compose_env_value(getattr(defaults, field)))
        assert rendered[name] == expected, name

    # The editor capability-token settings forward too: an unset secret
    # renders blank (the app falls back to a process-local random secret)
    # and the TTL default is the Settings default, not a literal here.
    assert rendered["DOSSIER_EDITOR_TOKEN_SECRET"] == ""
    assert rendered["DOSSIER_EDITOR_TOKEN_TTL_S"] == str(defaults.editor_token_ttl_s)


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker is not installed")
def test_compose_config_renders_without_filmcraft_web() -> None:
    result = subprocess.run(
        [
            "docker",
            "compose",
            "-f",
            "compose.yaml",
            "-f",
            "compose.dev.yaml",
            "config",
            "--format",
            "json",
        ],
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
        "nginxinc/nginx-unprivileged:1.31-alpine@"
        "sha256:b5047b9b76845eac124358373c6852377c52e4b05834a47647e955dd91cb8f1e"
    ) in text
    assert "AS filmcraft-assets" in text
    # The wasm size is asserted, so a substituted build fails the image build.
    assert "69985540" in text


def test_editor_bridge_keeps_the_token_out_of_urls_storage_and_dom() -> None:
    # Negative scan only: the positive guarantees (the token is appended to
    # import/project URLs and scrubbed from displayed errors, rotation on
    # reopen, header-not-URL on save) are behavioural tests in
    # web/src/features/editor/hostLogic.test.ts and useEditorSession.test.tsx.
    editor_dir = ROOT / "web" / "src" / "features" / "editor"
    hook = (editor_dir / "useEditorSession.ts").read_text(encoding="utf-8")
    logic = (editor_dir / "hostLogic.ts").read_text(encoding="utf-8")

    for forbidden in (
        "localStorage",
        "sessionStorage",
        "history.pushState",
        "history.replaceState",
        "eval(",
        "location.href =",
        "location.hash",
    ):
        assert forbidden not in hook
        assert forbidden not in logic
