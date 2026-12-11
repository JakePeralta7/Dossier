"""The FilmCraft editor assets served by the API at /editor/ (single-port).

The API embeds the pinned FilmCraft web build (app/filmcraft-ui in the image)
and serves it on the main origin, replacing the old separate nginx
container. These tests monkeypatch ``app.main.FILMCRAFT_UI_DIR`` at a tmp dir
with ``.gz`` siblings and drive the app through TestClient (no lifespan, so
no database/Valkey); the suite conftest points the settings singleton at a
completed config dir, so the setup gate lets the requests through.
"""

from __future__ import annotations

import gzip
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.main import app

INDEX = b"<html>editor shell</html>\n"
JS = b"console.log('editor');\n"
WASM = b"\x00asm\x01\x00\x00\x00fake-wasm-module"
CSS = b"body { margin: 0; }\n"
IMMUTABLE = "public, max-age=31536000, immutable"


@pytest.fixture
def editor_ui(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    ui = tmp_path / "filmcraft-ui"
    ui.mkdir()
    for name, data in (
        ("index.html", INDEX),
        ("filmcraft_web.js", JS),
        ("filmcraft_web_bg.wasm", WASM),
        ("styles.css", CSS),
    ):
        (ui / name).write_bytes(data)
        (ui / f"{name}.gz").write_bytes(gzip.compress(data))
    # A file just outside the served root: traversal must never reach it.
    (tmp_path / "secret.txt").write_text("outside-the-root", encoding="utf-8")
    monkeypatch.setattr(main_module, "FILMCRAFT_UI_DIR", ui)
    return ui


@pytest.fixture
def client() -> TestClient:
    return TestClient(app, raise_server_exceptions=False, follow_redirects=False)


def test_editor_redirects_to_trailing_slash(client: TestClient, editor_ui: Path) -> None:
    response = client.get("/editor")

    assert response.status_code == 307
    assert response.headers["location"] == "/editor/"


@pytest.mark.parametrize(
    "accept_encoding",
    [None, "identity"],
    ids=["default-encoding", "identity"],
)
def test_editor_index_headers(
    client: TestClient, editor_ui: Path, accept_encoding: str | None
) -> None:
    # /editor/{path:path} with an empty path serves the same shell either way;
    # an identity-only client is never handed a gzip body.
    headers = {} if accept_encoding is None else {"Accept-Encoding": accept_encoding}
    response = client.get("/editor/", headers=headers)

    assert response.status_code == 200
    assert response.content == INDEX
    if accept_encoding == "identity":
        assert "content-encoding" not in response.headers
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["content-security-policy"] == "frame-ancestors 'self'"
    assert "x-frame-options" not in response.headers
    # The wasm is single-threaded: deliberately no COOP/COEP isolation.
    assert "cross-origin-opener-policy" not in response.headers
    assert "cross-origin-embedder-policy" not in response.headers
    # Unchanged for every path.
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["referrer-policy"] == "no-referrer"


def test_editor_head_shows_headers_without_body(
    client: TestClient, editor_ui: Path
) -> None:
    # curl -sI verification relies on HEAD, as the old nginx static did.
    response = client.head("/editor/")

    assert response.status_code == 200
    assert response.content == b""
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["content-security-policy"] == "frame-ancestors 'self'"


def test_editor_wasm_gzip_and_immutable_cache(
    client: TestClient, editor_ui: Path
) -> None:
    response = client.get(
        "/editor/filmcraft_web_bg.wasm", headers={"Accept-Encoding": "gzip"}
    )

    assert response.status_code == 200
    # httpx transparently decodes the gzip body; the header stays visible.
    assert response.headers["content-encoding"] == "gzip"
    assert response.headers["vary"] == "Accept-Encoding"
    assert response.headers["content-type"] == "application/wasm"
    assert response.headers["cache-control"] == IMMUTABLE
    assert response.content == WASM


def test_editor_wasm_without_gzip_accept(
    client: TestClient, editor_ui: Path
) -> None:
    response = client.get(
        "/editor/filmcraft_web_bg.wasm", headers={"Accept-Encoding": "identity"}
    )

    assert response.status_code == 200
    assert "content-encoding" not in response.headers
    assert response.headers["content-type"] == "application/wasm"
    assert response.headers["cache-control"] == IMMUTABLE
    assert response.content == WASM


def test_editor_js_is_immutable(client: TestClient, editor_ui: Path) -> None:
    response = client.get(
        "/editor/filmcraft_web.js", headers={"Accept-Encoding": "gzip"}
    )

    assert response.status_code == 200
    assert response.headers["cache-control"] == IMMUTABLE
    assert "javascript" in response.headers["content-type"]
    assert response.content == JS


def test_editor_other_assets_revalidate(client: TestClient, editor_ui: Path) -> None:
    # Old nginx map parity: every non-js/wasm path under /editor/ is no-cache,
    # not just .html. A .gz sibling exists but css is never gzip-served.
    response = client.get(
        "/editor/styles.css", headers={"Accept-Encoding": "gzip"}
    )

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-cache"
    assert "content-encoding" not in response.headers
    assert response.content == CSS


def test_editor_directory_serves_index(client: TestClient, editor_ui: Path) -> None:
    (editor_ui / "subdir").mkdir()

    response = client.get("/editor/subdir")

    assert response.status_code == 200
    assert response.content == INDEX


def test_editor_missing_file_404(client: TestClient, editor_ui: Path) -> None:
    response = client.get("/editor/no-such-file.js")

    assert response.status_code == 404


@pytest.mark.parametrize(
    "url",
    [
        "/editor/../secret.txt",
        "/editor/%2e%2e%2fsecret.txt",
        "/editor/..%2fsecret.txt",
        "/editor/%2e%2e/secret.txt",
    ],
)
def test_editor_traversal_404(client: TestClient, editor_ui: Path, url: str) -> None:
    response = client.get(url)

    assert response.status_code == 404
    assert "outside-the-root" not in response.text


def test_host_redirects_valid_episode(client: TestClient, editor_ui: Path) -> None:
    episode = uuid.uuid4()

    for url in (f"/host/?episode={episode}", f"/host?episode={episode}"):
        response = client.get(url)

        assert response.status_code == 307
        assert response.headers["location"] == f"/ui/episodes/{episode}/editor"


@pytest.mark.parametrize(
    "url",
    [
        "/host/",
        "/host",
        "/host/?episode=",
        "/host/?episode=not-a-uuid",
        "/host/?other=123",
    ],
)
def test_host_without_valid_episode_404(
    client: TestClient, editor_ui: Path, url: str
) -> None:
    assert client.get(url).status_code == 404


def test_host_static_files_not_served(client: TestClient, editor_ui: Path) -> None:
    episode = uuid.uuid4()

    response = client.get(f"/host/index.html?episode={episode}")

    assert response.status_code == 404


@pytest.mark.parametrize(
    ("path", "expect_spa_csp", "expect_ok"),
    [
        ("/ui/", True, False),
        ("/health", False, True),
    ],
)
def test_non_editor_paths_keep_frame_options_deny(
    client: TestClient, editor_ui: Path, path: str, expect_spa_csp: bool, expect_ok: bool
) -> None:
    # The middleware sets the SPA CSP for /ui paths whether or not the built
    # SPA is present in this tree; only the headers are asserted there.
    response = client.get(path)

    if expect_ok:
        assert response.status_code == 200
    assert response.headers.get("x-frame-options") == "DENY"
    if expect_spa_csp:
        csp = response.headers.get("content-security-policy", "")
        assert "frame-src 'self'" in csp
        assert "frame-ancestors 'none'" in csp
