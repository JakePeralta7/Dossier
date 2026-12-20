"""FastAPI application: API wiring plus the bundled SPA."""

from __future__ import annotations

import logging
import mimetypes
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse, Response
from quoin_net import host_header_is_safe
from starlette.middleware.base import RequestResponseEndpoint
from starlette.staticfiles import StaticFiles

from app import __version__
from app import models as _models  # noqa: F401  (populate MODEL_REGISTRY)
from app import repositories as _repositories  # noqa: F401  (populate REPOSITORY_REGISTRY)
from app.api import api_router
from app.api.errors import install_error_handlers
from app.api.middleware import (
    AuthGateMiddleware,
    RequestIdMiddleware,
    SetupGateMiddleware,
    TrustedHostMiddleware,
)
from app.api.openapi import install_openapi
from app.checks import freeze_registries, validate_backends
from app.checks import run as run_checks
from app.config import settings
from app.core.logging import (
    install_access_log_redaction,
    install_json_logging,
    install_request_id_filter,
)
from app.core.settings_runtime import current_runtime_settings
from app.db.session import engine
from app.queue import tasks as _tasks  # noqa: F401  (populate TASK_REGISTRY)
from app.services.settings_store import initialize_settings_store
from app.services.setup import ensure_token_when_incomplete

logger = logging.getLogger("dossier.api")

# Session tokens also travel in the ``token`` query parameter because media
# elements cannot send a header; uvicorn's access log must not record them.
install_access_log_redaction()
# Correlation ids land on log records (and the access line) via the same
# install point; the middleware re-runs it per request for late handlers.
install_request_id_filter()
# DT8: JSON fleet vocabulary on the root handler plus every handler
# uvicorn configured before this import; the middleware re-runs it per
# request for handlers configured after import.
install_json_logging()

# The built SPA is copied to app/ui by the image build. Locally, point
# DOSSIER_UI_DIR at web/dist to exercise the same mount.
UI_DIR = Path(settings.ui_dir) if settings.ui_dir else Path(__file__).parent / "ui"
# The pinned FilmCraft web build embedded by the image (app/filmcraft-ui);
# served at /editor/ below. Read from the module global per request so tests
# can monkeypatch it at a tmp dir.
FILMCRAFT_UI_DIR = (
    Path(settings.filmcraft_ui_dir)
    if settings.filmcraft_ui_dir
    else Path(__file__).parent / "filmcraft-ui"
)


def _log_auth_configuration() -> None:
    """Startup warning names missing OIDC setting NAMES only, never values."""

    if settings.auth_misconfigured:
        logger.warning(
            "OIDC authentication is enabled but misconfigured; missing settings: %s",
            ", ".join(settings.oidc_missing_settings),
        )
    if settings.oidc_client_secret_unavailable:
        logger.warning(
            "OIDC client secret is stored but cannot be decrypted; check DOSSIER_SETTINGS_KEY"
        )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application lifespan.

    Imports have already populated the model, repository and task registries;
    freeze them so production cannot mutate dispatch after startup. The async
    engine exists from import time but does not connect until a check or request
    needs it. Dev runs the full registry/schema check; production relies on the
    ``migrate`` service having run ``app.checks --schema-only``.

    The arq pool is created here and closed on shutdown, so importing the app
    (and the OpenAPI export) never touches Valkey.
    """

    from arq import create_pool
    from arq.connections import RedisSettings

    logger.info("dossier %s starting (env=%s)", __version__, settings.env)
    try:
        await initialize_settings_store(settings)
    except Exception as exc:  # noqa: BLE001 - fail startup, never serve defaults
        logger.error("settings store initialization failed (%s)", type(exc).__name__)
        raise RuntimeError("settings store initialization failed") from None
    # Per-app runtime view (bootstrap layer + latest versioned snapshot); the
    # middleware republishes it per request and readers get it request-scoped.
    app.state.settings_runtime = current_runtime_settings(settings)
    _log_auth_configuration()
    # First boot: mint the per-boot setup token in memory when setup is
    # incomplete (logged once as ``setup_token=<token>`` for host-side
    # retrieval from the API logs; it dies with this process). The setup
    # routes also ensure it lazily, which covers in-process transports
    # that never run this lifespan.
    ensure_token_when_incomplete(settings)
    if settings.env == "dev" and run_checks() != 0:
        raise RuntimeError("startup checks failed")
    if settings.env != "dev":
        # Prod trusts the migrate service for schema, but a typo in a backend
        # name is still a startup failure, not a first-request surprise.
        backend_errors = validate_backends()
        if backend_errors:
            raise RuntimeError("backend check failed: " + "; ".join(backend_errors))
    # Every env freezes dispatch after validation, including the detection and
    # embedding registries that M3c resolves from tasks.
    freeze_registries()
    pool = None
    try:
        pool = await create_pool(
            RedisSettings.from_dsn(settings.valkey_url),
            default_queue_name=settings.queue_name,
        )
        app.state.arq_pool = pool
        yield
    finally:
        if pool is not None:
            await pool.aclose()
        await engine.dispose()
        logger.info("dossier stopped")


app = FastAPI(
    title="Dossier",
    version=__version__,
    lifespan=lifespan,
    # The schema is exported at build time for the UI's types; it is not served.
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

install_error_handlers(app)
install_openapi(app)
# Innermost first: AuthGate sits behind SetupGate so the first-run wizard
# stays reachable; trusted-host is outermost of the pair (added last): an
# untrusted Host is rejected 400 before setup or auth routing is considered.
app.add_middleware(AuthGateMiddleware)
app.add_middleware(SetupGateMiddleware)
app.add_middleware(TrustedHostMiddleware)


def _content_security_policy(request: Request) -> str:
    # Some browsers do not let 'self' cover WebSockets, so name this host.
    connect = "'self'"
    host = request.headers.get("host", "")
    if host_header_is_safe(host):
        connect += f" ws://{host} wss://{host}"
    return "; ".join(
        (
            "default-src 'self'",
            "script-src 'self'",
            "style-src 'self' 'unsafe-inline'",
            "img-src 'self' data: blob:",
            "media-src 'self' blob:",
            "font-src 'self' data:",
            f"connect-src {connect}",
            "worker-src 'self' blob:",
            "frame-src 'self'",
            "object-src 'none'",
            "base-uri 'self'",
            "form-action 'self'",
            "frame-ancestors 'none'",
        )
    )


@app.middleware("http")
async def security_headers(request: Request, call_next: RequestResponseEndpoint) -> Response:
    response: Response = await call_next(request)
    path = request.url.path

    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    if path == "/editor" or path.startswith("/editor/"):
        # The editor is framed by the same-origin SPA. Replicate the old
        # nginx headers exactly: this CSP and nothing else (a restrictive
        # default-src could break the wasm app), and no X-Frame-Options.
        response.headers.setdefault("Content-Security-Policy", "frame-ancestors 'self'")
    else:
        response.headers.setdefault("X-Frame-Options", "DENY")
        if path == "/" or path.startswith("/ui"):
            response.headers.setdefault(
                "Content-Security-Policy", _content_security_policy(request)
            )
    if path.startswith("/api/"):
        response.headers.setdefault("Cache-Control", "no-store")
    return response


# Registered after the security-headers middleware above so it stays the
# outermost user middleware: every response produced inside it - gate
# rejections, error-handler responses, /health and /readyz - carries
# X-Request-ID (the trusted-host/setup pair added above stays inside it).
app.add_middleware(RequestIdMiddleware)

app.include_router(api_router)


def _editor_media_type(target: Path) -> str:
    # A wrong wasm type makes the browser refuse to stream-compile it, so set
    # it explicitly regardless of mimetypes guessing.
    if target.suffix.lower() == ".wasm":
        return "application/wasm"
    guessed, _ = mimetypes.guess_type(target.name)
    return guessed or "application/octet-stream"


def _accepts_gzip(request: Request) -> bool:
    for part in request.headers.get("accept-encoding", "").split(","):
        if part.split(";")[0].strip().lower() == "gzip":
            return True
    return False


# The pinned FilmCraft web build, embedded at app/filmcraft-ui by the image
# build and served on this origin at /editor/ (replacing the old separate
# nginx container). Registered unconditionally: the handler
# reads FILMCRAFT_UI_DIR at request time and 404s when the assets are absent
# (dev/test trees). Like every non-UI route it stays behind the setup gate.
# HEAD rides along with GET (the old nginx static serving answered it;
# FastAPI's @app.get alone would 405 it).
@app.api_route("/editor", methods=["GET", "HEAD"], include_in_schema=False)
def editor_redirect() -> RedirectResponse:
    return RedirectResponse("/editor/", status_code=307)


@app.api_route("/editor/{path:path}", methods=["GET", "HEAD"], include_in_schema=False)
def editor_app(path: str, request: Request) -> FileResponse:
    root = FILMCRAFT_UI_DIR.resolve()
    target = (FILMCRAFT_UI_DIR / path).resolve()
    if not path or target.is_dir():
        target = root / "index.html"
    if root in target.parents and target.is_file():
        headers: dict[str, str] = {}
        suffix = target.suffix.lower()
        # Cache policy matching the old nginx map: hashed js/wasm assets are
        # immutable; everything else under /editor/ must revalidate.
        if suffix in {".js", ".wasm"}:
            headers["Cache-Control"] = "public, max-age=31536000, immutable"
        else:
            headers["Cache-Control"] = "no-cache"
        media_type = _editor_media_type(target)
        gzipped = target.with_name(target.name + ".gz")
        if suffix in {".wasm", ".js", ".html"} and gzipped.is_file() and _accepts_gzip(request):
            headers["Content-Encoding"] = "gzip"
            headers["Vary"] = "Accept-Encoding"
            return FileResponse(gzipped, media_type=media_type, headers=headers)
        return FileResponse(target, media_type=media_type, headers=headers)
    raise HTTPException(404)


# Bookmark compat for the old host page on the editor origin: bounce a valid
# episode id into the SPA's editor route. The /host/ static files themselves
# are not served.
@app.api_route("/host", methods=["GET", "HEAD"], include_in_schema=False)
@app.api_route("/host/", methods=["GET", "HEAD"], include_in_schema=False)
def host_redirect(request: Request) -> RedirectResponse:
    raw = request.query_params.get("episode")
    episode: uuid.UUID | None = None
    if raw:
        try:
            episode = uuid.UUID(raw)
        except ValueError:
            episode = None
    if episode is None:
        raise HTTPException(404)
    return RedirectResponse(f"/ui/episodes/{episode}/editor", status_code=307)


# The built SPA is copied to app/ui by the image build. When it is absent
# (development and tests) the JSON root endpoint remains available.
if (UI_DIR / "index.html").is_file():
    assets = UI_DIR / "assets"
    if assets.is_dir():
        app.mount("/ui/assets", StaticFiles(directory=assets), name="ui-assets")

    @app.get("/ui", include_in_schema=False)
    def ui_redirect() -> RedirectResponse:
        return RedirectResponse("/ui/", status_code=307)

    @app.get("/ui/{path:path}", include_in_schema=False)
    def ui_app(path: str) -> FileResponse:
        root = UI_DIR.resolve()
        target = (UI_DIR / path).resolve()
        if root in target.parents and target.is_file():
            return FileResponse(target)
        # Client-side routes: always revalidate the shell so upgrades take effect.
        return FileResponse(root / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/ui/", status_code=307)

else:

    @app.get("/", include_in_schema=False)
    def index() -> dict[str, str]:
        return {"service": "dossier", "version": __version__}
