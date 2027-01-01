"""Run the real-backend Playwright critical journey against real Postgres.

Starts the loopback OIDC test provider and the real FastAPI app (serving the
built SPA from ``web/dist``), then runs the Playwright project in
``web/e2e-real``. The caller must have run ``uv sync --frozen --extra dev``,
``pnpm install --frozen-lockfile``, ``pnpm run build`` in ``web/`` and
installed the Chromium browser. Postgres must be reachable through
``DOSSIER_TEST_DATABASE_URL`` (defaults to the Compose test database from
AGENTS.md) and Valkey through ``DOSSIER_VALKEY_URL`` (default
``redis://localhost:6379/0``).

Logs are written to ``E2E_LOG_DIR`` when set (kept for evidence); otherwise
they live in a temporary directory and are printed when the journey fails.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from quoin_devtools.pytest_helpers import require_destructive_database_url

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"
DEFAULT_DATABASE_URL = "postgresql+psycopg://dossier:devpassword@127.0.0.1:55433/dossier_test"
E2E_SETTINGS_KEY = "e2e-test-settings-key-0123456789abcdef0123456789"
CLIENT_ID = "dossier-e2e"
DATABASE_URL_ENV = "DOSSIER_TEST_DATABASE_URL"
DESTRUCTIVE_OVERRIDE_ENV = "DOSSIER_TEST_ALLOW_DESTRUCTIVE"


def require_e2e_database_url(database_url: str) -> str:
    """Fail closed unless the URL targets a disposable ``*_test*`` database."""

    try:
        return require_destructive_database_url(
            DATABASE_URL_ENV,
            override_env=DESTRUCTIVE_OVERRIDE_ENV,
            match="contains",
            environ={
                DATABASE_URL_ENV: database_url,
                DESTRUCTIVE_OVERRIDE_ENV: os.environ.get(DESTRUCTIVE_OVERRIDE_ENV, ""),
            },
            missing_message=(
                "Cannot run the real-backend E2E journey: DOSSIER_TEST_DATABASE_URL is not set. "
                "Point it at a disposable PostgreSQL database whose name contains _test."
            ),
            error_context=(
                "the E2E runner seeds Alembic migrations and overwrites persisted settings"
            ),
        )
    except pytest.UsageError as exc:
        raise ValueError(str(exc)) from None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_health(
    name: str,
    url: str,
    process: subprocess.Popen[bytes],
    *,
    timeout_s: float = 120.0,
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"{name} exited before becoming healthy (code {process.returncode})")
        try:
            with urllib.request.urlopen(url, timeout=1.0) as response:
                if response.status == 200:
                    return
        except OSError, urllib.error.URLError:
            time.sleep(0.2)
    raise RuntimeError(f"timed out waiting for {name} at {url}")


def _stop(process: subprocess.Popen[bytes] | None) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        if hasattr(os, "killpg"):
            os.killpg(process.pid, signal.SIGTERM)
        else:  # pragma: no cover - the journey is a Linux/macOS CI gate
            process.terminate()
        process.wait(timeout=10)
    except ProcessLookupError, subprocess.TimeoutExpired:
        if hasattr(os, "killpg"):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
        else:  # pragma: no cover
            process.kill()
        process.wait(timeout=5)


def _tail(path: Path, *, lines: int = 160) -> str:
    if not path.is_file():
        return f"(no log at {path})"
    content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(content[-lines:])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database-url",
        default=os.environ.get("DOSSIER_TEST_DATABASE_URL", DEFAULT_DATABASE_URL),
    )
    args = parser.parse_args(argv)
    try:
        database_url = require_e2e_database_url(args.database_url)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if not (WEB / "dist" / "index.html").is_file():
        print(
            "web/dist is missing: run `pnpm run build` in web/ before the real E2E journey",
            file=sys.stderr,
        )
        return 1
    if not (WEB / "node_modules" / "@playwright" / "test").exists():
        print(
            "web/node_modules is missing: run `pnpm install --frozen-lockfile` in web/",
            file=sys.stderr,
        )
        return 1
    pnpm = shutil.which("pnpm")
    if pnpm is None:
        print("pnpm is required to run the real E2E journey", file=sys.stderr)
        return 1

    workdir = Path(tempfile.mkdtemp(prefix="dossier-e2e-"))
    config_dir = workdir / "config"
    config_dir.mkdir(parents=True)
    log_env = os.environ.get("E2E_LOG_DIR")
    log_dir = Path(log_env) if log_env else workdir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    provider_log = log_dir / "oidc-provider.log"
    api_log = log_dir / "api.log"

    env = os.environ.copy()
    env.update(
        {
            "DOSSIER_DATABASE_URL": database_url,
            "DOSSIER_MIGRATION_DATABASE_URL": database_url,
            "DOSSIER_CONFIG_DIR": str(config_dir),
            "DOSSIER_SETTINGS_KEY": env.get("DOSSIER_SETTINGS_KEY", E2E_SETTINGS_KEY),
            "DOSSIER_UI_DIR": str(WEB / "dist"),
            "DOSSIER_ENV": env.get("DOSSIER_ENV", "dev"),
        }
    )

    idp_port = _free_port()
    api_port = _free_port()
    issuer = f"http://127.0.0.1:{idp_port}"
    redirect_uri = f"http://127.0.0.1:{api_port}/api/auth/oidc/callback"

    provider: subprocess.Popen[bytes] | None = None
    api: subprocess.Popen[bytes] | None = None
    failed = False
    try:
        seed = subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools" / "e2e" / "seed.py"),
                "--database-url",
                database_url,
                "--issuer",
                issuer,
                "--client-id",
                CLIENT_ID,
                "--redirect-uri",
                redirect_uri,
                "--config-dir",
                str(config_dir),
            ],
            env=env,
            check=False,
        )
        if seed.returncode != 0:
            print("E2E database preparation failed", file=sys.stderr)
            return seed.returncode

        with provider_log.open("wb") as provider_out:
            provider = subprocess.Popen(
                [
                    sys.executable,
                    str(ROOT / "tools" / "e2e" / "oidc_provider.py"),
                    "--port",
                    str(idp_port),
                    "--client-id",
                    CLIENT_ID,
                    "--issuer",
                    issuer,
                ],
                cwd=ROOT,
                env=env,
                stdout=provider_out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        _wait_for_health("OIDC provider", f"{issuer}/health", provider, timeout_s=30)

        with api_log.open("wb") as api_out:
            api = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "app.main:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(api_port),
                ],
                cwd=ROOT,
                env=env,
                stdout=api_out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        _wait_for_health("Dossier API", f"http://127.0.0.1:{api_port}/health", api)

        playwright_env = os.environ.copy()
        playwright_env["E2E_BASE_URL"] = f"http://127.0.0.1:{api_port}"
        result = subprocess.run(
            [pnpm, "run", "test:e2e:real"],
            cwd=WEB,
            env=playwright_env,
            check=False,
        )
        if result.returncode != 0:
            print("Real-backend critical journey failed", file=sys.stderr)
            failed = True
            return result.returncode
        print(f"Real-backend critical journey passed against {issuer} -> :{api_port}")
        return 0
    except Exception as exc:  # noqa: BLE001 - surface startup failures with logs below
        print(f"Real E2E runner failed: {exc}", file=sys.stderr)
        failed = True
        return 1
    finally:
        _stop(api)
        _stop(provider)
        if failed:
            print("--- OIDC provider log ---", file=sys.stderr)
            print(_tail(provider_log), file=sys.stderr)
            print("--- Dossier API log ---", file=sys.stderr)
            print(_tail(api_log), file=sys.stderr)
        if log_env:
            print(f"E2E logs: {log_dir}")
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
