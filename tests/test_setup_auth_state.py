"""DB-free tests for the consolidated setup auth and model-download state.

One ``SetupAuthState`` owns the per-boot token, its invalidation latch and
the failed-attempt budget behind a single lock, and one
``ModelDownloadProgress`` owns the download state with its asyncio
single-flight lock and threading admission guard. These tests pin the
budget semantics (exhaustion, success reset, token rotation, manual
reset), the latch, the single mint under concurrency and the absence of a
second state copy in the router.
"""

from __future__ import annotations

import ast
import secrets
import threading
from pathlib import Path

import pytest

from app.api import setup as setup_api
from app.services import setup as setup_service
from app.services.setup import ModelDownloadProgress, SetupAuthState

ROOT = Path(__file__).resolve().parents[1]
SETUP_API_FILE = ROOT / "app" / "api" / "setup.py"


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """These checks are pure/unit; skip conftest's Postgres migration."""


def _mint(auth: SetupAuthState) -> str:
    token = auth.get_or_create_token()
    assert token
    return token


def test_router_has_no_second_state_copy() -> None:
    assert setup_api.get_setup_auth_state() is setup_service.setup_auth_state()
    assert setup_api.get_setup_auth_state() is setup_api.get_setup_auth_state()
    for name in (
        "_TOKEN_ATTEMPT_LOCK",
        "_token_failed_attempts",
        "_token_attempt_fingerprint",
        "SETUP_TOKEN_MAX_FAILED_ATTEMPTS",
    ):
        assert not hasattr(setup_api, name), name


def test_budget_exhaustion_invalidates_the_token() -> None:
    auth = SetupAuthState(max_failed_attempts=3)
    token = _mint(auth)
    assert auth.verify("wrong") is False
    assert auth.verify("wrong") is False
    assert auth.verify("wrong") is False
    assert auth.get_or_create_token() is None
    assert auth.matches(token) is False
    assert auth.verify(token) is False


def test_success_resets_the_budget() -> None:
    auth = SetupAuthState(max_failed_attempts=3)
    token = _mint(auth)
    assert auth.verify("wrong") is False
    assert auth.verify("wrong") is False
    assert auth.verify(token) is True
    assert auth.verify("wrong") is False
    assert auth.verify("wrong") is False
    assert auth.matches(token) is True


def test_token_rotation_restarts_the_budget() -> None:
    auth = SetupAuthState(max_failed_attempts=3)
    _mint(auth)
    assert auth.verify("wrong") is False
    assert auth.verify("wrong") is False
    auth.reset_token()
    rotated = _mint(auth)
    assert auth.verify("wrong") is False
    assert auth.verify("wrong") is False
    assert auth.matches(rotated) is True


def test_reset_attempts_clears_the_budget_without_rotating() -> None:
    auth = SetupAuthState(max_failed_attempts=2)
    token = _mint(auth)
    assert auth.verify("wrong") is False
    auth.reset_attempts()
    # A second failure would exhaust the budget if the reset had not run.
    assert auth.verify("wrong") is False
    assert auth.matches(token) is True
    assert auth.get_or_create_token() == token


@pytest.mark.parametrize("candidate", ["tökén-€", "", None])
def test_rejects_non_ascii_and_empty_candidates(candidate: str | None) -> None:
    auth = SetupAuthState()
    _mint(auth)
    assert auth.matches(candidate) is False
    assert auth.verify(candidate) is False


def test_invalidation_latch_blocks_remint_until_reset() -> None:
    auth = SetupAuthState()
    token = _mint(auth)
    auth.invalidate()
    assert auth.get_or_create_token() is None
    assert auth.matches(token) is False
    auth.reset_token()
    fresh = _mint(auth)
    assert fresh != token
    assert auth.matches(fresh) is True


def test_concurrent_mint_mints_once(monkeypatch: pytest.MonkeyPatch) -> None:
    auth = SetupAuthState()
    real_token_urlsafe = secrets.token_urlsafe
    mint_calls: list[int] = []

    def counting_token_urlsafe(nbytes: int) -> str:
        mint_calls.append(nbytes)
        return real_token_urlsafe(nbytes)

    monkeypatch.setattr(secrets, "token_urlsafe", counting_token_urlsafe)
    barrier = threading.Barrier(8)
    mints: list[str | None] = []
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            barrier.wait(timeout=10)
            mints.append(auth.get_or_create_token())
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert not errors
    assert all(not thread.is_alive() for thread in threads)
    assert mint_calls == [32]
    assert len(mints) == 8
    assert len(set(mints)) == 1
    assert mints[0]


def test_model_download_progress_state_and_admission() -> None:
    progress = ModelDownloadProgress()
    assert progress.snapshot() == {
        "models_state": "not_started",
        "models_total": 0,
        "models_done": 0,
        "models_current": None,
        "models_error_code": None,
    }
    progress.record(done=3, total=10, current="x")
    assert progress.snapshot() == {
        "models_state": "downloading",
        "models_total": 10,
        "models_done": 3,
        "models_current": "x",
        "models_error_code": None,
    }
    progress.reset()
    assert progress.snapshot()["models_state"] == "not_started"
    assert progress.admit() is True
    assert progress.admit() is False
    progress.release()
    assert progress.admit() is True
    progress.release()


@pytest.mark.slow
def test_router_source_has_no_lock_call_or_removed_globals() -> None:
    tree = ast.parse(SETUP_API_FILE.read_text(encoding="utf-8"))
    lock_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "Lock"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "threading"
    ]
    assert lock_calls == []
    removed = {
        "_TOKEN_ATTEMPT_LOCK",
        "_token_failed_attempts",
        "_token_attempt_fingerprint",
        "SETUP_TOKEN_MAX_FAILED_ATTEMPTS",
    }
    assigned: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assigned.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            assigned.add(node.target.id)
    assert assigned & removed == set()
