"""Runtime settings view: bootstrap layer, versioned snapshot, request scope.

One ``RuntimeSettings`` pairs the immutable bootstrap configuration with a
versioned PostgreSQL snapshot so a reader sees one revision for a whole
request; the middleware publishes it into the ASGI scope and app state and
the dependency reads it back. Two app instances in one process keep separate
published views. No database is required here (runs with ``--noconftest``).
"""

from __future__ import annotations

import ast
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

from app.api import middleware as middleware_module
from app.api.deps import get_runtime_settings
from app.api.middleware import publish_runtime_settings
from app.config import BOOTSTRAP_ONLY_FIELDS, Settings
from app.core.settings_runtime import (
    PersistedSnapshot,
    RuntimeSettings,
    StoredSecret,
    apply_snapshot_to_settings,
    bootstrap_identity,
    bootstrap_settings,
    current_runtime_settings,
    explicit_runtime_values,
    reset_runtime_settings_state,
    resolve_stored_secret,
)


def _fresh(**kwargs: Any) -> Settings:
    return Settings(_env_file=None, **kwargs)


# ------------------------------------------------------------ bootstrap layer


def test_bootstrap_layer_is_the_bootstrap_allowlist_only(tmp_path: Path) -> None:
    cfg = _fresh(config_dir=tmp_path, s3_bucket="live-bucket", match_floor=0.9)

    bootstrap = bootstrap_settings(cfg)

    for name in BOOTSTRAP_ONLY_FIELDS:
        assert getattr(bootstrap, name) == getattr(cfg, name), name
    # Persisted values never leak into the bootstrap layer: code defaults.
    assert bootstrap.s3_bucket == ""
    assert bootstrap.match_floor == pytest.approx(0.65)
    assert bootstrap != cfg


def test_bootstrap_identity_never_carries_secret_material(tmp_path: Path) -> None:
    secret = "k" * 40
    identity = bootstrap_identity(_fresh(config_dir=tmp_path, settings_key=secret))

    assert all(secret not in repr(part) for part in identity)
    assert identity == bootstrap_identity(_fresh(config_dir=tmp_path, settings_key=secret))
    assert identity != bootstrap_identity(_fresh(config_dir=tmp_path, settings_key="m" * 40))


# ------------------------------------------------------- versioned runtime view


def test_runtime_view_resolves_snapshot_values_and_rebases_paths() -> None:
    snapshot = PersistedSnapshot(
        revision=4,
        values={"match_floor": 0.72, "models_dir": Path("/srv/models")},
        setup_completed_at=datetime(2026, 12, 16, tzinfo=UTC),
    )
    runtime = RuntimeSettings(bootstrap=bootstrap_settings(_fresh()), snapshot=snapshot)

    assert runtime.revision == 4
    assert runtime.setup_complete is True
    assert runtime.get("match_floor") == pytest.approx(0.72)
    # Model-path defaults follow the persisted models_dir, as the live applier does.
    assert runtime.get("face_model_path") == _fresh(models_dir=Path("/srv/models")).face_model_path


def test_runtime_view_is_a_stable_version_across_later_applies() -> None:
    reset_runtime_settings_state()
    try:
        first = RuntimeSettings(
            bootstrap=bootstrap_settings(_fresh()),
            snapshot=PersistedSnapshot(revision=1, values={"match_floor": 0.7}),
        )
        apply_snapshot_to_settings(PersistedSnapshot(revision=2, values={"match_floor": 0.8}))

        assert first.revision == 1
        assert first.get("match_floor") == pytest.approx(0.7)
        current = current_runtime_settings()
        assert current.revision == 2
        assert current.get("match_floor") == pytest.approx(0.8)
    finally:
        reset_runtime_settings_state()


def test_explicit_init_kwargs_win_over_the_snapshot() -> None:
    cfg = _fresh(
        s3_bucket="init-bucket",
        match_floor=0.9,
        s3_access_key="init-akid",
    )
    runtime = RuntimeSettings(
        bootstrap=bootstrap_settings(cfg),
        snapshot=PersistedSnapshot(
            revision=2,
            values={"s3_bucket": "stored-bucket", "match_floor": 0.7, "s3_region": "eu-x-1"},
            secrets={"s3_access_key": "stored-akid"},
            secret_keys=frozenset({"s3_access_key"}),
        ),
        explicit=explicit_runtime_values(cfg),
    )

    # Same precedence as apply_snapshot_to_settings: init kwargs > persisted.
    assert runtime.get("s3_bucket") == "init-bucket"
    assert runtime.get("match_floor") == pytest.approx(0.9)
    assert runtime.get("s3_access_key") == SecretStr("init-akid")
    # Non-explicit fields still follow the snapshot.
    assert runtime.get("s3_region") == "eu-x-1"
    # The explicit mapping is read-only.
    with pytest.raises(TypeError):
        runtime.explicit["s3_bucket"] = "mutated"  # type: ignore[index]


def test_current_view_carries_explicit_init_fields(tmp_path: Path) -> None:
    reset_runtime_settings_state()
    try:
        cfg = _fresh(config_dir=tmp_path, s3_bucket="init-bucket")
        apply_snapshot_to_settings(
            PersistedSnapshot(revision=3, values={"s3_bucket": "stored-bucket"}),
            cfg,
        )
        runtime = current_runtime_settings(cfg)

        assert runtime.revision == 3
        assert runtime.get("s3_bucket") == "init-bucket"
    finally:
        reset_runtime_settings_state()


def test_secret_failure_is_fail_closed_in_the_view() -> None:
    runtime = RuntimeSettings(
        bootstrap=bootstrap_settings(_fresh()),
        snapshot=PersistedSnapshot(
            secret_keys=frozenset({"s3_access_key"}),
            secret_errors={"s3_access_key": "settings_key_missing"},
        ),
    )

    assert runtime.get("s3_access_key") == SecretStr("")
    assert runtime.secret_error("s3_access_key") == "settings_key_missing"
    assert runtime.secret_error("s3_secret_key") is None


# ------------------------------------------------------------- request scope


def test_publish_is_request_and_app_scoped() -> None:
    app_a = SimpleNamespace(state=SimpleNamespace())
    app_b = SimpleNamespace(state=SimpleNamespace())
    scope_a: dict[str, Any] = {"type": "http", "app": app_a, "state": {}}
    scope_b: dict[str, Any] = {"type": "http", "app": app_b, "state": {}}
    runtime_a = publish_runtime_settings(
        scope_a, PersistedSnapshot(revision=3, values={"match_floor": 0.7})
    )
    runtime_b = publish_runtime_settings(
        scope_b, PersistedSnapshot(revision=9, values={"match_floor": 0.9})
    )

    assert runtime_a.revision == 3
    assert runtime_b.revision == 9
    assert app_a.state.settings_runtime is runtime_a
    assert app_b.state.settings_runtime is runtime_b
    assert scope_a["state"]["settings_revision"] == 3
    assert scope_b["state"]["settings_revision"] == 9
    assert runtime_a.get("match_floor") == pytest.approx(0.7)
    assert runtime_b.get("match_floor") == pytest.approx(0.9)


async def test_setup_gate_reads_the_versioned_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    """The gate follows the published snapshot, not the mutable singleton."""

    assert current_runtime_settings().setup_complete is False

    async def fake_run(scope: dict[str, Any], callback: Any) -> PersistedSnapshot:
        return PersistedSnapshot(
            revision=7,
            setup_completed_at=datetime(2026, 12, 19, tzinfo=UTC),
        )

    monkeypatch.setattr(middleware_module, "_run_with_uow", fake_run)
    scope: dict[str, Any] = {
        "type": "http",
        "app": SimpleNamespace(state=SimpleNamespace()),
        "state": {},
    }

    assert await middleware_module._setup_complete_live(scope) is True
    assert scope["state"]["settings_revision"] == 7


async def test_setup_gate_fails_closed_when_the_store_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def failing_run(scope: dict[str, Any], callback: Any) -> PersistedSnapshot:
        raise RuntimeError("settings store is down")

    monkeypatch.setattr(middleware_module, "_run_with_uow", failing_run)
    scope: dict[str, Any] = {
        "type": "http",
        "app": SimpleNamespace(state=SimpleNamespace()),
        "state": {},
    }

    assert await middleware_module._setup_complete_live(scope) is None
    assert "settings_runtime" not in scope["state"]


# ------------------------------------------------------ single-writer invariant

_ROOT = Path(__file__).resolve().parents[1]
_APPLIER = _ROOT / "app" / "core" / "settings_runtime.py"


def _check_only_the_settings_applier_mutates_the_live_singleton() -> None:
    """Acceptance ratchet: one applier owns writes to the live ``settings``."""

    offenders: list[tuple[str, int, str]] = []
    for path in sorted((_ROOT / "app").rglob("*.py")):
        if path == _APPLIER:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            targets: list[ast.expr] = []
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                targets = [node.target]
            for target in targets:
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "settings"
                ):
                    offenders.append((str(path.relative_to(_ROOT)), target.lineno, target.attr))
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "setattr"
                and node.args
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id == "settings"
            ):
                offenders.append((str(path.relative_to(_ROOT)), node.lineno, "setattr"))
    assert offenders == []


async def test_host_gate_reads_the_versioned_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The host allowlist comes from the request snapshot, not the singleton."""

    async def fake_run(scope: dict[str, Any], callback: Any) -> PersistedSnapshot:
        return PersistedSnapshot(revision=4, values={"trusted_hosts": ["nas.local"]})

    monkeypatch.setattr(middleware_module, "_run_with_uow", fake_run)
    seen: list[dict[str, Any]] = []

    async def inner(scope: dict[str, Any], receive: Any, send: Any) -> None:
        seen.append(scope)

    scope: dict[str, Any] = {
        "type": "http",
        "path": "/api/shows",
        "headers": [(b"host", b"nas.local")],
        "app": SimpleNamespace(state=SimpleNamespace()),
        "state": {},
    }
    await middleware_module.TrustedHostMiddleware(inner)(scope, None, None)

    assert seen, "the snapshot-trusted host must reach the app"


async def test_auth_gate_reads_the_versioned_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OIDC gate fields come from the snapshot; the singleton stays untouched."""

    async def fake_run(scope: dict[str, Any], callback: Any) -> PersistedSnapshot:
        return PersistedSnapshot(
            revision=5,
            values={
                "oidc_enabled": True,
                "oidc_issuer_url": "",
                "oidc_client_id": "",
                "oidc_redirect_uri": "",
            },
        )

    monkeypatch.setattr(middleware_module, "_run_with_uow", fake_run)
    messages: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        messages.append(message)

    async def inner(scope: dict[str, Any], receive: Any, send: Any) -> None:
        raise AssertionError("a misconfigured gate must not reach the app")

    scope: dict[str, Any] = {
        "type": "http",
        "path": "/api/shows",
        "method": "GET",
        "headers": [],
        "app": SimpleNamespace(state=SimpleNamespace()),
        "state": {},
    }
    await middleware_module.AuthGateMiddleware(inner)(scope, None, send)

    assert messages[0]["status"] == 503
    body = b"".join(
        message.get("body", b"") for message in messages if message["type"] == "http.response.body"
    )
    assert b"auth_misconfigured" in body


def test_effective_view_carries_the_snapshot_marker_and_secret_bookkeeping() -> None:
    """A request view handed to setup services keeps live-equivalent state."""

    runtime = RuntimeSettings(
        bootstrap=bootstrap_settings(_fresh()),
        snapshot=PersistedSnapshot(
            revision=3,
            secret_keys=frozenset({"s3_access_key", "s3_secret_key"}),
            secret_errors={"s3_secret_key": "settings_key_missing"},
            setup_completed_at=datetime(2026, 12, 19, tzinfo=UTC),
        ),
    )

    effective = runtime.effective()

    assert effective.setup_complete is True
    assert resolve_stored_secret(effective, "s3_secret_key") == StoredSecret(
        value="", present=True, error="settings_key_missing"
    )
    assert resolve_stored_secret(effective, "s3_access_key").present is True


def test_effective_view_reapplies_snapshot_instead_of_pinning_prior_values() -> None:
    """Setup completion rewrites the same view; prior snapshot fields are not explicit."""

    runtime = RuntimeSettings(
        bootstrap=bootstrap_settings(_fresh()),
        snapshot=PersistedSnapshot(revision=2, values={"s3_bucket": "old-bucket"}),
    )
    effective = runtime.effective()
    assert effective.s3_bucket == "old-bucket"

    apply_snapshot_to_settings(
        PersistedSnapshot(revision=3, values={"s3_bucket": "corrected-bucket"}),
        effective,
    )

    assert effective.s3_bucket == "corrected-bucket"


def _check_request_gates_do_not_read_gate_fields_from_the_live_singleton() -> None:
    """Acceptance ratchet: host/OIDC/setup gates resolve the request snapshot."""

    gate_modules = (
        _ROOT / "app" / "api" / "middleware.py",
        _ROOT / "app" / "api" / "auth.py",
        _ROOT / "app" / "api" / "setup.py",
    )
    gate_fields = frozenset(
        {
            "auth_enabled",
            "auth_misconfigured",
            "cookie_secure",
            "oidc_allowed_groups",
            "oidc_client_id",
            "oidc_client_secret",
            "oidc_client_secret_unavailable",
            "oidc_enabled",
            "oidc_issuer_url",
            "oidc_redirect_uri",
            "setup_complete",
            "trusted_host_set",
            "trusted_hosts",
        }
    )
    offenders: list[tuple[str, int, str]] = []
    for path in gate_modules:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "settings"
                and node.attr in gate_fields
            ):
                offenders.append((path.name, node.lineno, node.attr))
    assert offenders == []


def test_dependency_reads_the_request_snapshot_and_falls_back() -> None:
    runtime = RuntimeSettings(
        bootstrap=bootstrap_settings(_fresh()),
        snapshot=PersistedSnapshot(revision=5),
    )
    request = SimpleNamespace(state=SimpleNamespace(settings_runtime=runtime))

    assert get_runtime_settings(request) is runtime

    fallback = get_runtime_settings(SimpleNamespace(state=SimpleNamespace()))
    assert isinstance(fallback, RuntimeSettings)


# ------------------------------------------- request-path live settings budget

# Every module that serves a request (HTTP or WebSocket) resolves values from
# the request RuntimeSettings, never the mutable singleton. The single budgeted
# import is the per-boot setup token lifecycle in app/api/setup.py: it is
# process bootstrap, hands the object over and reads no field from it (status,
# S3 probe and completion all use the request snapshot).
_REQUEST_PATH_LIVE_SETTINGS_BUDGET = {
    "app/api/websocket.py": 0,
    "app/api/edits.py": 0,
    "app/api/setup.py": 1,
}
_SETUP_TOKEN_HANDOFF = frozenset({"ensure_token_when_incomplete"})


def test_request_paths_do_not_read_live_settings() -> None:
    """Acceptance ratchet: websocket/edits/setup resolve the request view."""

    offenders: list[tuple[str, int, str]] = []
    for relative, import_budget in _REQUEST_PATH_LIVE_SETTINGS_BUDGET.items():
        path = _ROOT / relative
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imports = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "app.config":
                imports += sum(alias.name == "settings" for alias in node.names)
            elif isinstance(node, ast.Import):
                imports += sum(alias.name == "app.config" for alias in node.names)
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "settings"
            ):
                offenders.append((relative, node.lineno, f"settings.{node.attr}"))
            if isinstance(node, ast.Call):
                handoff = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
                arguments = [*node.args, *(keyword.value for keyword in node.keywords)]
                if (
                    any(
                        isinstance(argument, ast.Name) and argument.id == "settings"
                        for argument in arguments
                    )
                    and handoff not in _SETUP_TOKEN_HANDOFF
                ):
                    offenders.append((relative, node.lineno, f"{handoff}(settings)"))
        if imports > import_budget:
            offenders.append((relative, 0, f"imports={imports} budget={import_budget}"))
    assert offenders == []


# ------------------------------------------- repo-wide settings import budget

# Every module in app/, alembic/ and tools/ that imports the process settings
# singleton. New imports are forbidden; a module that stops reading live
# settings must be removed here in the same change, so the list only shrinks.
# Request-path modules are held to the stricter budget above (websocket/edits:
# zero).
_SETTINGS_IMPORT_ALLOWLIST = frozenset(
    {
        "app/__main__.py",
        "app/api/deps.py",
        "app/api/health.py",
        "app/api/middleware.py",
        "app/api/setup.py",
        "app/checks.py",
        "app/composition.py",
        "app/core/settings_runtime.py",
        "app/core/settings_sync.py",
        "app/db/session.py",
        "app/edit/token.py",
        "app/main.py",
        "app/media/vad.py",
        "app/queue/client.py",
        "app/queue/locks.py",
        "app/queue/settings.py",
        "app/queue/tasks.py",
        "app/services/edit_build.py",
        "app/services/edit_exports.py",
        "app/services/edit_projects.py",
        "app/services/edit_runtime.py",
        "app/services/edit_sessions.py",
        "app/services/edit_translation.py",
        "app/services/episodes.py",
        "app/services/gc.py",
        "app/services/identity.py",
        "app/services/ingest.py",
        "app/services/jobs.py",
        "app/services/jobs_chain.py",
        "app/services/jobs_routing.py",
        "app/services/labels.py",
        "app/services/match_enroll.py",
        "app/services/match_face.py",
        "app/services/match_mic.py",
        "app/services/match_reads.py",
        "app/services/match_write.py",
        "app/services/matches.py",
        "app/services/media.py",
        "app/services/resources.py",
        "app/services/roster_export.py",
        "app/services/roster_export_bundle.py",
        "app/services/settings.py",
        "app/services/settings_store.py",
        "app/services/setup.py",
        "app/services/thresholds.py",
        "app/services/track_asd.py",
        "app/services/track_asd_math.py",
        "app/services/track_audio.py",
        "app/services/track_audit.py",
        "app/services/track_face_embed.py",
        "app/services/track_faces.py",
        "app/services/track_faces_math.py",
        "app/services/track_reads.py",
        "app/services/track_voice_embed.py",
        "app/services/tracks.py",
        "app/services/transcribe.py",
        "app/services/workcache.py",
        "alembic/env.py",
        "tools/backup_restore/run_drill.py",
        "tools/eval_episode.py",
        "tools/fetch_models.py",
    }
)


def _check_live_settings_imports_only_shrink() -> None:
    """Every module importing the process singleton is pinned and budgeted."""

    found: set[str] = set()
    paths = [
        path
        for directory in ("app", "alembic", "tools")
        for path in sorted((_ROOT / directory).rglob("*.py"))
    ]
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                (
                    isinstance(node, ast.ImportFrom)
                    and node.module == "app.config"
                    and any(alias.name == "settings" for alias in node.names)
                )
                or isinstance(node, ast.Import)
                and any(alias.name == "app.config" for alias in node.names)
            ):
                found.add(path.relative_to(_ROOT).as_posix())
    assert found == set(_SETTINGS_IMPORT_ALLOWLIST)


# ------------------------------------------- settings monkeypatch budget

# The suite drives settings through the store (request-path tests, the shared
# ``uow``) or through ``tests/settings_support.apply_settings`` (unit tests with
# no request scope), never by monkeypatching the live object or a module's
# Settings reference. Remaining budget entries are justified:
# - bootstrap-only process configuration (env, config_dir, settings_key,
#   editor_token_secret) cannot be part of a persisted snapshot;
# - worker/queue modules keep their own module-level Settings reference,
#   swapped by routing tests that run outside a request;
# - the settings_support entry is that bridge's own bootstrap-field write.
# Budgets only shrink: lowering a count means editing this table.
_SETTINGS_MONKEYPATCH_BUDGET: dict[str, dict[str, int]] = {
    # The bridge records undo for bootstrap fields, applier-touched fields and
    # model paths (three setattr call sites), never a test's own patching.
    "tests/settings_support.py": {"settings": 3},
    "tests/test_api_setup.py": {"settings": 3},
    "tests/test_auth_oidc.py": {"settings": 1},
    "tests/test_edit_token.py": {"settings": 5},
    "tests/test_plugin_registry.py": {"jobs_module.settings": 3},
    "tests/test_queue.py": {
        "jobs_module.settings": 1,
        "task_module.settings": 8,
        "worker.settings": 4,
    },
    "tests/test_repositories.py": {"settings": 1},
    "tests/test_settings_api.py": {"settings": 2},
    "tests/test_settings_store.py": {"settings": 2},
    "tests/test_tracks.py": {"settings": 1},
}


def _settings_patch_target(node: ast.Call) -> str | None:
    """The settings reference a ``setattr`` call patches, if any.

    Both the live-object form (``setattr(settings, "x", value)``) and the
    module-reference form (``setattr(jobs_module, "settings", value)``) count.
    """

    target = node.args[0]
    attribute = node.args[1] if len(node.args) > 1 else None
    name = attribute.value if isinstance(attribute, ast.Constant) else None
    if isinstance(target, ast.Name):
        if target.id == "settings":
            return "settings"
        return f"{target.id}.settings" if name == "settings" else None
    if isinstance(target, ast.Attribute):
        if target.attr == "settings":
            base = target.value
            return f"{base.id}.settings" if isinstance(base, ast.Name) else "*.settings"
        return "*.settings" if name == "settings" else None
    if isinstance(target, ast.Constant) and isinstance(target.value, str):
        return target.value if target.value.endswith(".settings") else None
    return None


def _check_settings_monkeypatch_budget_only_shrinks() -> None:
    """Acceptance ratchet: no new monkeypatched settings in the suite."""

    found: dict[str, dict[str, int]] = {}
    for path in sorted((_ROOT / "tests").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        relative = path.relative_to(_ROOT).as_posix()
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "setattr"
                and node.args
            ):
                continue
            target = _settings_patch_target(node)
            if target is None:
                continue
            counts = found.setdefault(relative, {})
            counts[target] = counts.get(target, 0) + 1
    over_budget = {
        file: targets
        for file, targets in found.items()
        if any(
            count > _SETTINGS_MONKEYPATCH_BUDGET.get(file, {}).get(target, 0)
            for target, count in targets.items()
        )
    }
    assert over_budget == {}


# One bridge write: apply_settings restores the applier's bookkeeping after a
# unit-test override so a later request refresh does not reset it.
_PRIVATE_SETTINGS_WRITE_BUDGET = {
    "tests/settings_support.py": {"_persisted_applied_fields": 1},
}


def _check_no_test_writes_private_settings_fields() -> None:
    """Acceptance ratchet: private marker fields are production bookkeeping."""

    found: dict[str, dict[str, int]] = {}
    for path in sorted((_ROOT / "tests").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        relative = path.relative_to(_ROOT).as_posix()
        for node in ast.walk(tree):
            targets: list[ast.expr] = []
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                targets = [node.target]
            for target in targets:
                if isinstance(target, ast.Attribute) and target.attr.startswith("_persisted"):
                    counts = found.setdefault(relative, {})
                    counts[target.attr] = counts.get(target.attr, 0) + 1
    over_budget = {
        file: targets
        for file, targets in found.items()
        if any(
            count > _PRIVATE_SETTINGS_WRITE_BUDGET.get(file, {}).get(name, 0)
            for name, count in targets.items()
        )
    }
    assert over_budget == {}


def test_live_settings_budget_ledger() -> None:
    """Acceptance ratchet: every live-settings budget scan stays at zero drift."""

    _check_only_the_settings_applier_mutates_the_live_singleton()
    _check_request_gates_do_not_read_gate_fields_from_the_live_singleton()
    _check_live_settings_imports_only_shrink()
    _check_settings_monkeypatch_budget_only_shrinks()
    _check_no_test_writes_private_settings_fields()
