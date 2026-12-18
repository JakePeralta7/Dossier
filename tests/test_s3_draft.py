"""DB-free golden tests for the shared S3 draft merge primitive.

Pins the merge semantics both S3 probe endpoints rely on and ratchets the
single definition plus both consumers. No fixtures: runs with --noconftest.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

import app.services.s3_draft as s3_draft
from app.config import Settings
from app.core.settings_runtime import StoredSecret

KEY = "test-settings-key-" + "x" * 32
ROOT = Path(__file__).resolve().parents[1]
SERVICES = ROOT / "app" / "services"


def _config(**kwargs: Any) -> Settings:
    return Settings(_env_file=None, settings_key=KEY, **kwargs)


def _fake_resolver(
    monkeypatch: pytest.MonkeyPatch,
    results: Mapping[str, StoredSecret] | None = None,
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake(
        config: Settings,
        name: str,
        *,
        explicit: frozenset[str] | None = None,
        secret_keys: frozenset[str] | None = None,
        secret_errors: Mapping[str, str] | None = None,
    ) -> StoredSecret:
        calls.append({"name": name, "secret_keys": secret_keys, "secret_errors": secret_errors})
        return (results or {}).get(name, StoredSecret())

    monkeypatch.setattr(s3_draft, "resolve_stored_secret", fake)
    return calls


def test_posted_non_secret_values_win_and_are_stripped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _fake_resolver(monkeypatch)

    draft = s3_draft.merge_s3_draft(
        _config(s3_endpoint_url="https://stored:9000", s3_bucket="stored"),
        endpoint_url="  https://posted:9000  ",
        bucket="  posted-bucket  ",
        region="  eu-central-1  ",
        addressing_style="  virtual  ",
    )

    assert draft.endpoint_url == "https://posted:9000"
    assert draft.bucket == "posted-bucket"
    assert draft.region == "eu-central-1"
    # Addressing style is posted verbatim (today's behavior), never stripped.
    assert draft.addressing_style == "  virtual  "
    assert [call["name"] for call in calls] == ["s3_access_key", "s3_secret_key"]


def test_omitted_values_fall_back_to_config_and_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_resolver(monkeypatch)
    config = _config(
        s3_endpoint_url="https://stored:9000",
        s3_bucket="stored-bucket",
        s3_region="eu-west-1",
        s3_addressing_style="virtual",
    )
    config.s3_region = ""
    config.s3_addressing_style = ""

    draft = s3_draft.merge_s3_draft(config)

    assert draft.endpoint_url == "https://stored:9000"
    assert draft.bucket == "stored-bucket"
    assert draft.region == "us-east-1"
    assert draft.addressing_style == "path"


def test_blank_posted_non_secret_clears_but_blank_secret_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _fake_resolver(
        monkeypatch,
        {
            "s3_access_key": StoredSecret(value="stored-access", present=True),
            "s3_secret_key": StoredSecret(value="stored-secret", present=True),
        },
    )

    draft = s3_draft.merge_s3_draft(
        _config(
            s3_endpoint_url="https://stored:9000",
            s3_bucket="stored-bucket",
            s3_region="eu-west-1",
        ),
        endpoint_url="",
        bucket="",
        region="",
        access_key="",
        secret_key="   ",
    )

    assert draft.endpoint_url == ""
    assert draft.bucket == ""
    # Region keeps today's `or "us-east-1"` normalization even when posted blank.
    assert draft.region == "us-east-1"
    assert draft.access_key == "stored-access"
    assert draft.secret_key == "stored-secret"
    assert [call["name"] for call in calls] == ["s3_access_key", "s3_secret_key"]


def test_non_blank_posted_secret_wins_without_resolving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _fake_resolver(monkeypatch)

    draft = s3_draft.merge_s3_draft(
        _config(),
        access_key="  posted-access  ",
        secret_key="  posted-secret  ",
    )

    assert draft.access_key == "posted-access"
    assert draft.secret_key == "posted-secret"
    assert draft.access_key_error is None
    assert draft.secret_key_error is None
    assert calls == []


def test_resolver_receives_snapshot_markers_and_defaults_to_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _fake_resolver(monkeypatch)

    s3_draft.merge_s3_draft(_config(), access_key="", secret_key="")

    assert calls[0]["secret_keys"] is None
    assert calls[0]["secret_errors"] is None

    calls.clear()
    keys = frozenset({"s3_access_key"})
    errors = {"s3_access_key": "settings_key_missing"}
    s3_draft.merge_s3_draft(
        _config(),
        access_key="",
        secret_key="",
        secret_keys=keys,
        secret_errors=errors,
    )

    assert calls[0]["secret_keys"] is keys
    assert calls[0]["secret_errors"] is errors


def test_unreadable_stored_secret_is_coded_not_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_resolver(
        monkeypatch,
        {"s3_access_key": StoredSecret(present=True, error="settings_key_missing")},
    )

    draft = s3_draft.merge_s3_draft(_config(), access_key="", secret_key="")

    assert draft.access_key == ""
    assert draft.access_key_error == "settings_key_missing"
    assert draft.secret_key == ""
    assert draft.secret_key_error is None


def test_merge_s3_draft_is_defined_exactly_once() -> None:
    definitions: list[Path] = []
    for path in sorted(SERVICES.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == "merge_s3_draft"
            ):
                definitions.append(path)

    assert definitions == [SERVICES / "s3_draft.py"]


def _called_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue
        if isinstance(child.func, ast.Name):
            names.add(child.func.id)
        elif isinstance(child.func, ast.Attribute):
            names.add(child.func.attr)
    return names


def test_both_s3_probe_consumers_delegate() -> None:
    setup_tree = ast.parse((SERVICES / "setup.py").read_text(encoding="utf-8"))
    setup_probe = next(
        node
        for node in setup_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "test_connection"
    )
    assert "merge_s3_draft" in _called_names(setup_probe)
    assert "_effective_secret" not in _called_names(setup_probe)

    settings_tree = ast.parse((SERVICES / "settings.py").read_text(encoding="utf-8"))
    service = next(
        node
        for node in settings_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "SettingsService"
    )
    draft_probe = next(
        node
        for node in service.body
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "test_s3_draft"
    )
    assert "merge_s3_draft" in _called_names(draft_probe)
    local_helpers = [
        node
        for node in ast.walk(draft_probe)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "resolve_secret"
    ]
    assert local_helpers == []
