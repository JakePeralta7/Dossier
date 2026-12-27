"""DB-free tests for the shared pure legacy-import planner.

The planner is shared by the async service writer and the sync repository
writer; it must select/validate candidates without I/O and report problems by
setting name only.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from app.config import Settings
from app.core.settings_import import plan_legacy_import
from app.core.settings_legacy import LegacySources

KEY = "test-settings-key-" + "p" * 32


def _config(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "config_dir": tmp_path,
        "settings_key": KEY,
    }
    values.update(overrides)
    return Settings(**values)


def test_plan_legacy_import_skips_existing_serializes_paths_and_names_problems(
    tmp_path: Path,
) -> None:
    sources = LegacySources(
        values={
            "s3_bucket": "legacy-bucket",
            "match_floor": "0.73",
            "datasets_dir": "/legacy/datasets",
            "lock_ttl_ms": 1000,
            "lock_heartbeat_s": 0.5,
            "export_max_bytes": 0,
        },
        secrets={
            "s3_access_key": "LEGACY-ACCESS-SENTINEL",
            "s3_secret_key": "LEGACY-SECRET-SENTINEL",
            "oidc_client_secret": "",
        },
        setup_completed_at="2026-12-10T00:00:00Z",
        problems=["legacy settings file settings.json: invalid JSON"],
    )

    plan = plan_legacy_import(
        _config(tmp_path),
        sources,
        existing_values={"s3_bucket": "db-bucket", "run_dir": "stored-non-persisted"},
        existing_secrets={"s3_secret_key"},
    )

    assert plan.skipped_existing == ("s3_bucket", "s3_secret_key")
    assert plan.values["match_floor"] == pytest.approx(0.73)
    assert plan.values["datasets_dir"] == str(Path("/legacy/datasets"))
    assert plan.values["lock_ttl_ms"] == 1000
    assert plan.values["lock_heartbeat_s"] == pytest.approx(0.5)
    assert "s3_bucket" not in plan.values
    assert "export_max_bytes" not in plan.values
    assert plan.invalid_settings == ("export_max_bytes",)
    assert any("export_max_bytes" in problem for problem in plan.problems)
    assert "legacy settings file settings.json: invalid JSON" in plan.problems
    assert all("LEGACY-ACCESS-SENTINEL" not in problem for problem in plan.problems)
    assert plan.secrets == {"s3_access_key": "LEGACY-ACCESS-SENTINEL"}
    assert plan.imported_settings == (
        "datasets_dir",
        "lock_heartbeat_s",
        "lock_ttl_ms",
        "match_floor",
    )
    assert plan.imported_secrets == ("s3_access_key",)
    assert plan.imported_setup_complete is True
    assert plan.setup_completed_at == datetime(2026, 12, 10, tzinfo=UTC)


def test_plan_legacy_import_defers_atomically_when_key_is_missing(tmp_path: Path) -> None:
    sources = LegacySources(
        values={"s3_bucket": "legacy-bucket"},
        secrets={"s3_access_key": "LEGACY-ACCESS-SENTINEL"},
        setup_completed_at="2026-12-10T00:00:00Z",
    )

    plan = plan_legacy_import(
        _config(tmp_path, settings_key=""),
        sources,
        existing_values={},
        existing_secrets=set(),
    )

    assert plan.deferred_key_missing is True
    assert plan.deferred_secrets == ("s3_access_key",)
    assert plan.deferred_key_error == "SettingsKeyMissingError"
    assert plan.values == {}
    assert plan.secrets == {}
    assert plan.setup_completed_at is None
    assert plan.imported_setup_complete is False


def test_plan_legacy_import_skips_invalid_marker_and_existing_marker(tmp_path: Path) -> None:
    invalid = plan_legacy_import(
        _config(tmp_path),
        LegacySources(
            values={"s3_bucket": "legacy-bucket"},
            setup_completed_at="not-a-date",
        ),
        existing_values={},
        existing_secrets=set(),
    )
    assert invalid.invalid_setup_marker is True
    assert invalid.imported_setup_complete is False
    assert invalid.setup_completed_at is None
    assert "legacy setup_completed_at is invalid" in invalid.problems

    existing_marker = plan_legacy_import(
        _config(tmp_path),
        LegacySources(setup_completed_at="2026-12-10T00:00:00Z"),
        existing_values={},
        existing_secrets=set(),
        setup_completed_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert existing_marker.imported_setup_complete is False
    assert existing_marker.setup_completed_at is None
    assert "setup_completed_at" in existing_marker.skipped_existing
