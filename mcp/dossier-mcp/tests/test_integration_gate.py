"""The opt-in integration gate must require both DOSSIER_INTEGRATION and DOSSIER_URL."""

from __future__ import annotations

from tests.test_integration import integration_skip_reason

URL = "http://127.0.0.1:8080"


def test_gate_is_open_only_with_both_opt_ins() -> None:
    assert integration_skip_reason({"DOSSIER_INTEGRATION": "1", "DOSSIER_URL": URL}) is None


def test_gate_names_the_missing_opt_in() -> None:
    no_flag = integration_skip_reason({"DOSSIER_URL": URL})
    assert no_flag is not None
    assert "DOSSIER_INTEGRATION" in no_flag

    no_url = integration_skip_reason({"DOSSIER_INTEGRATION": "1"})
    assert no_url is not None
    assert "DOSSIER_URL" in no_url

    empty_url = integration_skip_reason({"DOSSIER_INTEGRATION": "1", "DOSSIER_URL": ""})
    assert empty_url is not None
    assert "DOSSIER_URL" in empty_url
