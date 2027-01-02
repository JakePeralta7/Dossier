"""Golden fixtures and ownership ratchets for the log-redaction policy.

Dossier's policy extension over the shared fleet redaction reference
(XAPP-05) lives in :mod:`app.core.log_redaction`; this suite pins its golden
outputs, its host-policy ownership, its no-`app`-import purity and the
`app.core.logging` re-exports.
"""

from __future__ import annotations

import ast
import json
import logging
import sys
from pathlib import Path

import pytest

from app.core import log_redaction
from app.core import logging as logging_module
from app.core.log_redaction import (
    REDACTED,
    RedactionFilter,
    is_setup_token_emission,
    redact_secrets,
    redact_text,
    redact_token,
    redact_value,
)

APP_ROOT = Path(__file__).resolve().parents[1] / "app"
LOG_REDACTION_PATH = APP_ROOT / "core" / "log_redaction.py"

TOKEN = "ZXBpc29kZQ.1735689600.1a2b3c"

OWNED_NAMES = frozenset(
    {
        "_TOKEN_QUERY_VALUE",
        "_API_TOKEN",
        "_TOKEN_QUERY_RULE",
        "_API_TOKEN_RULE",
        "_SETUP_EXEMPTION",
        "REDACTED",
        "SECRET",
        "SECRET_POLICY",
        "REDACTION_POLICY",
        "redact_token",
        "redact_secrets",
        "redact_text",
        "redact_value",
        "is_setup_token_emission",
        "RedactionFilter",
    }
)

#: Shared quoin-web redaction rules must not be reimplemented locally.
SHARED_RULE_NAMES = frozenset(
    {
        "_URL_USERINFO",
        "_BEARER",
        "_SENSITIVE_KEY",
        "_SENSITIVE_VALUE",
        "_QUOTED",
        "_QUOTED_SECRET",
        "_redact_quoted",
    }
)


def _record(
    message: str = "hello",
    args: tuple[object, ...] | dict[str, object] | None = None,
    level: int = logging.INFO,
    logger: str = "dossier.test",
    exc_info: tuple[type[BaseException], BaseException, object] | None = None,
) -> logging.LogRecord:
    return logging.LogRecord(logger, level, __file__, 0, message, args, exc_info)


def _payload(record: logging.LogRecord) -> dict[str, object]:
    return json.loads(logging_module.JsonFormatter().format(record))


# --------------------------------------------------------------- ownership


def _defined_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


@pytest.mark.slow
def test_log_redaction_is_the_only_definition_site() -> None:
    owners: dict[str, set[str]] = {name: set() for name in OWNED_NAMES}
    for path in sorted(APP_ROOT.rglob("*.py")):
        defined = _defined_names(path) & OWNED_NAMES
        for name in defined:
            owners[name].add(path.relative_to(APP_ROOT).as_posix())
    expected = {"core/log_redaction.py"}
    for name, sites in owners.items():
        assert sites == expected, f"{name} is defined in {sorted(sites)}"


def test_log_redaction_imports_nothing_from_app() -> None:
    tree = ast.parse(
        LOG_REDACTION_PATH.read_text(encoding="utf-8"), filename=str(LOG_REDACTION_PATH)
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("app"), alias.name
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "no relative (app-internal) imports"
            assert not (node.module or "").startswith("app"), node.module


def test_shared_credential_rules_are_not_reimplemented_locally() -> None:
    for path in sorted(APP_ROOT.rglob("*.py")):
        assert not (_defined_names(path) & SHARED_RULE_NAMES), path

    source = LOG_REDACTION_PATH.read_text(encoding="utf-8")
    assert "from quoin_web.redaction import" in source
    assert "RedactionPolicy(" in source
    assert "LogExemption(" in source
    assert "RedactionRule(" in source


def test_logging_reexports_keep_identity() -> None:
    assert logging_module.REDACTED is log_redaction.REDACTED
    assert logging_module.redact_token is log_redaction.redact_token
    assert logging_module.redact_text is log_redaction.redact_text
    assert logging_module.TokenRedactionFilter is log_redaction.RedactionFilter


# ------------------------------------------------------------ golden text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "connect postgres://user:hunter2@db/app",
            "connect postgres://user:[REDACTED]@db/app",
        ),
        ("Bearer sk-live-abc.DEF_123", "Bearer [REDACTED]"),
        ("password=hunter2 user=alice", "password=[REDACTED] user=alice"),
        # quoin-web preserves the original key/value separator.
        ("api_key: abc123", "api_key: [REDACTED]"),
        ("api_key=abc123", "api_key=[REDACTED]"),
        ('value "my token is hunter2" end', "value [REDACTED] end"),
        ("short 'identifier' stays", "short 'identifier' stays"),
        ("processed 12 items in 1.5s", "processed 12 items in 1.5s"),
    ],
)
def test_golden_text_redaction(text: str, expected: str) -> None:
    assert redact_text(text) == expected


def test_capability_token_contract_wins() -> None:
    assert redact_text("/edit/media?token=" + TOKEN) == "/edit/media?token=" + REDACTED
    assert REDACTED == "[redacted]"
    assert log_redaction.SECRET == "[REDACTED]"


def test_capability_token_keeps_trailing_query_params() -> None:
    # Parity with the base filter, which only applied the token rule: the
    # credential rules must not swallow the rest of the query string.
    text = "/edit/media?token=" + TOKEN + "&range=1"
    assert redact_text(text) == "/edit/media?token=" + REDACTED + "&range=1"


def test_formatter_keeps_trailing_query_params_after_token() -> None:
    payload = _payload(_record("/edit/media?token=" + TOKEN + "&range=1"))
    assert payload["message"] == "/edit/media?token=" + REDACTED + "&range=1"


def test_filter_keeps_trailing_query_params_after_token() -> None:
    record = _record("%s", ("/edit/media?token=" + TOKEN + "&range=1",))
    assert RedactionFilter().filter(record) is True
    assert record.args == ("/edit/media?token=" + REDACTED + "&range=1",)


def test_api_tokens_are_redacted_by_shape() -> None:
    token = "dos_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8S9t0UvW"
    assert redact_text(f"Bearer {token}") == "Bearer [REDACTED]"
    assert redact_text(f"lookup failed for {token}") == "lookup failed for dos_[REDACTED]"
    assert redact_text("dos_short stays") == "dos_short stays"


def test_redact_secrets_leaves_plain_text_alone() -> None:
    text = "GET /api/episodes/6f1c/thumb.jpg 200 in 12.5ms"
    assert redact_secrets(text) == text
    assert redact_token(text) == text


# ------------------------------------------------------------ golden value


def test_golden_value_redaction() -> None:
    value = {
        "api_key": "x",
        "note": "token=abc",
        "nested": {"password": "y"},
        "items": ["secret=z"],
        "ok": 3,
    }
    assert redact_value(value) == {
        "api_key": "[REDACTED]",
        "note": "token=[REDACTED]",
        "nested": {"password": "[REDACTED]"},
        "items": ["secret=[REDACTED]"],
        "ok": 3,
    }


def test_redact_value_keeps_container_shapes() -> None:
    assert redact_value(("a", "secret=z")) == ("a", "secret=[REDACTED]")
    assert redact_value(["token=abc"]) == ["token=[REDACTED]"]
    assert redact_value(3) == 3
    assert redact_value(True) is True
    assert redact_value(None) is None


# ----------------------------------------------------------------- filter


def test_filter_redacts_tuple_arguments() -> None:
    record = _record("%s", ("password=hunter2",))
    assert RedactionFilter().filter(record) is True
    assert record.args == ("password=[REDACTED]",)


def test_filter_redacts_dict_arguments() -> None:
    record = _record("%(api_key)s", ({"api_key": "abc123"},))
    assert RedactionFilter().filter(record) is True
    assert record.args == {"api_key": "[REDACTED]"}


def test_filter_redacts_secret_extras_only() -> None:
    record = _record("hello")
    record.api_key = "abc123"
    record.note = "plain note"
    record.request_id = "corr-123"
    assert RedactionFilter().filter(record) is True
    assert record.api_key == "[REDACTED]"
    assert record.note == "plain note"
    assert record.request_id == "corr-123"


# -------------------------------------------------------------- formatter


def test_formatter_keeps_the_shared_field_set() -> None:
    payload = _payload(_record("hello %s", ("world",)))
    assert list(payload) == ["timestamp", "level", "logger", "service", "version", "message"]
    assert payload["message"] == "hello world"


def test_formatter_redacts_credential_shapes() -> None:
    payload = _payload(_record("password=hunter2"))
    assert payload["message"] == "password=[REDACTED]"


def test_formatter_redacts_exception_text() -> None:
    try:
        raise ValueError("boom api_key=abc123")
    except ValueError:
        exc_info = sys.exc_info()
    payload = _payload(_record("failed", exc_info=exc_info))
    assert "api_key=abc123" not in str(payload["exception"])
    assert "api_key=[REDACTED]" in str(payload["exception"])


def test_formatter_emits_bound_request_id_and_ignores_stamped_attribute() -> None:
    record = _record("hello")
    record.request_id = "corr-bound"
    assert "request_id" not in _payload(record)
    token = logging_module.request_id_var.set("corr-bound")
    try:
        assert _payload(record)["request_id"] == "corr-bound"
    finally:
        logging_module.request_id_var.reset(token)
    assert "request_id" not in _payload(record)


# ------------------------------------------------- setup-token exemption


SETUP_TOKEN = "s3cr3t-setup-token-value"


def test_setup_token_emission_is_left_readable() -> None:
    record = _record(
        "setup_token=%s", (SETUP_TOKEN,), level=logging.WARNING, logger="dossier.setup"
    )
    assert is_setup_token_emission(record) is True
    assert RedactionFilter().filter(record) is True
    # Shared LogExemption renders and marks the protected message (args are
    # collapsed so later formatting cannot re-expose the template value).
    assert record.args is None
    assert record.getMessage() == f"setup_token={SETUP_TOKEN}"
    assert _payload(record)["message"] == f"setup_token={SETUP_TOKEN}"
    # Re-filtering the marked record stays readable.
    assert RedactionFilter().filter(record) is True
    assert _payload(record)["message"] == f"setup_token={SETUP_TOKEN}"


def test_setup_token_exemption_still_redacts_extras_and_exceptions() -> None:
    record = _record(
        "setup_token=%s", (SETUP_TOKEN,), level=logging.WARNING, logger="dossier.setup"
    )
    record.api_key = "extra-secret"
    record.exc_text = "trace password=exc-secret"
    assert RedactionFilter().filter(record) is True
    assert record.api_key == "[REDACTED]"
    assert record.exc_text == "trace password=[REDACTED]"
    assert _payload(record)["message"] == f"setup_token={SETUP_TOKEN}"


def test_setup_template_on_another_logger_is_redacted() -> None:
    record = _record(
        "setup_token=%s", (SETUP_TOKEN,), level=logging.WARNING, logger="dossier.worker"
    )
    assert is_setup_token_emission(record) is False
    RedactionFilter().filter(record)
    message = str(_payload(record)["message"])
    assert SETUP_TOKEN not in message
    assert message == "setup_token=[REDACTED]"


def test_setup_logger_with_a_different_message_is_redacted() -> None:
    record = _record(
        "emitting setup_token=%s now", (SETUP_TOKEN,), level=logging.WARNING, logger="dossier.setup"
    )
    assert is_setup_token_emission(record) is False
    RedactionFilter().filter(record)
    message = str(_payload(record)["message"])
    assert SETUP_TOKEN not in message
    assert "setup_token=[REDACTED]" in message


# -------------------------------------------------------------- idempotency


def test_install_json_logging_keeps_one_redaction_filter() -> None:
    handler = logging_module.install_json_logging()
    logging_module.install_json_logging()
    filters = [item for item in handler.filters if isinstance(item, RedactionFilter)]
    assert len(filters) == 1
