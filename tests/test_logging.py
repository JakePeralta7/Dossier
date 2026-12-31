"""Editor tokens never reach an access-log record."""

from __future__ import annotations

import io
import json
import logging
import time
from datetime import UTC, datetime

import pytest
from uvicorn.logging import AccessFormatter

from app import __version__
from app.core.logging import (
    ACCESS_LOGGER,
    REDACTED,
    SERVICE_NAME,
    JsonFormatter,
    TokenRedactionFilter,
    install_access_log_redaction,
    install_json_logging,
    redact_token,
    request_id_var,
)

TOKEN = "ZXBpc29kZQ.1735689600.1a2b3c"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "/api/episodes/e/edit/media/name.mp4?token=" + TOKEN,
            "/api/episodes/e/edit/media/name.mp4?token=" + REDACTED,
        ),
        (
            "/api/episodes/e/edit/media/name.mp4?token=" + TOKEN + "&range=1",
            "/api/episodes/e/edit/media/name.mp4?token=" + REDACTED + "&range=1",
        ),
        (
            "/api/episodes/e/edit/project?browser=1&token=" + TOKEN,
            "/api/episodes/e/edit/project?browser=1&token=" + REDACTED,
        ),
        (
            "/api/episodes/e/edit/project?token=" + TOKEN + "&token=" + TOKEN,
            "/api/episodes/e/edit/project?token=" + REDACTED + "&token=" + REDACTED,
        ),
        ("/api/episodes/e/edit/project?browser=1", "/api/episodes/e/edit/project?browser=1"),
        # A malformed value is still redacted, not echoed.
        (
            "/api/episodes/e/edit/project?token=bad!value",
            "/api/episodes/e/edit/project?token=" + REDACTED,
        ),
    ],
)
def test_redact_token_rewrites_only_the_query_value(text: str, expected: str) -> None:
    assert redact_token(text) == expected


@pytest.mark.parametrize(
    ("message", "args", "expected"),
    [
        (
            '%s - "%s %s HTTP/%s" %d',
            (
                "127.0.0.1:1234",
                "GET",
                "/api/episodes/e/edit/media/name.mp4?token=" + TOKEN,
                "1.1",
                206,
            ),
            (
                '127.0.0.1:1234 - "GET '
                f'/api/episodes/e/edit/media/name.mp4?token={REDACTED} HTTP/1.1" 206'
            ),
        ),
        ("/edit/media?token=" + TOKEN, None, "/edit/media?token=" + REDACTED),
    ],
)
def test_the_filter_redacts_record_shapes(message, args, expected) -> None:  # type: ignore[no-untyped-def]
    record = logging.LogRecord(ACCESS_LOGGER, logging.INFO, __file__, 0, message, args, None)

    assert TokenRedactionFilter().filter(record) is True
    rendered = record.getMessage()
    assert TOKEN not in rendered
    assert rendered == expected


def test_the_filter_redacts_dict_arguments() -> None:
    # The mapping value itself carries the query so the dict branch, not the
    # message rewrite, is what has to redact it.
    record = logging.LogRecord(
        ACCESS_LOGGER,
        logging.INFO,
        __file__,
        0,
        "%(url)s",
        ({"url": "/edit/media?token=" + TOKEN},),
        None,
    )
    assert TokenRedactionFilter().filter(record) is True
    assert record.args == {"url": "/edit/media?token=" + REDACTED}
    assert TOKEN not in record.getMessage()


def test_installing_is_idempotent_and_reaches_the_access_logger() -> None:
    install_access_log_redaction()
    install_access_log_redaction()
    logger = logging.getLogger(ACCESS_LOGGER)
    filters = [item for item in logger.filters if isinstance(item, TokenRedactionFilter)]
    assert len(filters) == 1


def test_a_real_access_log_record_is_redacted() -> None:
    # Attach a handler directly: another test may configure uvicorn logging and
    # turn off propagation on ``uvicorn.access``.
    install_access_log_redaction()
    logger = logging.getLogger(ACCESS_LOGGER)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    previous_level = logger.level
    previous_disabled = logger.disabled
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.disabled = False
    try:
        logger.info(
            '%s - "%s %s HTTP/%s" %d',
            "127.0.0.1:1234",
            "GET",
            "/api/episodes/e/edit/resources/font.ttf?token=" + TOKEN,
            "1.1",
            200,
        )
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
        logger.disabled = previous_disabled

    rendered = stream.getvalue()
    assert TOKEN not in rendered
    assert f"token={REDACTED}" in rendered


def _record(
    message: str = "hello",
    args: tuple[object, ...] | None = None,
    level: int = logging.INFO,
    logger: str = "dossier.test",
    exc_info: tuple[type[BaseException], BaseException, object] | None = None,
) -> logging.LogRecord:
    return logging.LogRecord(logger, level, __file__, 0, message, args, exc_info)


def _payload(record: logging.LogRecord) -> dict:
    return json.loads(JsonFormatter().format(record))


def test_json_formatter_emits_exact_shared_field_set() -> None:
    payload = _payload(_record("hello %s", ("world",)))
    assert list(payload) == ["timestamp", "level", "logger", "service", "version", "message"]
    assert payload["level"] == "INFO"
    assert payload["logger"] == "dossier.test"
    assert payload["service"] == SERVICE_NAME == "dossier"
    assert payload["version"] == __version__
    assert payload["message"] == "hello world"


def test_json_timestamp_is_rfc3339_utc() -> None:
    record = _record()
    record.created = 0.0
    assert _payload(record)["timestamp"] == "1970-01-01T00:00:00.000Z"
    record.created = 1765800000.5
    expected = (
        datetime.fromtimestamp(1765800000.5, tz=UTC)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )
    rendered = _payload(record)["timestamp"]
    assert rendered == expected
    assert rendered.endswith("Z")
    assert "+00:00" not in rendered


def test_json_timestamp_is_host_tz_independent(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _record()
    record.created = 1765800000.5
    expected = _payload(record)["timestamp"]
    if hasattr(time, "tzset"):
        monkeypatch.setenv("TZ", "America/New_York")
        time.tzset()
        try:
            assert _payload(record)["timestamp"] == expected
        finally:
            monkeypatch.undo()
            time.tzset()


def test_json_request_id_present_only_when_bound() -> None:
    assert "request_id" not in _payload(_record())
    token = request_id_var.set("corr-123")
    try:
        assert _payload(_record())["request_id"] == "corr-123"
    finally:
        request_id_var.reset(token)
    assert "request_id" not in _payload(_record())


def test_json_request_id_comes_only_from_the_bound_context() -> None:
    # Shared quoin-web formatter: an unbound/stamped attribute (even empty)
    # is ignored so a caller cannot spoof request_id; only the bound context
    # emits it.
    record = _record()
    record.request_id = ""
    assert "request_id" not in _payload(record)
    record.request_id = "corr-stamped"
    assert "request_id" not in _payload(record)
    token = request_id_var.set("corr-bound")
    try:
        assert _payload(record)["request_id"] == "corr-bound"
    finally:
        request_id_var.reset(token)
    assert "request_id" not in _payload(record)


def test_json_formatter_keeps_access_status_code_and_custom_fields() -> None:
    record = _record("hello")
    record.status_code = 201
    record.job_id = "job-123"
    record.api_key = "secret-value"
    payload = _payload(record)
    assert payload["status_code"] == 201
    assert payload["job_id"] == "job-123"
    assert payload["api_key"] == "[REDACTED]"


def test_json_formatter_redacts_token_in_message() -> None:
    rendered = JsonFormatter().format(_record("/edit/media?token=" + TOKEN))
    assert TOKEN not in rendered
    assert "token=" + REDACTED in rendered


def test_json_formatter_serializes_exception_redacted() -> None:
    try:
        raise ValueError("boom ?token=" + TOKEN)
    except ValueError:
        import sys

        exc_info = sys.exc_info()
    payload = _payload(_record("failed", exc_info=exc_info))
    assert payload["message"] == "failed"
    assert "ValueError: boom" in payload["exception"]
    assert TOKEN not in payload["exception"]
    assert "token=" + REDACTED in payload["exception"]


def test_json_formatter_keeps_access_status_code() -> None:
    record = _record(
        '%s - "%s %s HTTP/%s" %d',
        ("127.0.0.1:1234", "GET", "/health?token=" + TOKEN, "1.1", 200),
        logger=ACCESS_LOGGER,
    )
    record.status_code = 200
    payload = _payload(record)
    assert payload["logger"] == ACCESS_LOGGER
    assert payload["status_code"] == 200
    assert TOKEN not in payload["message"]


def test_json_formatter_second_pass_collapses_long_token_bearing_access_line() -> None:
    # The filter/stock AccessFormatter path preserves the quoted request line;
    # the JSON formatter's shared second-pass redaction collapses a long quoted
    # literal (here the token-bearing access request line) to [REDACTED].
    record = _record(
        '%s - "%s %s HTTP/%s" %d',
        (
            "127.0.0.1:1234",
            "GET",
            "/api/episodes/e/edit/media/name.mp4?token=" + TOKEN,
            "1.1",
            206,
        ),
        logger=ACCESS_LOGGER,
    )
    record.status_code = 206
    payload = _payload(record)
    assert payload["message"] == "127.0.0.1:1234 - [REDACTED] 206"
    assert TOKEN not in payload["message"]
    assert payload["status_code"] == 206


def test_install_json_logging_is_idempotent_and_owns_the_root_handler() -> None:
    first = install_json_logging()
    assert install_json_logging() is first
    root = logging.getLogger()
    assert first in root.handlers
    assert isinstance(first.formatter, JsonFormatter)


def test_api_entry_point_installs_json_logging() -> None:
    import app.main  # noqa: F401  (the API factory/entry point installs on import)

    root = logging.getLogger()
    assert any(isinstance(handler.formatter, JsonFormatter) for handler in root.handlers)


def test_install_json_logging_replaces_a_stock_uvicorn_access_handler() -> None:
    # Uvicorn configures its access handler before importing the app; the
    # install must route that pre-existing handler through JSON too.
    install_json_logging()
    logger = logging.getLogger(ACCESS_LOGGER)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(
        AccessFormatter(
            fmt='%(levelprefix)s %(client_addr)s - "%(request_line)s" %(status_code)s',
            use_colors=False,
        )
    )
    previous_level = logger.level
    previous_disabled = logger.disabled
    previous_propagate = logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.disabled = False
    logger.propagate = False
    token = request_id_var.set("corr-install")
    try:
        install_json_logging()
        assert isinstance(handler.formatter, JsonFormatter)
        logger.info(
            '%s - "%s %s HTTP/%s" %d',
            "127.0.0.1:1234",
            "GET",
            "/health?token=" + TOKEN,
            "1.1",
            200,
            extra={"status_code": 200},
        )
    finally:
        request_id_var.reset(token)
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
        logger.disabled = previous_disabled
        logger.propagate = previous_propagate

    rendered = stream.getvalue()
    assert TOKEN not in rendered
    payload = json.loads(rendered.strip().splitlines()[-1])
    assert payload["logger"] == ACCESS_LOGGER
    assert payload["service"] == "dossier"
    assert payload["request_id"] == "corr-install"
    assert payload["status_code"] == 200


def test_training_json_formatter_emits_the_shared_field_set() -> None:
    training_logging = pytest.importorskip("dossier_training.json_logging")
    import dossier_training

    record = _record("train step done")
    payload = json.loads(training_logging.JsonFormatter().format(record))
    assert list(payload) == ["timestamp", "level", "logger", "service", "version", "message"]
    assert payload["service"] == "dossier"
    assert payload["version"] == dossier_training.__version__
    assert payload["message"] == "train step done"
