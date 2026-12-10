"""Editor tokens never reach an access-log record."""

from __future__ import annotations

import io
import logging

import pytest

from app.core.logging import (
    ACCESS_LOGGER,
    REDACTED,
    TokenRedactionFilter,
    install_access_log_redaction,
    redact_token,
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
            "/api/episodes/e/edit/media/name.mp4?token="
            + REDACTED
            + "&range=1",
        ),
        (
            "/api/episodes/e/edit/project?browser=1&token=" + TOKEN,
            "/api/episodes/e/edit/project?browser=1&token=" + REDACTED,
        ),
        (
            "/api/episodes/e/edit/project?token=" + TOKEN + "&token=" + TOKEN,
            "/api/episodes/e/edit/project?token="
            + REDACTED
            + "&token="
            + REDACTED,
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


def test_the_filter_redacts_uvicorn_access_arguments() -> None:
    record = logging.LogRecord(
        ACCESS_LOGGER,
        logging.INFO,
        __file__,
        0,
        '%s - "%s %s HTTP/%s" %d',
        (
            "127.0.0.1:1234",
            "GET",
            "/api/episodes/e/edit/media/name.mp4?token=" + TOKEN,
            "1.1",
            206,
        ),
        None,
    )

    assert TokenRedactionFilter().filter(record) is True
    rendered = record.getMessage()
    assert TOKEN not in rendered
    assert f"token={REDACTED}" in rendered
    # The rest of the access line is intact.
    assert rendered == (
        '127.0.0.1:1234 - "GET '
        f'/api/episodes/e/edit/media/name.mp4?token={REDACTED} HTTP/1.1" 206'
    )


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


def test_the_filter_redacts_a_preformatted_message() -> None:
    record = logging.LogRecord(
        ACCESS_LOGGER,
        logging.INFO,
        __file__,
        0,
        "/edit/media?token=" + TOKEN,
        None,
        None,
    )
    assert TokenRedactionFilter().filter(record) is True
    assert TOKEN not in record.getMessage()
    assert f"token={REDACTED}" in record.getMessage()


def test_installing_is_idempotent_and_reaches_the_access_logger() -> None:
    install_access_log_redaction()
    install_access_log_redaction()
    logger = logging.getLogger(ACCESS_LOGGER)
    filters = [
        item for item in logger.filters if isinstance(item, TokenRedactionFilter)
    ]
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


def test_the_application_installs_the_filter() -> None:
    # Importing the app module (as uvicorn does after logging is configured)
    # installs the filter on the access logger.
    import app.main  # noqa: F401

    logger = logging.getLogger(ACCESS_LOGGER)
    assert any(isinstance(item, TokenRedactionFilter) for item in logger.filters)
