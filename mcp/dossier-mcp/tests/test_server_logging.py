"""Logging setup: the documented format, correlation filter and per-call level."""

from __future__ import annotations

import logging

from dossier_mcp import runtime, server


def _restore_root(handlers: list[logging.Handler], level: int) -> None:
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    for handler in handlers:
        root.addHandler(handler)
    root.setLevel(level)


def test_configure_logging_installs_the_documented_handler(capsys) -> None:
    root = logging.getLogger()
    saved_handlers = list(root.handlers)
    saved_level = root.level
    try:
        server._configure_logging()

        # force=True replaced the MCP SDK's bare %(message)s handler.
        assert root.level == logging.INFO
        assert len(root.handlers) == 1
        handler = root.handlers[0]
        assert isinstance(handler, logging.StreamHandler)
        assert handler.formatter is not None
        assert any(isinstance(item, runtime._CorrelationFilter) for item in handler.filters)

        token = runtime.correlation_id.set("abc123")
        try:
            logging.getLogger("dossier_mcp.demo").info("hello")
        finally:
            runtime.correlation_id.reset(token)
        logging.getLogger("dossier_mcp.demo").info("bye", extra={"correlation_id": "xyz789"})

        err = capsys.readouterr().err
        assert "dossier_mcp.demo [abc123] hello" in err
        assert "dossier_mcp.demo [xyz789] bye" in err
    finally:
        _restore_root(saved_handlers, saved_level)


def test_per_call_records_are_info(caplog) -> None:
    @runtime.dossier_errors
    def tool() -> str:
        return "ok"

    with caplog.at_level(logging.INFO, logger="dossier_mcp.runtime"):
        assert tool() == "ok"

    messages = [record.message for record in caplog.records if record.name == "dossier_mcp.runtime"]
    assert "tool_call_start" in messages
    assert "tool_call_end" in messages
