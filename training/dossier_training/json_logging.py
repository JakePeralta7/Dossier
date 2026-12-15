"""JSON logging for the long-lived train worker (DT8).

The training environment is separate: the train image contains no app/
code and training never imports it, so this mirrors the app formatter in
app/core/logging.py with the same shared fleet field set instead of
importing it. service is still "dossier" (one service, two processes);
version is dossier_training.__version__ (mirrors training/pyproject.toml).
There is no HTTP request correlation in the train worker, so request_id
appears only if a record carries one. install_json_logging() creates a
stdout handler on the root logger and routes the arq logger's handler
(arq's CLI dictConfig) through the same formatter.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

from . import __version__

SERVICE_NAME = "dossier"

_MANAGED_LOGGERS = ("arq",)

_JSON_HANDLER: logging.Handler | None = None


def _rfc3339_utc(epoch_seconds: float) -> str:
    """RFC 3339 UTC timestamp; host-timezone independent by construction."""
    return (
        datetime.fromtimestamp(epoch_seconds, tz=UTC)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


class JsonFormatter(logging.Formatter):
    """One JSON object per line, shared fleet field set (DT8)."""

    def __init__(self, *, service: str = SERVICE_NAME, version: str | None = None) -> None:
        super().__init__()
        self._service = service
        self._version = __version__ if version is None else version

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": _rfc3339_utc(record.created),
            "level": record.levelname,
            "logger": record.name,
            "service": self._service,
            "version": self._version,
            "message": record.getMessage(),
        }
        request_id = getattr(record, "request_id", "")
        if request_id:
            payload["request_id"] = str(request_id)
        if record.exc_info is not None and record.exc_info[0] is not None:
            payload["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack"] = record.stack_info
        return json.dumps(payload, ensure_ascii=False, default=str)


_JSON_FORMATTER = JsonFormatter()


def _jsonify_handler(handler: logging.Handler) -> None:
    """Route one existing handler through the JSON formatter."""
    if type(handler).__module__.startswith("_pytest"):
        # pytest's capture handler is not a production output handler.
        return
    if not isinstance(handler.formatter, JsonFormatter):
        handler.setFormatter(_JSON_FORMATTER)


def install_json_logging() -> logging.Handler:
    """Install JSON logging on the root handler and the arq handler.

    Idempotent. Called from worker.main() before run_worker and from
    WorkerSettings.on_startup (after arq's CLI dictConfig when the worker
    is launched through the arq CLI instead).
    """
    global _JSON_HANDLER
    if _JSON_HANDLER is None:
        handler: logging.Handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(_JSON_FORMATTER)
        _JSON_HANDLER = handler
    root = logging.getLogger()
    if _JSON_HANDLER not in root.handlers:
        root.addHandler(_JSON_HANDLER)
    for handler in list(root.handlers):
        _jsonify_handler(handler)
    for name in _MANAGED_LOGGERS:
        managed = logging.getLogger(name)
        for handler in list(managed.handlers):
            _jsonify_handler(handler)
        if managed.handlers:
            # Keep arq.* records on arq's own (now JSON) handler only, or
            # they would also propagate to the root handler and duplicate.
            managed.propagate = False
    return _JSON_HANDLER
