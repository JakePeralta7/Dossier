"""Request correlation: one ``X-Request-ID`` per logical call.

A caller-supplied id wins, then one already set on the request, then a fresh
UUID4 hex. The executor reuses the same prepared request across retries, so one
correlation id covers every attempt.
"""

from __future__ import annotations

from collections.abc import Callable
from uuid import uuid4

from ..base import Plugin, PluginSlot, RequestContext

__all__ = ["CorrelationPlugin"]


class CorrelationPlugin(Plugin):
    """Ensure every outgoing request carries an ``X-Request-ID`` header."""

    id = "correlation"
    slot = PluginSlot.OBSERVABILITY

    def __init__(self, generator: Callable[[], str] | None = None) -> None:
        self._generator = generator if generator is not None else lambda: uuid4().hex

    def before_request(self, ctx: RequestContext) -> None:
        if ctx.headers.get("X-Request-ID") is not None:
            return
        ctx.headers.set("X-Request-ID", ctx.request_id or self._generator())
