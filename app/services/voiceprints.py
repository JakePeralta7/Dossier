"""Reader for the M3c ``analysis/voiceprints.json`` artifact.

Both the mapping service (enrollment) and the identity suggester consume the
file written by ``embed_voices``; keeping one parser means a malformed artifact
is rejected the same way everywhere instead of being silently half-read.
"""

from __future__ import annotations

import json
from typing import Any

from app.core.exceptions import InvalidOperationError, StorageNotFoundError
from app.services.paths import analysis_key
from app.storage.base import ObjectStore, read_stream, reading


async def load_voiceprint_entries_from_store(
    store: ObjectStore, workspace_prefix: str
) -> list[dict[str, Any]] | None:
    """Parse ``analysis/voiceprints.json`` from the bucket (same rules)."""

    key = analysis_key(workspace_prefix, "voiceprints.json")
    try:
        streamed = await store.get_stream(key)
    except StorageNotFoundError:
        return None
    async with reading(streamed) as stream:
        data = await read_stream(stream)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InvalidOperationError(
            "analysis/voiceprints.json is not valid JSON; run embed_voices first"
        ) from exc
    return _parse_entries(text)


def _parse_entries(text: str) -> list[dict[str, Any]]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InvalidOperationError(
            "analysis/voiceprints.json is not valid JSON; run embed_voices first"
        ) from exc
    if not isinstance(payload, list):
        raise InvalidOperationError(
            "analysis/voiceprints.json must contain a top-level list; run embed_voices first"
        )
    return [entry for entry in payload if isinstance(entry, dict)]


__all__ = ["load_voiceprint_entries_from_store"]
