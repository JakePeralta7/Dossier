"""Reader for the M3c ``analysis/voiceprints.json`` artifact.

Both the mapping service (enrollment) and the identity suggester consume the
file written by ``embed_voices``; keeping one parser means a malformed artifact
is rejected the same way everywhere instead of being silently half-read.
"""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from typing import Any

import anyio

from app.core.exceptions import InvalidOperationError
from app.services.paths import analysis_file


async def load_voiceprint_entries(root: Path) -> list[dict[str, Any]] | None:
    """Parse ``analysis/voiceprints.json`` below an episode workspace.

    Returns ``None`` when the file does not exist, leaving it to the caller to
    decide whether that is an error (enrollment) or a skip reason
    (suggestions). A malformed file is always a domain error: a corrupt
    artifact must never be mistaken for "no voiceprints".
    """

    path = analysis_file(root, "voiceprints.json")
    exists = await anyio.to_thread.run_sync(path.is_file)
    if not exists:
        return None
    text = await anyio.to_thread.run_sync(partial(_read_text, path))
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InvalidOperationError(
            "analysis/voiceprints.json is not valid JSON; run embed_voices first"
        ) from exc
    if not isinstance(payload, list):
        raise InvalidOperationError(
            "analysis/voiceprints.json must contain a top-level list; "
            "run embed_voices first"
        )
    return [entry for entry in payload if isinstance(entry, dict)]


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


__all__ = ["load_voiceprint_entries"]
