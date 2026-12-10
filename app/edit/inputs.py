"""Canonical digests and the manifest of one FilmCraft build.

Every hash a build records is a SHA-256 over canonical JSON: sorted keys,
compact separators and UTF-8, so the same input digests identically on every
host and a stored manifest can be re-derived from the plan and its inputs.

The manifest is metadata only: dataset-relative source paths, digests and
counts. It never carries a host path, media bytes or biometric data.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any


def canonical_json(value: object) -> str:
    """One deterministic JSON spelling of ``value`` for hashing."""

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )


def digest(value: object) -> str:
    """The SHA-256 of ``value``'s canonical JSON, as lowercase hex."""

    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def utc_now() -> str:
    """The current UTC instant as an ISO-8601 timestamp with its offset."""

    return datetime.now(UTC).isoformat(timespec="seconds")


def build_manifest(
    *,
    episode_id: str,
    sources: Sequence[Mapping[str, Any]],
    turns_hash: str,
    plan_hash: str,
    command_hash: str,
    filmcraft_version: str,
    program_angle: str,
    audio_angle: str,
    cut_count: int,
    skipped_count: int,
    resources: Sequence[Mapping[str, Any]] = (),
    captions: Mapping[str, Any] | None = None,
    qc: Mapping[str, Any] | None = None,
    warnings: Sequence[str] = (),
    created_at: str | None = None,
) -> dict[str, Any]:
    """The revision manifest: what the build consumed and what it produced.

    ``sources`` and ``resources`` are plain records with dataset-relative
    paths (sources) or catalog ids and content hashes (resources) only; the
    caller (a service that already holds the rows) is responsible for that
    shape. ``captions``/``qc`` describe the optional finish passes and the
    still gate, and ``warnings`` records skipped passes without host paths.
    """

    return {
        "episode_id": episode_id,
        "sources": [dict(source) for source in sources],
        "resources": [dict(resource) for resource in resources],
        "turns_hash": turns_hash,
        "plan_hash": plan_hash,
        "command_hash": command_hash,
        "filmcraft_version": filmcraft_version,
        "program_angle": program_angle,
        "audio_angle": audio_angle,
        "cut_count": cut_count,
        "skipped_count": skipped_count,
        "captions": dict(captions) if captions is not None else {"applied": False},
        "qc": dict(qc) if qc is not None else {},
        "warnings": [str(warning) for warning in warnings],
        "created_at": utc_now() if created_at is None else created_at,
    }


__all__ = [
    "build_manifest",
    "canonical_json",
    "digest",
    "utc_now",
]
