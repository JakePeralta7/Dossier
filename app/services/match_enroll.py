"""Voiceprint enrollment for MatchService (backend provenance gate included).

Stage collaborator of the MatchService facade (app.services.matches).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import UUID

from app.checks import expected_embedding_dimension
from app.config import settings
from app.core.exceptions import (
    InvalidOperationError,
)
from app.models.person import Person
from app.models.voiceprint import Voiceprint
from app.repositories.person import (
    VoiceprintRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.labels import Progress
from app.services.match_reads import MatchReads
from app.services.match_reads import (
    missing_evidence as missing_evidence,
)

logger = logging.getLogger("dossier.matches")


class MatchEnroll:
    """Stage collaborator of MatchService."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        reads: MatchReads,
        require_known_cluster: Callable[[UUID, str], Awaitable[None]],
        voiceprint_entries: Callable[[UUID], Awaitable[list[dict[str, Any]]]],
    ) -> None:
        self._uow = uow
        self._reads = reads
        self._require_known_cluster = require_known_cluster
        self._voiceprint_entries = voiceprint_entries

    async def enroll(
        self,
        person_id: UUID,
        episode_id: UUID,
        cluster: str,
        *,
        progress: Progress | None = None,
    ) -> Voiceprint:
        """Store one unit-normalised voiceprint for ``(person, episode)``.

        The M3c ``analysis/voiceprints.json`` is the source; a missing file, an
        absent cluster or a bad vector is a 422 that names ``embed_voices``.
        The sample-per-episode rule replaces the person's previous row from the
        same episode.
        """

        report = progress or _noop_progress
        episode = await self._reads.require_episode(episode_id)
        person = await self._uow.repository(Person).require(person_id)
        if person.show_id != episode.show_id:
            raise InvalidOperationError("the person belongs to a different show")

        name = cluster.strip()
        if not name:
            raise InvalidOperationError("cluster must not be empty")
        await self._require_known_cluster(episode_id, name)

        entries = await self._voiceprint_entries(episode_id)
        entry = next((item for item in entries if item.get("cluster") == name), None)
        if entry is None:
            raise InvalidOperationError(
                f"no voiceprint for cluster {name!r}; run embed_voices first"
            )

        expected_dim = expected_embedding_dimension("voice")
        dimension = entry.get("dim")
        if not isinstance(dimension, int) or dimension != expected_dim:
            raise InvalidOperationError(
                f"voiceprint for cluster {name!r} has dimension {dimension!r}, "
                f"expected {expected_dim}; re-run embed_voices"
            )

        model = entry.get("model")
        if not isinstance(model, str) or model != settings.voice_backend:
            raise InvalidOperationError(
                f"voiceprint for cluster {name!r} was made by {model!r}, not "
                f"the configured voice backend {settings.voice_backend!r}; "
                "re-run embed_voices"
            )

        vector = _normalised_vector(entry.get("vector"), name)
        if len(vector) != expected_dim:
            raise InvalidOperationError(
                f"voiceprint for cluster {name!r} has {len(vector)} dimensions, "
                f"expected {expected_dim}; re-run embed_voices"
            )
        quality = _quality(entry.get("quality"))

        await report(0.5, f"storing voiceprint for {name}")
        voiceprints = self._uow.repo(VoiceprintRepository)
        async with self._uow.transaction():
            await voiceprints.delete_for_episode(person.id, episode.id)
            row = await voiceprints.add(
                Voiceprint(
                    person_id=person.id,
                    model=model,
                    embedding=vector,
                    quality=quality,
                    episode_id=episode.id,
                )
            )
        await report(1.0, "voiceprint enrolled")
        return row


def _normalised_vector(raw: Any, cluster: str) -> list[float]:
    if not isinstance(raw, list) or not raw:
        raise InvalidOperationError(
            f"voiceprint for cluster {cluster!r} has no vector; run embed_voices first"
        )
    try:
        vector = [float(value) for value in raw]
    except (TypeError, ValueError) as exc:
        raise InvalidOperationError(
            f"voiceprint for cluster {cluster!r} contains a non-numeric value; re-run embed_voices"
        ) from exc
    norm = math.sqrt(sum(value * value for value in vector))
    if not math.isfinite(norm) or norm == 0.0:
        raise InvalidOperationError(
            f"voiceprint for cluster {cluster!r} is a zero vector; re-run embed_voices"
        )
    return [value / norm for value in vector]


def _quality(raw: Any) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return 0.0
    return min(1.0, max(0.0, float(raw)))


async def _noop_progress(_value: float, _message: str) -> None:
    return None
