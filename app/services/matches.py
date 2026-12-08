"""Mapping use cases: cluster overview, human confirmation and enrollment.

``person_match`` is the boundary between a model guess and ground truth. Only a
row with ``confirmed`` set may reach :mod:`app.services.labels`. A confirmed
row always names a person, belongs to the episode's show and may reference a
face track from the same episode; anything else is a domain error, never a raw
database failure.
"""

from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, cast
from uuid import UUID

import anyio
from sqlalchemy.exc import IntegrityError

from app.checks import expected_embedding_dimension
from app.config import settings
from app.core.exceptions import (
    ConflictError,
    InvalidOperationError,
    NotFoundError,
)
from app.models.episode import Episode
from app.models.face_track import FaceTrack
from app.models.person import Person
from app.models.person_match import PersonMatch
from app.models.voiceprint import Voiceprint
from app.repositories.episode import SourceRepository
from app.repositories.person import PersonRepository, VoiceprintRepository
from app.repositories.track import (
    PersonMatchRepository,
    SpeakerTurnRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.labels import LabelExportResult, LabelService, Progress
from app.services.paths import analysis_file, require_workspace

logger = logging.getLogger("dossier.matches")


@dataclass(frozen=True, slots=True)
class MatchOverview:
    """One diarization cluster plus its current match, if any."""

    cluster: str
    match_id: UUID | None
    person_id: UUID | None
    person_name: str | None
    face_track_id: UUID | None
    score: float
    margin: float
    method: str
    confirmed: bool
    turn_count: int
    duration_s: float
    voiceprint: bool


class MatchService(BaseService):
    """Read and write confirmed cluster-to-person mappings."""

    def __init__(self, uow: UnitOfWork, *, datasets_dir: Path | None = None) -> None:
        super().__init__(uow)
        self._datasets_dir = Path(
            settings.datasets_dir if datasets_dir is None else datasets_dir
        )

    # ------------------------------------------------------------------ reads

    async def require_episode(self, episode_id: UUID) -> Episode:
        return await self._uow.repository(Episode).require(episode_id)

    async def overview(self, episode_id: UUID) -> list[MatchOverview]:
        """Every cluster from the turns or an existing match, with turn stats."""

        await self.require_episode(episode_id)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(
            episode_id
        )
        matches = {
            match.cluster: match
            for match in await self._uow.repo(
                PersonMatchRepository
            ).list_for_episode(episode_id)
        }

        stats: dict[str, tuple[int, float]] = {}
        counts: dict[str, int] = defaultdict(int)
        durations: dict[str, float] = defaultdict(float)
        for turn in turns:
            counts[turn.cluster] += 1
            durations[turn.cluster] += max(
                0.0,
                float(cast(Any, turn.end_s)) - float(cast(Any, turn.start_s)),
            )
        for cluster, count in counts.items():
            stats[cluster] = (count, durations[cluster])

        person_ids = {
            match.person_id
            for match in matches.values()
            if match.person_id is not None
        }
        people = {
            person.id: person
            for person in await self._uow.repo(PersonRepository).list_by_ids(
                person_ids
            )
        }
        # A voiceprint is show-scoped evidence: any episode of the person
        # counts, not only the episode being reviewed.
        voiceprint_person_ids = {
            voiceprint.person_id
            for voiceprint in await self._uow.repo(
                VoiceprintRepository
            ).list_for_persons(person_ids)
        }

        rows: list[MatchOverview] = []
        for cluster in sorted(set(stats) | set(matches)):
            match = matches.get(cluster)
            count, duration = stats.get(cluster, (0, 0.0))
            pid = match.person_id if match is not None else None
            person = people.get(pid) if pid is not None else None
            rows.append(
                MatchOverview(
                    cluster=cluster,
                    match_id=match.id if match is not None else None,
                    person_id=match.person_id if match is not None else None,
                    person_name=person.name if person is not None else None,
                    face_track_id=(
                        match.face_track_id if match is not None else None
                    ),
                    score=float(match.score) if match is not None else 0.0,
                    margin=float(match.margin) if match is not None else 0.0,
                    method=match.method if match is not None else "",
                    confirmed=bool(match.confirmed) if match is not None else False,
                    turn_count=count,
                    duration_s=duration,
                    voiceprint=pid is not None and pid in voiceprint_person_ids,
                )
            )
        return rows

    async def unresolved(self, episode_id: UUID) -> list[str]:
        """Clusters that are not cleared for export, with the missing evidence.

        One entry per cluster, ordered like :meth:`overview` so the 409 message
        is stable between calls.
        """

        return [
            f"{row.cluster} ({', '.join(missing)})"
            for row in await self.overview(episode_id)
            if (missing := _missing_evidence(row))
        ]

    async def require_cleared(self, episode_id: UUID) -> None:
        """Refuse export until every cluster has a complete, confirmed match."""

        blocked = await self.unresolved(episode_id)
        if blocked:
            raise ConflictError(
                "the episode is not ready to export; resolve every cluster "
                "first: " + "; ".join(blocked)
            )

    # ------------------------------------------------------------------ writes

    async def upsert(
        self,
        episode_id: UUID,
        cluster: str,
        *,
        person_id: UUID | None = None,
        face_track_id: UUID | None = None,
        confirmed: bool = False,
    ) -> PersonMatch:
        """Create or replace the match row for one cluster.

        Assignments are replaced as a whole: ``person_id=None`` clears the
        person, ``face_track_id=None`` clears the face track, and confirming
        records the human decision (``method="human"``, score and margin 1.0).
        """

        name = cluster.strip()
        if not name:
            raise InvalidOperationError("cluster must not be empty")

        episode = await self.require_episode(episode_id)
        await self._require_known_cluster(episode_id, name)
        matches = self._uow.repo(PersonMatchRepository)
        existing = await matches.for_cluster(episode_id, name)

        person = None
        if person_id is not None:
            person = await self._uow.repository(Person).require(person_id)
            if person.show_id != episode.show_id:
                raise InvalidOperationError(
                    "the person belongs to a different show"
                )

        track = None
        if face_track_id is not None:
            track = await self._uow.repository(FaceTrack).require(face_track_id)
            if track.episode_id != episode_id:
                raise InvalidOperationError(
                    "the face track belongs to a different episode"
                )

        if confirmed and person is None:
            raise InvalidOperationError(
                "a match must name a person before it can be confirmed"
            )

        try:
            async with self._uow.transaction():
                match = existing
                if match is None:
                    match = await matches.add(
                        PersonMatch(episode_id=episode_id, cluster=name)
                    )
                match.person_id = person.id if person is not None else None
                match.face_track_id = track.id if track is not None else None
                match.confirmed = bool(confirmed)
                if confirmed:
                    match.method = "human"
                    match.score = 1.0
                    match.margin = 1.0
                await self._uow.session.flush()
                await self._uow.session.refresh(match)
        except IntegrityError as exc:
            raise ConflictError(
                f"cluster {name!r} was updated concurrently; retry the match"
            ) from exc
        return match

    async def merge_clusters(
        self, episode_id: UUID, from_cluster: str, into_cluster: str
    ) -> int:
        """Move every turn from one diarization cluster into another.

        This is the human repair for a split speaker. Both clusters must already
        exist in the episode; a confirmed match whose person differs from the
        target is refused rather than silently overwritten.
        """

        source = from_cluster.strip()
        target = into_cluster.strip()
        if not source or not target:
            raise InvalidOperationError("both clusters are required")
        if source == target:
            raise InvalidOperationError("choose two different clusters")
        await self.require_episode(episode_id)
        await self._require_known_cluster(episode_id, source)
        await self._require_known_cluster(episode_id, target)

        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(
            episode_id
        )
        matches = await self._uow.repo(
            PersonMatchRepository
        ).list_for_episode(episode_id)
        source_match = next(
            (match for match in matches if match.cluster == source), None
        )
        target_match = next(
            (match for match in matches if match.cluster == target), None
        )
        if (
            source_match is not None
            and target_match is not None
            and source_match.person_id is not None
            and target_match.person_id is not None
            and source_match.person_id != target_match.person_id
        ):
            raise InvalidOperationError(
                "the clusters are already mapped to different people; "
                "clear one match before merging"
            )

        moved = 0
        async with self._uow.transaction():
            for turn in turns:
                if turn.cluster == source:
                    turn.cluster = target
                    moved += 1
            if source_match is not None:
                if target_match is None:
                    source_match.cluster = target
                else:
                    if target_match.person_id is None:
                        target_match.person_id = source_match.person_id
                        target_match.face_track_id = source_match.face_track_id
                        target_match.confirmed = source_match.confirmed
                        target_match.method = source_match.method
                        target_match.score = source_match.score
                        target_match.margin = source_match.margin
                    await self._uow.session.delete(source_match)
            await self._uow.session.flush()
        logger.info(
            "merged cluster %s into %s for episode %s (%d turns)",
            source,
            target,
            episode_id,
            moved,
        )
        return moved

    async def unconfirm(self, episode_id: UUID, cluster: str) -> PersonMatch:
        """Keep the assignment as a suggestion but stop exporting it."""

        name = cluster.strip()
        if not name:
            raise InvalidOperationError("cluster must not be empty")
        existing = await self._uow.repo(PersonMatchRepository).for_cluster(
            episode_id, name
        )
        if existing is None:
            raise NotFoundError("match", f"{episode_id}/{name}")
        return await self.upsert(
            episode_id,
            name,
            person_id=existing.person_id,
            face_track_id=existing.face_track_id,
            confirmed=False,
        )

    # ------------------------------------------------------------------ enrollment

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
        episode = await self.require_episode(episode_id)
        person = await self._uow.repository(Person).require(person_id)
        if person.show_id != episode.show_id:
            raise InvalidOperationError("the person belongs to a different show")

        name = cluster.strip()
        if not name:
            raise InvalidOperationError("cluster must not be empty")
        await self._require_known_cluster(episode_id, name)

        entries = await self._voiceprint_entries(episode_id)
        entry = next(
            (item for item in entries if item.get("cluster") == name), None
        )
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

    # ------------------------------------------------------------------ export

    async def export_labels(
        self, episode_id: UUID, *, progress: Progress | None = None
    ) -> LabelExportResult:
        """Coordinate the label export; :class:`LabelService` owns the files.

        Clearance is re-checked here, at execution time, because the queue is
        asynchronous: a withdrawal, unconfirm, merge or person deletion between
        enqueue and execution must not export stale or invalid labels.
        """

        await self.require_cleared(episode_id)
        service = LabelService(self._uow, datasets_dir=self._datasets_dir)
        return await service.export(episode_id, progress=progress)

    # ------------------------------------------------------------------ helpers

    async def _require_known_cluster(self, episode_id: UUID, cluster: str) -> None:
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(
            episode_id
        )
        matches = await self._uow.repo(PersonMatchRepository).list_for_episode(
            episode_id
        )
        known = {turn.cluster for turn in turns}
        known.update(match.cluster for match in matches)
        if cluster not in known:
            raise InvalidOperationError(
                f"cluster {cluster!r} has no speaker turns in this episode"
            )

    async def _voiceprint_entries(self, episode_id: UUID) -> list[dict[str, Any]]:
        episode = await self.require_episode(episode_id)
        sources = await self._uow.repo(SourceRepository).list_for_episode(
            episode_id
        )
        root = require_workspace(self._datasets_dir, episode, sources)
        path = analysis_file(root, "voiceprints.json")
        exists = await anyio.to_thread.run_sync(path.is_file)
        if not exists:
            raise InvalidOperationError(
                "analysis/voiceprints.json is missing; run embed_voices first"
            )
        text = await anyio.to_thread.run_sync(partial(_read_text, path))
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise InvalidOperationError(
                "analysis/voiceprints.json is not valid JSON; run "
                "embed_voices first"
            ) from exc
        if not isinstance(payload, list):
            raise InvalidOperationError(
                "analysis/voiceprints.json must contain a top-level list; "
                "run embed_voices first"
            )
        return [entry for entry in payload if isinstance(entry, dict)]


def _missing_evidence(row: MatchOverview) -> list[str]:
    """Why one cluster is not cleared for export, in a stable order."""

    missing: list[str] = []
    if row.match_id is None:
        missing.append("no match")
    elif not row.confirmed:
        missing.append("unconfirmed")
    if row.person_id is None:
        missing.append("no person")
    if row.face_track_id is None:
        missing.append("no face track")
    if not row.voiceprint:
        missing.append("no voiceprint")
    return missing


def _normalised_vector(raw: Any, cluster: str) -> list[float]:
    if not isinstance(raw, list) or not raw:
        raise InvalidOperationError(
            f"voiceprint for cluster {cluster!r} has no vector; run "
            "embed_voices first"
        )
    try:
        vector = [float(value) for value in raw]
    except (TypeError, ValueError) as exc:
        raise InvalidOperationError(
            f"voiceprint for cluster {cluster!r} contains a non-numeric value; "
            "re-run embed_voices"
        ) from exc
    norm = math.sqrt(sum(value * value for value in vector))
    if not math.isfinite(norm) or norm == 0.0:
        raise InvalidOperationError(
            f"voiceprint for cluster {cluster!r} is a zero vector; re-run "
            "embed_voices"
        )
    return [value / norm for value in vector]


def _quality(raw: Any) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return 0.0
    return min(1.0, max(0.0, float(raw)))


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


async def _noop_progress(_value: float, _message: str) -> None:
    return None


__all__ = ["MatchOverview", "MatchService"]
