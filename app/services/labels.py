"""Label export: turn confirmed matches into ``labels/`` ground truth.

Only rows with ``person_match.confirmed`` reach the three files. The service
reads through repositories, writes files off the event loop, and never creates
a transaction â€” the caller (a task or a request) owns the unit of work.

Consent is a gate, not metadata: every confirmed person must hold an active
consent record for the ``labels`` purpose, otherwise the export raises
:class:`~app.core.exceptions.ConflictError` naming every offender and writes
nothing. ``people.json`` carries only the minimal, stable consent shape from
:func:`app.core.consent.minimal_consent`; evidence, dates and unknown keys
never leave the database.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, cast
from uuid import UUID

import anyio

from app.annotate.labels import (
    FaceLabel,
    PersonLabel,
    render_faces,
    render_people,
)
from app.annotate.rttm import RttmTurn, format_rttm
from app.config import settings
from app.core.consent import ConsentError, minimal_consent, require_active
from app.core.exceptions import ConflictError
from app.models.episode import Episode
from app.models.face_track import FaceTrack
from app.models.person import Person
from app.models.person_match import PersonMatch
from app.models.source import Source
from app.models.speaker_turn import SpeakerTurn
from app.repositories.episode import SourceRepository
from app.repositories.person import PersonRepository
from app.repositories.track import (
    FaceTrackRepository,
    PersonMatchRepository,
    SpeakerTurnRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.paths import labels_dir, require_workspace

logger = logging.getLogger("dossier.labels")

Progress = Callable[[float, str], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class LabelExportResult:
    episode_id: UUID
    turn_count: int
    person_count: int
    face_count: int
    directory: Path


class LabelService(BaseService):
    """Write ``labels/turns.rttm``, ``people.json`` and ``faces.json``."""

    def __init__(self, uow: UnitOfWork, *, datasets_dir: Path | None = None) -> None:
        super().__init__(uow)
        self._datasets_dir = Path(
            settings.datasets_dir if datasets_dir is None else datasets_dir
        )

    async def export(
        self, episode_id: UUID, progress: Progress | None = None
    ) -> LabelExportResult:
        report = progress or _noop_progress
        episode = await self._uow.repository(Episode).require(episode_id)
        sources = await self._uow.repo(SourceRepository).list_for_episode(episode_id)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(
            episode_id
        )
        tracks = await self._uow.repo(FaceTrackRepository).list_for_episode(
            episode_id
        )
        matches = [
            match
            for match in await self._uow.repo(
                PersonMatchRepository
            ).list_for_episode(episode_id)
            if match.confirmed and match.person_id is not None
        ]
        await report(0.1, "collecting confirmed matches")

        person_ids = {match.person_id for match in matches if match.person_id}
        people = await self._uow.repo(PersonRepository).list_by_ids(person_ids)
        people_by_id = {person.id: person for person in people}
        confirmed = [
            match for match in matches if match.person_id in people_by_id
        ]
        _require_consent(people)

        rttm_turns = _rttm_turns(episode, confirmed, turns)
        person_labels = _people_labels(people)
        face_labels = _faces_labels(confirmed, tracks, sources)
        directory = labels_dir(require_workspace(self._datasets_dir, episode, sources))

        await report(0.6, "writing label files")
        await anyio.to_thread.run_sync(
            partial(
                _write_files,
                directory,
                format_rttm(rttm_turns),
                render_people(person_labels),
                render_faces(face_labels),
            )
        )
        await report(1.0, "labels exported")
        logger.info(
            "exported %d turns, %d people and %d faces for episode %s",
            len(rttm_turns),
            len(person_labels),
            len(face_labels),
            episode_id,
        )
        return LabelExportResult(
            episode_id=episode_id,
            turn_count=len(rttm_turns),
            person_count=len(person_labels),
            face_count=len(face_labels),
            directory=directory,
        )


def _rttm_turns(
    episode: Episode,
    matches: Sequence[PersonMatch],
    turns: Sequence[SpeakerTurn],
) -> list[RttmTurn]:
    by_cluster: dict[str, list[SpeakerTurn]] = defaultdict(list)
    for turn in turns:
        by_cluster[turn.cluster].append(turn)

    rows: list[RttmTurn] = []
    for match in matches:
        if match.person_id is None:
            continue
        for turn in by_cluster.get(match.cluster, []):
            start_s = float(cast(Any, turn.start_s))
            end_s = float(cast(Any, turn.end_s))
            rows.append(
                RttmTurn(
                    file_id=str(episode.id),
                    start_s=start_s,
                    duration_s=max(0.0, end_s - start_s),
                    person_id=str(match.person_id),
                )
            )
    rows.sort(key=lambda row: (row.start_s, row.person_id))
    return rows


def _require_consent(people: Sequence[Person]) -> None:
    """Raise once, naming every confirmed person whose consent blocks export."""

    blocked: list[str] = []
    for person in people:
        try:
            require_active(person.consent, purpose="labels")
        except ConsentError as exc:
            blocked.append(f"{person.name} ({person.id}): {exc}")
    if blocked:
        raise ConflictError(
            "label export is blocked by consent; resolve every listed person "
            "first: " + "; ".join(blocked)
        )


def _people_labels(people: Sequence[Person]) -> list[PersonLabel]:
    ordered = sorted(people, key=lambda person: (person.name.casefold(), str(person.id)))
    return [
        PersonLabel(
            id=str(person.id),
            name=person.name,
            role=person.role,
            aliases=tuple(person.aliases),
            consent=minimal_consent(person.consent),
        )
        for person in ordered
    ]


def _faces_labels(
    matches: Sequence[PersonMatch],
    tracks: Sequence[FaceTrack],
    sources: Sequence[Source],
) -> list[FaceLabel]:
    track_by_id = {track.id: track for track in tracks}
    source_by_id = {source.id: source for source in sources}
    rows: list[FaceLabel] = []
    for match in matches:
        if match.person_id is None or match.face_track_id is None:
            continue
        track = track_by_id.get(match.face_track_id)
        if track is None:
            logger.warning(
                "confirmed match %s points at a missing face track %s",
                match.id,
                match.face_track_id,
            )
            continue
        source = source_by_id.get(track.source_id)
        if source is None:
            logger.warning(
                "face track %s points at a missing source %s",
                track.id,
                track.source_id,
            )
            continue
        rows.append(
            FaceLabel(
                person_id=str(match.person_id),
                track_id=str(track.id),
                source_id=str(track.source_id),
                source_key=source.key,
                start_s=float(track.start_s),
                end_s=float(track.end_s),
                cx=float(track.cx),
                cy=float(track.cy),
                w=float(track.w),
                h=float(track.h),
                quality=float(track.quality),
            )
        )
    rows.sort(key=lambda row: (row.start_s, row.track_id))
    return rows


def _write_files(
    directory: Path, rttm_text: str, people_text: str, faces_text: str
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, body in (
        ("turns.rttm", rttm_text),
        ("people.json", people_text),
        ("faces.json", faces_text),
    ):
        _write_if_changed(directory / name, body)


def _write_if_changed(target: Path, body: str) -> None:
    """Idempotent export: an unchanged file keeps its mtime."""

    if target.is_file() and target.read_text(encoding="utf-8") == body:
        return
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(body, encoding="utf-8", newline="\n")
    temporary.replace(target)


async def _noop_progress(_value: float, _message: str) -> None:
    return None


__all__ = ["LabelExportResult", "LabelService"]
