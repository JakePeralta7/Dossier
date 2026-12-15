"""Pure label-export rows built from already-loaded model rows.

Extracted verbatim from app.services.labels: RTTM/UEM rows, clearance
rows and people/faces label rows. No database or store access.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any, cast
from uuid import UUID

from app.annotate.labels import FaceLabel, PersonLabel
from app.annotate.rttm import RttmTurn
from app.core.consent import ConsentError, minimal_consent, require_active
from app.core.exceptions import ConflictError
from app.models.episode import Episode
from app.models.face_identity_match import FaceIdentityMatch
from app.models.face_track import FaceTrack
from app.models.person import Person
from app.models.person_match import PersonMatch
from app.models.source import Source
from app.models.speaker_turn import SpeakerTurn

logger = logging.getLogger("dossier.labels")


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
            if end_s <= start_s:
                continue
            rows.append(
                RttmTurn(
                    file_id=str(episode.id),
                    start_s=start_s,
                    duration_s=end_s - start_s,
                    person_id=str(match.person_id),
                )
            )
    rows.sort(key=lambda row: (row.start_s, row.person_id))
    return rows


def _episode_duration(episode: Episode, turns: Sequence[SpeakerTurn]) -> float:
    """The episode length, or the last turn end when the row has none."""

    if episode.duration_s is not None and float(episode.duration_s) > 0.0:
        return float(episode.duration_s)
    ends = [float(cast(Any, turn.end_s)) for turn in turns]
    return max([0.0, *ends])


def _uem_text(episode: Episode, turns: Sequence[SpeakerTurn]) -> str:
    """One UEM line per file id: ``<file> 1 0.000 <duration>``."""

    return f"{episode.id} 1 0.000 {_episode_duration(episode, turns):.3f}\n"


@dataclass(frozen=True, slots=True)
class _ClearanceRow:
    """One confirmed cluster's identity snapshot for the manifest."""

    cluster: str
    person_id: str
    face_track_id: str | None
    voiceprint: bool
    confirmed: bool

    def sort_key(self) -> tuple[str, str, str, bool, bool]:
        return (
            self.cluster,
            self.person_id,
            self.face_track_id or "",
            self.voiceprint,
            self.confirmed,
        )

    def as_object(self) -> dict[str, object]:
        return {
            "cluster": self.cluster,
            "person_id": self.person_id,
            "face_track_id": self.face_track_id,
            "voiceprint": self.voiceprint,
            "confirmed": self.confirmed,
        }

    def as_list(self) -> list[object]:
        return [
            self.cluster,
            self.person_id,
            self.face_track_id,
            self.voiceprint,
            self.confirmed,
        ]


def _face_representative_by_person(
    tracks: Sequence[FaceTrack],
    assignments: Sequence[FaceIdentityMatch],
) -> dict[UUID, FaceTrack]:
    """Best confirmed face track per person (quality, then track id)."""

    track_by_id = {track.id: track for track in tracks}
    representatives: dict[UUID, FaceTrack] = {}
    for assignment in assignments:
        if not assignment.confirmed or assignment.person_id is None:
            continue
        track = track_by_id.get(assignment.face_track_id)
        if track is None or track.excluded:
            continue
        current = representatives.get(assignment.person_id)
        if current is None or (track.quality, str(track.id)) > (
            current.quality,
            str(current.id),
        ):
            representatives[assignment.person_id] = track
    return representatives


def _clearance_rows(
    matches: Sequence[PersonMatch],
    voiceprint_person_ids: Collection[UUID],
    tracks: Sequence[FaceTrack] = (),
    assignments: Sequence[FaceIdentityMatch] = (),
) -> list[_ClearanceRow]:
    """Only confirmed matches with a person, sorted for a stable digest."""

    representatives = _face_representative_by_person(tracks, assignments)
    track_by_id = {track.id: track for track in tracks}
    rows: list[_ClearanceRow] = []
    for match in matches:
        if match.person_id is None or not match.confirmed:
            continue
        face_track_id = match.face_track_id
        legacy = track_by_id.get(face_track_id) if face_track_id is not None else None
        if legacy is None or legacy.excluded:
            representative = representatives.get(match.person_id)
            face_track_id = representative.id if representative else None
        rows.append(
            _ClearanceRow(
                cluster=match.cluster,
                person_id=str(match.person_id),
                face_track_id=(None if face_track_id is None else str(face_track_id)),
                voiceprint=match.person_id in voiceprint_person_ids,
                confirmed=True,
            )
        )
    rows.sort(key=_ClearanceRow.sort_key)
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
    assignments: Sequence[FaceIdentityMatch] = (),
) -> list[FaceLabel]:
    track_by_id = {track.id: track for track in tracks}
    source_by_id = {source.id: source for source in sources}
    pairs: list[tuple[UUID, FaceTrack]] = []
    seen: set[tuple[UUID, UUID]] = set()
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
        if track.excluded:
            continue
        key = (match.person_id, track.id)
        if key not in seen:
            seen.add(key)
            pairs.append((match.person_id, track))
    confirmed_person_ids = {match.person_id for match in matches if match.person_id is not None}
    for assignment in assignments:
        if (
            not assignment.confirmed
            or assignment.person_id is None
            or assignment.person_id not in confirmed_person_ids
        ):
            continue
        track = track_by_id.get(assignment.face_track_id)
        if track is None or track.excluded:
            continue
        key = (assignment.person_id, track.id)
        if key not in seen:
            seen.add(key)
            pairs.append((assignment.person_id, track))

    rows: list[FaceLabel] = []
    for person_id, track in pairs:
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
                person_id=str(person_id),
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
