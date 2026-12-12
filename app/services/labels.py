"""Label export: turn confirmed matches into ``labels/`` ground truth.

Only rows with ``person_match.confirmed`` reach the label files. The service
reads through repositories, writes files off the event loop, and never creates
a transaction â€” the caller (a task or a request) owns the unit of work.

One export is a five-file set (``turns.rttm``, ``turns.uem``, ``people.json``,
``faces.json`` and ``manifest.json``) published by a directory rename, so a
reader never sees a mixed old/new set. The manifest records each file's SHA-256
and size, the clearance snapshot (cluster, person, face track, voiceprint yes/no)
and the roster digest; it never carries embeddings or consent evidence.

Object-store mode (Phase 2) cannot rename a
tree, so it publishes a generation instead: the four data files under
``labels/<generation>/``, then ``labels/manifest-<generation>.json`` (the same
manifest payload, per-file digests included, plus the generation id), then the
``labels/current`` pointer object containing the generation id, PUT last.
Readers resolve pointer -> manifest -> files (:func:`load_current_labels`) and
never list the prefix: a generation torn by a crash before the pointer PUT is
invisible, and the previous generation stays current until the pointer flips.
Generation ids are uuid4 hex and carry no ordering - the pointer is the only
authority. The local mtime-preservation optimization is meaningless on objects
and is dropped in s3 mode only.

Consent is a gate, not metadata: every confirmed person must hold an active
consent record for the ``labels`` purpose, otherwise the export raises
:class:`~app.core.exceptions.ConflictError` naming every offender and writes
nothing. ``people.json`` carries only the minimal, stable consent shape from
:func:`app.core.consent.minimal_consent`; evidence, dates and unknown keys
never leave the database.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import shutil
from collections import defaultdict
from collections.abc import Awaitable, Callable, Collection, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, BinaryIO, cast
from uuid import UUID, uuid4

import anyio

from app import __version__
from app.annotate.labels import (
    FaceLabel,
    PersonLabel,
    render_faces,
    render_people,
)
from app.annotate.rttm import RttmTurn, format_rttm
from app.config import settings
from app.core.consent import ConsentError, minimal_consent, require_active
from app.core.exceptions import (
    ConflictError,
    InvalidOperationError,
    StorageNotFoundError,
)
from app.models.episode import Episode
from app.models.face_identity_match import FaceIdentityMatch
from app.models.face_track import FaceTrack
from app.models.person import Person
from app.models.person_match import PersonMatch
from app.models.source import Source
from app.models.speaker_turn import SpeakerTurn
from app.repositories.episode import SourceRepository
from app.repositories.person import PersonRepository, VoiceprintRepository
from app.repositories.track import (
    FaceIdentityMatchRepository,
    FaceTrackRepository,
    PersonMatchRepository,
    SpeakerTurnRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.exporting import canonical_digest, file_digest, publish_directory
from app.services.paths import (
    labels_current_key,
    labels_file_key,
    labels_manifest_key,
    resolve_workspace_prefix,
)
from app.storage import datasets_store
from app.storage.base import ObjectStore

logger = logging.getLogger("dossier.labels")

Progress = Callable[[float, str], Awaitable[None]]

LABEL_FILES = ("turns.rttm", "turns.uem", "people.json", "faces.json")
"""The data files; ``manifest.json`` is always written after them."""


@dataclass(frozen=True, slots=True)
class LabelExportResult:
    episode_id: UUID
    turn_count: int
    person_count: int
    face_count: int
    generation: str | None = None


class LabelService(BaseService):
    """Write ``labels/turns.rttm``, ``people.json`` and ``faces.json``."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        store: ObjectStore | None = None,
    ) -> None:
        super().__init__(uow)
        self._store = datasets_store(settings, injected=store)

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

        # The voice gate is show-scoped: a sample from any episode of the show
        # counts for every episode of it.
        voiceprints = await self._uow.repo(VoiceprintRepository).list_for_persons(
            {person.id for person in people}
        )
        voiceprint_person_ids = {
            voiceprint.person_id for voiceprint in voiceprints
        }
        # Face identity attaches to a person separately from voice, so the
        # export reads confirmed face-cluster assignments alongside the
        # legacy per-match face track.
        face_assignments = await self._uow.repo(
            FaceIdentityMatchRepository
        ).list_for_episode(episode_id)
        clearance = _clearance_rows(
            confirmed, voiceprint_person_ids, tracks, face_assignments
        )
        roster_ids = sorted(str(person.id) for person in people)

        rttm_turns = _rttm_turns(episode, confirmed, turns)
        person_labels = _people_labels(people)
        face_labels = _faces_labels(confirmed, tracks, sources, face_assignments)

        manifest: dict[str, object] = {
            "schema": 1,
            "episode_id": str(episode.id),
            "generated_at": datetime.now(UTC).isoformat(),
            "dossier_version": __version__,
            "clearance": {
                "digest": canonical_digest([row.as_list() for row in clearance]),
                "clusters": [row.as_object() for row in clearance],
            },
            "roster": {
                "digest": canonical_digest(roster_ids),
                "person_ids": roster_ids,
            },
        }
        bodies = {
            "turns.rttm": format_rttm(rttm_turns),
            "turns.uem": _uem_text(episode, turns),
            "people.json": render_people(person_labels),
            "faces.json": render_faces(face_labels),
        }

        await report(0.6, "writing label files")
        prefix = await resolve_workspace_prefix(self._store, episode, sources)
        generation = uuid4().hex
        await self._publish_to_store(prefix, generation, bodies, manifest)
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
            generation=generation,
        )

    async def _publish_to_store(
        self,
        prefix: str,
        generation: str,
        bodies: dict[str, str],
        manifest: dict[str, object],
    ) -> None:
        """Publish one generation: files, manifest, pointer last (see module)."""

        store = self._store
        encoded = {name: bodies[name].encode("utf-8") for name in LABEL_FILES}
        for name in LABEL_FILES:
            data = encoded[name]
            await store.put_stream(
                labels_file_key(prefix, generation, name),
                io.BytesIO(data),
                size_hint=len(data),
            )
        payload = {
            **manifest,
            "generation": generation,
            "files": {
                name: {
                    "sha256": hashlib.sha256(encoded[name]).hexdigest(),
                    "bytes": len(encoded[name]),
                }
                for name in LABEL_FILES
            },
        }
        manifest_bytes = (
            json.dumps(payload, sort_keys=True, indent=2) + "\n"
        ).encode("utf-8")
        await store.put_stream(
            labels_manifest_key(prefix, generation),
            io.BytesIO(manifest_bytes),
            size_hint=len(manifest_bytes),
        )
        pointer = generation.encode("utf-8")
        await store.put_stream(
            labels_current_key(prefix), io.BytesIO(pointer), size_hint=len(pointer)
        )


@dataclass(frozen=True, slots=True)
class CurrentLabels:
    """The current labels generation: manifest plus its verified data files."""

    generation: str
    manifest: dict[str, Any]
    files: dict[str, bytes]


async def load_current_labels(
    store: ObjectStore, workspace_prefix: str
) -> CurrentLabels | None:
    """Resolve the current labels generation through the pointer (see module).

    Returns None when no generation was ever published. A pointer whose
    manifest or files are missing, malformed or digest-mismatched is an error,
    never a silent fall-back to an older generation: the pointer PUT is last,
    so a readable pointer promises a complete generation.
    """

    try:
        pointer = await _get_bytes(store, labels_current_key(workspace_prefix))
    except StorageNotFoundError:
        return None
    generation = pointer.decode("utf-8", errors="replace").strip()
    if not generation or "/" in generation or "\\" in generation:
        raise InvalidOperationError("the labels pointer is malformed")
    manifest_bytes = await _get_bytes(
        store, labels_manifest_key(workspace_prefix, generation)
    )
    try:
        manifest = json.loads(manifest_bytes)
    except ValueError as exc:
        raise InvalidOperationError("the labels manifest is not valid JSON") from exc
    if not isinstance(manifest, dict):
        raise InvalidOperationError("the labels manifest is malformed")
    entries = manifest.get("files")
    if not isinstance(entries, dict):
        raise InvalidOperationError("the labels manifest has no file digests")
    files: dict[str, bytes] = {}
    for name in LABEL_FILES:
        data = await _get_bytes(
            store, labels_file_key(workspace_prefix, generation, name)
        )
        entry = entries.get(name)
        recorded = entry.get("sha256") if isinstance(entry, dict) else None
        if not isinstance(recorded, str) or hashlib.sha256(data).hexdigest() != recorded:
            raise InvalidOperationError(
                f"labels file {name} does not match its manifest digest"
            )
        files[name] = data
    return CurrentLabels(generation=generation, manifest=manifest, files=files)


async def _get_bytes(store: ObjectStore, key: str) -> bytes:
    streamed = await store.get_stream(key)
    try:
        return await anyio.to_thread.run_sync(partial(_read_all, streamed.stream))
    finally:
        with anyio.CancelScope(shield=True):
            await anyio.to_thread.run_sync(partial(_close_quietly, streamed.stream))


def _read_all(stream: BinaryIO) -> bytes:
    chunks: list[bytes] = []
    while chunk := stream.read(1024 * 1024):
        chunks.append(chunk)
    return b"".join(chunks)


def _close_quietly(stream: BinaryIO) -> None:
    with suppress(Exception):
        stream.close()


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
        legacy = (
            track_by_id.get(face_track_id) if face_track_id is not None else None
        )
        if legacy is None or legacy.excluded:
            representative = representatives.get(match.person_id)
            face_track_id = representative.id if representative else None
        rows.append(
            _ClearanceRow(
                cluster=match.cluster,
                person_id=str(match.person_id),
                face_track_id=(
                    None if face_track_id is None else str(face_track_id)
                ),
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
    confirmed_person_ids = {
        match.person_id for match in matches if match.person_id is not None
    }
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


def _write_files(
    directory: Path,
    bodies: dict[str, str],
    manifest: dict[str, object],
) -> None:
    """Write the five-file label set into a temp tree and swap it in.

    Unchanged data files are copied from the previous set so they keep their
    mtime; ``manifest.json`` is always rebuilt because it carries the new
    timestamp and hashes. A failure at any point removes the temp tree and
    leaves the previous complete set in place.
    """

    temporary = directory.parent / f".{directory.name}.tmp-{uuid4().hex}"
    try:
        temporary.mkdir(parents=True, exist_ok=False)
        if directory.is_dir():
            for name in LABEL_FILES:
                existing = directory / name
                if existing.is_file():
                    shutil.copy2(existing, temporary / name)
        for name in LABEL_FILES:
            _write_if_changed(temporary / name, bodies[name])
        payload = {
            **manifest,
            "files": {
                name: file_digest(temporary / name) for name in LABEL_FILES
            },
        }
        (temporary / "manifest.json").write_text(
            json.dumps(payload, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        publish_directory(temporary, directory)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def _write_if_changed(target: Path, body: str) -> None:
    """Idempotent export: an unchanged file keeps its mtime."""

    if target.is_file() and target.read_text(encoding="utf-8") == body:
        return
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(body, encoding="utf-8", newline="\n")
    temporary.replace(target)


async def _noop_progress(_value: float, _message: str) -> None:
    return None


__all__ = [
    "LABEL_FILES",
    "CurrentLabels",
    "LabelExportResult",
    "LabelService",
    "load_current_labels",
]
