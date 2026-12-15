"""Read-only track, turn, transcript and thumbnail queries.

Extracted from TrackService: every method here is a pure read (repository
listings plus object-store reads) — no flush, commit or store write happens
on these paths, so the UnitOfWork pending-writes guard stays satisfied.
The write/inference pipeline stays in app.services.tracks, whose facade
delegates the read methods below with identical signatures.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, cast
from uuid import UUID

from app.annotate.srt import build_cues, format_srt
from app.config import settings
from app.core.exceptions import InvalidOperationError, NotFoundError, StorageNotFoundError
from app.models.episode import Episode
from app.models.face_track import FaceTrack
from app.models.source import Source
from app.models.speaker_evidence import TurnSpeakerEvidence
from app.models.speaker_turn import SpeakerTurn
from app.repositories.episode import SourceRepository
from app.repositories.person import PersonRepository
from app.repositories.track import (
    FaceTrackRepository,
    SpeakerTurnRepository,
    TurnSpeakerEvidenceRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import PageResult
from app.services.paths import (
    analysis_key,
    captions_key,
    resolve_workspace_prefix,
    transcript_key,
)
from app.services.speaker_evidence import (
    PRECEDENCE,
    UNATTRIBUTED_KIND,
    UNKNOWN_SPEAKER,
    ResolvedTurnRef,
    attribute_segments,
)
from app.services.track_refs import _get_store_bytes, _get_store_text, _is_number
from app.storage.base import ObjectStore


@dataclass(frozen=True, slots=True)
class ThumbnailHandle:
    """A resolved face-track thumbnail: a local path, or a store object."""

    path: Path | None
    key: str | None = None
    size_bytes: int | None = None
    store: ObjectStore | None = field(default=None, repr=False, compare=False)
    last_modified: datetime | None = None


@dataclass(frozen=True, slots=True)
class _CaptionSegment:
    start_s: float
    end_s: float
    text: str


class TrackReads:
    """Read side of TrackService: lists, transcript/captions, thumbnails."""

    def __init__(self, uow: UnitOfWork, *, store: ObjectStore) -> None:
        self._uow = uow
        self._store = store

    async def list_tracks(
        self,
        episode_id: UUID,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> PageResult[FaceTrack]:
        await self._episode(episode_id)
        tracks = await self._uow.repo(FaceTrackRepository).list_for_episode(episode_id)
        return PageResult(items=tracks[offset : offset + limit], total=len(tracks))

    async def list_unattributed_turns(
        self, episode_id: UUID, *, limit: int = 100, offset: int = 0
    ) -> PageResult[dict[str, Any]]:
        """Resolved-but-unattributed turns with best-guess candidates."""

        episode = await self._episode(episode_id)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(episode.id)
        pending = [
            turn
            for turn in turns
            if turn.resolution_kind == UNATTRIBUTED_KIND and turn.resolved_person_id is None
        ]
        page = pending[offset : offset + limit]
        evidence = await self._uow.repo(TurnSpeakerEvidenceRepository).list_for_turns(
            [turn.id for turn in page]
        )
        people = await self._uow.repo(PersonRepository).search(show_id=episode.show_id, limit=500)
        names = {person.id: person.name for person in people}
        try:
            payload = await self._stored_transcript_payload(episode)
            segments = payload.get("segments") or []
        except NotFoundError, InvalidOperationError:
            segments = []
        items: list[dict[str, Any]] = []
        for turn in page:
            start_s = float(cast(Any, turn.start_s))
            end_s = float(cast(Any, turn.end_s))
            best_by_person: dict[UUID, dict[str, Any]] = {}
            for row in evidence:
                if (
                    row.turn_id != turn.id
                    or row.kind not in ("voiceprint", "face_voice", "asd")
                    or row.person_id is None
                    or row.person_id not in names
                ):
                    continue
                current = best_by_person.get(row.person_id)
                score_value: float | None = float(row.score) if row.score is not None else None
                candidate = {
                    "person_id": row.person_id,
                    "person_name": names[row.person_id],
                    "kind": row.kind,
                    "score": score_value,
                }
                if current is None or (
                    (score_value or 0.0) > float(cast(Any, current["score"]) or 0.0)
                ):
                    best_by_person[row.person_id] = candidate
            candidates = sorted(
                best_by_person.values(),
                key=lambda item: (
                    -(item["score"] or 0.0),
                    PRECEDENCE.index(item["kind"]),
                    item["person_name"],
                ),
            )
            snippet = " ".join(
                str(segment.get("text", ""))
                for segment in segments
                if isinstance(segment, dict)
                and _is_number(segment.get("start_s"))
                and _is_number(segment.get("end_s"))
                and min(float(segment["end_s"]), end_s) > max(float(segment["start_s"]), start_s)
            ).strip()[:200]
            items.append(
                {
                    "turn_id": turn.id,
                    "cluster": turn.cluster,
                    "start_s": start_s,
                    "end_s": end_s,
                    "snippet": snippet,
                    "candidates": candidates,
                }
            )
        return PageResult(items=items, total=len(pending))

    async def list_turns(
        self,
        episode_id: UUID,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> PageResult[dict[str, Any]]:
        """Turns with materialised person attribution and evidence summary."""

        episode = await self._episode(episode_id)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(episode.id)
        page = turns[offset : offset + limit]
        names = await self._person_names(
            episode, {turn.resolved_person_id for turn in page if turn.resolved_person_id}
        )
        evidence = await self._uow.repo(TurnSpeakerEvidenceRepository).list_for_turns(
            [turn.id for turn in page]
        )
        items = [
            {
                "id": turn.id,
                "episode_id": turn.episode_id,
                "cluster": turn.cluster,
                "start_s": float(cast(Any, turn.start_s)),
                "end_s": float(cast(Any, turn.end_s)),
                "origin": turn.origin,
                "confidence": float(cast(Any, turn.confidence)),
                "overlap": turn.overlap,
                "asd_score": (
                    float(cast(Any, turn.asd_score)) if turn.asd_score is not None else None
                ),
                "face_track_id": turn.face_track_id,
                "person_id": turn.resolved_person_id,
                "person_name": (
                    names.get(turn.resolved_person_id)
                    if turn.resolved_person_id is not None
                    else None
                ),
                "resolution_confidence": turn.resolution_confidence,
                "resolution_kind": turn.resolution_kind,
                "evidence_summary": _evidence_summary(turn, evidence),
            }
            for turn in page
        ]
        return PageResult(items=items, total=len(turns))

    async def _person_names(self, episode: Episode, person_ids: set[UUID]) -> dict[UUID, str]:
        if not person_ids:
            return {}
        people = await self._uow.repo(PersonRepository).search(show_id=episode.show_id, limit=500)
        return {person.id: person.name for person in people if person.id in person_ids}

    async def _resolved_turn_refs(
        self, episode: Episode, turns: Sequence[SpeakerTurn]
    ) -> list[ResolvedTurnRef]:
        names = await self._person_names(
            episode,
            {turn.resolved_person_id for turn in turns if turn.resolved_person_id},
        )
        return [
            ResolvedTurnRef(
                cluster=turn.cluster,
                start_s=float(cast(Any, turn.start_s)),
                end_s=float(cast(Any, turn.end_s)),
                person_id=turn.resolved_person_id,
                person_name=names.get(turn.resolved_person_id)
                if turn.resolved_person_id is not None
                else None,
                confidence=turn.resolution_confidence,
                kind=turn.resolution_kind,
            )
            for turn in turns
        ]

    async def get_transcript(self, episode_id: UUID) -> dict[str, Any]:
        """The stored transcript, person-enriched once resolution has run.

        Before the first resolution run the stored payload passes through
        unchanged (existing consumers keep the producer shape byte-for-
        byte in spirit). Afterwards each segment gains ``person_id``,
        ``person_name``, ``speaker_confidence`` and ``resolution_kind``
        from overlapping resolved turns (majority overlap duration with
        the inherited 50% coverage gate; ties lower the confidence --
        see app.services.speaker_evidence.segment_attribution), and
        ``speaker`` carries the person name, falling back to the stored
        or overlapping cluster label and finally "Unknown speaker" --
        never blank.
        """

        episode = await self._episode(episode_id)
        payload = await self._stored_transcript_payload(episode)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(episode.id)
        if not any(turn.resolution_kind is not None for turn in turns):
            return payload
        refs = await self._resolved_turn_refs(episode, turns)
        segments = payload.get("segments") or []
        attributions = attribute_segments(
            [
                (float(segment.get("start_s", 0.0)), float(segment.get("end_s", 0.0)))
                if isinstance(segment, dict)
                else (0.0, 0.0)
                for segment in segments
            ],
            refs,
            [segment.get("speaker") if isinstance(segment, dict) else None for segment in segments],
        )
        enriched: list[dict[str, Any]] = []
        for segment, attribution in zip(segments, attributions, strict=True):
            record = dict(segment) if isinstance(segment, dict) else {}
            record["speaker"] = attribution.speaker_label
            record["person_id"] = str(attribution.person_id) if attribution.person_id else None
            record["person_name"] = attribution.person_name
            record["speaker_confidence"] = attribution.confidence
            record["resolution_kind"] = attribution.kind
            enriched.append(record)
        return {**payload, "segments": enriched}

    async def _stored_transcript_payload(self, episode: Episode) -> dict[str, Any]:
        """The parsed stored transcript for one episode (passthrough load)."""

        sources = await self._sources(episode.id)
        prefix = await resolve_workspace_prefix(self._store, episode, sources)
        key, _captions = _current_transcript_keys(prefix, episode)
        try:
            text = await _get_store_text(self._store, key)
        except StorageNotFoundError as exc:
            raise NotFoundError("transcript", episode.id) from exc
        except UnicodeDecodeError as exc:
            raise InvalidOperationError("the stored transcript is not valid JSON") from exc
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise InvalidOperationError("the stored transcript is not valid JSON") from exc
        return _validate_transcript_payload(payload)

    async def get_captions(self, episode_id: UUID) -> bytes:
        """SRT captions carrying speaker names once resolution has run.

        Enriched generation: cues are rebuilt from the person-enriched
        transcript with a ``"<label>: "`` prefix per segment (person
        name, else cluster/unknown fallback -- never blank). Before any
        resolution run, or when no transcript exists to enrich from, the
        stored SRT bytes are served unchanged.
        """

        episode = await self._episode(episode_id)
        try:
            payload = await self.get_transcript(episode_id)
            segments = payload.get("segments") or []
            enriched = any(
                isinstance(segment, dict) and "speaker_confidence" in segment
                for segment in segments
            )
        except NotFoundError, InvalidOperationError:
            enriched = False
            payload = {}
            segments = []
        if enriched:
            caption_segments = [
                _CaptionSegment(
                    start_s=float(segment.get("start_s", 0.0)),
                    end_s=float(segment.get("end_s", 0.0)),
                    text=f"{segment.get('speaker') or UNKNOWN_SPEAKER}: {segment.get('text', '')}",
                )
                for segment in segments
                if isinstance(segment, dict)
            ]
            duration = payload.get("duration_s")
            cues = build_cues(
                caption_segments,
                max_chars=int(settings.asr_max_chars_per_cue),
                cps=float(settings.asr_cps),
                duration_s=float(cast(Any, duration)) if _is_number(duration) else None,
            )
            return format_srt(cues).encode("utf-8")
        sources = await self._sources(episode.id)
        prefix = await resolve_workspace_prefix(self._store, episode, sources)
        _transcript, key = _current_transcript_keys(prefix, episode)
        try:
            return await _get_store_bytes(self._store, key)
        except StorageNotFoundError as exc:
            raise NotFoundError("captions", episode_id) from exc

    async def thumbnail_handle(self, track_id: UUID) -> ThumbnailHandle:
        """Resolve a thumbnail from the bucket; missing is the same 404."""

        track = await self._uow.repo(FaceTrackRepository).require(track_id)
        episode = await self._episode(track.episode_id)
        sources = await self._sources(track.episode_id)
        prefix = await resolve_workspace_prefix(self._store, episode, sources)
        key = analysis_key(prefix, f"thumbs/{track.id}.jpg")
        head = await self._store.head(key)
        if head is None:
            raise NotFoundError("thumbnail", track_id)
        return ThumbnailHandle(
            path=None,
            key=key,
            size_bytes=head.size_bytes,
            store=self._store,
            last_modified=head.last_modified,
        )

    async def _episode(self, episode_id: UUID) -> Episode:
        return await self._uow.repository(Episode).require(episode_id)

    async def _sources(self, episode_id: UUID) -> list[Source]:
        return list(await self._uow.repo(SourceRepository).list_for_episode(episode_id))


def _evidence_summary(
    turn: SpeakerTurn, evidence: Sequence[TurnSpeakerEvidence]
) -> dict[str, Any] | None:
    """The deciding row's kind/score/detail for the turn API shape."""

    if turn.resolution_kind is None:
        return None
    rows = [row for row in evidence if row.turn_id == turn.id]
    manual = [row for row in rows if row.kind == "manual"]
    deciding = manual[-1] if manual else None
    if deciding is None:
        matching = [row for row in rows if row.kind == turn.resolution_kind]
        deciding = matching[-1] if matching else None
    if deciding is None:
        return None
    summary: dict[str, Any] = {
        "kind": deciding.kind,
        "score": deciding.score,
        "fingerprint": deciding.fingerprint,
        "resolved_at": deciding.resolved_at.isoformat()
        if deciding.resolved_at is not None
        else None,
    }
    if isinstance(deciding.detail, dict):
        summary.update(deciding.detail)
    return summary


def _current_transcript_keys(prefix: str, episode: Episode) -> tuple[str, str]:
    """The (transcript, captions) keys the episode pointer currently names.

    ``TranscribeService`` publishes generations and flips
    ``episode.transcript_generation``; generation 0 (nothing published
    through the pointer) falls back to the legacy fixed
    ``analysis/transcript.json`` / ``analysis/captions.srt`` keys.
    """

    generation = int(episode.transcript_generation or 0)
    if generation > 0:
        return transcript_key(prefix, generation), captions_key(prefix, generation)
    return (
        analysis_key(prefix, "transcript.json"),
        analysis_key(prefix, "captions.srt"),
    )


def _validate_transcript_payload(payload: Any) -> dict[str, Any]:
    """Shape-check a parsed transcript against the producer's payload.

    Only the fields the producer guarantees are required; unknown keys pass
    through untouched (the API schema allows extras for the same reason).
    Anything else is a mapped domain error, so a corrupt stored object
    never degrades into a silent empty transcript or a 500.
    """

    def malformed() -> InvalidOperationError:
        return InvalidOperationError("the stored transcript does not match the transcript format")

    if not isinstance(payload, dict):
        raise malformed()
    version = payload.get("version")
    if not isinstance(version, int) or isinstance(version, bool):
        raise malformed()
    if not isinstance(payload.get("backend"), str):
        raise malformed()
    if not isinstance(payload.get("model"), str):
        raise malformed()
    if "language" not in payload or not (
        payload["language"] is None or isinstance(payload["language"], str)
    ):
        raise malformed()
    if not _is_number(payload.get("duration_s")):
        raise malformed()
    segments = payload.get("segments")
    if not isinstance(segments, list):
        raise malformed()
    for segment in segments:
        if not isinstance(segment, dict):
            raise malformed()
        if not _is_number(segment.get("start_s")) or not _is_number(segment.get("end_s")):
            raise malformed()
        if not isinstance(segment.get("text"), str):
            raise malformed()
        speaker = segment.get("speaker")
        if speaker is not None and not isinstance(speaker, str):
            raise malformed()
    return payload
