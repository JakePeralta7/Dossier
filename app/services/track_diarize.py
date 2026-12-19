"""Diarization stage: per-mic VAD branch and shared-mix summarization branch.

Stage collaborator of ``TrackService`` (app.services.tracks): the facade
owns construction and delegates here. The logger keeps the
``dossier.tracks`` name so log patch points keep hitting.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any
from uuid import UUID

import anyio

from app.core.enums import SourceKind
from app.core.exceptions import (
    InvalidMediaError,
    InvalidOperationError,
)
from app.core.protocols import (
    SpeakerTurnData,
)
from app.media.vad import speech_intervals
from app.models.episode import Episode
from app.models.source import Source
from app.models.speaker_turn import SpeakerTurn
from app.repositories.track import (
    SpeakerTurnRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.track_asd_math import (
    ASD_SCORER_CODE_VERSION as ASD_SCORER_CODE_VERSION,
)
from app.services.track_asd_math import (
    _aggregate_asd_scores as _aggregate_asd_scores,
)
from app.services.track_asd_math import (
    _compete_asd_scores as _compete_asd_scores,
)
from app.services.track_asd_math import (
    _smooth_asd_scores as _smooth_asd_scores,
)
from app.services.track_audio import TrackAudio
from app.services.track_audit import TrackAudit
from app.services.track_faces_math import (
    _NormalisedDetection as _NormalisedDetection,
)
from app.services.track_reads import TrackReads
from app.services.track_refs import (
    OVERLAP_MIN_S,
    _noop_progress,
    _SourceRef,
)
from app.services.track_resolution import TrackResolution
from app.services.track_voice_math import (
    _voice_windows as _voice_windows,
)
from app.services.track_voice_math import (
    _window_dbfs as _window_dbfs,
)
from app.services.workcache import (
    pinned_source_path,
)
from app.storage.base import ObjectStore
from app.storage.cache import WorkingSetCache

logger = logging.getLogger("dossier.tracks")

Progress = Callable[[float, str], Awaitable[None]]


def _mark_overlaps(turns: Sequence[SpeakerTurnData]) -> list[SpeakerTurnData]:
    """Flag turns that share more than ``OVERLAP_MIN_S`` with another cluster.

    Every pair from different clusters is compared; both sides are flagged and
    kept, so bleed is visible without deleting a speaker's airtime.
    """

    flags = [False] * len(turns)
    for left in range(len(turns)):
        for right in range(left + 1, len(turns)):
            first, second = turns[left], turns[right]
            if first.cluster == second.cluster:
                continue
            shared = min(first.end_s, second.end_s) - max(first.start_s, second.start_s)
            if shared > OVERLAP_MIN_S:
                flags[left] = True
                flags[right] = True
    return [
        replace(turn, overlap=True) if flag else turn
        for turn, flag in zip(turns, flags, strict=True)
    ]


class TrackDiarize:
    """Diarization stage: per-mic VAD branch and shared-mix summarization branch."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        store: ObjectStore,
        cache: WorkingSetCache,
        reads: TrackReads,
        audio: TrackAudio,
        workspace_ref: Callable[[Episode, Sequence[Source]], Awaitable[tuple[Path, str]]],
        make_diarizer: Callable[[], Any],
        decode_audio: Callable[..., Any],
        audit: TrackAudit,
        resolution: TrackResolution,
    ) -> None:
        self._uow = uow
        self._store = store
        self._cache = cache
        self._reads = reads
        self._audio = audio
        self._workspace_ref = workspace_ref
        self._make_diarizer = make_diarizer
        self._decode_audio = decode_audio
        self._audit = audit
        self._resolution = resolution

    async def diarize(
        self, episode_id: UUID, progress: Progress | None = None
    ) -> list[SpeakerTurn]:
        """Produce speaker turns, one cluster per physical mic when possible."""

        report = progress or _noop_progress
        episode = await self._reads._episode(episode_id)
        sources = await self._reads._sources(episode.id)
        source_refs = [_SourceRef.of(source) for source in sources]
        mics = [source for source in source_refs if source.kind == SourceKind.MIC]
        episode_key = episode.id
        turns: list[SpeakerTurnData] = []
        mic_truth: dict[str, list[tuple[float, float]]] | None = None

        if len(mics) >= 2:
            root, prefix = await self._workspace_ref(episode, sources)
            await self._uow.end_read_transaction()
            await self._audio._ensure_audio_caches(
                root, mics, workspace_prefix=prefix, digest_sources=source_refs
            )
            for index, source in enumerate(mics):
                async with pinned_source_path(
                    self._store,
                    self._cache,
                    [source],
                    source.id,
                    digest_sources=source_refs,
                ) as master:
                    path, stream_index = await self._audio._audio_input(
                        root, source, workspace_prefix=prefix, master_path=master
                    )
                    try:
                        samples = await anyio.to_thread.run_sync(
                            partial(self._decode_audio, stream_index=stream_index), path
                        )
                    except (OSError, ValueError) as exc:
                        raise InvalidMediaError(str(exc)) from exc
                intervals = speech_intervals(samples)
                if mic_truth is None:
                    mic_truth = {}
                mic_truth[source.key] = [(float(s), float(e)) for s, e in intervals]
                for start_s, end_s in intervals:
                    turns.append(
                        SpeakerTurnData(
                            cluster=f"mic:{source.key}",
                            start_s=start_s,
                            end_s=end_s,
                            confidence=1.0,
                        )
                    )
                await report(
                    0.1 + 0.8 * (index + 1) / len(mics),
                    f"vad on {source.key}",
                )
            turns = _mark_overlaps(turns)
        else:
            # Patch target: TrackDiarize._diarization_source (stage class).
            source = self._diarization_source(source_refs)
            await self._uow.end_read_transaction()
            diarizer = self._make_diarizer()
            await report(0.2, f"diarizing {source.key}")
            # The mic count is the known speaker count for a shared mix; with
            # no mics the diarizer clusters on its own.
            async with pinned_source_path(
                self._store,
                self._cache,
                [source],
                source.id,
                digest_sources=source_refs,
            ) as path:
                turns = list(await diarizer.turns(path, speakers=len(mics) if mics else None))
            await report(0.9, "diarization finished")

        rows: list[SpeakerTurn] = []
        repository = self._uow.repo(SpeakerTurnRepository)
        async with self._uow.transaction():
            await repository.delete_for_episode(episode_key)
            for turn in turns:
                if turn.end_s < turn.start_s:
                    continue
                rows.append(
                    await repository.add(
                        SpeakerTurn(
                            episode_id=episode_key,
                            cluster=turn.cluster,
                            start_s=float(turn.start_s),
                            end_s=float(turn.end_s),
                            origin="model",
                            confidence=min(1.0, max(0.0, float(turn.confidence))),
                            overlap=bool(turn.overlap),
                        )
                    )
                )
        try:
            await self._audit.audit_episode_speakers(episode_key, mic_truth=mic_truth)
        except Exception:
            # Turns are already committed above; an audit failure (e.g. a
            # mic that no longer decodes) must not fail the diarization
            # job. The next confirmation/diarize trigger recomputes.
            logger.exception("speaker audit failed after diarization of episode %s", episode_key)
        await self._resolution.refresh_speaker_resolution(episode_key)
        return rows

    @staticmethod
    def _diarization_source(sources: Sequence[_SourceRef]) -> _SourceRef:
        audio = [
            source
            for source in sources
            if source.kind in (SourceKind.MIC, SourceKind.MIXED) and (source.sample_rate or 0) > 0
        ]
        if audio:
            # A mixed file is the complete soundtrack; prefer it over one mic.
            return min(
                audio,
                key=lambda source: (0 if source.kind == SourceKind.MIXED else 1, source.key),
            )
        angles = [source for source in sources if source.kind == SourceKind.ANGLE]
        if angles:
            return min(angles, key=lambda source: source.key)
        if sources:
            return sources[0]
        raise InvalidOperationError("the episode has no source media to diarize")

    @staticmethod
    def _source_for_cluster(sources: Sequence[_SourceRef], cluster: str) -> _SourceRef | None:
        if cluster.startswith("mic:"):
            key = cluster.removeprefix("mic:")
            for source in sources:
                if source.kind == SourceKind.MIC and source.key == key:
                    return source
            return None
        return TrackDiarize._diarization_source(sources)
