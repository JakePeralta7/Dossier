"""Program-mix stage: synthesize and register the mixed program source.

Stage collaborator of ``TrackService`` (app.services.tracks): the facade
owns construction and delegates here. The logger keeps the
``dossier.tracks`` name so log patch points keep hitting.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
from functools import partial
from pathlib import Path
from typing import Any, BinaryIO, cast
from uuid import UUID

import anyio
import numpy as np
from sqlalchemy.exc import IntegrityError

from app.core.enums import SourceKind
from app.models.episode import Episode
from app.models.source import Source
from app.repositories.episode import SourceRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.paths import (
    analysis_key,
    audio_cache_file,
    workspace_relative,
)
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
from app.services.track_audio import TrackAudio, _file_size
from app.services.track_faces_math import (
    _NormalisedDetection as _NormalisedDetection,
)
from app.services.track_reads import TrackReads
from app.services.track_refs import (
    _SourceRef,
)
from app.services.track_voice_math import (
    _voice_windows as _voice_windows,
)
from app.services.track_voice_math import (
    _window_dbfs as _window_dbfs,
)
from app.storage.base import ObjectStore

logger = logging.getLogger("dossier.tracks")


def _add_aligned(mixed: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Add two mono tracks that start at the same instant, padding the shorter."""

    length = max(mixed.size, samples.size)
    total = np.zeros(length, dtype=np.float32)
    total[: mixed.size] = mixed
    total[: samples.size] += samples
    return total


def _write_wav(target: Path, samples: np.ndarray, rate: int) -> None:
    """Write mono float samples as a 16-bit PCM WAV."""

    import wave

    target.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples, -1.0, 1.0)
    with wave.open(str(target), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes((pcm * 32767.0).astype("<i2").tobytes())


class TrackProgramMix:
    """Program-mix stage: synthesize and register the mixed program source."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        store: ObjectStore,
        reads: TrackReads,
        audio: TrackAudio,
        workspace_ref: Callable[[Episode, Sequence[Source]], Awaitable[tuple[Path, str]]],
        decode_audio: Callable[..., Any],
    ) -> None:
        self._uow = uow
        self._store = store
        self._reads = reads
        self._audio = audio
        self._workspace_ref = workspace_ref
        self._decode_audio = decode_audio

    async def ensure_program_mix(self, episode_id: UUID) -> Source | None:
        """Create the synthesized program mix when the bundle has none.

        A container with isolated microphones and no derived mix has no
        program audio of its own: taking one microphone as the program track
        would transcribe (and cut) one speaker only. The mix is the normalized
        sum of the microphone tracks, cached under ``analysis/audio`` and
        registered as a ``mixed`` source so the same audio feeds ASR and the
        rough cut. Returns the new row, or ``None`` when a mix already exists
        or there are fewer than two microphones.
        """

        episode = await self._reads._episode(episode_id)
        sources = await self._reads._sources(episode.id)
        existing_mix = next((source for source in sources if source.kind == SourceKind.MIXED), None)
        if existing_mix is not None:
            # The row is written only after a successful PUT, but an object can
            # still disappear (a partial failure, an operator deleting the key,
            # an older build writing it under the wrong prefix). A missing
            # object must not strand the episode on a source that cannot be
            # read: drop the row and synthesize it again.
            root, prefix = await self._workspace_ref(episode, sources)
            object_key = analysis_key(prefix, "audio/program-mix.wav")
            if await self._store.head(object_key) is not None:
                return None
            logger.warning(
                "the stored program mix for episode %s is missing; rebuilding it",
                episode.id,
            )
            async with self._uow.transaction():
                await self._uow.session.delete(existing_mix)
                await self._uow.session.flush()
            sources = await self._reads._sources(episode.id)
        microphones = [source for source in sources if source.kind == SourceKind.MIC]
        if len(microphones) < 2:
            return None
        root, prefix = await self._workspace_ref(episode, sources)
        await self._uow.end_read_transaction()
        refs = [_SourceRef.of(source) for source in sources]
        mic_refs = [_SourceRef.of(source) for source in microphones]
        await self._audio._ensure_audio_caches(
            root, mic_refs, workspace_prefix=prefix, digest_sources=refs
        )

        mixed: np.ndarray | None = None
        rate = 16_000
        for source in microphones:
            cached = audio_cache_file(root, source.id)
            if not cached.is_file():
                continue
            samples = await anyio.to_thread.run_sync(
                partial(self._decode_audio, cached, sample_rate=rate)
            )
            if samples.size == 0:
                continue
            mixed = samples if mixed is None else _add_aligned(mixed, samples)
        if mixed is None or mixed.size == 0:
            return None
        peak = float(np.max(np.abs(mixed)))
        if peak > 0:
            mixed = mixed * (0.95 / peak)

        relative = "analysis/audio/program-mix.wav"
        local = root / relative
        await anyio.to_thread.run_sync(partial(_write_wav, local, mixed, rate))
        size = await anyio.to_thread.run_sync(partial(_file_size, local))
        handle = cast(BinaryIO, await anyio.to_thread.run_sync(partial(local.open, "rb")))
        try:
            # The row records the workspace-relative path; the object key needs
            # the datasets prefix on top, exactly like every other source read.
            result = await self._store.put_stream(
                analysis_key(prefix, "audio/program-mix.wav"),
                handle,
                size_hint=size,
            )
        finally:
            with anyio.CancelScope(shield=True), suppress(Exception):
                await anyio.to_thread.run_sync(handle.close)

        try:
            async with self._uow.transaction():
                row = await self._uow.repo(SourceRepository).add(
                    Source(
                        episode_id=episode.id,
                        kind=SourceKind.MIXED,
                        key="program-mix",
                        path=f"{workspace_relative(prefix)}/{relative}",
                        sha256=result.sha256,
                        sample_rate=rate,
                        channels=1,
                    )
                )
        except IntegrityError:
            # A concurrent analysis/transcription won the insert; its row is
            # the same artifact.
            existing = await self._reads._sources(episode.id)
            return next((source for source in existing if source.kind == SourceKind.MIXED), None)
        return row
