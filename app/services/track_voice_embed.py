"""Voice-embedding stage: per-cluster windows, crosstalk gate, pooled centroids.

Stage collaborator of ``TrackService`` (app.services.tracks): the facade
owns construction and delegates here. The logger keeps the
``dossier.tracks`` name so log patch points keep hitting.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, cast
from uuid import UUID

import anyio
import numpy as np

from app.checks import embedder_dimension_errors
from app.config import settings
from app.core.enums import SourceKind
from app.core.exceptions import (
    InvalidOperationError,
)
from app.core.protocols import (
    SpeakerTurnData,
)
from app.media.audio import (
    DEFAULT_SAMPLE_RATE,
)
from app.models.episode import Episode
from app.models.source import Source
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
from app.services.track_faces_math import (
    _NormalisedDetection as _NormalisedDetection,
)
from app.services.track_reads import TrackReads
from app.services.track_refs import (
    _noop_progress,
    _SourceRef,
)
from app.services.track_voice_math import (
    _apply_crosstalk_gate,
    _pool_voice_windows,
    _voice_window_quality,
    _voice_windows_detailed,
    _VoiceWindow,
)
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


class TrackVoiceEmbed:
    """Voice-embedding stage: per-cluster windows, crosstalk gate, pooled centroids."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        store: ObjectStore,
        cache: WorkingSetCache,
        reads: TrackReads,
        audio: TrackAudio,
        workspace_ref: Callable[[Episode, Sequence[Source]], Awaitable[tuple[Path, str]]],
        make_voice_embedder: Callable[[], Any],
        decode_audio: Callable[..., Any],
        write_analysis: Callable[..., Awaitable[None]],
        source_for_cluster: Callable[[Sequence[_SourceRef], str], _SourceRef | None],
    ) -> None:
        self._uow = uow
        self._store = store
        self._cache = cache
        self._reads = reads
        self._audio = audio
        self._workspace_ref = workspace_ref
        self._make_voice_embedder = make_voice_embedder
        self._decode_audio = decode_audio
        self._write_analysis = write_analysis
        self._source_for_cluster = source_for_cluster

    async def embed_voices(
        self, episode_id: UUID, progress: Progress | None = None
    ) -> list[dict[str, Any]]:
        """Embed per-window voiceprints per cluster and pool each centroid.

        Each cluster's turns (in time order) are cut into
        ``settings.voice_window_s`` windows cut from same-cluster turns
        joined across pauses up to ``settings.voice_join_gap_s`` (see
        :func:`_voice_windows_detailed`; sub-minimum tails are absorbed
        into the previous window, not dropped) and at most
        ``settings.voice_max_windows`` windows spread evenly over the
        cluster's speech timeline are kept (see :func:`_voice_windows`).
        When ``settings.voice_crosstalk_gate_db`` is set, every mic
        cluster's windows must additionally dominate *all* other mic
        sources at the same timestamps (see :func:`_apply_crosstalk_gate`);
        the cluster-owning mic sources are pre-decoded before the loop so
        no mic escapes gating because of processing order.
        Surviving windows are embedded, unit-normalised and pooled with a
        robust trimmed quality-weighted mean (see :func:`_pool_voice_windows`).

        ``analysis/voiceprints.json`` entries keep ``cluster``/``model``/
        ``dim``/``quality``/``vector`` for the existing consumers and add
        ``windows``: one ``{start_s, end_s, duration_s, quality, vector}``
        per window that contributed to the pooled centroid. The entry
        ``quality`` combines the weighted mean of the surviving windows'
        quality factors (see :func:`_voice_window_quality`) with an
        evidence-amount factor over the surviving speech
        (``min(1, surviving_speech_s / (4 * voice_window_s))``, see
        :func:`_voice_evidence_factor`), clamped to [0, 1]; it supersedes
        the former ``total_speech / 8`` definition and the intermediate
        weighted-mean-only definition, which saturated at 1.0 for clean
        full-length windows however little speech a cluster had.
        """

        report = progress or _noop_progress
        episode = await self._reads._episode(episode_id)
        sources = await self._reads._sources(episode.id)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(episode.id)
        source_refs = [_SourceRef.of(source) for source in sources]
        turn_data = [
            SpeakerTurnData(
                cluster=turn.cluster,
                start_s=float(cast(Any, turn.start_s)),
                end_s=float(cast(Any, turn.end_s)),
                confidence=float(cast(Any, turn.confidence)),
                overlap=bool(turn.overlap),
            )
            for turn in turns
        ]
        root, prefix = await self._workspace_ref(episode, sources)
        entries: list[dict[str, Any]] = []
        await self._uow.end_read_transaction()
        if not turn_data:
            await self._write_analysis(
                "voiceprints.json", entries, root=root, workspace_prefix=prefix
            )
            await report(1.0, "no speaker turns to embed")
            return entries

        await self._audio._ensure_audio_caches(
            root, source_refs, workspace_prefix=prefix, digest_sources=source_refs
        )
        embedder = self._make_voice_embedder()
        dimension = int(getattr(embedder, "dimension", 0) or 0)
        errors = embedder_dimension_errors("voice", dimension)
        if errors:
            raise InvalidOperationError("; ".join(errors))
        model = str(getattr(embedder, "name", "") or settings.voice_backend)

        grouped: dict[str, list[SpeakerTurnData]] = defaultdict(list)
        for turn in turn_data:
            grouped[turn.cluster].append(turn)

        decoded: dict[UUID, np.ndarray] = {}
        failed_sources: set[UUID] = set()

        async def decode_source(source: _SourceRef, cluster: str) -> np.ndarray | None:
            cached = decoded.get(source.id)
            if cached is not None:
                return cached
            if source.id in failed_sources:
                return None
            try:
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
                    loaded = await anyio.to_thread.run_sync(
                        partial(self._decode_audio, stream_index=stream_index), path
                    )
            except (OSError, ValueError) as exc:
                logger.warning("cannot decode audio for cluster %s: %s", cluster, exc)
                failed_sources.add(source.id)
                return None
            samples = np.asarray(loaded, dtype=np.float32)
            decoded[source.id] = samples
            return samples

        gate_db = settings.voice_crosstalk_gate_db
        mic_source_ids = {ref.id for ref in source_refs if ref.kind == SourceKind.MIC}
        if gate_db is not None:
            # Pre-decode every cluster-owning mic source so each mic
            # cluster is gated against all other decoded mics, regardless
            # of sorted processing order (``decoded`` retains every
            # source's samples for the call either way).
            owning_mics: dict[UUID, _SourceRef] = {}
            for cluster in grouped:
                owner = self._source_for_cluster(source_refs, cluster)
                if owner is not None and owner.id in mic_source_ids:
                    owning_mics[owner.id] = owner
            for owner in sorted(owning_mics.values(), key=lambda ref: ref.key):
                await decode_source(owner, f"mic:{owner.key}")

        total = max(1, len(grouped))
        for index, (cluster, cluster_turns) in enumerate(sorted(grouped.items())):
            source = self._source_for_cluster(source_refs, cluster)
            if source is None:
                logger.warning("no audio source for cluster %s", cluster)
                continue
            samples = await decode_source(source, cluster)
            if samples is None:
                continue

            window_batch = _voice_windows_detailed(
                cluster_turns,
                window_s=settings.voice_window_s,
                min_window_s=settings.voice_min_window_s,
                max_windows=settings.voice_max_windows,
                other_turns=[turn for turn in turn_data if turn.cluster != cluster],
                join_gap_s=settings.voice_join_gap_s,
            )
            windows = window_batch.windows
            if gate_db is not None and source.kind == SourceKind.MIC:
                others = [
                    decoded_samples
                    for source_id, decoded_samples in decoded.items()
                    if source_id != source.id and source_id in mic_source_ids
                ]
                if others:
                    kept_windows = _apply_crosstalk_gate(windows, samples, others, gate_db)
                    logger.info(
                        "voice crosstalk gate for cluster %s: kept %d of %d windows",
                        cluster,
                        len(kept_windows),
                        len(windows),
                    )
                    windows = kept_windows
            # Slice each window out of the decoded samples; a window running
            # past the decoded tail (or rounding to nothing) is dropped here
            # so ``windows`` stays aligned with the embedded utterances.
            utterances: list[np.ndarray] = []
            sliced_windows: list[_VoiceWindow] = []
            for window in windows:
                start_index = max(0, int(round(window.start_s * DEFAULT_SAMPLE_RATE)))
                end_index = min(samples.size, int(round(window.end_s * DEFAULT_SAMPLE_RATE)))
                # One sample of slack absorbs index rounding at the minimum.
                if end_index - start_index < max(
                    1,
                    int(round(settings.voice_min_window_s * DEFAULT_SAMPLE_RATE)) - 1,
                ):
                    continue
                utterances.append(samples[start_index:end_index].copy())
                if end_index < int(round(window.end_s * DEFAULT_SAMPLE_RATE)):
                    window = replace(window, end_s=end_index / DEFAULT_SAMPLE_RATE)
                sliced_windows.append(window)
            if not utterances:
                logger.info(
                    "no usable voice windows for cluster %s: turns=%d windows=%d",
                    cluster,
                    len(cluster_turns),
                    len(windows),
                )
                continue

            vectors = [
                np.asarray(vector, dtype=np.float32) for vector in await embedder.embed(utterances)
            ]
            if any(vector.size != dimension for vector in vectors):
                raise InvalidOperationError(
                    f"{model} returned vectors that do not match dimension {dimension}"
                )
            pooled = _pool_voice_windows(vectors, sliced_windows, window_s=settings.voice_window_s)
            window_entries = [
                {
                    "start_s": round(sliced_windows[index].start_s, 4),
                    "end_s": round(sliced_windows[index].end_s, 4),
                    "duration_s": round(sliced_windows[index].duration_s, 4),
                    "quality": round(
                        _voice_window_quality(sliced_windows[index], settings.voice_window_s),
                        4,
                    ),
                    "vector": pooled.unit_vectors[index].tolist(),
                }
                for index in pooled.kept_indices
            ]
            entries.append(
                {
                    "cluster": cluster,
                    "model": model,
                    "dim": dimension,
                    "quality": round(pooled.quality, 4),
                    "vector": pooled.vector.tolist(),
                    "window_stats": window_batch.stats,
                    "windows": window_entries,
                }
            )
            await report(
                0.05 + 0.9 * (index + 1) / total,
                f"embedded {cluster}",
            )

        entries.sort(key=lambda entry: str(entry["cluster"]))
        await self._write_analysis("voiceprints.json", entries, root=root, workspace_prefix=prefix)
        return entries
