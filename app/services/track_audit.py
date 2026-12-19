"""Speaker-audit stage: mic-truth intervals (cached), expected-vs-detected rows.

Stage collaborator of ``TrackService`` (app.services.tracks): the facade
owns construction and delegates here. The logger keeps the
``dossier.tracks`` name so log patch points keep hitting.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any, cast
from uuid import UUID

import anyio

from app.config import settings
from app.core.enums import SourceKind
from app.core.exceptions import (
    InvalidOperationError,
)
from app.media.vad import speech_intervals
from app.models.episode import Episode
from app.models.source import Source
from app.models.speaker_audit import EpisodeSpeakerAudit
from app.repositories.person import MicRepository, PersonRepository
from app.repositories.track import (
    EpisodeSpeakerAuditRepository,
    PersonMatchRepository,
    SpeakerTurnRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import PageResult
from app.services.paths import (
    analysis_key,
    audio_cache_key,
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
from app.services.track_audio import TrackAudio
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
from app.services.workcache import (
    pinned_source_path,
)
from app.storage.base import ObjectStore, get_text
from app.storage.cache import WorkingSetCache

logger = logging.getLogger("dossier.tracks")

# Speech seconds at or above which the speaker audit counts a person as
# detected; below it a speaker is low-activity (or lost when expected
# speech is above the floor and nothing was detected).
AUDIT_MIN_DETECTED_SPEECH_S = 10.0
# Bump when speech_intervals semantics change: part of the mic-truth
# cache fingerprint, so stale intervals can never be read back.
MIC_TRUTH_CACHE_VERSION = 1


def _vad_fingerprint() -> dict[str, Any]:
    """Everything settings-side that can change speech_intervals output."""

    model_path = settings.vad_model_path
    model_sha256: str | None = None
    if model_path is not None:
        try:
            if model_path.is_file() and model_path.stat().st_size <= 64 * 1024 * 1024:
                model_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
        except OSError:
            model_sha256 = None
    return {
        "version": MIC_TRUTH_CACHE_VERSION,
        "backend": settings.vad_backend,
        "model_path": str(model_path) if model_path is not None else None,
        "model_sha256": model_sha256,
        "fixed_db": settings.vad_energy_fixed_db,
        "margin_db": settings.vad_energy_margin_db,
    }


def _mic_truth_fingerprint(identity: str, vad_fingerprint: dict[str, Any]) -> str:
    """Cache key for one mic source: content identity plus VAD config."""

    payload = json.dumps({"identity": identity, "vad": vad_fingerprint}, sort_keys=True).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


def _audit_reason(
    expected_s: float,
    detected_s: float,
    *,
    min_detected_speech_s: float | None = None,
) -> tuple[bool, str]:
    """(detected, reason) for one audit row's expected/detected speech."""
    floor = AUDIT_MIN_DETECTED_SPEECH_S if min_detected_speech_s is None else min_detected_speech_s
    if detected_s >= floor:
        return True, "ok"
    if detected_s > 0.0:
        return False, "low_activity"
    if expected_s >= floor:
        return False, "lost"
    return False, "no_speech"


def _union_speech_s(intervals: Sequence[tuple[float, float]]) -> float:
    """Total length of the union of [start, end] intervals."""

    total = 0.0
    cursor_end: float | None = None
    for start_s, end_s in sorted(intervals):
        if end_s <= start_s:
            continue
        if cursor_end is None or start_s > cursor_end:
            total += end_s - start_s
            cursor_end = end_s
        elif end_s > cursor_end:
            total += end_s - cursor_end
            cursor_end = end_s
    return total


class TrackAudit:
    """Speaker-audit stage: mic-truth intervals (cached), expected-vs-detected rows."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        store: ObjectStore,
        cache: WorkingSetCache,
        reads: TrackReads,
        audio: TrackAudio,
        workspace_ref: Callable[[Episode, Sequence[Source]], Awaitable[tuple[Path, str]]],
        decode_audio: Callable[..., Any],
        audit_min_detected_speech_s: Callable[[], float],
    ) -> None:
        self._uow = uow
        self._store = store
        self._cache = cache
        self._reads = reads
        self._audio = audio
        self._workspace_ref = workspace_ref
        self._decode_audio = decode_audio
        self._audit_min_detected_speech_s = audit_min_detected_speech_s

    async def audit_episode_speakers(
        self,
        episode_id: UUID,
        *,
        mic_truth: dict[str, list[tuple[float, float]]] | None = None,
    ) -> list[EpisodeSpeakerAudit]:
        """Recompute expected-vs-detected speech rows for the show roster.

        Expected speech is independent mic truth: per-mic VAD recomputed
        from mic source audio with the same speech_intervals helper the
        per-mic diarization uses (or intervals passed in by diarize, which
        computed them this run and avoids a second decode). A person's
        expected intervals come from mic sources linked by Mic rows
        (track_title equals the mic source key) or by a confirmed
        mic:<key> match. Detected speech is the union of materialised
        turn time in clusters confirmed-matched to the person;
        unconfirmed matches never attribute detected speech. Because
        expected does not derive from materialised turns, lost (expected
        at or above the floor, nothing detected) genuinely fires when a
        diarizer or a missing match drops a speaker. Bleed note: per-mic
        VAD on lav sources is an upper bound on solo speech, not solo
        speech itself.

        Cost: without passed-in intervals this decodes every mic source
        of the episode once (the diarize mic branch already pays this;
        confirmation-time recomputes pay it again). Episodes without mic
        sources skip audio entirely.
        """

        episode = await self._reads._episode(episode_id)
        sources = await self._reads._sources(episode.id)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(episode.id)
        matches = await self._uow.repo(PersonMatchRepository).list_for_episode(episode.id)
        persons = await self._uow.repo(PersonRepository).list_by_show(episode.show_id)
        mic_rows = await self._uow.repo(MicRepository).list_for_show(episode.show_id)
        cluster_person: dict[str, UUID] = {
            match.cluster: match.person_id
            for match in matches
            if match.confirmed and match.person_id is not None
        }
        mic_keys_by_person: dict[UUID, set[str]] = defaultdict(set)
        for mic_row in mic_rows:
            mic_keys_by_person[mic_row.person_id].add(mic_row.track_title)
        for cluster, matched_person in cluster_person.items():
            if cluster.startswith("mic:"):
                mic_keys_by_person[matched_person].add(cluster.removeprefix("mic:"))
        detected_map: dict[UUID, list[tuple[float, float]]] = defaultdict(list)
        for turn in turns:
            person_id = cluster_person.get(turn.cluster)
            if person_id is None:
                continue
            detected_map[person_id].append(
                (float(cast(Any, turn.start_s)), float(cast(Any, turn.end_s)))
            )
        # Snapshot ids before any read-transaction end expires ORM state.
        episode_id_value = episode.id
        person_ids = [person.id for person in persons]
        if mic_truth is None:
            await self._uow.end_read_transaction()
            mic_truth = await self._mic_truth_intervals(episode, sources)
        else:
            # Intervals computed by the caller (diarize) this run: cache
            # them for confirmation-time audits. Best-effort only — the
            # intervals are already truthful, caching must not fail here.
            await self._store_mic_truth_cache(episode, sources, mic_truth)
        rows: list[EpisodeSpeakerAudit] = []
        for person_id in person_ids:
            expected_intervals = [
                interval
                for key in mic_keys_by_person.get(person_id, ())
                for interval in mic_truth.get(key, ())
            ]
            expected_s = _union_speech_s(expected_intervals)
            detected_s = _union_speech_s(detected_map.get(person_id, []))
            detected_flag, reason = _audit_reason(
                expected_s,
                detected_s,
                min_detected_speech_s=self._audit_min_detected_speech_s(),
            )
            rows.append(
                EpisodeSpeakerAudit(
                    episode_id=episode_id_value,
                    person_id=person_id,
                    expected_speech_s=expected_s,
                    detected_speech_s=detected_s,
                    detected=detected_flag,
                    reason=reason,
                )
            )
        repository = self._uow.repo(EpisodeSpeakerAuditRepository)
        async with self._uow.transaction():
            await repository.delete_for_episode(episode_id_value)
            for row in rows:
                await repository.add(row)
        return rows

    def _mic_truth_cache_key(self, prefix: str, source_id: UUID) -> str:
        return analysis_key(prefix, f"audio/{source_id}.mictruth.json")

    async def _mic_identity(
        self,
        prefix: str,
        source: _SourceRef,
        digest_sources: Sequence[_SourceRef],
    ) -> str | None:
        """Content identity for one mic source, for cache keying.

        Prefers the extracted-FLAC bucket pair (sidecar SHA-256 plus the
        object HEAD etag/size); falls back to the master file row digest
        (the same digest the pinned-source machinery verifies) plus one
        HEAD etag/size probe of the master object. The identity is
        best-effort content evidence, not a proof: a re-PUT that
        preserves digest, etag and size would not change it. Returns
        None when no trustworthy identity exists: callers then compute
        intervals uncached rather than risk serving stale ones.
        """

        sidecar = await self._audio._flac_sidecar_if_bucket_valid(prefix, source.id)
        if sidecar is not None and sidecar.get("sha256"):
            head = await self._store.head(audio_cache_key(prefix, source.id))
            etag = head.etag if head is not None else None
            size = head.size_bytes if head is not None else sidecar.get("size_bytes")
            return f"flac:{sidecar['sha256']}:{etag}:{size}"
        digests: dict[str, str] = {}
        for ref in digest_sources:
            digest = str(getattr(ref, "sha256", "") or "")
            if digest and ref.path not in digests:
                digests[ref.path] = digest
        master_digest = digests.get(source.path)
        if master_digest:
            # One HEAD probe folds the object's current etag/size into the
            # fallback identity, so a re-PUT of the master changes it too.
            # Best-effort: an unreachable object degrades to digest+path.
            try:
                head = await self._store.head(source.path)
            except Exception:  # noqa: BLE001 - probe is best-effort
                head = None
            etag = head.etag if head is not None else ""
            size = head.size_bytes if head is not None else ""
            return f"master:{master_digest}:{source.path}:{etag}:{size}"
        return None

    async def _read_mic_truth_cache(
        self, prefix: str, source_id: UUID, fingerprint: str
    ) -> list[tuple[float, float]] | None:
        """Cached intervals when the fingerprint matches exactly, else None.

        A missing or corrupt cache object is a miss, never an error:
        the caller recomputes from audio.
        """

        try:
            payload = json.loads(
                await get_text(self._store, self._mic_truth_cache_key(prefix, source_id))
            )
            if not isinstance(payload, dict) or payload.get("fingerprint") != fingerprint:
                return None
            raw = payload.get("intervals")
            if not isinstance(raw, list):
                return None
            intervals: list[tuple[float, float]] = []
            for item in raw:
                if not isinstance(item, list) or len(item) != 2:
                    return None
                start_s = float(item[0])
                end_s = float(item[1])
                if not (math.isfinite(start_s) and math.isfinite(end_s)):
                    return None
                if end_s < start_s:
                    return None
                intervals.append((start_s, end_s))
        except Exception:
            # Corrupt cache entry (bad JSON, non-numeric or non-finite
            # bounds): a miss the caller recomputes, never a wedge.
            return None
        return intervals

    async def _write_mic_truth_cache(
        self,
        prefix: str,
        source_id: UUID,
        fingerprint: str,
        intervals: Sequence[tuple[float, float]],
    ) -> None:
        body = (
            json.dumps(
                {
                    "fingerprint": fingerprint,
                    "intervals": [[s, e] for s, e in intervals],
                },
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")
        await self._store.put_stream(
            self._mic_truth_cache_key(prefix, source_id),
            io.BytesIO(body),
            size_hint=len(body),
        )

    async def _store_mic_truth_cache(
        self,
        episode: Episode,
        sources: Sequence[Source],
        mic_truth: dict[str, list[tuple[float, float]]],
    ) -> None:
        """Best-effort caching of caller-computed mic intervals."""

        try:
            _root, prefix = await self._workspace_ref(episode, sources)
            vad_fingerprint = await anyio.to_thread.run_sync(_vad_fingerprint)
            source_refs = [_SourceRef.of(source) for source in sources]
            for source in source_refs:
                if source.kind != SourceKind.MIC or source.key not in mic_truth:
                    continue
                identity = await self._mic_identity(prefix, source, source_refs)
                if identity is None:
                    continue
                await self._write_mic_truth_cache(
                    prefix,
                    source.id,
                    _mic_truth_fingerprint(identity, vad_fingerprint),
                    mic_truth[source.key],
                )
        except Exception:
            logger.warning(
                "speaker audit: cannot cache mic truth for episode %s",
                episode.id,
                exc_info=True,
            )

    async def _compute_mic_intervals(
        self,
        root: Path,
        prefix: str,
        source: _SourceRef,
        source_refs: Sequence[_SourceRef],
    ) -> list[tuple[float, float]]:
        """Decode one mic source and run the shared VAD helper over it."""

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
                samples = await anyio.to_thread.run_sync(
                    partial(self._decode_audio, stream_index=stream_index), path
                )
            return [(float(start_s), float(end_s)) for start_s, end_s in speech_intervals(samples)]
        except Exception as exc:
            raise InvalidOperationError(
                f"speaker audit: mic truth failed for mic {source.key}: {exc}"
            ) from exc

    async def _mic_truth_intervals(
        self, episode: Episode, sources: Sequence[Source]
    ) -> dict[str, list[tuple[float, float]]]:
        """Per-mic VAD intervals keyed by mic source key (audit mic truth).

        Reuses the per-mic diarization path (audio caches, pinned source,
        decode, speech_intervals). Intervals are cached in the bucket per
        mic source, keyed by a fingerprint of source content identity
        plus the full VAD configuration, so a warm audit is arithmetic
        only and a stale entry is rejected by fingerprint mismatch
        (identity is best-effort content evidence; see _mic_identity).
        Any mic
        failure raises: callers must never write audit rows from partial
        truth (a failed mic reads as expected=0 and would disguise a
        genuinely lost speaker as no_speech).
        """

        source_refs = [_SourceRef.of(source) for source in sources]
        mics = [ref for ref in source_refs if ref.kind == SourceKind.MIC]
        if not mics:
            return {}
        root, prefix = await self._workspace_ref(episode, sources)
        vad_fingerprint = await anyio.to_thread.run_sync(_vad_fingerprint)
        truth: dict[str, list[tuple[float, float]]] = {}
        pending: list[tuple[_SourceRef, str | None]] = []
        for source in mics:
            identity = await self._mic_identity(prefix, source, source_refs)
            cached = None
            if identity is not None:
                cached = await self._read_mic_truth_cache(
                    prefix,
                    source.id,
                    _mic_truth_fingerprint(identity, vad_fingerprint),
                )
            if cached is not None:
                truth[source.key] = cached
            else:
                pending.append((source, identity))
        if pending:
            await self._audio._ensure_audio_caches(
                root,
                [source for source, _identity in pending],
                workspace_prefix=prefix,
                digest_sources=source_refs,
            )
            for source, identity in pending:
                intervals = await self._compute_mic_intervals(root, prefix, source, source_refs)
                truth[source.key] = intervals
                store_identity = identity
                if store_identity is None:
                    store_identity = await self._mic_identity(prefix, source, source_refs)
                if store_identity is not None:
                    try:
                        await self._write_mic_truth_cache(
                            prefix,
                            source.id,
                            _mic_truth_fingerprint(store_identity, vad_fingerprint),
                            intervals,
                        )
                    except Exception:
                        logger.warning(
                            "speaker audit: cannot cache mic truth for %s",
                            source.key,
                            exc_info=True,
                        )
        return truth

    async def list_speaker_audit(
        self, episode_id: UUID, *, limit: int = 100, offset: int = 0
    ) -> PageResult[dict[str, Any]]:
        """Stored audit rows for one episode, person name attached."""

        episode = await self._reads._episode(episode_id)
        detailed = await self._uow.repo(EpisodeSpeakerAuditRepository).list_for_episode_detailed(
            episode.id
        )
        items = [
            {
                "person_id": row.person_id,
                "person_name": name,
                "expected_speech_s": float(cast(Any, row.expected_speech_s)),
                "detected_speech_s": float(cast(Any, row.detected_speech_s)),
                "detected": bool(row.detected),
                "reason": row.reason,
            }
            for row, name in detailed[offset : offset + limit]
        ]
        return PageResult(items=items, total=len(detailed))
