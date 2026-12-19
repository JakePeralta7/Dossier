"""Active-speaker stage: score scopes, gated-union publish, fusion, backfill.

Stage collaborator of ``TrackService`` (app.services.tracks): the facade
owns construction and delegates here. The logger keeps the
``dossier.tracks`` name so log patch points keep hitting.
"""

from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from collections.abc import Awaitable, Callable, Iterable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np

from app.config import settings
from app.core.enums import SourceKind
from app.core.exceptions import (
    InvalidOperationError,
)
from app.core.protocols import (
    ActiveSpeakerDetector,
    FaceTrackData,
)
from app.core.redact import redact_paths
from app.media.audio import (
    DEFAULT_SAMPLE_RATE,
)
from app.media.crops import (
    ClusterChunk,
)
from app.models.episode import Episode
from app.models.source import Source
from app.repositories.episode import EpisodeRepository
from app.repositories.track import (
    FaceTrackRepository,
    SpeakerTurnRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.paths import (
    analysis_key,
)
from app.services.track_asd_math import (
    _ASD_PARTIAL_FILENAMES,
    _asd_payload,
    _asd_resume_fingerprint,
    _prepare_asd_frames,
    _program_frame_scores,
    _resolve_program_angle,
    _turn_asd_score,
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
from app.services.track_faces import _face_sampling
from app.services.track_faces_math import (
    _NormalisedDetection as _NormalisedDetection,
)
from app.services.track_reads import TrackReads
from app.services.track_refs import (
    ASD_FPS,
    ASD_TIME_EPSILON,
    _noop_progress,
    _SourceRef,
    _TrackRef,
)
from app.services.track_voice_math import (
    _voice_windows as _voice_windows,
)
from app.services.track_voice_math import (
    _window_dbfs as _window_dbfs,
)
from app.services.workcache import (
    pinned_source_paths,
)
from app.storage.base import ObjectStore, get_text
from app.storage.cache import WorkingSetCache

logger = logging.getLogger("dossier.tracks")

Progress = Callable[[float, str], Awaitable[None]]


class TrackAsd:
    """Active-speaker stage: score scopes, gated-union publish, fusion, backfill."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        store: ObjectStore,
        cache: WorkingSetCache,
        datasets_dir: Path,
        reads: TrackReads,
        workspace_ref: Callable[[Episode, Sequence[Source]], Awaitable[tuple[Path, str]]],
        make_asd_scorer: Callable[
            [dict[UUID, Callable[[Sequence[FaceTrackData]], Iterable[ClusterChunk]]]],
            ActiveSpeakerDetector,
        ],
        probe_async: Callable[..., Any],
        make_track_cluster_provider: Callable[..., Any],
        decode_audio_async: Callable[..., Any],
        write_analysis: Callable[..., Awaitable[None]],
    ) -> None:
        self._uow = uow
        self._store = store
        self._cache = cache
        self._datasets_dir = datasets_dir
        self._reads = reads
        self._workspace_ref = workspace_ref
        self._make_asd_scorer = make_asd_scorer
        self._probe_async = probe_async
        self._make_track_cluster_provider = make_track_cluster_provider
        self._decode_audio_async = decode_audio_async
        self._write_analysis = write_analysis

    async def _record_asd_failure(
        self,
        episode_id: UUID,
        *,
        episode: Episode,
        sources: Sequence[Source],
        error_type: str,
        message: str,
    ) -> None:
        """Best-effort error payload plus stale-score clearing after an ASD failure.

        Neither cleanup may replace the original ``asd_error``: both are logged
        and swallowed. The turns are cleared in one transaction so a partial
        failure cannot leave some turns showing an old score as current.
        """

        # Cleanup failures are logged with the redacted exception message
        # only, never exc_info: a traceback's frames carry workspace paths
        # into the worker log (the known paths are named so a path with
        # spaces is removed whole).
        root: Path | None = None
        try:
            # Refresh the caller's snapshots: a publish rollback (e.g. a
            # fuse failure inside detect_asd) expires ORM state, and
            # resolving the workspace from expired objects would fail
            # the write below outside a greenlet.
            await self._uow.session.refresh(episode)
            for source in sources:
                await self._uow.session.refresh(source)
            root, prefix = await self._workspace_ref(episode, sources)
            await self._write_analysis(
                "asd.json",
                {
                    "error": {"type": error_type, "message": message},
                    "scores": [],
                    "tracks": [],
                },
                root=root,
                workspace_prefix=prefix,
            )
        except Exception as exc:  # noqa: BLE001 - the original ASD error is the result
            logger.warning(
                "could not write the ASD error payload for episode %s: %s",
                episode_id,
                redact_paths(str(exc), root, self._datasets_dir, settings.asd_model_path),
            )
        try:
            async with self._uow.transaction():
                turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(episode_id)
                for turn in turns:
                    turn.asd_score = None
                    turn.face_track_id = None
        except Exception as exc:  # noqa: BLE001 - keep the original ASD error
            logger.warning(
                "could not clear stale ASD scores for episode %s: %s",
                episode_id,
                redact_paths(str(exc), root, self._datasets_dir, settings.asd_model_path),
            )
            try:
                # A driver-level failure can leave the session unusable; reset
                # it so a later step in this unit still has a chance.
                await self._uow.rollback_if_idle()
            except Exception as exc:  # noqa: BLE001 - cleanup never masks the ASD error
                logger.warning(
                    "could not reset the session after the ASD cleanup failure: %s",
                    redact_paths(str(exc), root, self._datasets_dir, settings.asd_model_path),
                )

    async def _load_asd_partial(
        self,
        workspace_prefix: str,
        fingerprint: str,
        tracks: Sequence[_TrackRef],
        *,
        partial_filename: str = "asd.partial.json",
    ) -> tuple[dict[UUID, dict[str, Any]], dict[UUID, float]]:
        """Completed per-track entries from an interrupted detect_asd run.

        Only entries stored under the same resume fingerprint count;
        anything else (missing, malformed, stale fingerprint) yields
        empty maps and the caller re-scores from scratch. Each entry
        is also cross-checked against its DB track (source match,
        origin inside the track interval, finite scores); mismatches
        are dropped so a stale or edited partial can never inject
        foreign frames into the final assembly. ``partial_filename``
        selects the scope's partial file (see ``_ASD_PARTIAL_FILENAMES``).
        """

        key = analysis_key(workspace_prefix, partial_filename)
        if await self._store.head(key) is None:
            return {}, {}
        try:
            payload = json.loads(await get_text(self._store, key))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            logger.warning("ignoring malformed ASD partial file: %s", exc)
            return {}, {}
        if not isinstance(payload, dict) or payload.get("fingerprint") != fingerprint:
            return {}, {}
        scores: dict[UUID, float] = {}
        raw_scores = payload.get("scores")
        if isinstance(raw_scores, list):
            for item in raw_scores:
                if not isinstance(item, dict):
                    continue
                try:
                    score_id = UUID(str(item["track_id"]))
                    value = float(item["score"])
                except KeyError, TypeError, ValueError:
                    continue
                if math.isfinite(value):
                    scores[score_id] = value
        by_id = {track.id: track for track in tracks}
        done: dict[UUID, dict[str, Any]] = {}
        raw_tracks = payload.get("tracks")
        if not isinstance(raw_tracks, list):
            return {}, {}
        for entry in raw_tracks:
            if not isinstance(entry, dict):
                continue
            raw_values = entry.get("frame_scores")
            start_raw = entry.get("start_s")
            if (
                not isinstance(raw_values, list)
                or isinstance(start_raw, bool)
                or not isinstance(start_raw, (int, float))
                or not math.isfinite(float(start_raw))
            ):
                continue
            try:
                track_id = UUID(str(entry["track_id"]))
                source_id = UUID(str(entry["source_id"]))
            except KeyError, TypeError, ValueError:
                continue
            track_ref = by_id.get(track_id)
            if track_ref is None or track_id in done:
                continue
            if source_id != track_ref.source_id or not (
                track_ref.start_s - ASD_TIME_EPSILON
                <= float(start_raw)
                <= track_ref.end_s + ASD_TIME_EPSILON
            ):
                logger.warning(
                    "dropping ASD partial entry for track %s: does not "
                    "match the DB track (source/interval)",
                    track_id,
                )
                continue
            values: list[float] = []
            valid = True
            for value in raw_values:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                ):
                    valid = False
                    break
                values.append(float(value))
            if not valid:
                continue
            end_raw = entry.get("end_s")
            end_s = (
                float(end_raw)
                if isinstance(end_raw, (int, float))
                and not isinstance(end_raw, bool)
                and math.isfinite(float(end_raw))
                else float(start_raw) + len(values) / ASD_FPS
            )
            done[track_id] = {
                "source_id": str(source_id),
                "track_id": str(track_id),
                "start_s": float(start_raw),
                "end_s": end_s,
                "fps": 25,
                "frame_scores": values,
            }
            scores.setdefault(track_id, float(np.mean(values)) if values else 0.0)
        return done, scores

    async def _score_asd_scope(
        self,
        *,
        episode_duration_s: float | None,
        root: Path,
        prefix: str,
        scoped_angles: list[_SourceRef],
        by_source: dict[UUID, list[_TrackRef]],
        ordered_ids: list[UUID],
        fingerprint: str,
        partial_filename: str,
        report: Progress,
    ) -> tuple[dict[UUID, dict[str, Any]], dict[UUID, float], dict[UUID, list[float]]]:
        """Score one ASD scope's tracks, resuming from its partial file.

        The per-angle chunk-streaming loop shared by every scope: angles
        are visited in key order, completed tracks resume from the scope
        partial under ``fingerprint``, and each finished track rewrites
        the partial before progress is reported, so a kill loses at most
        the track in flight.
        """

        # One crop provider per angle: the source frame rate is probed once and
        # reused for every track of that angle. All providers feed the single
        # scorer this call builds. The scored angles stay pinned in the
        # working-set cache while ffprobe/crops/decode read them.
        scored_angles = [source for source in scoped_angles if by_source.get(source.id)]
        frames_by_track: dict[UUID, list[float]] = {}
        scoped_tracks = [
            track for source in scoped_angles for track in by_source.get(source.id, [])
        ]
        # Incremental persistence: after each track, the completed entries
        # are rewritten to this scope's partial file under its resume
        # fingerprint (model + score-affecting config + scoped track set).
        # A timeout/cancel loses at most the track in flight; a re-run
        # under the same fingerprint skips completed tracks.
        done, done_scores = await self._load_asd_partial(
            prefix, fingerprint, scoped_tracks, partial_filename=partial_filename
        )

        async def write_partial() -> None:
            await self._write_analysis(
                partial_filename,
                {
                    "fingerprint": fingerprint,
                    "tracks": [done[tid] for tid in ordered_ids if tid in done],
                    "scores": [
                        {"track_id": str(tid), "score": done_scores[tid]}
                        for tid in ordered_ids
                        if tid in done_scores
                    ],
                },
                root=root,
                workspace_prefix=prefix,
            )

        async with pinned_source_paths(self._store, self._cache, scored_angles) as paths:
            providers: dict[
                UUID,
                Callable[[Sequence[FaceTrackData]], Iterable[ClusterChunk]],
            ] = {}
            # Tracked crops are opt-in (``asd_tracked_crops``, default off):
            # when enabled a stored detection may be used only within the
            # effective face-sampling interval of the target timestamp,
            # capped at 2.0 s by the provider regardless of that interval.
            sampling_every_s, _ = _face_sampling(episode_duration_s)
            for source in scored_angles:
                path = paths[source.id]
                info = await self._probe_async(path)
                source_fps = info.video.fps if info.video is not None else 0.0
                providers[source.id] = self._make_track_cluster_provider(
                    path,
                    fps=ASD_FPS,
                    source_fps=source_fps,
                    sampling_interval_s=sampling_every_s,
                    tracked_crops=settings.asd_tracked_crops,
                )
            scorer: ActiveSpeakerDetector | None = None
            total_tracks = max(1, len(ordered_ids))
            completed_count = 0

            for source in scoped_angles:
                source_tracks = by_source.get(source.id, [])
                if not source_tracks or not providers:
                    continue
                path = paths[source.id]
                # Resumed tracks keep their stored scores; pending tracks
                # are decoded below in overlap-connected clusters with
                # one capture per cluster (see the cluster chunk provider
                # in app/media/crops.py).
                pending: list[tuple[_TrackRef, FaceTrackData]] = []
                for track in source_tracks:
                    if track.id in done:
                        frames_by_track[track.id] = [
                            float(score) for score in done[track.id]["frame_scores"]
                        ]
                        completed_count += 1
                        await report(
                            0.1 + 0.8 * completed_count / total_tracks,
                            f"active-speaker track {completed_count}/{total_tracks} (resumed)",
                        )
                        continue
                    pending.append(
                        (
                            track,
                            FaceTrackData(
                                source_id=track.source_id,
                                start_s=track.start_s,
                                end_s=track.end_s,
                                cx=track.cx,
                                cy=track.cy,
                                w=track.w,
                                h=track.h,
                                quality=track.quality,
                                detections=track.detections,
                            ),
                        )
                    )
                if not pending:
                    continue
                if scorer is None:
                    scorer = self._make_asd_scorer(providers)
                # Decode the angle's audio once for its pending tracks: an
                # angle whose tracks all resumed needs no decode at all.
                samples = await self._decode_audio_async(path, sample_rate=DEFAULT_SAMPLE_RATE)
                pending_scores: dict[UUID, list[float]] = {track.id: [] for track, _data in pending}
                by_identity: dict[int, _TrackRef] = {id(data): track for track, data in pending}
                finished_ids: set[UUID] = set()

                async def finish_track(track: _TrackRef, frame_scores: list[float]) -> None:
                    nonlocal completed_count
                    frames_by_track[track.id] = frame_scores
                    done[track.id] = {
                        "source_id": str(track.source_id),
                        "track_id": str(track.id),
                        "start_s": float(track.start_s),
                        "end_s": float(track.start_s) + len(frame_scores) / ASD_FPS,
                        "fps": 25,
                        "frame_scores": frame_scores,
                    }
                    if frame_scores:
                        done_scores[track.id] = float(np.mean(frame_scores))
                    else:
                        logger.warning(
                            "active speaker backend returned no frame scores for track %s",
                            track.id,
                        )
                        done_scores[track.id] = 0.0
                    # Persist before reporting: a failure from here on
                    # loses at most the remaining in-flight tracks, never
                    # this one.
                    await write_partial()
                    completed_count += 1
                    await report(
                        0.1 + 0.8 * completed_count / total_tracks,
                        f"active-speaker track {completed_count}/{total_tracks}",
                    )

                def resolve_track(
                    data: FaceTrackData,
                    *,
                    _by_identity: dict[int, _TrackRef] = by_identity,
                    _pending: list[tuple[_TrackRef, FaceTrackData]] = pending,
                    _finished_ids: set[UUID] = finished_ids,
                ) -> _TrackRef | None:
                    ref = _by_identity.get(id(data))
                    if ref is not None:
                        return ref
                    # Fallback for providers that rebuild track objects:
                    # match on the full geometry of a pending track.
                    for candidate, candidate_data in _pending:
                        if candidate.id in _finished_ids:
                            continue
                        if (
                            candidate_data.source_id == data.source_id
                            and candidate_data.start_s == data.start_s
                            and candidate_data.end_s == data.end_s
                            and candidate_data.cx == data.cx
                            and candidate_data.cy == data.cy
                            and candidate_data.w == data.w
                            and candidate_data.h == data.h
                        ):
                            return candidate
                    return None

                # Stream the angle's pending tracks cluster by cluster
                # (30 s chunks at 25 fps): score each chunk as its crops
                # arrive and keep only the scores, so a full-length track
                # never materialises as one crop/feature array. Chunk
                # starts sit on the track grid, so concatenated frame i
                # belongs at track.start_s + i / ASD_FPS.
                for event in providers[source.id]([data for _track, data in pending]):
                    ref = resolve_track(event.track)
                    if ref is None:
                        logger.warning(
                            "ignoring ASD chunk for unknown track (source %s, start %s)",
                            event.track.source_id,
                            event.track.start_s,
                        )
                        continue
                    if event.crops is None:
                        if ref.id not in finished_ids:
                            finished_ids.add(ref.id)
                            await finish_track(ref, pending_scores[ref.id])
                        continue
                    chunk_data = FaceTrackData(
                        source_id=ref.source_id,
                        start_s=float(event.start_s),
                        end_s=float(event.start_s) + len(event.crops) / ASD_FPS,
                        cx=ref.cx,
                        cy=ref.cy,
                        w=ref.w,
                        h=ref.h,
                        quality=ref.quality,
                        detections=ref.detections,
                    )
                    chunk_scores = await scorer.frame_scores(
                        chunk_data, path, crops=event.crops, samples=samples
                    )
                    pending_scores[ref.id].extend(float(score) for score in chunk_scores)
                # The cluster provider finishes every pending track; this
                # only guards a provider that ends early.
                for track, _data in pending:
                    if track.id not in finished_ids and track.id not in done:
                        await finish_track(track, pending_scores[track.id])
        return done, done_scores, frames_by_track

    async def detect_asd(
        self,
        episode_id: UUID,
        progress: Progress | None = None,
        *,
        scope: str = "all",
    ) -> list[dict[str, Any]]:
        """Score face tracks and fuse ASD into speaker turns, by scope.

        ``scope`` selects the angle subset: ``"all"`` (the default, and the
        historical behavior) scores every angle, ``"program"`` only the
        program angle (``role == "program"``, else the first angle by key),
        and ``"others"`` every remaining angle. Each scope resumes from
        its own partial file under its own fingerprint (see
        ``_asd_resume_fingerprint``).

        A program or all run publishes its scope's entries as a gated
        union with any still-valid carried-over entries (see
        ``_publish_asd_union``) and fuses the program angle's frames into
        ``speaker_turn.asd_score``/``face_track_id`` through ``_fuse_asd``. An
        others run instead merges its entries into the existing
        ``asd.json`` the same way and neither fuses nor
        clears: fusion reads the program angle only, so the turns
        already carry the final values. A failed program run records
        the error payload and clears stale turn scores via
        ``_record_asd_failure`` before re-raising; an all
        run keeps the historical caller-recorded duty (its standalone task
        does not record), and an others failure leaves turns and the
        published scores untouched. The publish
        read-modify-write runs under the episode row lock
        (``EpisodeRepository.lock``), the transcribe-publication
        precedent, so a concurrent standalone run cannot lose a merge
        or have its write clobbered by a stale snapshot.
        """

        if scope not in ("program", "others", "all"):
            raise InvalidOperationError(
                f"unknown ASD scope {scope!r}; expected 'program', 'others' or 'all'"
            )
        report = progress or _noop_progress
        episode = await self._reads._episode(episode_id)
        sources = await self._reads._sources(episode.id)
        tracks = await self._uow.repo(FaceTrackRepository).list_for_episode(episode.id)
        root, prefix = await self._workspace_ref(episode, sources)
        angles = sorted(
            (_SourceRef.of(source) for source in sources if source.kind == SourceKind.ANGLE),
            key=lambda source: source.key,
        )
        track_refs = [_TrackRef.of(track) for track in tracks]
        episode_key = episode.id
        await self._uow.end_read_transaction()
        if not angles:
            if scope == "others":
                # Nothing to score or merge, and others never fuses or
                # rewrites the published payload on its own.
                await report(1.0, "no angle sources to score")
                return []
            async with self._uow.transaction():
                await self._uow.repo(EpisodeRepository).lock(episode_key)
                await self._write_analysis(
                    "asd.json",
                    {"scores": [], "tracks": []},
                    root=root,
                    workspace_prefix=prefix,
                )
                await self._fuse_asd(episode_key, program_id=None, tracks=[], frames={})
            for stale_partial in _ASD_PARTIAL_FILENAMES.values():
                with suppress(Exception):
                    await self._store.delete(analysis_key(prefix, stale_partial))
            await report(1.0, "no angle sources to score")
            return []

        by_source: dict[UUID, list[_TrackRef]] = defaultdict(list)
        for track in track_refs:
            by_source[track.source_id].append(track)
        program = _resolve_program_angle(angles)
        if scope == "program":
            scoped_angles = [program]
        elif scope == "others":
            scoped_angles = [source for source in angles if source.id != program.id]
        else:
            scoped_angles = angles
        scoped_ids = {source.id for source in scoped_angles}
        scoped_tracks = [track for track in track_refs if track.source_id in scoped_ids]
        ordered_ids = [
            track.id for source in scoped_angles for track in by_source.get(source.id, [])
        ]
        fingerprint = _asd_resume_fingerprint(
            scoped_tracks, duration_s=episode.duration_s, scope=scope
        )
        partial_filename = _ASD_PARTIAL_FILENAMES[scope]

        try:
            done, done_scores, frames_by_track = await self._score_asd_scope(
                episode_duration_s=episode.duration_s,
                root=root,
                prefix=prefix,
                scoped_angles=scoped_angles,
                by_source=by_source,
                ordered_ids=ordered_ids,
                fingerprint=fingerprint,
                partial_filename=partial_filename,
                report=report,
            )
            # Assembly: every scored track exactly once, in deterministic
            # angle/track order, whether its scores came from this run or
            # a resumed partial.
            frame_entries = [done[tid] for tid in ordered_ids if tid in done]
            entries = [
                {"track_id": str(tid), "score": done_scores[tid]}
                for tid in ordered_ids
                if tid in done
            ]
            if scope == "others":
                # Patch target: TrackAsd._publish_asd_union (stage class).
                await self._publish_asd_union(
                    episode_key,
                    root=root,
                    prefix=prefix,
                    angles=angles,
                    program_id=program.id,
                    track_refs=track_refs,
                    new_frame_entries=frame_entries,
                    new_scores={str(tid): done_scores[tid] for tid in ordered_ids if tid in done},
                    writer_scope="others",
                    writer_fingerprint=fingerprint,
                    duration_s=episode.duration_s,
                    partial_filename=partial_filename,
                )
            else:
                # Patch target: TrackAsd._publish_asd_union (stage class).
                await self._publish_asd_union(
                    episode_key,
                    root=root,
                    prefix=prefix,
                    angles=angles,
                    program_id=program.id,
                    track_refs=track_refs,
                    new_frame_entries=frame_entries,
                    new_scores={str(tid): done_scores[tid] for tid in ordered_ids if tid in done},
                    writer_scope=scope,
                    writer_fingerprint=fingerprint,
                    duration_s=episode.duration_s,
                    partial_filename=partial_filename,
                    fuse_frames=frames_by_track,
                    fuse_tracks=[track for track in track_refs if track.source_id == program.id],
                    fuse_origins={track.id: float(track.start_s) for track in track_refs},
                )
        except Exception as exc:
            if scope == "program":
                # The program pass owns fusion, so its failure owns the
                # stale-score clearing too (mirrors analyze's all-scope
                # recording); an others failure must leave the fused
                # turns and published program scores exactly as they are.
                detail = redact_paths(str(exc), settings.asd_model_path)
                await self._record_asd_failure(
                    episode_key,
                    episode=episode,
                    sources=sources,
                    error_type=type(exc).__name__,
                    message=detail,
                )
            raise
        await report(0.95 if frame_entries else 1.0, f"scored {len(entries)} tracks")
        return entries

    async def _read_gated_asd_entries(
        self,
        *,
        prefix: str,
        track_refs: list[_TrackRef],
        program_id: UUID,
        duration_s: float | None,
    ) -> tuple[
        dict[str, dict[str, Any]],
        dict[str, float],
        dict[str, Any] | None,
        dict[str, str],
    ]:
        """Validated carried-over entries and preserved error from asd.json.

        Caller must hold the episode lock. An existing entry is carried
        only when the payload fingerprint proves it was scored under
        the current generation for its scope (program entries under the
        program or all fingerprint, others entries under the others or
        all fingerprint) AND the entry cross-checks against its DB
        track (source match, origin inside the track interval, finite
        scores, no repeats) the way the resume-partial loader and the
        backfill validator check entries. Anything else is dropped
        with a warning, never silently trusted. Returns the validated
        frame entries and scores keyed by track id, the normalized
        preserved 'error' payload if the file carries one, and the
        expected per-scope fingerprints under current settings.
        Malformed or missing payloads yield empty maps.
        """

        key = analysis_key(prefix, "asd.json")
        program_refs = [track for track in track_refs if track.source_id == program_id]
        other_refs = [track for track in track_refs if track.source_id != program_id]
        expected = {
            "program": _asd_resume_fingerprint(
                program_refs, duration_s=duration_s, scope="program"
            ),
            "others": _asd_resume_fingerprint(other_refs, duration_s=duration_s, scope="others"),
            "all": _asd_resume_fingerprint(track_refs, duration_s=duration_s, scope="all"),
        }
        if await self._store.head(key) is None:
            return {}, {}, None, expected
        try:
            existing = json.loads(await get_text(self._store, key))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            logger.warning("ignoring malformed asd.json while publishing ASD: %s", exc)
            return {}, {}, None, expected
        if not isinstance(existing, dict):
            logger.warning("ignoring non-object asd.json while publishing ASD")
            return {}, {}, None, expected
        error: dict[str, Any] | None = None
        raw_error = existing.get("error")
        if raw_error is not None:
            if isinstance(raw_error, dict):
                error = {
                    "type": str(raw_error.get("type") or "Error"),
                    "message": str(raw_error.get("message") or ""),
                }
            else:
                error = {"type": "Error", "message": str(raw_error)}
        fingerprint = existing.get("fingerprint")
        if not isinstance(fingerprint, str):
            fingerprint = None
        trusted: set[str] = set()
        if fingerprint in (expected["program"], expected["all"]):
            trusted.add("program")
        if fingerprint in (expected["others"], expected["all"]):
            trusted.add("others")
        payload_scores: dict[str, float] = {}
        raw_scores = existing.get("scores")
        if isinstance(raw_scores, list):
            for item in raw_scores:
                if not isinstance(item, dict):
                    continue
                raw_score = item.get("score")
                if (
                    isinstance(item.get("track_id"), str)
                    and isinstance(raw_score, (int, float))
                    and not isinstance(raw_score, bool)
                    and math.isfinite(float(raw_score))
                ):
                    payload_scores[item["track_id"]] = float(raw_score)
        by_id = {track.id: track for track in track_refs}
        frame_by_id: dict[str, dict[str, Any]] = {}
        score_by_id: dict[str, float] = {}
        raw_tracks = existing.get("tracks")
        if isinstance(raw_tracks, list) and raw_tracks and not trusted:
            logger.warning(
                "dropping carried ASD entries: asd.json fingerprint does "
                "not match the current ASD generation"
            )
        if isinstance(raw_tracks, list):
            for raw in raw_tracks:
                if not isinstance(raw, dict):
                    continue
                raw_values = raw.get("frame_scores")
                start_raw = raw.get("start_s")
                if (
                    not isinstance(raw_values, list)
                    or isinstance(start_raw, bool)
                    or not isinstance(start_raw, (int, float))
                    or not math.isfinite(float(start_raw))
                ):
                    continue
                try:
                    track_id = UUID(str(raw["track_id"]))
                    source_id = UUID(str(raw["source_id"]))
                except KeyError, TypeError, ValueError:
                    continue
                track_ref = by_id.get(track_id)
                track_key = str(track_id)
                if track_ref is None or track_key in frame_by_id:
                    continue
                if source_id != track_ref.source_id or not (
                    track_ref.start_s - ASD_TIME_EPSILON
                    <= float(start_raw)
                    <= track_ref.end_s + ASD_TIME_EPSILON
                ):
                    logger.warning(
                        "dropping carried ASD entry for track %s: does not "
                        "match the DB track (source/interval)",
                        track_id,
                    )
                    continue
                values: list[float] = []
                valid = True
                for value in raw_values:
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(float(value))
                    ):
                        valid = False
                        break
                    values.append(float(value))
                if not valid:
                    continue
                scope_name = "program" if track_ref.source_id == program_id else "others"
                if scope_name not in trusted:
                    continue
                end_raw = raw.get("end_s")
                end_s = (
                    float(end_raw)
                    if isinstance(end_raw, (int, float))
                    and not isinstance(end_raw, bool)
                    and math.isfinite(float(end_raw))
                    else float(start_raw) + len(values) / ASD_FPS
                )
                frame_by_id[track_key] = {
                    "source_id": str(source_id),
                    "track_id": track_key,
                    "start_s": float(start_raw),
                    "end_s": end_s,
                    "fps": 25,
                    "frame_scores": values,
                }
                if track_key in payload_scores:
                    score_by_id[track_key] = payload_scores[track_key]
                else:
                    score_by_id[track_key] = float(np.mean(values)) if values else 0.0
        return frame_by_id, score_by_id, error, expected

    async def _publish_asd_union(
        self,
        episode_id: UUID,
        *,
        root: Path,
        prefix: str,
        angles: list[_SourceRef],
        program_id: UUID,
        track_refs: list[_TrackRef],
        new_frame_entries: list[dict[str, Any]],
        new_scores: dict[str, float],
        writer_scope: str,
        writer_fingerprint: str,
        duration_s: float | None,
        partial_filename: str,
        fuse_frames: dict[UUID, list[float]] | None = None,
        fuse_tracks: list[_TrackRef] | None = None,
        fuse_origins: dict[UUID, float] | None = None,
    ) -> None:
        """Publish asd.json as a gated union under the episode lock.

        The existing payload is read inside the lock (never snapshotted
        before scoring), still-valid carried-over entries are
        preserved, and this run's entries overlay them by track id, so
        standalone scopes compose in either order without losing
        completed work. The published fingerprint claims only a
        generation the entries actually satisfy: the writer scope's
        fingerprint for single-scope entry sets, the all-scope
        fingerprint when both halves are present and validated, and
        the all writer's own fingerprint (today's behavior). An
        others publish preserves a carried 'error' signal (normalized)
        alongside its entries - it cannot cure a program failure - so
        backfill keeps failing loudly until a successful program/all
        publish supersedes the error. Fusion (program/all writers
        only) runs in the same transaction after the write; the scope
        partial is deleted only after that transaction commits, so a
        fuse or commit failure leaves the partial intact for resume.
        """

        by_source: dict[UUID, list[_TrackRef]] = defaultdict(list)
        for track in track_refs:
            by_source[track.source_id].append(track)
        ordered_ids = [track.id for source in angles for track in by_source.get(source.id, [])]
        async with self._uow.transaction():
            await self._uow.repo(EpisodeRepository).lock(episode_id)
            (
                carried_frame,
                carried_scores,
                preserved_error,
                expected,
            ) = await self._read_gated_asd_entries(
                prefix=prefix,
                track_refs=track_refs,
                program_id=program_id,
                duration_s=duration_s,
            )
            if writer_scope != "others":
                preserved_error = None
            frame_by_id = dict(carried_frame)
            for entry in new_frame_entries:
                if isinstance(entry.get("track_id"), str):
                    frame_by_id[entry["track_id"]] = entry
            score_by_id = dict(carried_scores)
            score_by_id.update(new_scores)
            frame_entries: list[dict[str, Any]] = []
            entries: list[dict[str, Any]] = []
            for track_id in ordered_ids:
                track_key = str(track_id)
                merged_entry = frame_by_id.get(track_key)
                if merged_entry is None:
                    continue
                frame_entries.append(merged_entry)
                entries.append({"track_id": track_key, "score": score_by_id.get(track_key, 0.0)})
            has_program = any(entry.get("source_id") == str(program_id) for entry in frame_entries)
            has_others = any(entry.get("source_id") != str(program_id) for entry in frame_entries)
            if writer_scope == "all":
                fingerprint = writer_fingerprint
            elif has_program and has_others:
                fingerprint = expected["all"]
            elif has_program:
                fingerprint = expected["program"]
            elif has_others:
                fingerprint = expected["others"]
            else:
                fingerprint = writer_fingerprint
            payload = _asd_payload(str(angles[0].id), fingerprint, frame_entries, entries)
            if preserved_error is not None:
                payload = {"error": preserved_error, **payload}
            await self._write_analysis("asd.json", payload, root=root, workspace_prefix=prefix)
            if fuse_frames is not None:
                await self._fuse_asd(
                    episode_id,
                    program_id=program_id,
                    tracks=fuse_tracks or [],
                    frames=fuse_frames,
                    origins=fuse_origins,
                )
        with suppress(Exception):
            await self._store.delete(analysis_key(prefix, partial_filename))

    async def _fuse_asd(
        self,
        episode_id: UUID,
        *,
        program_id: UUID | None,
        tracks: Sequence[_TrackRef],
        frames: dict[UUID, list[float]],
        origins: dict[UUID, float] | None = None,
    ) -> int:
        """Write ``speaker_turn.asd_score`` and ``face_track_id`` in one transaction.

        Only the program angle's tracks and frame scores are considered; a
        turn with no overlapping track (or no frame inside it) gets ``None``
        for both. The turns are loaded inside the write transaction, not before
        it. Returns the number of turns linked to a face track.

        This is the single fusion path for :meth:`detect_asd` and
        :meth:`backfill_asd_face_tracks`: per-track scores are smoothed,
        competed and aggregated exactly as configured in the ``asd_*``
        settings (defaults reproduce the historical max-in-turn fusion).
        The stored ``asd.json`` frame scores stay raw, so a backfill
        re-applies the current settings exactly once.
        """

        prepared = _prepare_asd_frames(
            frames,
            tracks,
            smoothing_frames=settings.asd_smoothing_frames,
            competition=settings.asd_competition,
            origins=origins,
        )
        aggregation = settings.asd_aggregation
        linked = 0
        async with self._uow.transaction():
            turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(episode_id)
            for turn in turns:
                score, track_id = _turn_asd_score(
                    turn,
                    program_id,
                    tracks,
                    prepared,
                    aggregation=aggregation,
                    origins=origins,
                )
                turn.asd_score = score
                turn.face_track_id = track_id
                if track_id is not None:
                    linked += 1
        return linked

    async def backfill_asd_face_tracks(self, episode_id: UUID) -> int:
        """Re-link turns from ``analysis/asd.json`` without running inference.

        The stored per-frame scores are fused exactly like :meth:`detect_asd`,
        using the program angle's tracks from the database. No ASD scorer is
        constructed, so a changed turn set can be re-linked on CPU. Returns the
        number of turns linked to a face track.
        """

        episode = await self._reads._episode(episode_id)
        sources = await self._reads._sources(episode.id)
        angles = sorted(
            (source for source in sources if source.kind == SourceKind.ANGLE),
            key=lambda source: source.key,
        )
        if not angles:
            raise InvalidOperationError("the episode has no angle sources to backfill")
        program = next((source for source in angles if source.role == "program"), angles[0])
        root, prefix = await self._workspace_ref(episode, sources)
        tracks = await self._uow.repo(FaceTrackRepository).list_for_episode(episode.id)
        program_tracks = [_TrackRef.of(track) for track in tracks if track.source_id == program.id]
        episode_key = episode.id
        await self._uow.end_read_transaction()

        key = analysis_key(prefix, "asd.json")
        if await self._store.head(key) is None:
            raise InvalidOperationError("analysis/asd.json is missing; run detect_asd first")
        text = await get_text(self._store, key)
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise InvalidOperationError(
                "analysis/asd.json is not valid JSON; run detect_asd first"
            ) from exc
        frames, origins = _program_frame_scores(
            payload, program_id=program.id, tracks=program_tracks
        )
        return await self._fuse_asd(
            episode_key,
            program_id=program.id,
            tracks=program_tracks,
            frames=frames,
            origins=origins,
        )
