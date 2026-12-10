"""Transcribe one episode's program audio into a transcript and captions.

The ``transcribe`` queue task calls :meth:`TranscribeService.transcribe`. It
resolves the same program/audio source the rough-cut build uses, extracts a
mono 16 kHz WAV with ffmpeg into the episode workspace, runs a local ASR
backend, and publishes ``analysis/transcript.json`` plus
``analysis/captions.srt`` so the ``filmcraft_build`` finish pass can import
real captions. There is no cloud call, no new table and no UI.

Concurrency is handled at the publish boundary with the established
per-episode row lock. The read phase snapshots the outputs that were there
when the run started; the long extraction and transcription run with no
database transaction open; the publish phase takes
:meth:`~app.repositories.episode.EpisodeRepository.lock` again, fails cleanly
with a conflict when another run published meanwhile, and otherwise swaps
both files in with ``os.replace``. A failure or cancellation therefore leaves
the previous outputs untouched and no temporary audio behind.

On the object store (``storage_backend_datasets=s3``) the pair is published as
generations instead: ``analysis/transcript/gen-<n>.json`` and
``analysis/captions/gen-<n>.srt`` from unique staging objects, copied to their
generation keys inside the episode-lock transaction, which then flips
``transcript_generation`` and both digests on the episode row. The snapshot
conflict check becomes a generation comparison under that lock; rollback is
simply not flipping (the previous generation stays readable), and a loser
never copies to a generation key. Local mode keeps the fixed paths and pair
swap and never writes the pointer columns (they stay ``0``/``""``).

Speaker labels come only from diarization turns by time overlap. The
transcript carries the turn's cluster name, never a person identity and never
any biometric data. Messages that leave the service (job rows, logs) carry
counts and backend names only, never a host path or transcript text.
"""

from __future__ import annotations

import io
import json
import logging
import tempfile
from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, cast
from uuid import UUID, uuid4

import anyio

from app.annotate.srt import Cue, build_cues, clean_text, format_srt
from app.asr.base import (
    AsrArtifacts,
    Transcriber,
    Transcript,
    TranscriptSegment,
    create_transcriber,
)
from app.config import settings
from app.core.exceptions import ConflictError, InvalidMediaError, InvalidOperationError
from app.core.redact import redact_paths
from app.media.audio import DEFAULT_SAMPLE_RATE, extract_wav
from app.media.probe import MediaError, probe_async
from app.media.storage import sha256_file_async
from app.models.episode import Episode
from app.repositories.episode import EpisodeRepository, SourceRepository
from app.repositories.show import ShowRepository
from app.repositories.track import SpeakerTurnRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.exporting import fsync_directory, fsync_file
from app.services.paths import (
    analysis_dir,
    captions_key,
    require_workspace,
    resolve_workspace_prefix,
    scratch_workspace_path,
    transcript_key,
)
from app.services.selection import select_audio_source, select_microphones, select_program
from app.services.workcache import pinned_source_path, working_set_cache
from app.storage import datasets_store_or_none
from app.storage.base import ObjectStore
from app.storage.cache import WorkingSetCache

Progress = Callable[[float, str], Awaitable[None]]

logger = logging.getLogger("dossier.transcribe")

TRANSCRIPT_VERSION = 1
TRANSCRIPT_FILENAME = "transcript.json"
CAPTIONS_FILENAME = "captions.srt"
_COVERAGE = 0.5


@dataclass(frozen=True, slots=True)
class TranscribeOutcome:
    """What the queue task reports: counts and names only, never text or paths."""

    language: str | None
    segment_count: int
    srt_cue_count: int
    backend: str
    duration_s: float


@dataclass(frozen=True, slots=True)
class _SourceRef:
    """A plain copy of a source row kept after the read phase."""

    id: UUID
    kind: str
    key: str
    path: str
    root: str
    role: str
    stream_index: int | None
    sha256: str = ""

    @classmethod
    def of(cls, source: Any) -> _SourceRef:
        return cls(
            id=source.id,
            kind=source.kind,
            key=source.key,
            path=source.path,
            root=source.root,
            role=source.role,
            stream_index=source.stream_index,
            sha256=str(getattr(source, "sha256", "") or ""),
        )


@dataclass(frozen=True, slots=True)
class _TurnRef:
    cluster: str
    start_s: float
    end_s: float


@dataclass(frozen=True, slots=True)
class _LabelledSegment:
    start_s: float
    end_s: float
    text: str
    speaker: str | None = None


# (backend, artifacts, device) -> a loaded transcriber. Loading is blocking and
# expensive, so the service always calls the factory on a worker thread.
TranscriberFactory = Callable[[str, AsrArtifacts, str], Transcriber]


def _default_factory(backend: str, artifacts: AsrArtifacts, device: str) -> Transcriber:
    return create_transcriber(backend, artifacts, device=device)


def resolve_language(show_language: str, configured: str | None) -> str | None:
    """The language handed to the backend for one episode.

    A Hebrew show always transcribes as Hebrew. Every other show uses the
    configured ``asr_language``, or ``None`` (auto-detect) when it is unset.
    """

    language = show_language.strip().lower().replace("_", "-")
    if language in {"he", "iw", "heb"} or language.startswith("he-"):
        return "he"
    return configured


def resolve_whisper_path(show_language: str) -> Path:
    """The faster-whisper snapshot for a show: the Hebrew fine-tune or the default."""

    if resolve_language(show_language, None) == "he":
        return Path(settings.asr_hebrew_model_path)
    return Path(settings.asr_model_path)


def speaker_for(segment: TranscriptSegment, turns: Sequence[_TurnRef]) -> str | None:
    """The cluster of the turn that covers ``segment``, or ``None``.

    The winning turn is the one with the longest overlap; ties go to the
    earliest turn, then to the lexicographically first cluster name. A turn
    only labels a segment when it covers at least half of it (a zero-length
    segment uses its midpoint), so a stray overlap in a pause does not
    attribute speech to the wrong speaker.
    """

    best: tuple[float, float, str] | None = None
    for turn in turns:
        if turn.end_s < turn.start_s:
            continue
        if segment.end_s > segment.start_s:
            overlap = min(segment.end_s, turn.end_s) - max(segment.start_s, turn.start_s)
            covers = overlap >= _COVERAGE * (segment.end_s - segment.start_s)
        else:
            midpoint = segment.start_s
            overlap = 1.0 if turn.start_s <= midpoint <= turn.end_s else 0.0
            covers = overlap > 0.0
        if not covers:
            continue
        candidate = (overlap, turn.start_s, turn.cluster)
        if best is None or _ranks_before(candidate, best):
            best = candidate
    return best[2] if best is not None else None


def _ranks_before(candidate: tuple[float, float, str], best: tuple[float, float, str]) -> bool:
    """More overlap wins, then the earlier turn, then the first cluster name."""

    if candidate[0] != best[0]:
        return candidate[0] > best[0]
    if candidate[1] != best[1]:
        return candidate[1] < best[1]
    return candidate[2] < best[2]


class TranscribeService(BaseService):
    """Produce ``analysis/transcript.json`` and ``analysis/captions.srt`` for one episode."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        datasets_dir: Path | None = None,
        transcriber_factory: TranscriberFactory | None = None,
        store: ObjectStore | None = None,
        cache: WorkingSetCache | None = None,
    ) -> None:
        super().__init__(uow)
        self._datasets_dir = Path(settings.datasets_dir if datasets_dir is None else datasets_dir)
        self._factory = transcriber_factory or _default_factory
        self._store = datasets_store_or_none(settings, injected=store)
        self._cache = working_set_cache(self._store, cache)

    async def transcribe(
        self,
        episode_id: UUID,
        *,
        progress: Progress | None = None,
    ) -> TranscribeOutcome:
        """Transcribe the episode's program audio and publish both artifacts."""

        await _report(progress, 0.05, "loading the episode")
        (
            root,
            source_refs,
            turns,
            show_language,
            existing,
            prefix,
            snapshot_generation,
        ) = await self._load(episode_id)

        program = select_program(source_refs)
        microphones = select_microphones(source_refs)

        await _report(progress, 0.15, "probing the program source")
        # ffprobe reads the pinned cache copy (bucket master) or the local
        # file (reference/pre-cutover) - never a streamed bucket object.
        async with pinned_source_path(
            self._store,
            self._cache,
            self._datasets_dir,
            [program],
            program.id,
            digest_sources=source_refs,
        ) as program_file:
            try:
                probe = await probe_async(program_file)
            except MediaError:
                raise InvalidMediaError(
                    f"cannot read the program source {program.path} as media"
                ) from None
        audio = select_audio_source(
            program=program,
            microphones=microphones,
            probe_audio=probe.audio is not None,
        )
        if audio is None:
            raise InvalidOperationError("the episode has no audio source to transcribe")
        stream_index = audio.stream_index
        if stream_index is None and audio.id == program.id and probe.audio is not None:
            stream_index = probe.audio.index
        # The probe described the program file; a microphone's own length comes
        # from the backend's transcript instead.
        duration_hint = probe.duration_s if audio.id == program.id else 0.0

        language = resolve_language(show_language, settings.asr_language)
        artifacts = AsrArtifacts(
            whisper=Path(resolve_whisper_path(show_language)),
            sherpa_encoder=Path(settings.asr_sherpa_encoder),
            sherpa_decoder=Path(settings.asr_sherpa_decoder),
            sherpa_tokens=Path(settings.asr_sherpa_tokens),
        )

        token = uuid4().hex
        if self._store is None:
            analysis = analysis_dir(root)
            temp_audio = analysis / f".transcribe-{token}.wav"
            temp_transcript = analysis / f".transcript.json.tmp-{token}"
            temp_srt = analysis / f".captions.srt.tmp-{token}"
        else:
            # The workspace is in the bucket; scratch audio lives in the system
            # temp directory and is removed by the finally below either way.
            scratch = Path(tempfile.gettempdir())
            temp_audio = scratch / f"dossier-transcribe-{token}.wav"
            temp_transcript = scratch / f"dossier-transcript-{token}.json.tmp"
            temp_srt = scratch / f"dossier-captions-{token}.srt.tmp"
        try:
            if self._store is None:
                await anyio.to_thread.run_sync(
                    partial(analysis.mkdir, parents=True, exist_ok=True)
                )

            await _report(progress, 0.30, "extracting the program audio")
            async with pinned_source_path(
                self._store,
                self._cache,
                self._datasets_dir,
                [audio],
                audio.id,
                digest_sources=source_refs,
            ) as source_path:
                try:
                    await anyio.to_thread.run_sync(
                        partial(
                            extract_wav,
                            source_path,
                            temp_audio,
                            stream_index=stream_index,
                            sample_rate=DEFAULT_SAMPLE_RATE,
                        )
                    )
                except MediaError as exc:
                    raise InvalidMediaError(
                        f"cannot extract audio from {audio.path}: "
                        f"{redact_paths(str(exc), source_path)}"
                    ) from None

            await _report(progress, 0.50, "transcribing the audio")
            transcriber = await anyio.to_thread.run_sync(
                partial(
                    self._factory,
                    str(settings.asr_backend),
                    artifacts,
                    str(settings.asr_device),
                )
            )
            transcript = await anyio.to_thread.run_sync(
                partial(transcriber.transcribe, temp_audio, language=language)
            )

            labelled = _label_segments(transcript.segments, turns)
            duration_s = _duration(transcript, duration_hint, labelled)
            payload = _transcript_payload(
                backend=transcriber.name,
                model=transcriber.model,
                language=transcript.language or language,
                duration_s=duration_s,
                segments=labelled,
            )
            cues = build_cues(
                labelled,
                max_chars=int(settings.asr_max_chars_per_cue),
                cps=float(settings.asr_cps),
                duration_s=duration_s if duration_s > 0 else None,
            )

            await _report(progress, 0.85, "writing the transcript and captions")
            if self._store is None:
                await anyio.to_thread.run_sync(
                    partial(_write_temps, temp_transcript, temp_srt, payload, cues)
                )
                await self._publish(episode_id, root, existing, temp_transcript, temp_srt)
            else:
                assert prefix is not None  # narrowed by _load in s3 mode
                transcript_bytes, srt_bytes = _render_outputs(payload, cues)
                await self._publish_to_store(
                    episode_id,
                    prefix,
                    snapshot_generation,
                    transcript_bytes,
                    srt_bytes,
                )

            outcome = TranscribeOutcome(
                language=payload["language"],
                segment_count=len(labelled),
                srt_cue_count=len(cues),
                backend=transcriber.name,
                duration_s=duration_s,
            )
            logger.info(
                "transcribed episode %s: backend=%s language=%s segments=%d cues=%d",
                episode_id,
                outcome.backend,
                outcome.language,
                outcome.segment_count,
                outcome.srt_cue_count,
            )
            await _report(progress, 1.0, "transcription complete")
            return outcome
        finally:
            await _cleanup(temp_audio, temp_transcript, temp_srt)

    async def _load(
        self, episode_id: UUID
    ) -> tuple[
        Path,
        list[_SourceRef],
        list[_TurnRef],
        str,
        tuple[str | None, str | None],
        str | None,
        int,
    ]:
        """Read and copy everything the long phase needs, under the episode lock.

        Local mode snapshots the pair's file digests; s3 mode snapshots the
        pointer generation (taken under the same lock, for the same reason:
        a run publishing right after we release it must conflict, not become
        our baseline) plus the workspace prefix.
        """

        async with self._uow.transaction():
            await self._uow.repo(EpisodeRepository).lock(episode_id)
            episode = await self._uow.repository(Episode).require(episode_id)
            sources = await self._uow.repo(SourceRepository).list_for_episode(episode_id)
            turn_rows = await self._uow.repo(SpeakerTurnRepository).list_for_episode(episode_id)
            show = await self._uow.repo(ShowRepository).get(episode.show_id)
            if show is None:
                raise InvalidOperationError("the episode's show was not found")
            prefix: str | None = None
            snapshot_generation = 0
            if self._store is not None:
                prefix = await resolve_workspace_prefix(self._store, episode, sources)
                root = scratch_workspace_path(self._datasets_dir, prefix)
                snapshot_generation = int(episode.transcript_generation or 0)
                existing: tuple[str | None, str | None] = (
                    episode.transcript_sha256 or None,
                    episode.captions_sha256 or None,
                )
            else:
                root = require_workspace(self._datasets_dir, episode, sources)
                existing = await _digests(root)
            source_refs = [_SourceRef.of(source) for source in sources]
            turns = [
                _TurnRef(
                    cluster=turn.cluster,
                    start_s=float(cast(Any, turn.start_s)),
                    end_s=float(cast(Any, turn.end_s)),
                )
                for turn in turn_rows
            ]
            show_language = str(show.language or "")
        return (
            root,
            source_refs,
            turns,
            show_language,
            existing,
            prefix,
            snapshot_generation,
        )

    async def _publish(
        self,
        episode_id: UUID,
        root: Path,
        existing: tuple[str | None, str | None],
        temp_transcript: Path,
        temp_srt: Path,
    ) -> None:
        """Swap both artifacts in under the episode lock, or fail cleanly."""

        async with self._uow.transaction():
            await self._uow.repo(EpisodeRepository).lock(episode_id)
            if await _digests(root) != existing:
                raise ConflictError(
                    "another transcription published while this one was running; "
                    "the published transcript was kept"
                )
            await anyio.to_thread.run_sync(
                partial(
                    _replace_pair,
                    temp_transcript,
                    temp_srt,
                    analysis_dir(root) / TRANSCRIPT_FILENAME,
                    analysis_dir(root) / CAPTIONS_FILENAME,
                )
            )

    async def _publish_to_store(
        self,
        episode_id: UUID,
        prefix: str,
        snapshot_generation: int,
        transcript_bytes: bytes,
        srt_bytes: bytes,
    ) -> None:
        """Publish both generation objects and flip the pointer, or conflict.

        Staging PUTs run outside any transaction. Inside the episode lock the
        generation is re-checked (the digest-snapshot check, as a generation
        comparison), the staging objects are copied to ``gen-<snapshot+1>``
        keys transcript-first, and only then are the pointer columns flipped -
        so a failed copy or commit leaves the previous generation readable and
        a loser never reaches a generation key. Staging objects are deleted in
        shielded cleanup on every path.
        """

        store = self._store
        assert store is not None  # narrowed by transcribe()
        token = uuid4().hex
        staging_transcript = f"{prefix}/analysis/transcript/.staging-{token}.json"
        staging_srt = f"{prefix}/analysis/captions/.staging-{token}.srt"
        try:
            transcript_result = await store.put_stream(
                staging_transcript,
                io.BytesIO(transcript_bytes),
                size_hint=len(transcript_bytes),
            )
            srt_result = await store.put_stream(
                staging_srt, io.BytesIO(srt_bytes), size_hint=len(srt_bytes)
            )
            async with self._uow.transaction():
                episode = await self._uow.repo(EpisodeRepository).lock(episode_id)
                if int(episode.transcript_generation or 0) != snapshot_generation:
                    raise ConflictError(
                        "another transcription published while this one was running; "
                        "the published transcript was kept"
                    )
                generation = snapshot_generation + 1
                await store.copy(
                    staging_transcript, transcript_key(prefix, generation)
                )
                await store.copy(staging_srt, captions_key(prefix, generation))
                episode.transcript_generation = generation
                episode.transcript_sha256 = transcript_result.sha256
                episode.captions_sha256 = srt_result.sha256
                await self._uow.session.flush()
        finally:
            with anyio.CancelScope(shield=True), suppress(Exception):
                await store.delete(staging_transcript)
            with anyio.CancelScope(shield=True), suppress(Exception):
                await store.delete(staging_srt)


def _label_segments(
    segments: Sequence[TranscriptSegment], turns: Sequence[_TurnRef]
) -> list[_LabelledSegment]:
    labelled: list[_LabelledSegment] = []
    for segment in segments:
        text = clean_text(segment.text)
        if not text:
            continue
        start_s = max(0.0, float(segment.start_s))
        end_s = max(start_s, float(segment.end_s))
        speaker = speaker_for(
            TranscriptSegment(start_s=start_s, end_s=end_s, text=text), turns
        )
        labelled.append(
            _LabelledSegment(start_s=start_s, end_s=end_s, text=text, speaker=speaker)
        )
    labelled.sort(key=lambda item: (item.start_s, item.end_s))
    return labelled


def _duration(
    transcript: Transcript, hint: float, segments: Sequence[_LabelledSegment]
) -> float:
    if transcript.duration_s > 0:
        return float(transcript.duration_s)
    if hint > 0:
        return float(hint)
    return max((segment.end_s for segment in segments), default=0.0)


def _transcript_payload(
    *,
    backend: str,
    model: str,
    language: str | None,
    duration_s: float,
    segments: Sequence[_LabelledSegment],
) -> dict[str, Any]:
    rendered: list[dict[str, Any]] = []
    for segment in segments:
        record: dict[str, Any] = {
            "start_s": round(segment.start_s, 3),
            "end_s": round(segment.end_s, 3),
            "text": segment.text,
        }
        if segment.speaker is not None:
            record["speaker"] = segment.speaker
        rendered.append(record)
    return {
        "version": TRANSCRIPT_VERSION,
        "backend": backend,
        "model": model,
        "language": language,
        "duration_s": round(float(duration_s), 3),
        "segments": rendered,
    }


def _render_outputs(payload: dict[str, Any], cues: Sequence[Cue]) -> tuple[bytes, bytes]:
    """The exact transcript/SRT bytes both backends publish."""

    transcript_text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    return transcript_text.encode("utf-8"), format_srt(cues).encode("utf-8")


def _write_temps(
    temp_transcript: Path, temp_srt: Path, payload: dict[str, Any], cues: Sequence[Cue]
) -> None:
    transcript_bytes, srt_bytes = _render_outputs(payload, cues)
    _write_sibling(temp_transcript, transcript_bytes)
    _write_sibling(temp_srt, srt_bytes)


def _write_sibling(path: Path, content: bytes) -> None:
    with path.open("wb") as handle:
        handle.write(content)
        handle.flush()
        fsync_file(path)
    fsync_directory(path.parent)


def _replace_pair(
    temp_transcript: Path, temp_srt: Path, transcript_target: Path, srt_target: Path
) -> None:
    """Swap both artifacts in under the episode lock.

    Another transcribe run can never interleave with this swap: it holds the
    same episode lock. A failure between the two renames would still leave a
    new transcript next to the old SRT, so the previous bytes are kept in
    memory (both files are small) and put back if the second rename fails.
    """

    targets = (transcript_target, srt_target)
    previous = [target.read_bytes() if target.is_file() else None for target in targets]
    try:
        for temporary, target in (
            (temp_transcript, transcript_target),
            (temp_srt, srt_target),
        ):
            temporary.replace(target)
    except BaseException:
        for target, content in zip(targets, previous, strict=True):
            _restore(target, content)
        raise
    fsync_directory(transcript_target.parent)


def _restore(target: Path, content: bytes | None) -> None:
    """Put one target back after a half-finished pair swap (best effort)."""

    try:
        if content is None:
            target.unlink(missing_ok=True)
            return
        temporary = target.with_name(f".{target.name}.restore-{uuid4().hex}")
        _write_sibling(temporary, content)
        temporary.replace(target)
    except OSError:
        logger.warning("could not restore %s after a failed caption swap", target.name)


async def _digests(root: Path) -> tuple[str | None, str | None]:
    analysis = analysis_dir(root)
    digests: list[str | None] = []
    for name in (TRANSCRIPT_FILENAME, CAPTIONS_FILENAME):
        target = analysis / name
        exists = await anyio.to_thread.run_sync(target.is_file)
        digests.append(await sha256_file_async(target) if exists else None)
    return digests[0], digests[1]


async def _cleanup(*paths: Path) -> None:
    """Remove scratch files even while the task is being cancelled."""

    with anyio.CancelScope(shield=True):
        await anyio.to_thread.run_sync(partial(_remove, *paths))


def _remove(*paths: Path) -> None:
    for path in paths:
        with suppress(OSError):  # best effort cleanup
            path.unlink(missing_ok=True)


async def _report(progress: Progress | None, value: float, message: str) -> None:
    if progress is not None:
        await progress(value, message)


__all__ = [
    "TRANSCRIPT_FILENAME",
    "CAPTIONS_FILENAME",
    "TRANSCRIPT_VERSION",
    "TranscribeOutcome",
    "TranscribeService",
    "TranscriberFactory",
    "resolve_language",
    "resolve_whisper_path",
    "speaker_for",
]
