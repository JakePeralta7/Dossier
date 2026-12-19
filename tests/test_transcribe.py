"""The transcribe service: outputs, language/model selection, atomicity, locking.

Every test runs against real Postgres rows and real files but a fake probe,
ffmpeg extraction and ASR backend: no model is loaded and nothing is
downloaded. The concurrency test uses two real connections, like the
identity-lock test, to prove that a second run can never interleave its
outputs with the first.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

from app.annotate.srt import parse_srt
from app.asr.base import AsrArtifacts, AsrBackendError, Transcriber, Transcript, TranscriptSegment
from app.config import settings
from app.core.exceptions import ConflictError, InvalidOperationError
from app.media.probe import AudioInfo, ProbeResult, VideoInfo
from app.models.episode import Episode
from app.models.show import Show
from app.models.source import Source
from app.models.speaker_turn import SpeakerTurn
from app.repositories.episode import EpisodeRepository, SourceRepository
from app.repositories.track import SpeakerTurnRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services import transcribe as transcribe_module
from app.services.paths import captions_key, transcript_key, workspace_prefix_for
from app.services.transcribe import (
    TranscribeService,
    _TurnRef,
    resolve_language,
    resolve_whisper_path,
    speaker_for,
)
from app.storage.base import StorageCapabilities
from app.storage.cache import WorkingSetCache
from tests.factories import EpisodeFactory, ShowFactory
from tests.fakes import FakeObjectStore
from tests.settings_support import apply_settings

WORKSPACE = "episodes/ep-one"
PREFIX = workspace_prefix_for(WORKSPACE)


@pytest.fixture
def datasets_dir(tmp_path: Path) -> Path:
    return tmp_path / "datasets"


@pytest.fixture
def store() -> FakeObjectStore:
    return FakeObjectStore()


# ------------------------------------------------------------------ fakes


@dataclass
class FakeTranscriber:
    """A ``Transcriber`` that records its inputs and returns canned segments."""

    name: str = "faster-whisper"
    model: str = "fake-whisper"
    language: str | None = "he"
    duration_s: float = 2.4
    segments: tuple[TranscriptSegment, ...] = ()
    error: BaseException | None = None
    seen: tuple[Path, str | None] | None = field(default=None, init=False)

    def transcribe(self, audio: Path, *, language: str | None) -> Transcript:
        self.seen = (Path(audio), language)
        if self.error is not None:
            raise self.error
        return Transcript(
            language=language or self.language,
            duration_s=self.duration_s,
            segments=self.segments,
        )


def factory_for(
    transcriber: Transcriber,
    seen: list[tuple[str, AsrArtifacts, str]] | None = None,
):
    def factory(backend: str, artifacts: AsrArtifacts, device: str) -> Transcriber:
        if seen is not None:
            seen.append((backend, artifacts, device))
        return transcriber

    return factory


def install_probe(
    monkeypatch: pytest.MonkeyPatch, *, audio: bool = True, duration: float = 2.4
) -> None:
    result = ProbeResult(
        path=Path("program.mp4"),
        format_name="mp4",
        duration_s=duration,
        size_bytes=1,
        video=VideoInfo(index=0, codec="h264", width=640, height=360, fps=25.0),
        audio=(AudioInfo(index=1, codec="aac", sample_rate=48_000, channels=2) if audio else None),
    )

    async def fake_probe(path: Path | str) -> ProbeResult:
        return result

    monkeypatch.setattr(transcribe_module, "probe_async", fake_probe)


def install_extract(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Path, Path, dict]]:
    calls: list[tuple[Path, Path, dict]] = []

    def fake_extract(path: Path | str, destination: Path | str, **kwargs) -> Path:
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"RIFF stub")
        calls.append((Path(path), target, kwargs))
        return target

    monkeypatch.setattr(transcribe_module, "extract_wav", fake_extract)
    return calls


class PresignableStore(FakeObjectStore):
    """Fake store that can mint presigned GET URLs (records every mint)."""

    def __init__(self) -> None:
        super().__init__()
        self.presigned_calls: list[tuple[str, int]] = []

    @property
    def capabilities(self) -> StorageCapabilities:
        return StorageCapabilities(
            conditional_put=True,
            multipart=True,
            server_side_copy=True,
            range_get=True,
            listing=True,
            presigned_get=True,
        )

    async def presigned_get_url(self, key: str, *, expires_s: int) -> str:
        self.presigned_calls.append((key, expires_s))
        return (
            f"https://store.example.test/{key}"
            f"?X-Amz-Signature=TESTSIGNATURE&X-Amz-Expires={expires_s}"
        )


# ------------------------------------------------------------------ seeding


def media_file(datasets_dir: Path, relative: str) -> Path:
    path = datasets_dir / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fake media")
    return path


async def add_source(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    *,
    kind: str = "angle",
    key: str,
    path: str,
    role: str = "",
    stream_index: int | None = None,
) -> Source:
    media_file(datasets_dir, path)
    return await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode.id,
            kind=kind,
            key=key,
            path=path,
            role=role,
            stream_index=stream_index,
        )
    )


async def add_turn(
    uow: UnitOfWork, episode: Episode, cluster: str, start: float, end: float
) -> SpeakerTurn:
    return await uow.repo(SpeakerTurnRepository).add(
        SpeakerTurn(episode_id=episode.id, cluster=cluster, start_s=start, end_s=end)
    )


async def seed_episode(
    uow: UnitOfWork,
    datasets_dir: Path,
    store: FakeObjectStore,
    *,
    language: str = "he",
    mic: bool = False,
) -> dict[str, object]:
    show = await uow.repository(Show).add(ShowFactory.build(language=language))
    episode = await uow.repository(Episode).add(
        EpisodeFactory.build(
            show_id=show.id,
            workspace=WORKSPACE,
            title="Episode One",
            duration_s=2.4,
        )
    )
    program = await add_source(
        uow,
        episode,
        datasets_dir,
        key="program",
        path="angles/program.mp4",
        role="program",
    )
    microphone = None
    if mic:
        microphone = await add_source(
            uow,
            episode,
            datasets_dir,
            kind="mic",
            key="mic-1",
            path="audio/mic-1.wav",
        )
    for source_path in ("angles/program.mp4", "audio/mic-1.wav"):
        local = datasets_dir / source_path
        if local.is_file():
            store.objects[f"datasets/{source_path}"] = local.read_bytes()
    await uow.commit()
    uow.session.expunge(show)
    uow.session.expunge(episode)
    return {"show": show, "episode": episode, "program": program, "mic": microphone}


def analysis_of(datasets_dir: Path) -> Path:
    return datasets_dir / WORKSPACE / "analysis"


def _transcript_text(store: FakeObjectStore, generation: int = 1) -> str:
    return store.objects[transcript_key(PREFIX, generation)].decode("utf-8")


def _captions_text(store: FakeObjectStore, generation: int = 1) -> str:
    return store.objects[captions_key(PREFIX, generation)].decode("utf-8")


# ------------------------------------------------------------------ end to end


async def test_transcribe_writes_a_valid_transcript_and_srt(
    uow: UnitOfWork, datasets_dir: Path, store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    seeded = await seed_episode(uow, datasets_dir, store)
    episode: Episode = seeded["episode"]  # type: ignore[assignment]
    install_probe(monkeypatch)
    install_extract(monkeypatch)
    await add_turn(uow, episode, "S0", 0.0, 1.2)
    await add_turn(uow, episode, "S1", 1.2, 2.4)
    await uow.commit()
    transcriber = FakeTranscriber(
        segments=(
            TranscriptSegment(0.0, 1.0, " Hello there. "),
            TranscriptSegment(1.1, 2.3, "Second line."),
        )
    )
    seen: list[tuple[str, AsrArtifacts, str]] = []

    outcome = await TranscribeService(
        uow,
        datasets_dir=datasets_dir,
        store=store,
        transcriber_factory=factory_for(transcriber, seen),
    ).transcribe(episode.id)

    payload = json.loads(_transcript_text(store))
    assert payload["version"] == 1
    assert payload["backend"] == "faster-whisper"
    assert payload["model"] == "fake-whisper"
    assert payload["language"] == "he"
    assert payload["duration_s"] == pytest.approx(2.4)
    assert [segment["text"] for segment in payload["segments"]] == [
        "Hello there.",
        "Second line.",
    ]
    assert [segment["speaker"] for segment in payload["segments"]] == ["S0", "S1"]
    assert payload["segments"][0]["start_s"] == 0.0
    # No host path, no biometrics, no cluster internals beyond the speaker name.
    rendered = json.dumps(payload, ensure_ascii=False)
    assert str(datasets_dir) not in rendered
    assert "embedding" not in rendered
    assert "cluster" not in rendered

    cues = parse_srt(_captions_text(store))
    assert [cue.text for cue in cues] == ["Hello there.", "Second line."]
    assert all(cue.start_s < cue.end_s for cue in cues)

    assert (outcome.language, outcome.segment_count, outcome.srt_cue_count) == (
        "he",
        2,
        2,
    )
    assert outcome.backend == "faster-whisper"
    # The Hebrew show selected the Hebrew snapshot and language.
    assert seen == [("faster-whisper", seen[0][1], "cpu")]
    assert seen[0][1].whisper == Path(settings.asr_hebrew_model_path)
    assert transcriber.seen is not None and transcriber.seen[1] == "he"
    # The extraction target was a temporary file inside the workspace, gone now.
    assert not (transcriber.seen[0]).exists()
    assert sorted(
        key.removeprefix(f"{PREFIX}/analysis/")
        for key in store.objects
        if key.startswith(f"{PREFIX}/analysis/")
    ) == ["captions/gen-1.srt", "transcript/gen-1.json"]


async def test_a_segment_outside_any_turn_omits_the_speaker(
    uow: UnitOfWork, datasets_dir: Path, store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    seeded = await seed_episode(uow, datasets_dir, store)
    episode: Episode = seeded["episode"]  # type: ignore[assignment]
    install_probe(monkeypatch)
    install_extract(monkeypatch)
    await add_turn(uow, episode, "S0", 5.0, 6.0)
    await uow.commit()

    await TranscribeService(
        uow,
        datasets_dir=datasets_dir,
        store=store,
        transcriber_factory=factory_for(
            FakeTranscriber(segments=(TranscriptSegment(0.0, 1.0, "no turn here"),))
        ),
    ).transcribe(episode.id)

    payload = json.loads(_transcript_text(store))
    assert "speaker" not in payload["segments"][0]


async def test_a_microphone_source_is_not_bounded_by_the_program_duration(
    uow: UnitOfWork, datasets_dir: Path, store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The program probe describes the program file, not the chosen microphone."""

    seeded = await seed_episode(uow, datasets_dir, store, mic=True)
    episode: Episode = seeded["episode"]  # type: ignore[assignment]
    # The program angle has no audio stream, so the microphone is selected,
    # but its probe still reports the 2.4 s program duration.
    install_probe(monkeypatch, audio=False, duration=2.4)
    install_extract(monkeypatch)

    await TranscribeService(
        uow,
        datasets_dir=datasets_dir,
        store=store,
        transcriber_factory=factory_for(
            FakeTranscriber(
                duration_s=0.0,
                segments=(TranscriptSegment(0.0, 9.0, "microphone speech"),),
            )
        ),
    ).transcribe(episode.id)

    payload = json.loads(_transcript_text(store))
    assert payload["duration_s"] == pytest.approx(9.0)
    assert parse_srt(_captions_text(store))[-1].end_s > 2.4


async def test_a_second_run_republishes_identical_outputs(
    uow: UnitOfWork, datasets_dir: Path, store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    seeded = await seed_episode(uow, datasets_dir, store)
    episode: Episode = seeded["episode"]  # type: ignore[assignment]
    install_probe(monkeypatch)
    install_extract(monkeypatch)
    service = TranscribeService(
        uow,
        datasets_dir=datasets_dir,
        store=store,
        transcriber_factory=factory_for(
            FakeTranscriber(segments=(TranscriptSegment(0.0, 1.0, "same text"),))
        ),
    )

    first = await service.transcribe(episode.id)
    transcript = _transcript_text(store, 1)
    srt = _captions_text(store, 1)
    second = await service.transcribe(episode.id)

    assert first == second
    assert _transcript_text(store, 2) == transcript
    assert _captions_text(store, 2) == srt


async def test_the_output_snapshot_is_taken_inside_the_locked_transaction(
    uow: UnitOfWork, datasets_dir: Path, store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A publish after the read lock is released must not become the baseline."""

    seeded = await seed_episode(uow, datasets_dir, store)
    episode: Episode = seeded["episode"]  # type: ignore[assignment]
    install_probe(monkeypatch)
    install_extract(monkeypatch)
    original = EpisodeRepository.lock
    in_transaction: list[bool] = []

    async def tracking(self: EpisodeRepository, episode_id: UUID) -> Episode:
        result = await original(self, episode_id)
        in_transaction.append(uow.session.in_transaction())
        return result

    monkeypatch.setattr(EpisodeRepository, "lock", tracking)

    await TranscribeService(
        uow,
        datasets_dir=datasets_dir,
        store=store,
        transcriber_factory=factory_for(FakeTranscriber()),
    ).transcribe(episode.id)

    # Both the baseline snapshot and the publish re-check hold the lock, so
    # each runs with an open session transaction.
    assert in_transaction == [True, True]


# ------------------------------------------------------------------ failures


async def test_a_backend_failure_leaves_no_outputs_or_temp_audio(
    uow: UnitOfWork, datasets_dir: Path, store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    seeded = await seed_episode(uow, datasets_dir, store)
    episode: Episode = seeded["episode"]  # type: ignore[assignment]
    install_probe(monkeypatch)
    install_extract(monkeypatch)

    with pytest.raises(AsrBackendError, match="could not load") as excinfo:
        await TranscribeService(
            uow,
            datasets_dir=datasets_dir,
            store=store,
            transcriber_factory=factory_for(
                FakeTranscriber(error=AsrBackendError("could not load the fake model"))
            ),
        ).transcribe(episode.id)

    assert str(datasets_dir) not in str(excinfo.value)
    assert not [key for key in store.objects if "/transcript/" in key or "/captions/" in key]


async def test_a_cancelled_run_leaves_no_outputs_or_temp_audio(
    uow: UnitOfWork, datasets_dir: Path, store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    seeded = await seed_episode(uow, datasets_dir, store)
    episode: Episode = seeded["episode"]  # type: ignore[assignment]
    install_probe(monkeypatch)
    install_extract(monkeypatch)
    entered = threading.Event()
    release = threading.Event()

    class BlockingTranscriber(FakeTranscriber):
        def transcribe(self, audio: Path, *, language: str | None) -> Transcript:
            entered.set()
            release.wait(30)
            return Transcript(language="he", duration_s=1.0, segments=())

    task = asyncio.create_task(
        TranscribeService(
            uow,
            datasets_dir=datasets_dir,
            store=store,
            transcriber_factory=factory_for(BlockingTranscriber()),
        ).transcribe(episode.id)
    )

    async def wait_for_entered() -> None:
        # Bounded: if the service fails before reaching the transcriber, spin
        # no longer - surface its exception (or a clear timeout) instead.
        while not entered.is_set():
            if task.done():
                task.result()
                raise AssertionError("the run finished before the transcriber started")
            await asyncio.sleep(0.01)

    try:
        await asyncio.wait_for(wait_for_entered(), timeout=30)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
        # Also on the timeout path: never leave the service task pending.
        if not task.done():
            task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task

    assert not [key for key in store.objects if "/transcript/" in key or "/captions/" in key]


async def test_an_episode_without_audio_is_a_domain_error(
    uow: UnitOfWork, datasets_dir: Path, store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    seeded = await seed_episode(uow, datasets_dir, store)
    episode: Episode = seeded["episode"]  # type: ignore[assignment]
    install_probe(monkeypatch, audio=False)

    with pytest.raises(InvalidOperationError, match="no audio source"):
        await TranscribeService(
            uow,
            datasets_dir=datasets_dir,
            store=store,
            transcriber_factory=factory_for(FakeTranscriber()),
        ).transcribe(episode.id)


# ------------------------------------------------------------------ concurrency


async def test_concurrent_runs_never_corrupt_the_outputs(
    engine: AsyncEngine,
    datasets_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two real connections: the second run's publish makes the first fail."""
    maker = async_sessionmaker(engine, expire_on_commit=False)
    show_id: UUID | None = None
    async with maker() as setup:
        show = Show(name=f"ASR {uuid4().hex[:8]}", language="he")
        setup.add(show)
        await setup.flush()
        episode = Episode(show_id=show.id, title="Concurrent", workspace=WORKSPACE)
        setup.add(episode)
        await setup.flush()
        setup.add(
            Source(
                episode_id=episode.id,
                kind="angle",
                key="program",
                path="angles/program.mp4",
                role="program",
            )
        )
        await setup.commit()
        show_id, episode_id = show.id, episode.id
    media_file(datasets_dir, "angles/program.mp4")
    store = FakeObjectStore()
    store.objects["datasets/angles/program.mp4"] = b"fake media"
    install_probe(monkeypatch)
    install_extract(monkeypatch)
    started = threading.Event()
    release = threading.Event()

    class SlowTranscriber(FakeTranscriber):
        def transcribe(self, audio: Path, *, language: str | None) -> Transcript:
            started.set()
            release.wait(30)
            return Transcript(
                language="he",
                duration_s=2.0,
                segments=(TranscriptSegment(0.0, 1.0, "from the slow run"),),
            )

    try:
        async with maker() as session_a:
            uow_a = UnitOfWork(session_a)
            slow = asyncio.create_task(
                TranscribeService(
                    uow_a,
                    datasets_dir=datasets_dir,
                    store=store,
                    transcriber_factory=factory_for(SlowTranscriber()),
                ).transcribe(episode_id)
            )
            try:
                assert await asyncio.to_thread(started.wait, 10)
                async with maker() as session_b:
                    uow_b = UnitOfWork(session_b)
                    fast = await TranscribeService(
                        uow_b,
                        datasets_dir=datasets_dir,
                        store=store,
                        transcriber_factory=factory_for(
                            FakeTranscriber(
                                segments=(TranscriptSegment(0.0, 1.0, "from the fast run"),)
                            )
                        ),
                    ).transcribe(episode_id)
            finally:
                release.set()
            with pytest.raises(ConflictError, match="another transcription"):
                await asyncio.wait_for(slow, timeout=30)
        assert fast.segment_count == 1
        srt = _captions_text(store, 1)
        assert "from the fast run" in srt
        assert "from the slow run" not in srt
        # The loser never reaches a generation key: no gen-2 objects, no
        # staging leftovers, the loser's bytes in no stored object, and
        # the pointer still names the winner's generation-1 digests.
        assert transcript_key(PREFIX, 2) not in store.objects
        assert captions_key(PREFIX, 2) not in store.objects
        assert store.staging_keys() == []
        assert all(
            "from the slow run" not in obj.decode("utf-8", errors="ignore")
            for obj in store.objects.values()
        )
        async with maker() as check:
            row = await check.get(Episode, episode_id)
            assert row is not None
            assert row.transcript_generation == 1
            assert (
                row.transcript_sha256
                == hashlib.sha256(store.objects[transcript_key(PREFIX, 1)]).hexdigest()
            )
            assert (
                row.captions_sha256
                == hashlib.sha256(store.objects[captions_key(PREFIX, 1)]).hexdigest()
            )
    finally:
        async with maker() as cleanup:
            stored = await cleanup.get(Show, show_id)
            if stored is not None:
                await cleanup.delete(stored)
                await cleanup.commit()


async def test_a_failed_srt_swap_restores_the_previous_transcript(
    uow: UnitOfWork, datasets_dir: Path, store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    seeded = await seed_episode(uow, datasets_dir, store)
    episode: Episode = seeded["episode"]  # type: ignore[assignment]
    install_probe(monkeypatch)
    install_extract(monkeypatch)
    service = TranscribeService(
        uow,
        datasets_dir=datasets_dir,
        store=store,
        transcriber_factory=factory_for(
            FakeTranscriber(segments=(TranscriptSegment(0.0, 1.0, "first"),))
        ),
    )
    await service.transcribe(episode.id)
    published = _transcript_text(store, 1)

    # The captions copy fails after the transcript copy: the pointer must
    # stay on generation 1 and the published bytes remain intact.
    from app.core.exceptions import StorageError

    original_copy = store.copy

    async def failing_copy(source_key: str, destination_key: str):  # type: ignore[no-untyped-def]
        if destination_key == captions_key(PREFIX, 2):
            raise StorageError("object storage operation failed")
        return await original_copy(source_key, destination_key)

    monkeypatch.setattr(store, "copy", failing_copy)

    with pytest.raises(StorageError):
        await service.transcribe(episode.id)

    assert _transcript_text(store, 1) == published
    row = await uow.repository(Episode).get(episode.id)
    assert row is not None and row.transcript_generation == 1
    assert store.staging_keys() == []


# ------------------------------------------------------------------ language/model


@pytest.mark.parametrize(
    ("show_language", "configured", "expected"),
    [
        ("he", None, "he"),
        ("he", "fr", "he"),
        ("he-IL", None, "he"),
        ("iw", None, "he"),
        ("en", None, None),
        ("en", "fr", "fr"),
    ],
)
def test_resolve_language(
    show_language: str,
    configured: str | None,
    expected: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert resolve_language(show_language, configured) == expected
    # Folded in: the whisper snapshot follows the same Hebrew detection.
    apply_settings(monkeypatch, asr_model_path=Path("/models/default"))
    apply_settings(monkeypatch, asr_hebrew_model_path=Path("/models/hebrew"))
    expected_path = Path("/models/hebrew") if expected == "he" else Path("/models/default")
    assert resolve_whisper_path(show_language) == expected_path


@pytest.mark.parametrize("configured", [None, "fr"])
async def test_a_non_hebrew_show_uses_the_default_snapshot_and_configured_language(
    uow: UnitOfWork,
    datasets_dir: Path,
    store: FakeObjectStore,
    monkeypatch: pytest.MonkeyPatch,
    configured: str | None,
) -> None:
    seeded = await seed_episode(uow, datasets_dir, store, language="en")
    episode: Episode = seeded["episode"]  # type: ignore[assignment]
    install_probe(monkeypatch)
    install_extract(monkeypatch)
    apply_settings(monkeypatch, asr_language=configured)
    transcriber = FakeTranscriber(language="en")
    seen: list[tuple[str, AsrArtifacts, str]] = []

    await TranscribeService(
        uow,
        datasets_dir=datasets_dir,
        store=store,
        transcriber_factory=factory_for(transcriber, seen),
    ).transcribe(episode.id)

    assert seen[0][1].whisper == Path(settings.asr_model_path)
    assert transcriber.seen is not None and transcriber.seen[1] == configured


# ------------------------------------------------------------------ speaker overlap


def turn(cluster: str, start: float, end: float) -> _TurnRef:
    return _TurnRef(cluster=cluster, start_s=start, end_s=end)


@pytest.mark.parametrize(
    ("segment", "turns", "expected"),
    [
        (TranscriptSegment(0.0, 1.0, "x"), [turn("S0", 0.0, 1.2)], "S0"),
        # A stray overlap under half of the segment does not label it.
        (TranscriptSegment(0.0, 2.0, "x"), [turn("S0", 1.5, 1.8)], None),
        # Exactly half is covered.
        (TranscriptSegment(0.0, 2.0, "x"), [turn("S0", 1.0, 3.0)], "S0"),
        # The longest overlap wins.
        (
            TranscriptSegment(0.0, 2.0, "x"),
            [turn("S0", 0.0, 0.8), turn("S1", 0.8, 2.0)],
            "S1",
        ),
        # A zero-length segment uses its midpoint.
        (TranscriptSegment(1.0, 1.0, "x"), [turn("S0", 0.5, 1.5)], "S0"),
        (TranscriptSegment(1.0, 1.0, "x"), [turn("S0", 2.0, 3.0)], None),
        (TranscriptSegment(0.0, 1.0, "x"), [], None),
    ],
)
def test_speaker_for_labels_by_turn_overlap(
    segment: TranscriptSegment, turns: Sequence[_TurnRef], expected: str | None
) -> None:
    assert speaker_for(segment, turns) == expected


async def test_probe_reads_the_presigned_url_without_materialising_the_master(
    uow: UnitOfWork,
    datasets_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Capable store: probe gets the URL; only the extraction pin fills."""

    store = PresignableStore()
    seeded = await seed_episode(uow, datasets_dir, store)
    episode: Episode = seeded["episode"]  # type: ignore[assignment]
    cache = WorkingSetCache(tmp_path / "cache", max_bytes=10 * 1024 * 1024)
    cache_file = cache.path_for("datasets/angles/program.mp4")
    extracts = install_extract(monkeypatch)
    await add_turn(uow, episode, "S0", 0.0, 1.2)
    await uow.commit()

    probed: list[Path | str] = []
    materialised_at_probe: list[bool] = []

    async def fake_probe(locator: Path | str) -> ProbeResult:
        probed.append(locator)
        materialised_at_probe.append(cache_file.exists())
        return ProbeResult(
            path=Path("program.mp4"),
            format_name="mp4",
            duration_s=2.4,
            size_bytes=1,
            video=VideoInfo(index=0, codec="h264", width=640, height=360, fps=25.0),
            audio=AudioInfo(index=1, codec="aac", sample_rate=48_000, channels=2),
        )

    monkeypatch.setattr(transcribe_module, "probe_async", fake_probe)

    await TranscribeService(
        uow,
        datasets_dir=datasets_dir,
        store=store,
        cache=cache,
        transcriber_factory=factory_for(
            FakeTranscriber(segments=(TranscriptSegment(0.0, 1.0, "hello"),))
        ),
    ).transcribe(episode.id)

    expected_url = (
        "https://store.example.test/datasets/angles/program.mp4"
        f"?X-Amz-Signature=TESTSIGNATURE&X-Amz-Expires={settings.storage_presigned_url_ttl_s}"
    )
    assert probed == [expected_url]
    assert materialised_at_probe == [False]
    assert store.presigned_calls == [
        ("datasets/angles/program.mp4", settings.storage_presigned_url_ttl_s)
    ]
    # The audio-extraction pin below the probe is unchanged (Phase 2): it
    # still receives the pinned cache path, never the URL.
    assert extracts[0][0] == cache_file
    # The bearer URL was never persisted into any published object.
    assert all(b"TESTSIGNATURE" not in body for body in store.objects.values())


def test_speaker_for_breaks_a_tie_by_earliest_turn_then_first_cluster() -> None:
    segment = TranscriptSegment(0.0, 2.0, "x")

    # Equal overlap: the earlier turn wins whatever order the turns arrive in.
    assert speaker_for(segment, [turn("S1", 1.0, 2.0), turn("S0", 0.0, 1.0)]) == "S0"
    # Equal start too: the lexicographically first cluster wins.
    assert speaker_for(segment, [turn("S1", 0.0, 1.0), turn("S0", 0.0, 1.0)]) == "S0"
    assert speaker_for(segment, [turn("S0", 0.0, 1.0), turn("S1", 0.0, 1.0)]) == "S0"
