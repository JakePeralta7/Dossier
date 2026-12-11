"""Episode workspaces on the object store (Phase 2): fake-store lifecycle.

The store is injected into each service (the only production path).
The fake is an in-memory ``ObjectStore`` - no
endpoint is assumed beyond the protocol.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, BinaryIO
from uuid import UUID, uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

from app.api.deps import get_track_service, get_uow
from app.asr.base import AsrArtifacts, Transcriber, Transcript, TranscriptSegment
from app.config import Settings
from app.core.exceptions import (
    ConflictError,
    InvalidOperationError,
    NotFoundError,
    StorageError,
    StorageNotFoundError,
    StorageRangeNotSatisfiableError,
)
from app.edit.captions import BUNDLED_FONT_FALLBACK
from app.main import app
from app.media.audio import decode_audio_async
from app.media.probe import AudioInfo, ProbeResult, VideoInfo
from app.media.storage import UploadItem
from app.models.episode import Episode
from app.models.face_track import FaceTrack
from app.models.person import Person
from app.models.person_match import PersonMatch
from app.models.show import Show
from app.models.source import Source
from app.models.speaker_turn import SpeakerTurn
from app.repositories.episode import SourceRepository
from app.repositories.track import (
    FaceTrackRepository,
    PersonMatchRepository,
    SpeakerTurnRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services import edit_build as edit_build_module
from app.services import transcribe as transcribe_module
from app.services.edit_build import EditBuildService
from app.services.edit_projects import EditProjectService
from app.services.gc import ExportGcService, ResourceGcService
from app.services.ingest import IngestService
from app.services.labels import LabelService, load_current_labels
from app.services.paths import (
    analysis_key,
    audio_cache_key,
    audio_cache_sidecar_key,
    captions_key,
    episode_toml_key,
    export_marker_key,
    export_media_key,
    labels_current_key,
    manifest_key,
    resolve_workspace_prefix,
    revision_key,
    transcript_key,
    workspace_prefix_for,
)
from app.services.shows import ShowService
from app.services.tracks import ThumbnailHandle, TrackService, _SourceRef, _TrackDraft
from app.services.transcribe import TranscribeService
from app.services.voiceprints import load_voiceprint_entries_from_store
from app.storage import resolve_s3_config
from app.storage.base import (
    ObjectEntry,
    ObjectHead,
    ObjectStore,
    PutResult,
    StorageCapabilities,
    StreamedObject,
)
from tests.factories import EpisodeFactory, ShowFactory
from tests.filmcraft_fakes import FakeRunner
from tests.media_fixtures import make_bundle, make_video, require_ffmpeg

WORKSPACE = "episodes/ep-one"
PREFIX = workspace_prefix_for(WORKSPACE)
_CAPS = StorageCapabilities(
    conditional_put=True, multipart=True, server_side_copy=True, range_get=True, listing=True
)


class FakeObjectStore:
    """In-memory protocol implementation (tests-local, no filesystem)."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.last_modified: dict[str, datetime] = {}

    @property
    def capabilities(self) -> StorageCapabilities:
        return _CAPS

    async def head(self, key: str) -> ObjectHead | None:
        data = self.objects.get(key)
        if data is None:
            return None
        return ObjectHead(
            key=key,
            size_bytes=len(data),
            last_modified=self.last_modified.get(key),
            etag='"fake-opaque"',
        )

    async def get_stream(self, key: str) -> StreamedObject:
        data = self.objects.get(key)
        if data is None:
            raise StorageNotFoundError("object was not found in object storage")
        return StreamedObject(
            stream=io.BytesIO(data), size_bytes=len(data), total_size=len(data)
        )

    async def get_range(
        self, key: str, start: int, end: int | None = None
    ) -> StreamedObject:
        data = self.objects.get(key)
        if data is None:
            raise StorageNotFoundError("object was not found in object storage")
        if start < 0 or start >= len(data):
            raise StorageRangeNotSatisfiableError("requested byte range not satisfiable")
        clamped = len(data) - 1 if end is None else min(end, len(data) - 1)
        body = data[start : clamped + 1]
        return StreamedObject(
            stream=io.BytesIO(body),
            size_bytes=len(body),
            content_range=f"bytes {start}-{clamped}/{len(data)}",
            total_size=len(data),
        )

    async def put_stream(
        self, key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        data = stream.read()
        if isinstance(data, str):
            data = data.encode()
        self.objects[key] = data
        self.last_modified[key] = datetime.now(UTC)
        return PutResult(
            key=key, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data)
        )

    async def put_conditional(
        self, key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        if key in self.objects:
            raise StorageError("object already exists in object storage")
        return await self.put_stream(key, stream, size_hint=size_hint)

    async def list_objects(
        self, prefix: str = "", *, delimiter: str | None = None
    ) -> AsyncIterator[ObjectEntry]:
        entries: dict[str, ObjectEntry] = {}
        for key in sorted(self.objects):
            if not key.startswith(prefix):
                continue
            if delimiter:
                remainder = key[len(prefix) :]
                if delimiter in remainder:
                    group = prefix + remainder.split(delimiter, 1)[0] + delimiter
                    entries.setdefault(group, ObjectEntry(key=group, is_prefix=True))
                    continue
            entries[key] = ObjectEntry(
                key=key,
                size_bytes=len(self.objects[key]),
                last_modified=self.last_modified.get(key),
            )
        for key in sorted(entries):
            yield entries[key]

    async def delete(self, key: str) -> None:
        self.objects.pop(key, None)
        self.last_modified.pop(key, None)

    async def copy(self, source_key: str, destination_key: str) -> ObjectHead:
        if source_key not in self.objects:
            raise StorageNotFoundError("object was not found in object storage")
        self.objects[destination_key] = self.objects[source_key]
        self.last_modified[destination_key] = datetime.now(UTC)
        head = await self.head(destination_key)
        assert head is not None
        return head

    def staging_keys(self) -> list[str]:
        return sorted(key for key in self.objects if ".staging" in key)


@pytest.fixture
def datasets_dir(tmp_path: Path) -> Path:
    return tmp_path / "datasets"


@pytest.fixture
def store() -> FakeObjectStore:
    return FakeObjectStore()


@pytest.fixture
async def episode(uow: UnitOfWork) -> Episode:
    show = await uow.repository(Show).add(ShowFactory.build())
    row = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace=WORKSPACE, title="Episode One")
    )
    await uow.commit()
    uow.session.expunge(show)
    uow.session.expunge(row)
    return row


def project_bytes(**overrides: object) -> bytes:
    payload: dict[str, object] = {
        "format": "filmcraft",
        "schema_version": 19,
        "items": {},
    }
    payload.update(overrides)
    return json.dumps(payload).encode("utf-8")


# ------------------------------------------------------------ resolution


async def test_workspace_prefix_resolution_and_legacy_fallback(
    store: FakeObjectStore,
) -> None:
    episode = Episode(title="legacy")
    source = Source(
        episode_id=uuid4(),
        kind="angle",
        key="cam",
        path="shows/s/ep/angles/cam.mp4",
    )
    with pytest.raises(InvalidOperationError, match="no workspace"):
        await resolve_workspace_prefix(store, episode, [source])

    # episode.toml at the ancestor prefix resolves the legacy row (HEAD walk).
    store.objects[f"{PREFIX}/episode.toml"] = b'kind = "bundle"\n'
    store.objects["datasets/shows/s/ep/episode.toml"] = b'kind = "bundle"\n'
    prefix = await resolve_workspace_prefix(store, episode, [source])
    assert prefix == "datasets/shows/s/ep"

    # A recorded workspace wins without any HEAD, and validates its shape.
    episode.workspace = WORKSPACE
    assert await resolve_workspace_prefix(store, episode, []) == PREFIX
    episode.workspace = "../escape"
    with pytest.raises(InvalidOperationError, match="outside the dataset"):
        await resolve_workspace_prefix(store, episode, [])


def test_datasets_backend_settings_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for variable in (
        "DOSSIER_S3_ENDPOINT_URL",
        "DOSSIER_S3_BUCKET",
    ):
        monkeypatch.delenv(variable, raising=False)
    access = tmp_path / "access.txt"
    secret = tmp_path / "secret.txt"
    access.write_text("AKID\n", encoding="utf-8")
    secret.write_text("secret\n", encoding="utf-8")

    # Setup mode (Task 4): no endpoint/bucket imports cleanly and reports
    # unconfigured; factories fail closed at use time instead.
    monkeypatch.delenv("DOSSIER_CONFIG_DIR", raising=False)
    incomplete = Settings(
        _env_file=None,
        config_dir=tmp_path,
        s3_access_key_file=access,
        s3_secret_key_file=secret,
    )
    assert incomplete.s3_bucket == ""
    assert resolve_s3_config(incomplete).configured is False

    parsed = Settings(
        _env_file=None,
        config_dir=tmp_path,
        s3_endpoint_url="https://s3.example.test:9000",
        s3_bucket="bucket",
        s3_access_key_file=access,
        s3_secret_key_file=secret,
    )
    assert resolve_s3_config(parsed).configured is True
    # The deleted per-root backend switches are gone (extra keys ignored).


# ------------------------------------------------------------ revisions


async def test_revision_store_read_and_manifest_on_the_store(
    uow: UnitOfWork, episode: Episode, datasets_dir: Path, store: FakeObjectStore
) -> None:
    service = EditProjectService(uow, datasets_dir=datasets_dir, store=store)
    content = project_bytes(marker="one")
    manifest = {"episode_id": str(episode.id), "command_hash": "abc123"}

    row = await service.store(
        episode.id,
        content=content,
        source="worker",
        base_revision=None,
        schema_version=19,
        expected_head=None,
        manifest=manifest,
    )

    assert row.revision == 1
    assert row.path == "analysis/edit/revisions/000001.fcproj"
    assert store.objects[revision_key(PREFIX, 1)] == content
    assert json.loads(store.objects[manifest_key(PREFIX, 1)]) == manifest
    assert store.staging_keys() == []
    assert await service.read(episode.id, 1) == content
    # Nothing authoritative was written to the local workspace.
    assert not (datasets_dir / WORKSPACE / "analysis").exists()


async def test_concurrent_revision_stores_take_exactly_one(
    engine: AsyncEngine, datasets_dir: Path, store: FakeObjectStore
) -> None:
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        show = Show(name=f"Concurrent {uuid4().hex[:8]}")
        session.add(show)
        await session.flush()
        race = Episode(show_id=show.id, title="race", workspace=WORKSPACE)
        session.add(race)
        await session.commit()
        show_id, episode_id = show.id, race.id
    try:

        async def store_once() -> tuple[int, bytes]:
            content = project_bytes(marker=uuid4().hex)
            async with factory() as session, UnitOfWork(session) as uow:
                row = await EditProjectService(
                    uow, datasets_dir=datasets_dir, store=store
                ).store(
                    episode_id,
                    content=content,
                    source="worker",
                    base_revision=None,
                    schema_version=19,
                    expected_head=None,
                )
            return row.revision, content

        results = await asyncio.gather(
            store_once(), store_once(), return_exceptions=True
        )
        winners = [r for r in results if isinstance(r, tuple)]
        conflicts = [r for r in results if isinstance(r, ConflictError)]
        assert len(winners) == 1
        assert len(conflicts) == 1

        revision, content = winners[0]
        assert revision == 1
        # The loser never completed/copied over the winner's final key.
        assert store.objects[revision_key(PREFIX, 1)] == content
        assert store.staging_keys() == []
        async with factory() as session, UnitOfWork(session) as uow:
            service = EditProjectService(uow, datasets_dir=datasets_dir, store=store)
            assert await service.read(episode_id, 1) == content
    finally:
        async with factory() as session:
            stored = await session.get(Show, show_id)
            if stored is not None:
                await session.delete(stored)
                await session.commit()


class _FailManifestCopyStore(FakeObjectStore):
    async def copy(self, source_key: str, destination_key: str) -> ObjectHead:
        if "/manifests/" in destination_key:
            raise StorageError("object storage operation failed")
        return await super().copy(source_key, destination_key)


async def test_failed_manifest_copy_leaves_no_readable_revision(
    uow: UnitOfWork, episode: Episode, datasets_dir: Path
) -> None:
    service = EditProjectService(
        uow, datasets_dir=datasets_dir, store=_FailManifestCopyStore()
    )
    with pytest.raises(StorageError):
        await service.store(
            episode.id,
            content=project_bytes(marker="doomed"),
            source="worker",
            base_revision=None,
            schema_version=19,
            expected_head=None,
            manifest={"episode_id": str(episode.id)},
        )
    # The DB row never committed, so the revision is a 404 through the service
    # even though an orphan final object may remain for GC.
    with pytest.raises(NotFoundError):
        await service.read(episode.id, 1)
    with pytest.raises(NotFoundError):
        await service.revision(episode.id, 1)


# ------------------------------------------------------------ labels


async def _seed_labels(
    uow: UnitOfWork, episode: Episode
) -> None:
    person = await uow.repository(Person).add(
        Person(
            show_id=episode.show_id,
            name="Dana",
            role="host",
            aliases=[],
            consent={"granted": True},
        )
    )
    await uow.commit()
    uow.session.expunge(person)
    await uow.repo(SpeakerTurnRepository).add(
        SpeakerTurn(
            episode_id=episode.id,
            cluster="mic:mic0",
            start_s=0.0,
            end_s=1.0,
            origin="model",
            confidence=0.9,
        )
    )
    await uow.repo(PersonMatchRepository).add(
        PersonMatch(
            episode_id=episode.id,
            cluster="mic:mic0",
            person_id=person.id,
            confirmed=True,
        )
    )
    await uow.commit()


async def test_labels_pointer_protocol_and_torn_generation(
    uow: UnitOfWork, episode: Episode, datasets_dir: Path, store: FakeObjectStore
) -> None:
    await _seed_labels(uow, episode)
    service = LabelService(uow, datasets_dir=datasets_dir, store=store)

    first = await service.export(episode.id)
    assert first.directory is None
    assert first.generation is not None
    assert store.objects[labels_current_key(PREFIX)].decode() == first.generation

    current = await load_current_labels(store, PREFIX)
    assert current is not None
    assert current.generation == first.generation
    assert current.manifest["generation"] == first.generation
    assert set(current.files) == {"turns.rttm", "turns.uem", "people.json", "faces.json"}
    for name, data in current.files.items():
        digest = current.manifest["files"][name]
        assert digest["sha256"] == hashlib.sha256(data).hexdigest()
        assert digest["bytes"] == len(data)

    # A torn generation (files written, pointer not flipped) is invisible.
    torn = "torn-generation"
    store.objects[f"{PREFIX}/labels/{torn}/turns.rttm"] = b"torn bytes\n"
    still = await load_current_labels(store, PREFIX)
    assert still is not None and still.generation == first.generation

    # A second export flips the pointer; readers now see the new generation.
    await uow.repo(SpeakerTurnRepository).add(
        SpeakerTurn(
            episode_id=episode.id,
            cluster="mic:mic0",
            start_s=1.0,
            end_s=2.0,
            origin="model",
            confidence=0.9,
        )
    )
    await uow.commit()
    second = await service.export(episode.id)
    assert second.generation is not None and second.generation != first.generation
    current = await load_current_labels(store, PREFIX)
    assert current is not None and current.generation == second.generation
    assert current.files["turns.rttm"].count(b"SPEAKER") == 2


# ------------------------------------------------------------ transcribe


@dataclass
class FakeTranscriber:
    name: str = "faster-whisper"
    model: str = "fake-whisper"
    language: str | None = "he"
    duration_s: float = 2.4
    segments: tuple[TranscriptSegment, ...] = ()

    def transcribe(self, audio: Path, *, language: str | None) -> Transcript:
        return Transcript(
            language=language or self.language,
            duration_s=self.duration_s,
            segments=self.segments,
        )


def _factory_for(transcriber: Transcriber):
    def factory(backend: str, artifacts: AsrArtifacts, device: str) -> Transcriber:
        return transcriber

    return factory


def _install_transcribe_fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    result = ProbeResult(
        path=Path("program.mp4"),
        format_name="mp4",
        duration_s=2.4,
        size_bytes=1,
        video=VideoInfo(index=0, codec="h264", width=640, height=360, fps=25.0),
        audio=AudioInfo(index=1, codec="aac", sample_rate=48_000, channels=2),
    )

    async def fake_probe(path: Path | str) -> ProbeResult:
        return result

    def fake_extract(path: Path | str, destination: Path | str, **kwargs: object) -> Path:
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"RIFF stub")
        return target

    monkeypatch.setattr(transcribe_module, "probe_async", fake_probe)
    monkeypatch.setattr(transcribe_module, "extract_wav", fake_extract)


async def _seed_transcribe_episode(
    uow: UnitOfWork, datasets_dir: Path, store: FakeObjectStore
) -> Episode:
    show = await uow.repository(Show).add(ShowFactory.build(language="he"))
    episode_row = await uow.repository(Episode).add(
        EpisodeFactory.build(
            show_id=show.id, workspace=WORKSPACE, title="Episode One", duration_s=2.4
        )
    )
    media = datasets_dir / "angles" / "program.mp4"
    media.parent.mkdir(parents=True, exist_ok=True)
    media.write_bytes(b"fake media")
    store.objects["datasets/angles/program.mp4"] = b"fake media"
    await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode_row.id,
            kind="angle",
            key="program",
            path="angles/program.mp4",
            role="program",
        )
    )
    await uow.commit()
    uow.session.expunge(show)
    uow.session.expunge(episode_row)
    return episode_row


def _transcriber(text: str) -> FakeTranscriber:
    return FakeTranscriber(
        segments=(TranscriptSegment(0.0, 1.0, text), TranscriptSegment(1.1, 2.3, "Second."))
    )


async def _pointer(uow: UnitOfWork, episode_id: UUID) -> tuple[int, str, str]:
    row = await uow.repository(Episode).get(episode_id)
    assert row is not None
    return (
        int(row.transcript_generation or 0),
        row.transcript_sha256 or "",
        row.captions_sha256 or "",
    )


async def test_transcribe_publishes_generation_and_flips_pointer(
    uow: UnitOfWork, datasets_dir: Path, store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    episode = await _seed_transcribe_episode(uow, datasets_dir, store)
    _install_transcribe_fakes(monkeypatch)

    outcome = await TranscribeService(
        uow,
        datasets_dir=datasets_dir,
        transcriber_factory=_factory_for(_transcriber("Hello there.")),
        store=store,
    ).transcribe(episode.id)

    assert outcome.segment_count == 2
    generation, transcript_sha, captions_sha = await _pointer(uow, episode.id)
    assert generation == 1
    assert store.objects[transcript_key(PREFIX, 1)]
    assert store.objects[captions_key(PREFIX, 1)]
    assert hashlib.sha256(store.objects[transcript_key(PREFIX, 1)]).hexdigest() == transcript_sha
    assert hashlib.sha256(store.objects[captions_key(PREFIX, 1)]).hexdigest() == captions_sha
    assert store.staging_keys() == []
    # Local fixed-path artifacts were not written in s3 mode.
    assert not (datasets_dir / WORKSPACE / "analysis" / "transcript.json").exists()
    assert not (datasets_dir / WORKSPACE / "analysis" / "captions.srt").exists()


class _FailSrtPutStore(FakeObjectStore):
    fail_srt_put = False

    async def put_stream(
        self, key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        if self.fail_srt_put and ".staging-" in key and key.endswith(".srt"):
            raise StorageError("object storage operation failed")
        return await super().put_stream(key, stream, size_hint=size_hint)


async def test_transcribe_failed_second_put_keeps_previous_generation(
    uow: UnitOfWork, datasets_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _FailSrtPutStore()
    episode = await _seed_transcribe_episode(uow, datasets_dir, store)
    _install_transcribe_fakes(monkeypatch)
    service = TranscribeService(
        uow,
        datasets_dir=datasets_dir,
        transcriber_factory=_factory_for(_transcriber("First.")),
        store=store,
    )
    await service.transcribe(episode.id)
    before = await _pointer(uow, episode.id)
    assert before[0] == 1
    first_srt = store.objects[captions_key(PREFIX, 1)]

    store.fail_srt_put = True
    with pytest.raises(StorageError):
        await TranscribeService(
            uow,
            datasets_dir=datasets_dir,
            transcriber_factory=_factory_for(_transcriber("Second.")),
            store=store,
        ).transcribe(episode.id)

    assert await _pointer(uow, episode.id) == before
    assert store.objects[captions_key(PREFIX, 1)] == first_srt
    assert transcript_key(PREFIX, 2) not in store.objects
    assert captions_key(PREFIX, 2) not in store.objects
    assert store.staging_keys() == []


class _FlipGenerationStore(FakeObjectStore):
    """Flips the DB pointer mid-publish, simulating a concurrent publisher."""

    def __init__(self, uow: UnitOfWork, episode_id: UUID) -> None:
        super().__init__()
        self._uow = uow
        self._episode_id = episode_id
        self.armed = False

    async def put_stream(
        self, key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        result = await super().put_stream(key, stream, size_hint=size_hint)
        if self.armed and ".staging-" in key:
            self.armed = False
            row = await self._uow.repository(Episode).get(self._episode_id)
            assert row is not None
            row.transcript_generation = 41
            await self._uow.commit()
        return result


async def test_transcribe_concurrent_flip_conflicts_without_publishing(
    uow: UnitOfWork, datasets_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _FlipGenerationStore(uow, uuid4())
    episode = await _seed_transcribe_episode(uow, datasets_dir, store)
    _install_transcribe_fakes(monkeypatch)
    store._episode_id = episode.id
    await TranscribeService(
        uow,
        datasets_dir=datasets_dir,
        transcriber_factory=_factory_for(_transcriber("First.")),
        store=store,
    ).transcribe(episode.id)
    assert (await _pointer(uow, episode.id))[0] == 1

    store.armed = True
    with pytest.raises(ConflictError, match="another transcription published"):
        await TranscribeService(
            uow,
            datasets_dir=datasets_dir,
            transcriber_factory=_factory_for(_transcriber("Second.")),
            store=store,
        ).transcribe(episode.id)

    generation, _, _ = await _pointer(uow, episode.id)
    assert generation == 41
    assert transcript_key(PREFIX, 2) not in store.objects
    assert captions_key(PREFIX, 2) not in store.objects
    assert store.staging_keys() == []


# ------------------------------------------------------------ analysis artifacts


async def test_asd_failure_payload_and_backfill_read_from_the_store(
    uow: UnitOfWork, datasets_dir: Path, store: FakeObjectStore
) -> None:
    show = await uow.repository(Show).add(ShowFactory.build())
    episode = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace=WORKSPACE)
    )
    source = await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode.id, kind="angle", key="cam-1", path="angles/cam-1.mp4"
        )
    )
    track = await uow.repo(FaceTrackRepository).add(
        FaceTrack(
            episode_id=episode.id,
            source_id=source.id,
            start_s=0.0,
            end_s=2.0,
            cx=0.5,
            cy=0.4,
            w=0.2,
            h=0.2,
            cluster="cam-1:c1",
            quality=0.7,
        )
    )
    turn = await uow.repo(SpeakerTurnRepository).add(
        SpeakerTurn(
            episode_id=episode.id,
            cluster="S0",
            start_s=0.0,
            end_s=1.0,
            origin="model",
            confidence=1.0,
            asd_score=0.9,
        )
    )
    await uow.commit()
    episode_id, source_id, track_id, turn_id = episode.id, source.id, track.id, turn.id
    service = TrackService(uow, datasets_dir=datasets_dir, store=store)

    await service._record_asd_failure(  # noqa: SLF001
        episode_id,
        episode=episode,
        sources=[source],
        error_type="RuntimeError",
        message="boom",
    )
    payload = json.loads(store.objects[analysis_key(PREFIX, "asd.json")])
    assert payload["error"] == {"type": "RuntimeError", "message": "boom"}
    refreshed = await uow.repo(SpeakerTurnRepository).get(turn_id)
    assert refreshed is not None and refreshed.asd_score is None

    # Backfill resolves the same object through the store and re-links.
    store.objects[analysis_key(PREFIX, "asd.json")] = json.dumps(
        {
            "source_id": str(source_id),
            "fps": 25,
            "tracks": [
                {
                    "source_id": str(source_id),
                    "track_id": str(track_id),
                    "frame_scores": [0.2, 0.6, 0.4],
                }
            ],
            "scores": [],
        }
    ).encode()
    linked = await service.backfill_asd_face_tracks(episode_id)
    assert linked == 1
    refreshed = await uow.repo(SpeakerTurnRepository).get(turn_id)
    assert refreshed is not None and refreshed.asd_score == pytest.approx(0.6)


async def test_voiceprints_round_trip_through_the_store(
    uow: UnitOfWork, datasets_dir: Path, store: FakeObjectStore
) -> None:
    service = TrackService(uow, datasets_dir=datasets_dir, store=store)
    entries = [{"cluster": "S0", "model": "fake", "dim": 192, "vector": [0.0] * 192}]
    await service._write_analysis(  # noqa: SLF001
        "voiceprints.json", entries, root=datasets_dir / WORKSPACE, workspace_prefix=PREFIX
    )
    loaded = await load_voiceprint_entries_from_store(store, PREFIX)
    assert loaded == entries
    assert await load_voiceprint_entries_from_store(store, "datasets/nowhere") is None


async def test_thumbnail_written_to_store_and_served(
    uow: UnitOfWork,
    datasets_dir: Path,
    store: FakeObjectStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    show = await uow.repository(Show).add(ShowFactory.build())
    episode = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace=WORKSPACE)
    )
    source = await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode.id, kind="angle", key="cam-1", path="angles/cam-1.mp4"
        )
    )
    track = await uow.repo(FaceTrackRepository).add(
        FaceTrack(
            episode_id=episode.id,
            source_id=source.id,
            start_s=0.0,
            end_s=2.0,
            cx=0.5,
            cy=0.4,
            w=0.2,
            h=0.2,
            cluster="cam-1:c1",
            quality=0.7,
        )
    )
    await uow.commit()
    track_id = track.id

    async def fake_write(video: Any, output: Any, **kwargs: Any) -> Path:
        target = Path(output)
        target.write_bytes(b"\xff\xd8fake-jpeg")
        return target

    monkeypatch.setattr("app.services.tracks.write_thumbnail_async", fake_write)
    service = TrackService(uow, datasets_dir=datasets_dir, store=store)
    draft = _TrackDraft(
        id=track_id,
        source_id=source.id,
        cluster="cam-1:c1",
        start_s=0.0,
        end_s=2.0,
        cx=0.5,
        cy=0.4,
        w=0.2,
        h=0.2,
        quality=0.7,
        frame_width=640,
        frame_height=360,
    )
    await service._write_thumbnails(  # noqa: SLF001
        datasets_dir / WORKSPACE,
        [draft],
        {source.id: datasets_dir / "angles" / "cam-1.mp4"},
        workspace_prefix=PREFIX,
    )
    key = analysis_key(PREFIX, f"thumbs/{track_id}.jpg")
    assert store.objects[key] == b"\xff\xd8fake-jpeg"

    handle = await service.thumbnail_handle(track_id)
    assert isinstance(handle, ThumbnailHandle)
    assert handle.path is None and handle.key == key

    async def override_uow() -> AsyncIterator[UnitOfWork]:
        yield uow

    def override_service() -> TrackService:
        return TrackService(uow, datasets_dir=datasets_dir, store=store)

    app.dependency_overrides[get_uow] = override_uow
    app.dependency_overrides[get_track_service] = override_service
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get(f"/api/face-tracks/{track_id}/thumb")
        assert response.status_code == 200, response.text
        assert response.content == b"\xff\xd8fake-jpeg"
        assert "max-age=300" in response.headers["cache-control"]
    finally:
        app.dependency_overrides.clear()


async def _draft(
    uow: UnitOfWork, episode: Episode, source: Source
) -> _TrackDraft:
    track = await uow.repo(FaceTrackRepository).add(
        FaceTrack(
            episode_id=episode.id,
            source_id=source.id,
            start_s=0.0,
            end_s=2.0,
            cx=0.5,
            cy=0.4,
            w=0.2,
            h=0.2,
            cluster="cam-1:c1",
            quality=0.7,
        )
    )
    return _TrackDraft(
        id=track.id,
        source_id=source.id,
        cluster="cam-1:c1",
        start_s=0.0,
        end_s=2.0,
        cx=0.5,
        cy=0.4,
        w=0.2,
        h=0.2,
        quality=0.7,
        frame_width=640,
        frame_height=360,
    )


async def test_thumbnail_put_failure_does_not_abort_detection(
    uow: UnitOfWork,
    datasets_dir: Path,
    store: FakeObjectStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    show = await uow.repository(Show).add(ShowFactory.build())
    episode = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace=WORKSPACE)
    )
    source = await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode.id, kind="angle", key="cam-1", path="angles/cam-1.mp4"
        )
    )
    first = await _draft(uow, episode, source)
    second = await _draft(uow, episode, source)
    await uow.commit()
    failing_key = analysis_key(PREFIX, f"thumbs/{first.id}.jpg")

    async def fake_write(video: Any, output: Any, **kwargs: Any) -> Path:
        target = Path(output)
        target.write_bytes(b"\xff\xd8fake-jpeg")
        return target

    monkeypatch.setattr("app.services.tracks.write_thumbnail_async", fake_write)
    original_put = store.put_stream

    async def flaky_put(
        key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        if key == failing_key:
            raise StorageError("object storage operation failed")
        return await original_put(key, stream, size_hint=size_hint)

    monkeypatch.setattr(store, "put_stream", flaky_put)
    service = TrackService(uow, datasets_dir=datasets_dir, store=store)

    # Detection completion must not depend on one thumbnail PUT succeeding.
    await service._write_thumbnails(  # noqa: SLF001
        datasets_dir / WORKSPACE,
        [first, second],
        {source.id: datasets_dir / "angles" / "cam-1.mp4"},
        workspace_prefix=PREFIX,
    )

    assert failing_key not in store.objects
    assert store.objects[analysis_key(PREFIX, f"thumbs/{second.id}.jpg")] == (
        b"\xff\xd8fake-jpeg"
    )


async def test_thumbnail_range_contract(
    uow: UnitOfWork, datasets_dir: Path, store: FakeObjectStore
) -> None:
    show = await uow.repository(Show).add(ShowFactory.build())
    episode = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace=WORKSPACE)
    )
    source = await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode.id, kind="angle", key="cam-1", path="angles/cam-1.mp4"
        )
    )
    track = await uow.repo(FaceTrackRepository).add(
        FaceTrack(
            episode_id=episode.id,
            source_id=source.id,
            start_s=0.0,
            end_s=2.0,
            cx=0.5,
            cy=0.4,
            w=0.2,
            h=0.2,
            cluster="cam-1:c1",
            quality=0.7,
        )
    )
    await uow.commit()
    body = b"\xff\xd8fake-jpeg-body"
    store.objects[analysis_key(PREFIX, f"thumbs/{track.id}.jpg")] = body

    async def override_uow() -> AsyncIterator[UnitOfWork]:
        yield uow

    def override_service() -> TrackService:
        return TrackService(uow, datasets_dir=datasets_dir, store=store)

    app.dependency_overrides[get_uow] = override_uow
    app.dependency_overrides[get_track_service] = override_service
    url = f"/api/face-tracks/{track.id}/thumb"
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            huge = "9" * 5000
            for header in (f"bytes={huge}-", f"bytes=0-{huge}", "bytes=0-1,3-4"):
                response = await client.get(url, headers={"Range": header})
                assert response.status_code == 200, header[:24]
                assert response.content == body
            unsatisfiable = await client.get(
                url, headers={"Range": f"bytes={len(body) + 10}-"}
            )
            assert unsatisfiable.status_code == 416
            assert unsatisfiable.json()["code"] == "RangeNotSatisfiable"
            partial = await client.get(url, headers={"Range": "bytes=0-3"})
            assert partial.status_code == 206
            assert partial.content == body[:4]
    finally:
        app.dependency_overrides.clear()


# ------------------------------------------------------------ speaker FLAC cache


async def test_flac_stale_cache_rejection_reextracts(
    uow: UnitOfWork, datasets_dir: Path, store: FakeObjectStore
) -> None:
    require_ffmpeg()
    show = await uow.repository(Show).add(ShowFactory.build())
    episode = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace=WORKSPACE)
    )
    master = make_video(datasets_dir / "angles" / "prog.mp4", audio=True, duration=1.0)
    store.objects["datasets/angles/prog.mp4"] = master.read_bytes()
    source = await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode.id,
            kind="angle",
            key="prog",
            path="angles/prog.mp4",
            stream_index=1,
        )
    )
    await uow.commit()
    uow.session.expunge(source)
    service = TrackService(uow, datasets_dir=datasets_dir, store=store)
    root = datasets_dir / WORKSPACE
    ref = _SourceRef.of(source)

    local, stream_index = await service._audio_input(  # noqa: SLF001
        root, ref, workspace_prefix=PREFIX
    )
    assert stream_index is None and local.is_file()
    flac_key = audio_cache_key(PREFIX, source.id)
    sidecar_key = audio_cache_sidecar_key(PREFIX, source.id)
    sidecar = json.loads(store.objects[sidecar_key])
    assert sidecar["sha256"] == hashlib.sha256(store.objects[flac_key]).hexdigest()
    assert sidecar["size_bytes"] == len(store.objects[flac_key])
    assert hashlib.sha256(local.read_bytes()).hexdigest() == sidecar["sha256"]

    # Corrupt the bucket object: HEAD size now disagrees with the sidecar, so
    # the next lookup must re-extract instead of trusting existence.
    store.objects[flac_key] = store.objects[flac_key] + b"stale"
    again, _ = await service._audio_input(root, ref, workspace_prefix=PREFIX)  # noqa: SLF001
    assert again == local
    sidecar = json.loads(store.objects[sidecar_key])
    assert sidecar["sha256"] == hashlib.sha256(store.objects[flac_key]).hexdigest()
    assert sidecar["size_bytes"] == len(store.objects[flac_key])
    assert hashlib.sha256(local.read_bytes()).hexdigest() == sidecar["sha256"]


async def test_flac_same_size_bucket_corruption_is_detected_and_repaired(
    uow: UnitOfWork, datasets_dir: Path, store: FakeObjectStore
) -> None:
    """Regression: HEAD-size-valid but byte-corrupt bucket FLACs must repair.

    Flipping bytes without changing size defeats the HEAD pre-check, so the
    download path must digest-verify against the sidecar and fall through to
    re-extraction instead of handing corrupt audio to decode (and then
    re-downloading the same bad object on every later call).
    """
    require_ffmpeg()
    show = await uow.repository(Show).add(ShowFactory.build())
    episode = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace=WORKSPACE)
    )
    master = make_video(datasets_dir / "angles" / "prog.mp4", audio=True, duration=1.0)
    store.objects["datasets/angles/prog.mp4"] = master.read_bytes()
    source = await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode.id,
            kind="angle",
            key="prog",
            path="angles/prog.mp4",
            stream_index=1,
        )
    )
    await uow.commit()
    uow.session.expunge(source)
    service = TrackService(uow, datasets_dir=datasets_dir, store=store)
    root = datasets_dir / WORKSPACE
    ref = _SourceRef.of(source)
    flac_key = audio_cache_key(PREFIX, source.id)
    sidecar_key = audio_cache_sidecar_key(PREFIX, source.id)

    local, _ = await service._audio_input(root, ref, workspace_prefix=PREFIX)  # noqa: SLF001
    assert hashlib.sha256(local.read_bytes()).hexdigest() == hashlib.sha256(
        store.objects[flac_key]
    ).hexdigest()

    def corrupt_same_size() -> bytes:
        data = bytearray(store.objects[flac_key])
        for index in range(min(len(data), 64)):
            data[index] ^= 0xFF
        assert bytes(data) != store.objects[flac_key]
        store.objects[flac_key] = bytes(data)
        return bytes(data)

    async def assert_repaired(corrupted: bytes) -> None:
        sidecar = json.loads(store.objects[sidecar_key])
        repaired = store.objects[flac_key]
        assert repaired != corrupted
        assert len(repaired) == len(corrupted)
        assert sidecar["sha256"] == hashlib.sha256(repaired).hexdigest()
        assert sidecar["size_bytes"] == len(repaired)
        assert hashlib.sha256(local.read_bytes()).hexdigest() == sidecar["sha256"]
        samples = await decode_audio_async(local)
        assert samples.size > 0

    # Single-stream path: no local copy, so the corrupt object would be
    # downloaded - the digest check must reject it and repair instead.
    corrupted = corrupt_same_size()
    local.unlink()
    repaired_local, _ = await service._audio_input(  # noqa: SLF001
        root, ref, workspace_prefix=PREFIX
    )
    assert repaired_local == local
    await assert_repaired(corrupted)

    # Bulk path: same corruption, repaired through _ensure_audio_caches.
    corrupted = corrupt_same_size()
    local.unlink()
    await service._ensure_audio_caches(root, [ref], workspace_prefix=PREFIX)  # noqa: SLF001
    await assert_repaired(corrupted)

    # And later calls keep returning the repaired copy (no re-download loop).
    again, _ = await service._audio_input(root, ref, workspace_prefix=PREFIX)  # noqa: SLF001
    assert again == local
    sidecar = json.loads(store.objects[sidecar_key])
    assert hashlib.sha256(local.read_bytes()).hexdigest() == sidecar["sha256"]


# ------------------------------------------------------------ build integration


def _install_build_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    result = ProbeResult(
        path=Path("program.mp4"),
        format_name="mp4",
        duration_s=10.0,
        size_bytes=1,
        video=VideoInfo(index=0, codec="h264", width=640, height=360, fps=25.0),
        audio=AudioInfo(index=1, codec="aac", sample_rate=48_000, channels=2),
    )

    async def fake_probe(path: Path | str) -> ProbeResult:
        return result

    monkeypatch.setattr(edit_build_module, "probe_async", fake_probe)


async def test_build_finish_resolves_srt_via_pointer(
    uow: UnitOfWork,
    datasets_dir: Path,
    tmp_path: Path,
    store: FakeObjectStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    _install_build_probe(monkeypatch)
    show = await uow.repository(Show).add(ShowFactory.build())
    srt_text = "1\n00:00:00,500 --> 00:00:02,000\nHello world\n"
    srt_bytes = srt_text.encode()
    episode = await uow.repository(Episode).add(
        EpisodeFactory.build(
            show_id=show.id,
            workspace=WORKSPACE,
            title="Episode One",
            duration_s=10.0,
            transcript_generation=1,
            transcript_sha256=hashlib.sha256(b"{}").hexdigest(),
            captions_sha256=hashlib.sha256(srt_bytes).hexdigest(),
        )
    )
    for key, path, role in (
        ("program", "angles/program.mp4", "program"),
        ("cam-1", "angles/cam-1.mp4", ""),
    ):
        media = datasets_dir / path
        media.parent.mkdir(parents=True, exist_ok=True)
        media.write_bytes(b"fake media")
        store.objects[f"datasets/{path}"] = b"fake media"
        await uow.repo(SourceRepository).add(
            Source(episode_id=episode.id, kind="angle", key=key, path=path, role=role)
        )
    await uow.repo(SpeakerTurnRepository).add(
        SpeakerTurn(
            episode_id=episode.id,
            cluster="S0",
            start_s=0.0,
            end_s=2.5,
            origin="model",
            confidence=1.0,
        )
    )
    await uow.commit()
    store.objects[captions_key(PREFIX, 1)] = srt_bytes

    runner = FakeRunner()
    service = EditBuildService(
        uow,
        datasets_dir=datasets_dir,
        resources_dir=tmp_path / "resources",
        runner=runner,
        store=store,
        resources_store=store,
    )
    outcome = await service.build(episode.id)
    assert outcome.revision == 1

    # The revision itself landed on the store, readable through the service.
    projects = EditProjectService(uow, datasets_dir=datasets_dir, store=store)
    assert await projects.read(episode.id, 1) == json.dumps(runner.project).encode()

    # The finish pass imported the remapped copy staged on local scratch.
    assembly = runner.scripts[1]
    caption_imports = [
        command for command in assembly if command["id"] == "captions.import"
    ]
    assert len(caption_imports) == 1
    remapped = Path(caption_imports[0]["params"]["path"])
    assert remapped.is_file()

    manifest = json.loads(store.objects[manifest_key(PREFIX, 1)])
    assert set(manifest["captions"]) == {
        "applied",
        "font",
        "font_source",
        "size",
        "margin",
        "color",
        "sha256",
    }
    assert manifest["captions"]["applied"] is True
    assert manifest["captions"]["font"] == BUNDLED_FONT_FALLBACK
    assert manifest["captions"]["sha256"] == hashlib.sha256(remapped.read_bytes()).hexdigest()


# ------------------------------------------------------------ ingest + GC interim


def _upload_items(source: Path) -> list[UploadItem]:
    return [
        UploadItem(
            filename=f"bundle/{path.relative_to(source).as_posix()}",
            stream=io.BytesIO(path.read_bytes()),
        )
        for path in sorted(source.rglob("*"))
        if path.is_file()
    ]


async def test_ingest_also_puts_episode_toml_object(
    uow: UnitOfWork, datasets_dir: Path, tmp_path: Path, store: FakeObjectStore
) -> None:
    bundle = make_bundle(datasets_dir / "incoming" / "bundle", angles=1, mics=1)
    show = await ShowService(uow).create(f"Toml {uuid4().hex[:8]}")
    episode = await IngestService(
        uow, datasets_dir=datasets_dir, upload_dir=tmp_path / "uploads", store=store
    ).create_from_upload(show.id, "Toml Episode", _upload_items(bundle))

    prefix = workspace_prefix_for(episode.workspace)
    local_toml = (datasets_dir / episode.workspace / "episode.toml").read_bytes()
    assert store.objects[episode_toml_key(prefix)] == local_toml


async def test_gc_exports_aborts_all_when_datasets_store_unavailable(
    uow: UnitOfWork,
    store: FakeObjectStore,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The session-scoped migration fixture leaves app loggers disabled.
    monkeypatch.setattr(logging.getLogger("dossier.gc"), "disabled", False)
    show = await uow.repository(Show).add(ShowFactory.build())
    await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace=WORKSPACE)
    )
    await uow.commit()
    # Pre-existing aged export unit in the bucket (retention 0 + temp
    # grace 0 in the service below would delete it if the sweep ran).
    episode_id = uuid4()
    generation = uuid4().hex
    marker_key = export_marker_key(episode_id, 1, "old.mp4")
    media_key = export_media_key(episode_id, 1, "old.mp4", generation)
    aged = datetime.now(UTC) - timedelta(days=2)
    store.objects[marker_key] = json.dumps({"generation": generation}).encode()
    store.objects[media_key] = b"media"
    store.last_modified[marker_key] = aged
    store.last_modified[media_key] = aged

    def datasets_unavailable(_config: object) -> ObjectStore:
        raise StorageError("object store is unavailable")

    monkeypatch.setattr("app.storage.datasets_store", datasets_unavailable)
    service = ExportGcService(
        uow,
        retention_days=0,
        temp_grace_days=0,
        exports_store=store,
    )
    with caplog.at_level(logging.WARNING, logger="dossier.gc"):
        result = await service.sweep()

    # Datasets store unavailable: zero deletes, bucket objects survive.
    assert result.deleted == 0
    assert marker_key in store.objects and media_key in store.objects
    assert any("nothing was deleted" in w for w in result.warnings)
    assert "nothing was deleted" in caplog.text


async def test_gc_resources_aborts_all_in_s3_datasets_mode(
    uow: UnitOfWork,
    store: FakeObjectStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aged_key = f"some-show/font/{'c' * 64}/asset.ttf"
    store.objects[aged_key] = b"blob"
    store.last_modified[aged_key] = datetime.now(UTC) - timedelta(days=30)

    def datasets_unavailable(_config: object) -> ObjectStore:
        raise StorageError("object store is unavailable")

    monkeypatch.setattr("app.storage.datasets_store", datasets_unavailable)
    service = ResourceGcService(
        uow,
        grace_days=0,
        resources_store=store,
    )
    result = await service.sweep()

    assert result.deleted == 0
    assert aged_key in store.objects
    assert any(
        "object store is unavailable" in w and "nothing was deleted" in w
        for w in result.warnings
    )


