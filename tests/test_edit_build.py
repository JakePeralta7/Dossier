"""Rough-cut build: command passes, item mapping, revision storage and failure.

The builder tests use a fake runner (a Python object, never a shell) that
records every script and writes a canned project on ``file.saveAs``. The
service tests add real Postgres rows through the test UoW and a fake probe, so
the whole plan -> build -> finish -> QC -> store path runs without media or the
FilmCraft binary. One optional integration test drives the real CLI on a
synthetic clip.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from app.annotate.srt import Cue, parse_srt
from app.config import settings
from app.core.exceptions import InvalidOperationError
from app.edit.build import (
    DEFAULT_TIMEOUT_S,
    BuiltProject,
    CaptionRequest,
    FinishRequest,
    MediaImport,
    RoughCutBuilder,
    SequenceSettings,
)
from app.edit.captions import BUNDLED_FONT_FALLBACK, CaptionStyle
from app.edit.commands import command_hash
from app.edit.errors import FilmCraftCommandError, FilmCraftError
from app.edit.plan import FrameTarget, RoughCutPlan, TurnSpan, build_plan
from app.edit.qc import QC_TIMEOUT_S, render_stills
from app.edit.runner import FilmCraftRunner
from app.edit.ticks import seconds_to_ticks, ticks_to_seconds
from app.media.probe import AudioInfo, ProbeResult, VideoInfo
from app.models.episode import Episode
from app.models.person import Person
from app.models.person_match import PersonMatch
from app.models.seat import Seat
from app.models.show import Show
from app.models.show_resource import ShowResource
from app.models.source import Source
from app.models.speaker_turn import SpeakerTurn
from app.repositories.episode import SourceRepository
from app.repositories.person import SeatRepository
from app.repositories.resource import ResourceRepository
from app.repositories.track import PersonMatchRepository, SpeakerTurnRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services import edit_build as edit_build_module
from app.services.edit_build import EditBuildService
from app.services.edit_projects import EditProjectService
from app.services.paths import (
    captions_key,
    edit_dir,
    manifest_key,
    workspace_prefix_for,
)
from app.storage.base import StorageCapabilities
from app.storage.cache import WorkingSetCache
from tests.factories import EpisodeFactory, ShowFactory
from tests.fakes import FakeObjectStore
from tests.filmcraft_fakes import FakeRunner

WORKSPACE = "episodes/ep-one"
PREFIX = workspace_prefix_for(WORKSPACE)
PERSON_A = UUID("01a251e0-0000-7000-8000-000000000001")
PERSON_B = UUID("01a251e0-0000-7000-8000-000000000002")

SEQUENCE = SequenceSettings(name="Rough cut", width=640, height=360, fps=25.0, sample_rate=48_000)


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


def rough_plan(*, fps: float = 25.0) -> RoughCutPlan:
    return build_plan(
        turns=[TurnSpan("S0", 0.0, 1.0), TurnSpan("S1", 1.0, 2.5)],
        matches={"S0": PERSON_A, "S1": PERSON_B},
        seats={PERSON_A: ["cam-1"], PERSON_B: ["cam-2"]},
        angles=["cam-1", "cam-2", "program"],
        program="program",
        duration_s=10.0,
        fps=fps,
    )


def media_imports(tmp_path: Path) -> tuple[MediaImport, ...]:
    return (
        MediaImport(key="cam-1", path="angles/cam-1.mp4", media_path=tmp_path / "cam-1.mp4"),
        MediaImport(key="cam-2", path="angles/cam-2.mp4", media_path=tmp_path / "cam-2.mp4"),
        MediaImport(
            key="program",
            path="angles/program.mp4",
            media_path=tmp_path / "program.mp4",
        ),
    )


async def run_builder(
    runner: FakeRunner, staging: Path, *, plan: RoughCutPlan | None = None
) -> BuiltProject:
    builder = RoughCutBuilder(runner, staging=staging, timeout_s=5)
    return await builder.build(
        plan if plan is not None else rough_plan(),
        imports=media_imports(staging.parent),
        audio_key="program",
        sequence=SEQUENCE,
        project_name="Episode One",
    )


# --------------------------------------------------------------- builder


def test_the_cli_timeout_budgets_fit_the_task_timeouts() -> None:
    # Cross-file invariant (merged with the former export-file deadlines
    # test): every inner per-call budget must leave room inside the
    # queue-task timeout registered for its job. Budgets come from the
    # defaults/settings actually used; limits come from the registry.
    import app.queue.tasks  # noqa: F401 - importing it registers every task
    from app.queue.registry import TASK_REGISTRY

    # Three script passes plus at most four QC stills fit filmcraft_build.
    build_budget_s = DEFAULT_TIMEOUT_S * 3 + QC_TIMEOUT_S * 4
    assert build_budget_s < TASK_REGISTRY.get("filmcraft_build").timeout_s
    render_budget_s = settings.render_still_timeout_s * settings.render_max_stills
    assert render_budget_s < TASK_REGISTRY.get("filmcraft_render").timeout_s
    assert settings.export_timeout_s < TASK_REGISTRY.get("filmcraft_export").timeout_s


async def test_builder_emits_the_exact_command_sequence(tmp_path: Path) -> None:
    runner = FakeRunner()
    staging = tmp_path / "stage.fcproj"

    built = await run_builder(runner, staging)

    first, second = runner.scripts
    assert [command["id"] for command in first] == [
        "file.newProject",
        "file.import",
        "file.import",
        "file.import",
        "file.saveAs",
    ]
    assert first[0]["params"] == {"name": "Episode One"}
    assert [command["params"]["paths"] for command in first[1:4]] == [
        [str(tmp_path / "cam-1.mp4")],
        [str(tmp_path / "cam-2.mp4")],
        [str(tmp_path / "program.mp4")],
    ]
    import_path = staging.with_name(f"{staging.stem}.import{staging.suffix}")
    assert first[-1]["params"] == {"path": str(import_path)}

    assert [command["id"] for command in second] == [
        "file.open",
        "file.newSequence",
        "timeline.place",
        "timeline.place",
        "timeline.place",
        "timeline.place",
        "file.saveAs",
    ]
    assert second[0]["params"] == {"path": str(import_path)}
    assert second[1]["params"] == {
        "name": "Rough cut",
        "width": 640,
        "height": 360,
        "fps": 25.0,
        "sampleRate": 48_000,
        "video": 1,
        "audio": 1,
    }
    assert second[-1]["params"] == {"path": str(staging)}

    assert built.content == json.dumps(runner.project).encode("utf-8")
    assert built.command_hash == command_hash(built.passes)
    assert built.filmcraft_version == "0.21.1"


async def test_builder_places_video_on_v1_and_program_audio_on_a1(
    tmp_path: Path,
) -> None:
    runner = FakeRunner()
    await run_builder(runner, tmp_path / "stage.fcproj")

    second = runner.scripts[1]
    video0, audio0, video1, audio1 = (command["params"] for command in second[2:6])
    one_second = ticks_to_seconds(seconds_to_ticks(1.0))

    assert (video0["track"], video0["video"], video0["audio"]) == ("V1", True, False)
    assert (audio0["track"], audio0["video"], audio0["audio"]) == ("A1", False, True)
    # Import order is cam-1, cam-2, program: items 1, 2, 3.
    assert (video0["item"], audio0["item"]) == (1, 3)
    assert (video1["item"], audio1["item"]) == (2, 3)

    # Both tracks of a cut share the output time, source in and duration.
    assert video0["seconds"] == audio0["seconds"] == 0.0
    assert video0["sourceIn"] == audio0["sourceIn"] == {"seconds": 0.0}
    assert video0["duration"] == audio0["duration"] == {"seconds": one_second}
    # The second cut is placed back to back, not at its wall-clock position.
    assert video1["seconds"] == audio1["seconds"] == one_second
    assert video1["sourceIn"] == {"seconds": 1.0}


async def test_builder_omits_audio_when_no_audio_source_exists(
    tmp_path: Path,
) -> None:
    runner = FakeRunner()
    builder = RoughCutBuilder(runner, staging=tmp_path / "stage.fcproj", timeout_s=5)

    await builder.build(
        rough_plan(),
        imports=media_imports(tmp_path),
        audio_key="",
        sequence=SEQUENCE,
        project_name="Episode One",
    )

    places = [
        command["params"] for command in runner.scripts[1] if command["id"] == "timeline.place"
    ]
    assert len(places) == 2
    assert all(params["track"] == "V1" for params in places)


async def test_command_hash_is_stable_across_staging_paths(tmp_path: Path) -> None:
    first = await run_builder(FakeRunner(), tmp_path / "one.fcproj")
    second = await run_builder(FakeRunner(), tmp_path / "two.fcproj")

    assert first.command_hash == second.command_hash
    assert first.content == second.content


class ErrorImportRunner(FakeRunner):
    async def run_script(
        self,
        commands: Iterable[Mapping[str, Any]],
        *,
        timeout_s: float,
        log_path: Path | None = None,
    ) -> list[dict[str, Any]]:
        results = await super().run_script(commands, timeout_s=timeout_s, log_path=log_path)
        results[1]["result"] = {"errors": ["cannot read media"], "items": []}
        return results


async def test_a_failed_import_result_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FilmCraftError, match="cannot read media"):
        await run_builder(ErrorImportRunner(), tmp_path / "stage.fcproj")


class EmptyItemsRunner(FakeRunner):
    async def run_script(
        self,
        commands: Iterable[Mapping[str, Any]],
        *,
        timeout_s: float,
        log_path: Path | None = None,
    ) -> list[dict[str, Any]]:
        results = await super().run_script(commands, timeout_s=timeout_s, log_path=log_path)
        results[1]["result"] = {"errors": [], "items": []}
        return results


async def test_an_import_without_an_item_id_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FilmCraftError, match="returned no item id"):
        await run_builder(EmptyItemsRunner(), tmp_path / "stage.fcproj")


class BadItemRunner(FakeRunner):
    async def run_script(
        self,
        commands: Iterable[Mapping[str, Any]],
        *,
        timeout_s: float,
        log_path: Path | None = None,
    ) -> list[dict[str, Any]]:
        results = await super().run_script(commands, timeout_s=timeout_s, log_path=log_path)
        results[1]["result"] = {"errors": [], "items": ["not-an-id"]}
        return results


async def test_a_non_integer_item_id_is_a_filmcraft_error(tmp_path: Path) -> None:
    with pytest.raises(FilmCraftError, match="non-integer item id"):
        await run_builder(BadItemRunner(), tmp_path / "stage.fcproj")


async def test_a_failing_cli_line_propagates(tmp_path: Path) -> None:
    runner = FakeRunner(fail_on=(0, 2))

    with pytest.raises(FilmCraftCommandError, match="file.import"):
        await run_builder(runner, tmp_path / "stage.fcproj")


@pytest.mark.parametrize(
    ("project", "message"),
    [
        ({"format": "filmcraft.project", "schema_version": 18}, "schema_version"),
        ({"format": "", "schema_version": 19}, "format"),
        ({"format": "filmcraft.project"}, "schema_version"),
    ],
)
async def test_the_saved_project_must_be_v19(
    tmp_path: Path, project: dict[str, Any], message: str
) -> None:
    with pytest.raises(FilmCraftError, match=message):
        await run_builder(FakeRunner(project=project), tmp_path / "stage.fcproj")


async def test_a_missing_saved_project_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FilmCraftError, match="did not save"):
        await run_builder(FakeRunner(save=False), tmp_path / "stage.fcproj")


async def test_an_empty_plan_is_rejected_before_the_cli(tmp_path: Path) -> None:
    runner = FakeRunner()
    empty = build_plan(
        turns=[],
        matches={},
        seats={},
        angles=["program"],
        program="program",
        duration_s=10.0,
        fps=25.0,
    )

    with pytest.raises(FilmCraftError, match="no cuts"):
        await run_builder(runner, tmp_path / "stage.fcproj", plan=empty)
    assert runner.scripts == []


# --------------------------------------------------------------- service


@pytest.fixture
def datasets_dir(tmp_path: Path) -> Path:
    return tmp_path / "datasets"


@pytest.fixture
def resources_dir(tmp_path: Path) -> Path:
    return tmp_path / "resources"


@pytest.fixture
def runner() -> FakeRunner:
    return FakeRunner()


@pytest.fixture
def fake_store() -> FakeObjectStore:
    return FakeObjectStore()


@pytest.fixture
def service(
    uow: UnitOfWork,
    datasets_dir: Path,
    resources_dir: Path,
    runner: FakeRunner,
    fake_store: FakeObjectStore,
) -> EditBuildService:
    return EditBuildService(
        uow,
        datasets_dir=datasets_dir,
        resources_dir=resources_dir,
        runner=runner,
        store=fake_store,
        resources_store=fake_store,
    )


@pytest.fixture
async def episode(uow: UnitOfWork) -> Episode:
    show = await uow.repository(Show).add(ShowFactory.build())
    row = await uow.repository(Episode).add(
        EpisodeFactory.build(
            show_id=show.id,
            workspace=WORKSPACE,
            title="Episode One",
            duration_s=10.0,
        )
    )
    await uow.commit()
    uow.session.expunge(show)
    uow.session.expunge(row)
    return row


def media_file(datasets_dir: Path, relative: str) -> Path:
    path = datasets_dir / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(f"fake media:{relative}".encode())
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
    sha256: str = "",
    store: FakeObjectStore | None = None,
) -> Source:
    media_file(datasets_dir, path)
    data = (datasets_dir / path).read_bytes()
    if store is not None:
        store.objects[f"datasets/{path}"] = data
    sha256 = hashlib.sha256(data).hexdigest()
    return await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode.id,
            kind=kind,
            key=key,
            path=path,
            role=role,
            sha256=sha256,
        )
    )


async def add_person(uow: UnitOfWork, show_id: UUID, name: str) -> Person:
    return await uow.repository(Person).add(Person(show_id=show_id, name=name))


async def add_seat(uow: UnitOfWork, person_id: UUID, camera: str) -> Seat:
    return await uow.repo(SeatRepository).add(
        Seat(person_id=person_id, camera_key=camera, cx=0.5, cy=0.5, confidence=1.0)
    )


async def add_turn(
    uow: UnitOfWork, episode: Episode, cluster: str, start: float, end: float
) -> SpeakerTurn:
    return await uow.repo(SpeakerTurnRepository).add(
        SpeakerTurn(episode_id=episode.id, cluster=cluster, start_s=start, end_s=end)
    )


async def add_match(
    uow: UnitOfWork,
    episode: Episode,
    cluster: str,
    person_id: UUID,
    *,
    confirmed: bool = True,
) -> PersonMatch:
    return await uow.repo(PersonMatchRepository).add(
        PersonMatch(
            episode_id=episode.id,
            cluster=cluster,
            person_id=person_id,
            score=1.0,
            margin=1.0,
            method="human",
            confirmed=confirmed,
        )
    )


async def add_resource(
    uow: UnitOfWork,
    episode: Episode,
    resources_dir: Path,
    *,
    kind: str,
    name: str,
    mime: str = "image/png",
    details: dict[str, Any] | None = None,
    write: bool = True,
    store: FakeObjectStore | None = None,
) -> ShowResource:
    """Insert one catalog row and (by default) its blob under resources_dir."""

    filename = f"{name.lower().replace(' ', '-')}.bin"
    data = f"{kind}:{name}".encode()
    sha256 = hashlib.sha256(data).hexdigest()
    relative = f"{episode.show_id}/{kind}/{sha256}/{filename}"
    path = resources_dir / relative
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if store is not None:
            store.objects[relative] = data
    return await uow.repo(ResourceRepository).add(
        ShowResource(
            show_id=episode.show_id,
            kind=kind,
            name=name,
            filename=filename,
            mime=mime,
            size_bytes=len(data),
            sha256=sha256,
            storage_path=relative,
            details=details or {},
        )
    )


async def write_captions(store: FakeObjectStore, uow: UnitOfWork, episode: Episode) -> bytes:
    """Publish the captions generation the build pointer resolves."""

    data = b"1\n00:00:00,500 --> 00:00:02,000\nHello world\n"
    store.objects[captions_key(PREFIX, 1)] = data
    row = await uow.repository(Episode).require(episode.id)
    row.transcript_generation = 1
    row.captions_sha256 = hashlib.sha256(data).hexdigest()
    await uow.commit()
    return data


def install_probe(
    monkeypatch: pytest.MonkeyPatch,
    *,
    duration: float = 10.0,
    fps: float = 25.0,
    width: int = 640,
    height: int = 360,
    sample_rate: int = 48_000,
    audio: bool = True,
) -> None:
    result = ProbeResult(
        path=Path("program.mp4"),
        format_name="mp4",
        duration_s=duration,
        size_bytes=1,
        video=VideoInfo(index=0, codec="h264", width=width, height=height, fps=fps),
        audio=(
            AudioInfo(index=1, codec="aac", sample_rate=sample_rate, channels=2) if audio else None
        ),
    )

    async def fake_probe(path: Path | str) -> ProbeResult:
        return result

    monkeypatch.setattr(edit_build_module, "probe_async", fake_probe)


@pytest.fixture
async def seeded(
    uow: UnitOfWork, episode: Episode, datasets_dir: Path, fake_store: FakeObjectStore
) -> dict[str, Any]:
    dana = await add_person(uow, episode.show_id, "Dana")
    noa = await add_person(uow, episode.show_id, "Noa")
    program = await add_source(
        uow,
        episode,
        datasets_dir,
        key="program",
        path="angles/program.mp4",
        role="program",
        sha256="p" * 64,
        store=fake_store,
    )
    cam1 = await add_source(
        uow,
        episode,
        datasets_dir,
        key="cam-1",
        path="angles/cam-1.mp4",
        sha256="1" * 64,
        store=fake_store,
    )
    cam2 = await add_source(
        uow,
        episode,
        datasets_dir,
        key="cam-2",
        path="angles/cam-2.mp4",
        sha256="2" * 64,
        store=fake_store,
    )
    mic = await add_source(
        uow,
        episode,
        datasets_dir,
        kind="mic",
        key="mic-1",
        path="audio/mic-1.wav",
        sha256="m" * 64,
        store=fake_store,
    )
    await add_seat(uow, dana.id, "cam-1")
    await add_seat(uow, noa.id, "cam-2")
    await add_turn(uow, episode, "S0", 0.0, 1.0)
    await add_turn(uow, episode, "S1", 1.0, 2.5)
    await add_turn(uow, episode, "S0", 20.0, 21.0)  # past the source duration
    await add_match(uow, episode, "S0", dana.id)
    await add_match(uow, episode, "S1", noa.id)
    await uow.commit()
    return {
        "dana": dana,
        "noa": noa,
        "program": program,
        "cam1": cam1,
        "cam2": cam2,
        "mic": mic,
    }


async def test_service_cuts_by_seat_and_stores_one_revision(
    service: EditBuildService,
    uow: UnitOfWork,
    episode: Episode,
    seeded: dict[str, Any],
    datasets_dir: Path,
    runner: FakeRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_probe(monkeypatch)

    outcome = await service.build(episode.id)

    assert (outcome.revision, outcome.cut_count, outcome.skipped_count) == (1, 2, 1)
    projects = EditProjectService(uow, store=service._store)
    head = await projects.head(episode.id)
    assert head is not None and head.head_revision == 1
    # The stored bytes are exactly what the fake CLI saved.
    assert await projects.read(episode.id, 1) == json.dumps(runner.project).encode("utf-8")

    # Seats chose cam-1 then cam-2; the program supplies audio for both cuts.
    second = runner.scripts[1]
    video_items = [
        command["params"]["item"]
        for command in second
        if command["id"] == "timeline.place" and command["params"]["track"] == "V1"
    ]
    audio_items = [
        command["params"]["item"]
        for command in second
        if command["id"] == "timeline.place" and command["params"]["track"] == "A1"
    ]
    assert video_items == [1, 2]
    assert audio_items == [3, 3]

    manifest = json.loads(service._store.objects[manifest_key(PREFIX, 1)].decode("utf-8"))
    assert manifest["episode_id"] == str(episode.id)
    assert manifest["program_angle"] == "program"
    assert manifest["audio_angle"] == "program"
    assert manifest["cut_count"] == 2
    assert manifest["skipped_count"] == 1
    assert manifest["filmcraft_version"] == "0.21.1"
    assert manifest["command_hash"]
    assert manifest["plan_hash"]
    assert manifest["turns_hash"]
    assert manifest["created_at"]
    assert [source["path"] for source in manifest["sources"]] == [
        "angles/cam-1.mp4",
        "angles/cam-2.mp4",
        "angles/program.mp4",
        "audio/mic-1.wav",
    ]
    assert all(source["sha256"] for source in manifest["sources"])
    # No catalog resources and no transcript: no finish media, no captions.
    assert manifest["resources"] == []
    assert manifest["captions"]["applied"] is False
    assert manifest["qc"]["passed"] is True
    assert len(manifest["qc"]["stills"]) == 3
    assert all(
        still["width"] > 0 and still["name"].endswith(".png") for still in manifest["qc"]["stills"]
    )
    assert any("no active show resources" in warning for warning in manifest["warnings"])
    assert any("no captions transcript" in warning for warning in manifest["warnings"])
    rendered = json.dumps(manifest)
    assert str(datasets_dir) not in rendered
    assert "embedding" not in rendered

    # The finish pass only framed the cuts: no brand, end card, SFX or captions.
    finish_ids = [command["id"] for command in runner.scripts[2]]
    assert set(finish_ids) <= {"file.open", "effects.setParam", "file.saveAs"}
    assembly_ids = [command["id"] for command in second]
    assert "sequence.addTracks" not in assembly_ids
    assert "captions.import" not in assembly_ids

    # The QC stills sit next to the revision they gated (bucket generation).
    stills = sorted(
        key
        for key in service._store.objects  # noqa: SLF001
        if key.startswith(f"{PREFIX}/analysis/edit/qc/000001/") and key.endswith(".png")
    )
    assert len(stills) == 3

    # The staged project is removed after the store.
    assert list((edit_dir(datasets_dir / WORKSPACE) / ".staging").glob("*.fcproj")) == []


async def test_a_second_build_advances_the_head(
    service: EditBuildService,
    episode: Episode,
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_probe(monkeypatch)

    first = await service.build(episode.id)
    second = await service.build(episode.id)

    assert (first.revision, second.revision) == (1, 2)
    assert first.sha256 == second.sha256  # same inputs, same cut


async def test_a_stale_import_save_is_never_published(
    service: EditBuildService,
    uow: UnitOfWork,
    episode: Episode,
    seeded: dict[str, Any],
    datasets_dir: Path,
    runner: FakeRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_probe(monkeypatch)
    # The import pass saves; the assembly pass exits 0 without writing.
    runner.save_scripts = {0}

    with pytest.raises(InvalidOperationError, match="did not save"):
        await service.build(episode.id)

    projects = EditProjectService(uow, store=service._store)
    assert await projects.head(episode.id) is None
    assert list((edit_dir(datasets_dir / WORKSPACE) / ".staging").glob("*.fcproj")) == []


async def test_a_mic_key_that_collides_with_an_angle_is_namespaced(
    service: EditBuildService,
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    runner: FakeRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_probe(monkeypatch, audio=False)
    dana = await add_person(uow, episode.show_id, "Dana")
    await add_source(
        uow, episode, datasets_dir, key="cam-1", path="angles/cam-1.mp4", store=service._store
    )
    await add_source(
        uow,
        episode,
        datasets_dir,
        kind="mic",
        key="cam-1",
        path="audio/mic-1.wav",
        store=service._store,
    )
    await add_seat(uow, dana.id, "cam-1")
    await add_turn(uow, episode, "S0", 0.0, 1.0)
    await add_match(uow, episode, "S0", dana.id)
    await uow.commit()

    await service.build(episode.id)

    second = runner.scripts[1]
    video = next(
        command["params"]
        for command in second
        if command["id"] == "timeline.place" and command["params"]["track"] == "V1"
    )
    audio = next(
        command["params"]
        for command in second
        if command["id"] == "timeline.place" and command["params"]["track"] == "A1"
    )
    # The angle keeps its key; the colliding microphone gets a namespaced item.
    assert video["item"] == 1
    assert audio["item"] == 2
    manifest = json.loads(service._store.objects[manifest_key(PREFIX, 1)].decode("utf-8"))
    assert manifest["audio_angle"] == "audio:cam-1"


async def test_service_falls_back_to_the_first_mic_for_audio(
    service: EditBuildService,
    uow: UnitOfWork,
    episode: Episode,
    seeded: dict[str, Any],
    datasets_dir: Path,
    runner: FakeRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_probe(monkeypatch, audio=False)

    outcome = await service.build(episode.id)

    assert outcome.revision == 1
    second = runner.scripts[1]
    audio_items = [
        command["params"]["item"]
        for command in second
        if command["id"] == "timeline.place" and command["params"]["track"] == "A1"
    ]
    # cam-1, cam-2 then the microphone: the program angle was never imported.
    assert audio_items == [3, 3]
    manifest = json.loads(service._store.objects[manifest_key(PREFIX, 1)].decode("utf-8"))
    assert manifest["audio_angle"] == "mic-1"


async def test_service_falls_back_to_program_for_unassigned_turns(
    service: EditBuildService,
    uow: UnitOfWork,
    episode: Episode,
    seeded: dict[str, Any],
    runner: FakeRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_probe(monkeypatch)
    await add_turn(uow, episode, "S2", 2.5, 3.5)  # no confirmed match
    await uow.commit()

    await service.build(episode.id)

    video_items = [
        command["params"]["item"]
        for command in runner.scripts[1]
        if command["id"] == "timeline.place" and command["params"]["track"] == "V1"
    ]
    # cam-1=1, cam-2=2, program=3: the unassigned turn cuts to the program.
    assert video_items == [1, 2, 3]


async def test_service_ignores_unconfirmed_matches(
    service: EditBuildService,
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    runner: FakeRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_probe(monkeypatch)
    dana = await add_person(uow, episode.show_id, "Dana")
    await add_source(
        uow,
        episode,
        datasets_dir,
        key="program",
        path="angles/program.mp4",
        role="program",
        store=service._store,
    )
    await add_source(
        uow, episode, datasets_dir, key="cam-1", path="angles/cam-1.mp4", store=service._store
    )
    await add_seat(uow, dana.id, "cam-1")
    await add_turn(uow, episode, "S0", 0.0, 1.0)
    await add_match(uow, episode, "S0", dana.id, confirmed=False)
    await uow.commit()

    await service.build(episode.id)

    video = next(
        command["params"]
        for command in runner.scripts[1]
        if command["id"] == "timeline.place" and command["params"]["track"] == "V1"
    )
    assert video["item"] == 1  # program, the only imported source


async def test_resources_and_captions_drive_the_finish_passes(
    service: EditBuildService,
    uow: UnitOfWork,
    episode: Episode,
    seeded: dict[str, Any],
    datasets_dir: Path,
    resources_dir: Path,
    runner: FakeRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_probe(monkeypatch)
    await add_resource(
        uow,
        episode,
        resources_dir,
        kind="font",
        name="Sans",
        mime="font/ttf",
        details={"family": "Test Sans"},
        store=service._store,
    )
    await add_resource(uow, episode, resources_dir, kind="brand", name="Logo", store=service._store)
    await add_resource(
        uow, episode, resources_dir, kind="end_card", name="End", store=service._store
    )
    await add_resource(
        uow,
        episode,
        resources_dir,
        kind="sfx",
        name="Stinger",
        mime="audio/wav",
        details={"duration_s": 1.5},
        store=service._store,
    )
    await uow.commit()
    srt = await write_captions(service._store, uow, episode)

    await service.build(episode.id)

    assembly = runner.scripts[1]
    places = [command["params"] for command in assembly if command["id"] == "timeline.place"]
    tracks = [params["track"] for params in places]
    assert tracks == ["V1", "A1", "V1", "A1", "V2", "V1", "A2"]
    # Imports are cam-1, cam-2, program, brand, end card, SFX: items 1..6.
    assert places[4]["item"] == 4  # brand on V2 over the whole program
    assert places[4]["duration"] == {"seconds": 2.5}
    assert (places[4]["video"], places[4]["audio"]) == (True, False)  # brand is video-only
    assert places[5]["item"] == 5  # end card after the last cut
    assert places[5]["seconds"] == 2.5
    assert places[5]["duration"] == {"seconds": 3.0}
    assert (places[5]["video"], places[5]["audio"]) == (True, False)
    assert places[6]["item"] == 6  # SFX at the first cut
    assert places[6]["seconds"] == 0.0
    assert places[6]["duration"] == {"seconds": 1.5}
    assert (places[6]["video"], places[6]["audio"]) == (False, True)  # SFX is audio-only
    tracks_command = next(command for command in assembly if command["id"] == "sequence.addTracks")
    assert tracks_command["params"] == {"video": 1, "audio": 1}

    caption_commands = [command for command in assembly if command["id"].startswith("captions.")]
    assert [command["id"] for command in caption_commands] == [
        "captions.import",
        "captions.setStyle",
    ]
    # The import reads the remapped copy staged under edit/.staging, never the
    # absolute-program-time original (which the seeded plan leaves unchanged
    # in time because its cuts are contiguous from zero).
    remapped = Path(caption_commands[0]["params"]["path"])
    assert remapped != srt
    assert remapped.parent == edit_dir(datasets_dir / WORKSPACE) / ".staging"
    # The seeded plan changes angle at 1.0 s, so the cue splits there (its
    # times are unchanged because the cuts are contiguous from zero).
    assert parse_srt(remapped.read_text(encoding="utf-8")) == [
        Cue(0.5, 1.0, "Hello world"),
        Cue(1.0, 2.0, "Hello world"),
    ]
    assert caption_commands[1]["params"] == {
        "track": "C1",
        "font": "Test Sans",
        "size": 42.0,
        "margin": 0.06,
        "color": "#ffffff",
    }

    finish = runner.scripts[2]
    opacity = next(
        command["params"]
        for command in finish
        if command["id"] == "effects.setParam" and command["params"]["effect"] == "opacity"
    )
    assert (opacity["clip"], opacity["param"], opacity["value"]) == (5, "opacity", 80.0)
    gain = next(command["params"] for command in finish if command["id"] == "clip.audioGain")
    assert (gain["clips"], gain["db"]) == ([7], -12.0)
    assert gain["mode"] == "set"
    # The brand opacity effect is fitted to frame before it is applied; the
    # image end card in this build carries no transition of its own.
    fit_clips = [
        command["params"]["clips"] for command in finish if command["id"] == "clip.fitToFrame"
    ]
    assert [5] in fit_clips

    manifest = json.loads(service._store.objects[manifest_key(PREFIX, 1)].decode("utf-8"))
    kinds = [resource["kind"] for resource in manifest["resources"]]
    assert kinds == ["font", "end_card", "brand", "sfx"]
    assert all(resource["sha256"] and "path" not in resource for resource in manifest["resources"])
    assert manifest["captions"]["applied"] is True
    assert manifest["captions"]["sha256"] == hashlib.sha256(remapped.read_bytes()).hexdigest()
    assert manifest["captions"]["font"] == "Test Sans"
    assert manifest["captions"]["font_source"] == "resource"
    assert manifest["qc"]["passed"] is True
    assert len(manifest["qc"]["stills"]) == 4
    rendered = json.dumps(manifest)
    assert str(resources_dir) not in rendered
    assert str(datasets_dir) not in rendered


async def test_captions_without_a_font_resource_use_the_bundled_fallback(
    service: EditBuildService,
    uow: UnitOfWork,
    episode: Episode,
    seeded: dict[str, Any],
    datasets_dir: Path,
    runner: FakeRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_probe(monkeypatch)
    await write_captions(service._store, uow, episode)

    await service.build(episode.id)

    style = next(
        command["params"] for command in runner.scripts[1] if command["id"] == "captions.setStyle"
    )
    assert style["font"] == BUNDLED_FONT_FALLBACK
    manifest = json.loads(service._store.objects[manifest_key(PREFIX, 1)].decode("utf-8"))
    assert manifest["captions"]["font_source"] == "fallback"


async def test_captions_are_shifted_by_the_removed_silence(
    service: EditBuildService,
    uow: UnitOfWork,
    episode: Episode,
    seeded: dict[str, Any],
    datasets_dir: Path,
    runner: FakeRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_probe(monkeypatch)
    # A turn after a 2.5 s pause: the rough cut drops the pause, so every
    # later caption must move 2.5 s earlier on the output timeline.
    await add_turn(uow, episode, "S1", 5.0, 6.0)
    await uow.commit()
    original = (
        "1\n00:00:00,500 --> 00:00:01,000\nFirst\n\n"
        "2\n00:00:03,000 --> 00:00:04,000\nIn the removed pause\n\n"
        "3\n00:00:05,500 --> 00:00:06,500\nSecond\n"
    )
    data = original.encode("utf-8")
    service._store.objects[captions_key(PREFIX, 1)] = data  # noqa: SLF001
    row = await uow.repository(Episode).require(episode.id)
    row.transcript_generation = 1
    row.captions_sha256 = hashlib.sha256(data).hexdigest()
    await uow.commit()

    await service.build(episode.id)

    import_command = next(
        command for command in runner.scripts[1] if command["id"] == "captions.import"
    )
    remapped = Path(import_command["params"]["path"])
    assert remapped.parent == edit_dir(datasets_dir / WORKSPACE) / ".staging"
    # "Second" started at 5.5 s of program time; with the pause removed it
    # sits at 3.0 s, clamped to the cut's output end at 3.5 s. The pause cue
    # is gone entirely.
    assert parse_srt(remapped.read_text(encoding="utf-8")) == [
        Cue(0.5, 1.0, "First"),
        Cue(3.0, 3.5, "Second"),
    ]
    # The transcript artifact itself is untouched.
    assert service._store.objects[captions_key(PREFIX, 1)] == data  # noqa: SLF001

    manifest = json.loads(service._store.objects[manifest_key(PREFIX, 1)].decode("utf-8"))
    assert manifest["captions"]["applied"] is True
    assert manifest["captions"]["sha256"] == hashlib.sha256(remapped.read_bytes()).hexdigest()


async def test_captions_with_no_cue_in_the_cuts_are_omitted(
    service: EditBuildService,
    uow: UnitOfWork,
    episode: Episode,
    seeded: dict[str, Any],
    datasets_dir: Path,
    runner: FakeRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_probe(monkeypatch)
    await add_turn(uow, episode, "S1", 5.0, 6.0)
    await uow.commit()
    data = b"1\n00:00:03,000 --> 00:00:04,000\nOnly in the pause\n"
    service._store.objects[captions_key(PREFIX, 1)] = data  # noqa: SLF001
    row = await uow.repository(Episode).require(episode.id)
    row.transcript_generation = 1
    row.captions_sha256 = hashlib.sha256(data).hexdigest()
    await uow.commit()

    await service.build(episode.id)

    assert not [command for command in runner.scripts[1] if command["id"] == "captions.import"]
    manifest = json.loads(service._store.objects[manifest_key(PREFIX, 1)].decode("utf-8"))
    assert manifest["captions"] == {"applied": False}
    assert any("no cues within the rough cut" in warning for warning in manifest["warnings"])


async def test_a_filmcraft_failure_message_carries_no_host_path(
    uow: UnitOfWork,
    episode: Episode,
    seeded: dict[str, Any],
    datasets_dir: Path,
    resources_dir: Path,
    fake_store: FakeObjectStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_probe(monkeypatch)
    leak = tmp_path / "staging" / "stage.fcproj"

    class PathLeakingRunner(FakeRunner):
        async def run_script(self, commands, *, timeout_s, log_path=None):  # noqa: ANN001, ANN204
            raise FilmCraftCommandError(
                f"filmcraft command 1 failed: cannot open {leak}",
                line=1,
                exit_code=1,
                stderr_tail=f"cannot open {leak}",
            )

    leaking = EditBuildService(
        uow,
        datasets_dir=datasets_dir,
        resources_dir=resources_dir,
        runner=PathLeakingRunner(),
        store=fake_store,
        resources_store=fake_store,
    )

    with pytest.raises(InvalidOperationError, match="FilmCraft build failed") as excinfo:
        await leaking.build(episode.id)

    assert str(tmp_path) not in str(excinfo.value)
    assert "<path>" in str(excinfo.value)


async def test_a_video_end_card_places_its_audio_and_a_transition(
    service: EditBuildService,
    uow: UnitOfWork,
    episode: Episode,
    seeded: dict[str, Any],
    resources_dir: Path,
    runner: FakeRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_probe(monkeypatch)  # the fake end card probes as 10 s video + audio
    await add_resource(
        uow,
        episode,
        resources_dir,
        kind="end_card",
        name="End",
        mime="video/mp4",
        store=service._store,
    )
    await uow.commit()

    await service.build(episode.id)

    assembly = runner.scripts[1]
    end_places = [
        command["params"]
        for command in assembly
        if command["id"] == "timeline.place" and command["params"]["seconds"] == 2.5
    ]
    assert [params["track"] for params in end_places] == ["V1", "A1"]
    assert [params["item"] for params in end_places] == [4, 4]
    assert [(params["video"], params["audio"]) for params in end_places] == [
        (True, False),
        (False, True),
    ]
    finish = runner.scripts[2]
    transition = next(
        command["params"] for command in finish if command["id"] == "sequence.applyVideoTransition"
    )
    # The V1 end-card clip is the fifth placement of the assemble pass.
    assert transition["clip"] == 5
    assert transition["effect"] == "cross_dissolve"


async def test_a_missing_brand_file_is_a_warning_not_a_failure(
    service: EditBuildService,
    uow: UnitOfWork,
    episode: Episode,
    seeded: dict[str, Any],
    datasets_dir: Path,
    resources_dir: Path,
    runner: FakeRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_probe(monkeypatch)
    await add_resource(
        uow, episode, resources_dir, kind="brand", name="Logo", write=False, store=service._store
    )
    await uow.commit()

    outcome = await service.build(episode.id)

    assert outcome.revision == 1
    assert not [
        command
        for command in runner.scripts[1]
        if command["id"] == "timeline.place" and command["params"]["track"] == "V2"
    ]
    manifest = json.loads(service._store.objects[manifest_key(PREFIX, 1)].decode("utf-8"))
    assert any(
        "brand resource 'Logo' has no readable file" in warning for warning in manifest["warnings"]
    )
    assert manifest["resources"] == []


async def test_an_unreadable_end_card_fails_the_build(
    service: EditBuildService,
    uow: UnitOfWork,
    episode: Episode,
    seeded: dict[str, Any],
    datasets_dir: Path,
    resources_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_probe(monkeypatch)
    await add_resource(
        uow, episode, resources_dir, kind="end_card", name="End", write=False, store=service._store
    )
    await uow.commit()

    with pytest.raises(InvalidOperationError, match="end card resource has no readable file"):
        await service.build(episode.id)

    projects = EditProjectService(uow, store=service._store)
    assert await projects.head(episode.id) is None


async def test_a_failed_qc_still_publishes_nothing(
    service: EditBuildService,
    uow: UnitOfWork,
    episode: Episode,
    seeded: dict[str, Any],
    datasets_dir: Path,
    runner: FakeRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_probe(monkeypatch)
    runner.render_empty_at = 1.25  # the middle still

    with pytest.raises(InvalidOperationError, match="QC still gate failed") as excinfo:
        await service.build(episode.id)

    assert str(datasets_dir) not in str(excinfo.value)
    projects = EditProjectService(uow, store=service._store)
    assert await projects.head(episode.id) is None
    assert list((edit_dir(datasets_dir / WORKSPACE) / ".staging").glob("*.fcproj")) == []
    assert list((edit_dir(datasets_dir / WORKSPACE) / "qc").glob("*")) == []


@pytest.mark.parametrize(
    ("failure", "match"),
    [
        ("cli", "FilmCraft build failed"),
        ("invalid", "FilmCraft build failed"),
    ],
)
async def test_a_failed_build_publishes_nothing(
    service: EditBuildService,
    uow: UnitOfWork,
    episode: Episode,
    seeded: dict[str, Any],
    datasets_dir: Path,
    runner: FakeRunner,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    match: str,
) -> None:
    install_probe(monkeypatch)
    if failure == "cli":
        runner.fail_on = (1, 2)
    else:
        runner.project = {"format": "filmcraft.project", "schema_version": 18}

    with pytest.raises(InvalidOperationError, match=match):
        await service.build(episode.id)

    projects = EditProjectService(uow, store=service._store)
    assert await projects.head(episode.id) is None
    assert list((edit_dir(datasets_dir / WORKSPACE) / ".staging").glob("*.fcproj")) == []


async def test_service_requires_an_angle(
    service: EditBuildService,
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_probe(monkeypatch)
    await add_source(
        uow,
        episode,
        datasets_dir,
        kind="mic",
        key="mic-1",
        path="audio/mic-1.wav",
    )
    await uow.commit()

    with pytest.raises(InvalidOperationError, match="no angle source"):
        await service.build(episode.id)


async def test_service_requires_a_usable_turn(
    service: EditBuildService,
    uow: UnitOfWork,
    episode: Episode,
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_probe(monkeypatch)
    turns = await uow.repo(SpeakerTurnRepository).list_for_episode(episode.id)
    for turn in turns:
        await uow.session.delete(turn)
    await uow.commit()

    with pytest.raises(InvalidOperationError, match="no speaker turn"):
        await service.build(episode.id)


# --------------------------------------------------------------- real CLI

REAL_CLI = shutil.which("filmcraft-cli") or (
    str(settings.filmcraft_cli_path) if Path(settings.filmcraft_cli_path).is_file() else None
)


def synthetic_clip(path: Path, *, seconds: float = 3.0) -> Path:
    """A short H.264/AAC clip with both streams, made with ffmpeg."""

    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size=640x360:rate=30:duration={seconds:g}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=48000:duration={seconds:g}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
        check=True,
    )
    return path


@pytest.mark.skipif(REAL_CLI is None, reason="filmcraft-cli is not installed")
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
async def test_real_cli_builds_a_v19_project(tmp_path: Path) -> None:
    clip = synthetic_clip(tmp_path / "clip.mp4")
    plan = build_plan(
        turns=[TurnSpan("S0", 0.0, 3.0)],
        matches={},
        seats={},
        angles=["program"],
        program="program",
        duration_s=3.0,
        fps=30.0,
    )
    staging = tmp_path / "staging" / "real.fcproj"
    staging.parent.mkdir()
    assert REAL_CLI is not None
    built = await RoughCutBuilder(FilmCraftRunner(REAL_CLI), staging=staging, timeout_s=120).build(
        plan,
        imports=(MediaImport(key="program", path="clip.mp4", media_path=clip),),
        audio_key="program",
        sequence=SequenceSettings(
            name="Rough cut",
            width=640,
            height=360,
            fps=30.0,
            sample_rate=48_000,
        ),
        project_name="Real CLI test",
    )

    payload = json.loads(built.content)
    assert payload["format"] == "filmcraft.project"
    assert payload["schema_version"] == 19
    sequences = [
        item for item in payload["project"]["items"].values() if "Sequence" in item["kind"]
    ]
    assert sequences
    sequence = sequences[0]["kind"]["Sequence"]
    assert sequence["video_tracks"][0]["items"]
    assert sequence["audio_tracks"][0]["items"]


@pytest.mark.skipif(REAL_CLI is None, reason="filmcraft-cli is not installed")
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
async def test_real_cli_finishes_a_project_and_renders_qc_stills(
    tmp_path: Path,
) -> None:
    clip = synthetic_clip(tmp_path / "clip.mp4", seconds=6.0)
    end_card = synthetic_clip(tmp_path / "end.mp4", seconds=2.0)
    brand = tmp_path / "brand.png"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:size=320x180",
            "-frames:v",
            "1",
            str(brand),
        ],
        check=True,
    )
    srt = tmp_path / "captions.srt"
    srt.write_text("1\n00:00:00,500 --> 00:00:02,000\nHello world\n", encoding="utf-8")
    plan = build_plan(
        turns=[TurnSpan("S0", 0.0, 2.0), TurnSpan("S1", 3.0, 4.0)],
        matches={},
        seats={},
        angles=["program"],
        program="program",
        duration_s=6.0,
        fps=30.0,
    )
    staging = tmp_path / "staging" / "finish.fcproj"
    staging.parent.mkdir()
    assert REAL_CLI is not None
    runner = FilmCraftRunner(REAL_CLI)
    brand_import = MediaImport(key="brand", path="brand.png", media_path=brand)
    end_import = MediaImport(key="end", path="end.mp4", media_path=end_card)
    built = await RoughCutBuilder(runner, staging=staging, timeout_s=120).build(
        plan,
        imports=(
            MediaImport(key="program", path="clip.mp4", media_path=clip),
            brand_import,
            end_import,
        ),
        audio_key="program",
        sequence=SequenceSettings(
            name="Finish", width=640, height=360, fps=30.0, sample_rate=48_000
        ),
        project_name="Real finish test",
        finish=FinishRequest(
            brand=brand_import,
            end_card=end_import,
            end_card_duration_s=2.0,
            end_card_audio=True,
            end_card_transition=True,
            captions=CaptionRequest(
                srt_path=srt,
                style=CaptionStyle(font="Noto Sans"),
                sha256="c" * 64,
            ),
            framing={0: FrameTarget(0.4, 0.5)},
        ),
    )

    assert built.passes[-1].name == "finish"
    qc = await render_stills(
        runner,
        project=staging,
        times=(0.0, 1.5),
        directory=tmp_path / "qc",
        timeout_s=120,
    )
    assert [still.info.width for still in qc.stills] == [640, 640]
    assert all(still.info.size_bytes > 0 for still in qc.stills)


async def test_probe_reads_the_presigned_url_without_materialising_the_master(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    resources_dir: Path,
    runner: FakeRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Capable store: probe gets the URL; the FilmCraft import set still pins."""

    store = PresignableStore()
    cache = WorkingSetCache(tmp_path / "cache", max_bytes=10 * 1024 * 1024)
    cache_file = cache.path_for("datasets/angles/program.mp4")
    dana = await add_person(uow, episode.show_id, "Dana")
    noa = await add_person(uow, episode.show_id, "Noa")
    await add_source(
        uow,
        episode,
        datasets_dir,
        key="program",
        path="angles/program.mp4",
        role="program",
        store=store,
    )
    await add_source(uow, episode, datasets_dir, key="cam-1", path="angles/cam-1.mp4", store=store)
    await add_source(uow, episode, datasets_dir, key="cam-2", path="angles/cam-2.mp4", store=store)
    await add_source(
        uow,
        episode,
        datasets_dir,
        kind="mic",
        key="mic-1",
        path="audio/mic-1.wav",
        store=store,
    )
    await add_seat(uow, dana.id, "cam-1")
    await add_seat(uow, noa.id, "cam-2")
    await add_turn(uow, episode, "S0", 0.0, 1.0)
    await add_turn(uow, episode, "S1", 1.0, 2.5)
    await add_match(uow, episode, "S0", dana.id)
    await add_match(uow, episode, "S1", noa.id)
    await uow.commit()

    probed: list[Path | str] = []
    materialised_at_probe: list[bool] = []

    async def fake_probe(locator: Path | str) -> ProbeResult:
        probed.append(locator)
        materialised_at_probe.append(cache_file.exists())
        return ProbeResult(
            path=Path("program.mp4"),
            format_name="mp4",
            duration_s=10.0,
            size_bytes=1,
            video=VideoInfo(index=0, codec="h264", width=640, height=360, fps=25.0),
            audio=AudioInfo(index=1, codec="aac", sample_rate=48_000, channels=2),
        )

    monkeypatch.setattr(edit_build_module, "probe_async", fake_probe)
    service = EditBuildService(
        uow,
        datasets_dir=datasets_dir,
        resources_dir=resources_dir,
        runner=runner,
        store=store,
        resources_store=store,
        cache=cache,
    )

    outcome = await service.build(episode.id)

    assert (outcome.revision, outcome.cut_count) == (1, 2)
    expected_url = (
        "https://store.example.test/datasets/angles/program.mp4"
        f"?X-Amz-Signature=TESTSIGNATURE&X-Amz-Expires={settings.storage_presigned_url_ttl_s}"
    )
    assert probed == [expected_url]
    assert materialised_at_probe == [False]
    assert store.presigned_calls == [
        ("datasets/angles/program.mp4", settings.storage_presigned_url_ttl_s)
    ]
    # The FilmCraft import set is path-bound and still pinned at cache
    # paths; no script, revision or stored object carries the URL.
    import_paths = [
        path
        for script in runner.scripts
        for command in script
        if command["id"] == "file.import"
        for path in command["params"]["paths"]
    ]
    assert import_paths
    assert all(path.startswith(str(cache.root)) for path in import_paths)
    assert "TESTSIGNATURE" not in json.dumps(runner.scripts)
    assert all(b"TESTSIGNATURE" not in body for body in store.objects.values())
