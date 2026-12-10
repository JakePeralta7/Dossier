"""Rough-cut build: command passes, item mapping, revision storage and failure.

The builder tests use a fake runner (a Python object, never a shell) that
records every script and writes a canned project on ``file.saveAs``. The
service tests add real Postgres rows through the test UoW and a fake probe, so
the whole plan -> build -> store path runs without media or the FilmCraft
binary. One optional integration test drives the real CLI on a synthetic clip.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from app.config import settings
from app.core.exceptions import InvalidOperationError
from app.edit.build import (
    DEFAULT_TIMEOUT_S,
    BuiltProject,
    MediaImport,
    RoughCutBuilder,
    SequenceSettings,
)
from app.edit.commands import command_hash
from app.edit.errors import FilmCraftCommandError, FilmCraftError
from app.edit.plan import RoughCutPlan, TurnSpan, build_plan
from app.edit.runner import FilmCraftRunner
from app.edit.ticks import seconds_to_ticks, ticks_to_seconds
from app.media.probe import AudioInfo, ProbeResult, VideoInfo
from app.models.episode import Episode
from app.models.person import Person
from app.models.person_match import PersonMatch
from app.models.seat import Seat
from app.models.show import Show
from app.models.source import Source
from app.models.speaker_turn import SpeakerTurn
from app.repositories.episode import SourceRepository
from app.repositories.person import SeatRepository
from app.repositories.track import PersonMatchRepository, SpeakerTurnRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services import edit_build as edit_build_module
from app.services.edit_build import EditBuildService
from app.services.edit_projects import EditProjectService
from app.services.paths import edit_dir, manifest_file
from tests.factories import EpisodeFactory, ShowFactory

WORKSPACE = "episodes/ep-one"
PERSON_A = UUID("01a251e0-0000-7000-8000-000000000001")
PERSON_B = UUID("01a251e0-0000-7000-8000-000000000002")

SEQUENCE = SequenceSettings(name="Rough cut", width=640, height=360, fps=25.0, sample_rate=48_000)


# --------------------------------------------------------------- fake runner


class FakeRunner:
    """A FilmCraft runner that records scripts and saves a canned project."""

    def __init__(
        self,
        *,
        project: Mapping[str, Any] | None = None,
        fail_on: tuple[int, int] | None = None,
        save: bool = True,
        save_scripts: set[int] | None = None,
        version: str = "0.21.1",
    ) -> None:
        self.project: dict[str, Any] = dict(
            project
            if project is not None
            else {"format": "filmcraft.project", "schema_version": 19, "project": {}}
        )
        # (script index, 1-based line number) that raises like a failing CLI line.
        self.fail_on = fail_on
        self.save = save
        # When set, only these script indexes write their file.saveAs target.
        self.save_scripts = save_scripts
        self.version_text = version
        self.scripts: list[list[dict[str, Any]]] = []
        self.saved: list[Path] = []
        self._item = 0

    async def version(self) -> str:
        return self.version_text

    async def run_script(
        self,
        commands: Iterable[Mapping[str, Any]],
        *,
        timeout_s: float,
        log_path: Path | None = None,
    ) -> list[dict[str, Any]]:
        script = [dict(command) for command in commands]
        index = len(self.scripts)
        self.scripts.append(script)
        results: list[dict[str, Any]] = []
        for number, command in enumerate(script, start=1):
            if self.fail_on == (index, number):
                raise FilmCraftCommandError(
                    f"filmcraft command {number} ({command['id']}) failed",
                    line=number,
                    exit_code=1,
                    stderr_tail="fake failure",
                )
            result: dict[str, Any] = {}
            if command["id"] == "file.import":
                self._item += 1
                result = {"errors": [], "items": [self._item]}
            elif command["id"] == "file.newSequence":
                result = {"sequence": 90}
            elif command["id"] == "timeline.place":
                result = {"clips": [90 + number]}
            elif (
                command["id"] == "file.saveAs"
                and self.save
                and (self.save_scripts is None or index in self.save_scripts)
            ):
                path = Path(command["params"]["path"])
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(self.project), encoding="utf-8")
                self.saved.append(path)
            results.append({"id": command["id"], "line": number, "ok": True, "result": result})
        return results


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


def test_the_cli_timeout_budget_fits_the_task_timeout() -> None:
    # Two invocations (import, assemble) must fit in filmcraft_build's 15 min.
    assert DEFAULT_TIMEOUT_S * 2 < 15 * 60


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
        results = await super().run_script(
            commands, timeout_s=timeout_s, log_path=log_path
        )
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
        results = await super().run_script(
            commands, timeout_s=timeout_s, log_path=log_path
        )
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
        results = await super().run_script(
            commands, timeout_s=timeout_s, log_path=log_path
        )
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
def runner() -> FakeRunner:
    return FakeRunner()


@pytest.fixture
def service(uow: UnitOfWork, datasets_dir: Path, runner: FakeRunner) -> EditBuildService:
    return EditBuildService(uow, datasets_dir=datasets_dir, runner=runner)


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
    sha256: str = "",
) -> Source:
    media_file(datasets_dir, path)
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
async def seeded(uow: UnitOfWork, episode: Episode, datasets_dir: Path) -> dict[str, Any]:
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
    )
    cam1 = await add_source(
        uow,
        episode,
        datasets_dir,
        key="cam-1",
        path="angles/cam-1.mp4",
        sha256="1" * 64,
    )
    cam2 = await add_source(
        uow,
        episode,
        datasets_dir,
        key="cam-2",
        path="angles/cam-2.mp4",
        sha256="2" * 64,
    )
    mic = await add_source(
        uow,
        episode,
        datasets_dir,
        kind="mic",
        key="mic-1",
        path="audio/mic-1.wav",
        sha256="m" * 64,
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
    projects = EditProjectService(uow, datasets_dir=datasets_dir)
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

    manifest = json.loads(manifest_file(datasets_dir / WORKSPACE, 1).read_text(encoding="utf-8"))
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
    rendered = json.dumps(manifest)
    assert str(datasets_dir) not in rendered
    assert "embedding" not in rendered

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

    projects = EditProjectService(uow, datasets_dir=datasets_dir)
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
        uow, episode, datasets_dir, key="cam-1", path="angles/cam-1.mp4"
    )
    await add_source(
        uow,
        episode,
        datasets_dir,
        kind="mic",
        key="cam-1",
        path="audio/mic-1.wav",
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
    manifest = json.loads(
        manifest_file(datasets_dir / WORKSPACE, 1).read_text(encoding="utf-8")
    )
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
    manifest = json.loads(manifest_file(datasets_dir / WORKSPACE, 1).read_text(encoding="utf-8"))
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
    )
    await add_source(uow, episode, datasets_dir, key="cam-1", path="angles/cam-1.mp4")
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

    projects = EditProjectService(uow, datasets_dir=datasets_dir)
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


@pytest.mark.skipif(REAL_CLI is None, reason="filmcraft-cli is not installed")
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
async def test_real_cli_builds_a_v19_project(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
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
            "testsrc=size=640x360:rate=30:duration=3",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(clip),
        ],
        check=True,
    )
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
