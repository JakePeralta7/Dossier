"""Mapping, enrollment and label export (M4)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, func, select

from app import __version__
from app.annotate.labels import (
    FaceLabel,
    LabelParseError,
    PersonLabel,
    parse_faces,
    parse_people,
    render_faces,
    render_people,
)
from app.annotate.rttm import RttmParseError, RttmTurn, format_rttm, parse_rttm
from app.api.deps import get_job_queue, get_match_service, get_uow
from app.config import settings
from app.core.consent import consent_state
from app.core.exceptions import (
    ConflictError,
    InvalidOperationError,
    NotFoundError,
)
from app.core.ids import new_uuid7
from app.main import app
from app.models.episode import Episode
from app.models.face_track import FaceTrack
from app.models.job import Job
from app.models.person import Person
from app.models.person_match import PersonMatch
from app.models.source import Source
from app.models.speaker_turn import SpeakerTurn
from app.models.voiceprint import Voiceprint
from app.repositories.episode import SourceRepository
from app.repositories.person import VoiceprintRepository
from app.repositories.track import (
    FaceTrackRepository,
    PersonMatchRepository,
    SpeakerTurnRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.labels import LABEL_FILES, LabelService
from app.services.matches import MatchService
from app.services.people import PersonService
from app.services.shows import ShowService
from tests.fakes import FakeObjectStore

MODEL = "fake-voice"


# --------------------------------------------------------------------------- fixtures


async def _setup(
    uow: UnitOfWork, tmp_path: Path, *, mics: int = 1
) -> tuple[Any, Any, list[Source], Path, Path, FakeObjectStore]:
    """A show, one episode, a stored bundle root and one or more sources."""

    datasets = tmp_path / "datasets"
    root = datasets / "shows" / "s" / "ep"
    (root / "angles").mkdir(parents=True)
    (root / "episode.toml").write_text('kind = "bundle"\n', encoding="utf-8")
    (root / "angles" / "wide.mp4").write_bytes(b"")

    show = await ShowService(uow).create(f"Labels {new_uuid7().hex[:8]}")
    episode = await uow.repository(Episode).add(
        Episode(show_id=show.id, title="Episode")
    )
    sources: list[Source] = []
    sources.append(
        await uow.repo(SourceRepository).add(
            Source(
                episode_id=episode.id,
                kind="angle",
                key="wide",
                path="shows/s/ep/angles/wide.mp4",
            )
        )
    )
    for index in range(mics):
        (root / "audio").mkdir(exist_ok=True)
        name = f"mic{index}.wav"
        (root / "audio" / name).write_bytes(b"")
        sources.append(
            await uow.repo(SourceRepository).add(
                Source(
                    episode_id=episode.id,
                    kind="mic",
                    key=f"mic{index}",
                    path=f"shows/s/ep/audio/{name}",
                )
            )
        )
    store = FakeObjectStore()
    for path in sorted(datasets.rglob("*")):
        if path.is_file():
            store.objects[f"datasets/{path.relative_to(datasets).as_posix()}"] = (
                path.read_bytes()
            )
    return show, episode, sources, datasets, root, store


async def _person(
    uow: UnitOfWork,
    show_id: UUID,
    name: str,
    *,
    consent: dict[str, Any] | None = None,
) -> Person:
    return await PersonService(uow).create(
        show_id, name, role="host", aliases=[f"{name}-alias"], consent=consent
    )


async def _turn(
    uow: UnitOfWork,
    episode_id: UUID,
    cluster: str,
    start_s: float,
    end_s: float,
) -> SpeakerTurn:
    return await uow.repo(SpeakerTurnRepository).add(
        SpeakerTurn(
            episode_id=episode_id,
            cluster=cluster,
            start_s=start_s,
            end_s=end_s,
            origin="model",
            confidence=0.9,
        )
    )


async def _track(
    uow: UnitOfWork, episode_id: UUID, source_id: UUID, start_s: float = 1.0
) -> FaceTrack:
    return await uow.repo(FaceTrackRepository).add(
        FaceTrack(
            episode_id=episode_id,
            source_id=source_id,
            start_s=start_s,
            end_s=start_s + 0.5,
            cx=0.4,
            cy=0.3,
            w=0.2,
            h=0.2,
            cluster="wide:c1",
            quality=0.75,
        )
    )


def _workspace_of(root: Path) -> str:
    parts = root.parts
    index = len(parts) - 1 - parts[::-1].index("datasets")
    return "/".join(parts[index + 1 :])


def _write_voiceprints(
    store: FakeObjectStore,
    root: Path,
    entries: list[dict[str, Any]],
) -> None:
    workspace = _workspace_of(root)
    store.objects[f"datasets/{workspace}/analysis/voiceprints.json"] = json.dumps(
        entries
    ).encode("utf-8")


def _label_bytes(store: FakeObjectStore, root: Path, name: str) -> bytes:
    """The current labels generation's ``name`` object bytes."""

    workspace = _workspace_of(root)
    generation = store.objects[f"datasets/{workspace}/labels/current"].decode()
    if name == "manifest.json":
        key = f"datasets/{workspace}/labels/manifest-{generation}.json"
    else:
        key = f"datasets/{workspace}/labels/{generation}/{name}"
    return store.objects[key]


def _label_text(store: FakeObjectStore, root: Path, name: str) -> str:
    return _label_bytes(store, root, name).decode("utf-8")


def _voiceprint_entry(
    cluster: str,
    *,
    model: str = MODEL,
    dim: int = 192,
    vector: list[float] | None = None,
    quality: float = 0.9,
) -> dict[str, Any]:
    values = vector if vector is not None else [1.0] + [0.0] * 191
    return {
        "cluster": cluster,
        "model": model,
        "dim": dim,
        "quality": quality,
        "vector": values,
    }


async def _cleared_episode(
    uow: UnitOfWork, tmp_path: Path
) -> tuple[Episode, Path, Path, FakeObjectStore]:
    """A fully cleared episode, with its datasets directory and bundle root."""

    show, episode, sources, datasets, root, store = await _setup(uow, tmp_path)
    await _turn(uow, episode.id, "mic:mic0", 0.0, 1.0)
    dana = await _person(uow, show.id, "Dana", consent={"granted": True})
    track = await _track(uow, episode.id, sources[0].id)
    await uow.repo(VoiceprintRepository).add(
        Voiceprint(
            person_id=dana.id,
            model=MODEL,
            embedding=[1.0] + [0.0] * 191,
            quality=0.9,
            episode_id=episode.id,
        )
    )
    await MatchService(uow, datasets_dir=datasets, store=store).upsert(
        episode.id,
        "mic:mic0",
        person_id=dana.id,
        face_track_id=track.id,
        confirmed=True,
    )
    return episode, datasets, root, store


# --------------------------------------------------------------------------- parsers


def test_rttm_round_trip_and_rejects_bad_lines() -> None:
    turns = [
        RttmTurn(
            file_id="episode-1", start_s=0.5, duration_s=1.25, person_id="p1"
        ),
        RttmTurn(
            file_id="episode-1", start_s=2.0, duration_s=0.75, person_id="p2"
        ),
    ]
    text = format_rttm(turns)
    assert text.splitlines()[0] == (
        "SPEAKER episode-1 1 0.500 1.250 <NA> <NA> p1 <NA> <NA>"
    )
    assert parse_rttm(text) == turns

    # The trailing confidence field is optional: the 9-field form round-trips.
    nine = "SPEAKER episode-1 1 3.000 2.500 <NA> <NA> p3 <NA>\n"
    assert parse_rttm(nine) == [
        RttmTurn(file_id="episode-1", start_s=3.0, duration_s=2.5, person_id="p3")
    ]

    with pytest.raises(RttmParseError):
        parse_rttm("SPEAKER too few fields\n")
    with pytest.raises(RttmParseError):
        parse_rttm("SPEAKER f 1 nope 1 <NA> <NA> p <NA> <NA>\n")
    with pytest.raises(RttmParseError):
        parse_rttm("SPEAKER f 1 -1 1 <NA> <NA> p <NA> <NA>\n")


def test_people_and_faces_round_trip_and_consent_rule() -> None:
    people = [
        PersonLabel(
            id="p1",
            name="Dana",
            role="host",
            aliases=("Dani",),
            consent={"granted": True, "scopes": ["training"]},
        )
    ]
    assert parse_people(render_people(people)) == people

    faces = [
        FaceLabel(
            person_id="p1",
            track_id="t1",
            source_id="s1",
            source_key="wide",
            start_s=1.0,
            end_s=2.5,
            cx=0.4,
            cy=0.3,
            w=0.2,
            h=0.25,
            quality=0.8,
        )
    ]
    assert parse_faces(render_faces(faces)) == faces

    with pytest.raises(LabelParseError):
        parse_people("{}")
    with pytest.raises(LabelParseError):
        parse_faces('[{"person_id": "p1"}]')

    assert consent_state({"granted": True}) == "active"
    assert consent_state({"status": "granted"}) == "active"
    assert consent_state({"status": "pending"}) == "missing"
    assert consent_state(None) == "missing"


def test_label_modules_import_without_worker_extras() -> None:
    code = (
        "import sys\n"
        "import app.annotate.rttm, app.annotate.labels\n"
        "import app.services.labels, app.services.matches\n"
        "assert 'cv2' not in sys.modules\n"
        "assert 'sherpa_onnx' not in sys.modules\n"
        "assert 'onnxruntime' not in sys.modules\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


# --------------------------------------------------------------------------- matching


async def test_upsert_confirm_unconfirm_and_clear(uow: UnitOfWork, tmp_path: Path) -> None:
    show, episode, sources, _, _, store = await _setup(uow, tmp_path)
    await _turn(uow, episode.id, "mic:mic0", 0.0, 1.0)
    dana = await _person(uow, show.id, "Dana")
    noa = await _person(uow, show.id, "Noa")
    service = MatchService(uow, datasets_dir=tmp_path / "datasets", store=store)

    confirmed = await service.upsert(
        episode.id, "mic:mic0", person_id=dana.id, confirmed=True
    )
    assert confirmed.confirmed is True
    assert confirmed.person_id == dana.id
    assert confirmed.method == "human"
    assert confirmed.score == pytest.approx(1.0)
    assert confirmed.margin == pytest.approx(1.0)

    unconfirmed = await service.unconfirm(episode.id, "mic:mic0")
    assert unconfirmed.id == confirmed.id
    assert unconfirmed.confirmed is False
    assert unconfirmed.person_id == dana.id

    reassigned = await service.upsert(
        episode.id, " mic:mic0 ", person_id=noa.id, confirmed=False
    )
    assert reassigned.id == confirmed.id
    assert reassigned.person_id == noa.id
    assert reassigned.confirmed is False

    cleared = await service.upsert(episode.id, "mic:mic0", confirmed=False)
    assert cleared.person_id is None
    assert cleared.face_track_id is None
    assert await uow.repo(PersonMatchRepository).count() == 1


async def test_upsert_rejects_invalid_entities(uow: UnitOfWork, tmp_path: Path) -> None:
    show, episode, sources, _, _, store = await _setup(uow, tmp_path)
    await _turn(uow, episode.id, "mic:mic0", 0.0, 1.0)
    dana = await _person(uow, show.id, "Dana")
    other_show = await ShowService(uow).create(f"Other {new_uuid7().hex[:8]}")
    outsider = await _person(uow, other_show.id, "Outsider")
    service = MatchService(uow, datasets_dir=tmp_path / "datasets", store=store)

    # A failed write rolls its transaction back and expires loaded objects, so
    # keep the ids the rest of the test needs.
    show_id = show.id
    episode_id = episode.id
    source_id = sources[0].id
    dana_id = dana.id
    outsider_id = outsider.id
    missing = new_uuid7()

    with pytest.raises(InvalidOperationError, match="different show"):
        await service.upsert(
            episode_id, "mic:mic0", person_id=outsider_id, confirmed=False
        )

    with pytest.raises(InvalidOperationError, match="must name a person"):
        await service.upsert(episode_id, "mic:mic0", confirmed=True)

    with pytest.raises(InvalidOperationError, match="no speaker turns"):
        await service.upsert(
            episode_id, "does-not-exist", person_id=dana_id, confirmed=False
        )

    with pytest.raises(InvalidOperationError, match="must not be empty"):
        await service.upsert(episode_id, "   ", person_id=dana_id, confirmed=False)

    with pytest.raises(NotFoundError):
        await service.upsert(
            episode_id, "mic:mic0", person_id=missing, confirmed=False
        )

    other_episode = await uow.repository(Episode).add(
        Episode(show_id=show_id, title="Other")
    )
    other_episode_id = other_episode.id
    await _turn(uow, other_episode_id, "S0", 0.0, 1.0)
    track = await _track(uow, episode_id, source_id)
    track_id = track.id
    with pytest.raises(InvalidOperationError, match="different episode"):
        await service.upsert(
            other_episode_id,
            "S0",
            person_id=dana_id,
            face_track_id=track_id,
            confirmed=False,
        )
    with pytest.raises(NotFoundError):
        await service.upsert(
            episode_id,
            "mic:mic0",
            person_id=dana_id,
            face_track_id=missing,
            confirmed=False,
        )


async def test_overview_merges_turns_and_matches(uow: UnitOfWork, tmp_path: Path) -> None:
    show, episode, _, _, _, store = await _setup(uow, tmp_path)
    await _turn(uow, episode.id, "S0", 0.0, 1.5)
    await _turn(uow, episode.id, "S0", 2.0, 2.5)
    await _turn(uow, episode.id, "S1", 3.0, 4.0)
    dana = await _person(uow, show.id, "Dana")
    service = MatchService(uow, datasets_dir=tmp_path / "datasets", store=store)
    await service.upsert(episode.id, "S0", person_id=dana.id, confirmed=True)
    # A suggestion whose turns were removed still appears: the match is the
    # source of truth for the cluster list, not only the current turns.
    await uow.repo(PersonMatchRepository).add(
        PersonMatch(episode_id=episode.id, cluster="ghost", person_id=dana.id)
    )

    rows = {row.cluster: row for row in await service.overview(episode.id)}
    assert set(rows) == {"S0", "S1", "ghost"}
    assert rows["S0"].turn_count == 2
    assert rows["S0"].duration_s == pytest.approx(2.0)
    assert rows["S0"].person_name == "Dana"
    assert rows["S0"].confirmed is True
    assert rows["S0"].voiceprint is False
    assert rows["S1"].turn_count == 1
    assert rows["S1"].person_id is None
    assert rows["ghost"].turn_count == 0


async def test_overview_voiceprint_is_show_scoped(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    """A sample from any episode counts; a person without one stays false."""

    show, episode, _, _, _, store = await _setup(uow, tmp_path)
    await _turn(uow, episode.id, "S0", 0.0, 1.0)
    await _turn(uow, episode.id, "S1", 1.0, 2.0)
    dana = await _person(uow, show.id, "Dana")
    noa = await _person(uow, show.id, "Noa")
    other_episode = await uow.repository(Episode).add(
        Episode(show_id=show.id, title="Other")
    )
    await uow.repo(VoiceprintRepository).add(
        Voiceprint(
            person_id=dana.id,
            model=MODEL,
            embedding=[1.0] + [0.0] * 191,
            quality=0.9,
            episode_id=other_episode.id,
        )
    )
    service = MatchService(uow, datasets_dir=tmp_path / "datasets", store=store)
    await service.upsert(episode.id, "S0", person_id=dana.id, confirmed=False)
    await service.upsert(episode.id, "S1", person_id=noa.id, confirmed=False)

    rows = {row.cluster: row for row in await service.overview(episode.id)}
    assert rows["S0"].voiceprint is True
    assert rows["S1"].voiceprint is False


async def test_require_cleared_names_every_unresolved_cluster(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    show, episode, _, datasets, _, store = await _setup(uow, tmp_path)
    await _turn(uow, episode.id, "mic:moran", 0.0, 1.0)
    await _turn(uow, episode.id, "mic:noa", 1.0, 2.0)
    dana = await _person(uow, show.id, "Dana")
    service = MatchService(uow, datasets_dir=datasets, store=store)
    await service.upsert(episode.id, "mic:noa", person_id=dana.id, confirmed=True)

    assert await service.unresolved(episode.id) == [
        "mic:moran (no match, no person, no face track, no voiceprint)",
        "mic:noa (no face track, no voiceprint)",
    ]
    with pytest.raises(ConflictError) as raised:
        await service.require_cleared(episode.id)
    message = str(raised.value)
    for fragment in (
        "mic:moran",
        "mic:noa",
        "no person",
        "no face track",
        "no voiceprint",
    ):
        assert fragment in message


# --------------------------------------------------------------------------- export


async def test_export_contains_only_confirmed_rows_and_round_trips(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    show, episode, sources, datasets, root, store = await _setup(uow, tmp_path)
    await _turn(uow, episode.id, "mic:mic0", 0.0, 1.0)
    await _turn(uow, episode.id, "mic:mic0", 3.0, 4.25)
    await _turn(uow, episode.id, "mic:mic1", 1.0, 2.0)
    dana = await _person(uow, show.id, "Dana", consent={"granted": True})
    noa = await _person(uow, show.id, "Noa")
    track = await _track(uow, episode.id, sources[0].id)
    service = MatchService(uow, datasets_dir=datasets, store=store)
    await service.upsert(
        episode.id,
        "mic:mic0",
        person_id=dana.id,
        face_track_id=track.id,
        confirmed=True,
    )
    # A suggestion for another cluster must never reach the export.
    await service.upsert(episode.id, "mic:mic1", person_id=noa.id, confirmed=False)

    labels = LabelService(uow, datasets_dir=datasets, store=store)
    result = await labels.export(episode.id)

    rttm_text = _label_text(store, root, "turns.rttm")
    uem_text = _label_text(store, root, "turns.uem")
    people_text = _label_text(store, root, "people.json")
    faces_text = _label_text(store, root, "faces.json")

    turns = parse_rttm(rttm_text)
    assert result.turn_count == 2
    assert len(turns) == 2
    assert all(turn.file_id == str(episode.id) for turn in turns)
    assert {turn.person_id for turn in turns} == {str(dana.id)}
    assert [turn.start_s for turn in turns] == pytest.approx([0.0, 3.0])
    assert [turn.duration_s for turn in turns] == pytest.approx([1.0, 1.25])
    assert str(noa.id) not in rttm_text

    people = parse_people(people_text)
    assert [person.id for person in people] == [str(dana.id)]
    assert people[0].consent == {"granted": True, "status": "active"}
    assert "Noa" not in people_text

    faces = parse_faces(faces_text)
    assert len(faces) == 1
    assert faces[0].person_id == str(dana.id)
    assert faces[0].track_id == str(track.id)
    assert faces[0].source_key == "wide"
    assert faces[0].quality == pytest.approx(0.75)

    # Re-export keeps the data files byte-identical; only the manifest carries
    # a fresh timestamp.
    again = await labels.export(episode.id)
    assert again.turn_count == 2
    assert _label_text(store, root, "turns.rttm") == rttm_text
    assert _label_text(store, root, "turns.uem") == uem_text
    assert _label_text(store, root, "people.json") == people_text
    assert _label_text(store, root, "faces.json") == faces_text


async def test_export_of_an_unconfirmed_only_episode_is_empty(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    show, episode, _, datasets, root, store = await _setup(uow, tmp_path)
    await _turn(uow, episode.id, "mic:mic0", 0.0, 1.0)
    dana = await _person(uow, show.id, "Dana")
    service = MatchService(uow, datasets_dir=datasets, store=store)
    await service.upsert(episode.id, "mic:mic0", person_id=dana.id, confirmed=False)

    # MatchService would refuse the export; only confirmed rows may reach the
    # files, which LabelService is responsible for.
    result = await LabelService(uow, datasets_dir=datasets, store=store).export(episode.id)
    assert result.turn_count == 0
    assert result.person_count == 0
    assert result.face_count == 0
    assert _label_text(store, root, "turns.rttm") == ""
    assert parse_people(_label_text(store, root, "people.json")) == []


async def test_export_blocks_on_consent_and_names_every_offender(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    """A withdrawn or unscoped person stops the export before any file write."""

    show, episode, _, datasets, root, store = await _setup(uow, tmp_path)
    withdrawn = await _person(
        uow, show.id, "Withdrawn", consent={"status": "withdrawn"}
    )
    unscoped = await _person(
        uow, show.id, "Unscoped", consent={"granted": True, "scopes": ["pensieve"]}
    )
    active = await _person(uow, show.id, "Active", consent={"granted": True})
    service = MatchService(uow, datasets_dir=datasets, store=store)
    for index, person in enumerate((withdrawn, unscoped, active)):
        cluster = f"mic:mic{index}"
        await _turn(uow, episode.id, cluster, float(index), float(index) + 1.0)
        await service.upsert(
            episode.id, cluster, person_id=person.id, confirmed=True
        )

    with pytest.raises(ConflictError) as raised:
        await LabelService(uow, datasets_dir=datasets, store=store).export(episode.id)

    message = str(raised.value)
    assert "Withdrawn" in message and str(withdrawn.id) in message
    assert "withdrawn" in message
    assert "Unscoped" in message and str(unscoped.id) in message
    assert "does not cover" in message
    assert "Active" not in message
    assert f"datasets/{_workspace_of(root)}/labels/current" not in store.objects


async def test_export_labels_rechecks_clearance_at_execution(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    """An unconfirm between enqueue and execution blocks the export."""

    episode, datasets, root, store = await _cleared_episode(uow, tmp_path)
    service = MatchService(uow, datasets_dir=datasets, store=store)
    await service.export_labels(episode.id)

    workspace = _workspace_of(root)
    before = {
        key: store.last_modified.get(key)
        for key in store.objects
        if key.startswith(f"datasets/{workspace}/labels/")
    }
    generation = store.objects[f"datasets/{workspace}/labels/current"].decode()
    assert {
        key.rsplit("/", 1)[-1]
        for key in before
        if key.startswith(f"datasets/{workspace}/labels/{generation}/")
    } == {"turns.rttm", "turns.uem", "people.json", "faces.json"}
    assert f"datasets/{workspace}/labels/manifest-{generation}.json" in before

    await service.unconfirm(episode.id, "mic:mic0")

    with pytest.raises(ConflictError) as raised:
        await service.export_labels(episode.id)
    assert "mic:mic0" in str(raised.value)
    assert "unconfirmed" in str(raised.value)

    after = {
        key: store.last_modified.get(key)
        for key in store.objects
        if key.startswith(f"datasets/{workspace}/labels/")
    }
    assert after == before


async def test_export_manifest_matches_files_clearance_and_roster(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    show, episode, sources, datasets, root, store = await _setup(uow, tmp_path)
    await _turn(uow, episode.id, "mic:mic0", 0.0, 1.0)
    await _turn(uow, episode.id, "mic:mic1", 2.0, 3.5)
    dana = await _person(
        uow,
        show.id,
        "Dana",
        consent={"granted": True, "evidence": "signed-form-42"},
    )
    noa = await _person(uow, show.id, "Noa", consent={"granted": True})
    track = await _track(uow, episode.id, sources[0].id)
    # A sample from another episode still counts: voiceprints are show-scoped.
    other_episode = await uow.repository(Episode).add(
        Episode(show_id=show.id, title="Other")
    )
    await uow.repo(VoiceprintRepository).add(
        Voiceprint(
            person_id=dana.id,
            model=MODEL,
            embedding=[0.123456] + [0.0] * 191,
            quality=0.9,
            episode_id=other_episode.id,
        )
    )
    service = MatchService(uow, datasets_dir=datasets, store=store)
    await service.upsert(
        episode.id,
        "mic:mic0",
        person_id=dana.id,
        face_track_id=track.id,
        confirmed=True,
    )
    await service.upsert(episode.id, "mic:mic1", person_id=noa.id, confirmed=True)

    await LabelService(uow, datasets_dir=datasets, store=store).export(episode.id)

    manifest = json.loads(_label_text(store, root, "manifest.json"))
    assert manifest["schema"] == 1
    assert manifest["episode_id"] == str(episode.id)
    assert manifest["dossier_version"] == __version__
    assert manifest["generated_at"].endswith("+00:00")

    assert set(manifest["files"]) == set(LABEL_FILES)
    for name, entry in manifest["files"].items():
        body = _label_bytes(store, root, name)
        assert entry == {
            "sha256": hashlib.sha256(body).hexdigest(),
            "bytes": len(body),
        }

    clusters = manifest["clearance"]["clusters"]
    assert [row["cluster"] for row in clusters] == ["mic:mic0", "mic:mic1"]
    assert clusters[0] == {
        "cluster": "mic:mic0",
        "person_id": str(dana.id),
        "face_track_id": str(track.id),
        "voiceprint": True,
        "confirmed": True,
    }
    assert clusters[1]["person_id"] == str(noa.id)
    assert clusters[1]["face_track_id"] is None
    assert clusters[1]["voiceprint"] is False

    rows = [
        [
            row["cluster"],
            row["person_id"],
            row["face_track_id"],
            row["voiceprint"],
            row["confirmed"],
        ]
        for row in clusters
    ]
    canonical = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert manifest["clearance"]["digest"] == hashlib.sha256(canonical).hexdigest()

    roster = sorted([str(dana.id), str(noa.id)])
    assert manifest["roster"]["person_ids"] == roster
    assert manifest["roster"]["digest"] == hashlib.sha256(
        json.dumps(roster, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    # The manifest is an identity snapshot, never consent evidence or biometrics.
    raw = json.dumps(manifest)
    assert "signed-form-42" not in raw
    assert "granted" not in raw and "consent" not in raw
    assert "0.123456" not in raw
    assert "embedding" not in raw


async def test_export_writes_uem_with_episode_duration_or_last_turn(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    show, episode, _, datasets, root, store = await _setup(uow, tmp_path)
    await _turn(uow, episode.id, "mic:mic0", 1.0, 4.25)
    service = LabelService(uow, datasets_dir=datasets, store=store)

    await service.export(episode.id)
    assert _label_text(store, root, "turns.uem") == f"{episode.id} 1 0.000 4.250\n"

    episode.duration_s = 12.3456
    await uow.session.flush()
    await service.export(episode.id)
    assert _label_text(store, root, "turns.uem") == f"{episode.id} 1 0.000 12.346\n"

    episode.duration_s = None
    await uow.session.execute(delete(SpeakerTurn))
    await uow.session.flush()
    await service.export(episode.id)
    assert _label_text(store, root, "turns.uem") == f"{episode.id} 1 0.000 0.000\n"


async def test_export_rttm_skips_zero_length_turns_and_uses_three_decimals(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    show, episode, _, datasets, root, store = await _setup(uow, tmp_path)
    await _turn(uow, episode.id, "mic:mic0", 0.0, 2.0)
    await _turn(uow, episode.id, "mic:mic0", 2.0, 2.0)
    dana = await _person(uow, show.id, "Dana", consent={"granted": True})
    await MatchService(uow, datasets_dir=datasets, store=store).upsert(
        episode.id, "mic:mic0", person_id=dana.id, confirmed=True
    )

    await LabelService(uow, datasets_dir=datasets, store=store).export(episode.id)

    lines = _label_text(store, root, "turns.rttm").splitlines()
    assert len(lines) == 1
    fields = lines[0].split()
    assert fields[3] == "0.000"
    assert fields[4] == "2.000"
    for line in lines:
        fields = line.split()
        assert fields[3].count(".") == 1 and len(fields[3].split(".")[1]) == 3
        assert fields[4].count(".") == 1 and len(fields[4].split(".")[1]) == 3
        assert float(fields[4]) > 0.0


async def test_export_failure_mid_write_keeps_the_previous_set(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    episode, datasets, root, store = await _cleared_episode(uow, tmp_path)
    service = LabelService(uow, datasets_dir=datasets, store=store)
    await service.export(episode.id)
    workspace = _workspace_of(root)
    generation_before = store.objects[f"datasets/{workspace}/labels/current"]
    before = {
        name: _label_bytes(store, root, name) for name in (*LABEL_FILES, "manifest.json")
    }

    original_put = store.put_stream

    async def failing_put(key, stream, *, size_hint=None):  # type: ignore[no-untyped-def]
        if key.endswith("/faces.json"):
            raise RuntimeError("simulated disk failure")
        return await original_put(key, stream, size_hint=size_hint)

    monkeypatch.setattr(store, "put_stream", failing_put)

    with pytest.raises(RuntimeError, match="simulated disk failure"):
        await service.export(episode.id)

    # The failed generation never became current: the previous set is intact.
    assert store.objects[f"datasets/{workspace}/labels/current"] == generation_before
    after = {
        name: _label_bytes(store, root, name) for name in (*LABEL_FILES, "manifest.json")
    }
    assert after == before


async def test_reexport_preserves_data_file_mtimes(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    episode, datasets, root, store = await _cleared_episode(uow, tmp_path)
    service = LabelService(uow, datasets_dir=datasets, store=store)
    await service.export(episode.id)

    before = {name: _label_bytes(store, root, name) for name in LABEL_FILES}
    await service.export(episode.id)
    after = {name: _label_bytes(store, root, name) for name in LABEL_FILES}
    assert after == before
    assert _label_bytes(store, root, "manifest.json")


async def test_export_task_refuses_after_unconfirm(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker re-checks clearance: a withdrawn cluster raises, writes nothing."""

    from contextlib import asynccontextmanager

    from app.queue.tasks import export_labels

    episode, datasets, root, store = await _cleared_episode(uow, tmp_path)
    await MatchService(uow, datasets_dir=datasets, store=store).unconfirm(
        episode.id, "mic:mic0"
    )
    monkeypatch.setattr(settings, "datasets_dir", datasets)
    monkeypatch.setattr(
        "app.queue.tasks.MatchService",
        lambda uow_: MatchService(uow_, datasets_dir=datasets, store=store),
    )

    @asynccontextmanager
    async def fake_open_uow() -> AsyncIterator[UnitOfWork]:
        yield uow

    async def no_progress(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr("app.queue.tasks.open_uow", fake_open_uow)
    monkeypatch.setattr("app.queue.tasks.report_progress", no_progress)

    with pytest.raises(ConflictError) as raised:
        await export_labels({"job_id": None}, str(episode.id))

    assert "mic:mic0" in str(raised.value)
    assert f"datasets/{_workspace_of(root)}/labels/current" not in store.objects


async def test_export_task_calls_the_service(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import asynccontextmanager

    from app.queue.tasks import export_labels

    episode, datasets, root, store = await _cleared_episode(uow, tmp_path)
    monkeypatch.setattr(settings, "datasets_dir", datasets)
    monkeypatch.setattr(
        "app.queue.tasks.MatchService",
        lambda uow_: MatchService(uow_, datasets_dir=datasets, store=store),
    )

    @asynccontextmanager
    async def fake_open_uow() -> AsyncIterator[UnitOfWork]:
        yield uow

    async def no_progress(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr("app.queue.tasks.open_uow", fake_open_uow)
    monkeypatch.setattr("app.queue.tasks.report_progress", no_progress)

    payload = await export_labels({"job_id": None}, str(episode.id))

    assert payload["turn_count"] == 1
    assert payload["person_count"] == 1
    assert _label_bytes(store, root, "turns.rttm")


# --------------------------------------------------------------------------- enrollment


async def test_enroll_normalises_and_replaces_prior_episode_row(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "voice_backend", MODEL)
    show, episode, _, datasets, root, store = await _setup(uow, tmp_path)
    await _turn(uow, episode.id, "mic:mic0", 0.0, 1.0)
    dana = await _person(uow, show.id, "Dana")
    other_episode = await uow.repository(Episode).add(
        Episode(show_id=show.id, title="Other")
    )
    voiceprints = uow.repo(VoiceprintRepository)
    stale = await voiceprints.add(
        Voiceprint(
            person_id=dana.id,
            model=MODEL,
            embedding=[1.0] + [0.0] * 191,
            quality=0.1,
            episode_id=episode.id,
        )
    )
    elsewhere = await voiceprints.add(
        Voiceprint(
            person_id=dana.id,
            model=MODEL,
            embedding=[1.0] + [0.0] * 191,
            quality=0.2,
            episode_id=other_episode.id,
        )
    )
    vector = [3.0, 4.0] + [0.0] * 190
    _write_voiceprints(store, root, [_voiceprint_entry("mic:mic0", vector=vector)])

    row = await MatchService(uow, datasets_dir=datasets, store=store).enroll(
        dana.id, episode.id, "mic:mic0"
    )

    assert row.id != stale.id
    assert row.model == MODEL
    assert row.quality == pytest.approx(0.9)
    assert row.embedding[:2] == pytest.approx([0.6, 0.8])
    norm = sum(value * value for value in row.embedding) ** 0.5
    assert norm == pytest.approx(1.0)

    current = await voiceprints.list_for_episode(dana.id, episode.id)
    assert [item.id for item in current] == [row.id]
    other = await voiceprints.list_for_episode(dana.id, other_episode.id)
    assert [item.id for item in other] == [elsewhere.id]


async def test_enroll_fails_loudly_without_a_usable_voiceprint(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "voice_backend", MODEL)
    show, episode, _, datasets, root, store = await _setup(uow, tmp_path)
    await _turn(uow, episode.id, "mic:mic0", 0.0, 1.0)
    dana = await _person(uow, show.id, "Dana")
    service = MatchService(uow, datasets_dir=datasets, store=store)

    with pytest.raises(InvalidOperationError, match="embed_voices"):
        await service.enroll(dana.id, episode.id, "mic:mic0")

    _write_voiceprints(store, root, [_voiceprint_entry("mic:mic0", dim=128)])
    with pytest.raises(InvalidOperationError, match="dimension"):
        await service.enroll(dana.id, episode.id, "mic:mic0")

    _write_voiceprints(store, root, [_voiceprint_entry("mic:mic0", model="other")])
    with pytest.raises(InvalidOperationError, match="configured voice backend"):
        await service.enroll(dana.id, episode.id, "mic:mic0")

    _write_voiceprints(store, root, [_voiceprint_entry("mic:mic0", vector=[0.0] * 192)])
    with pytest.raises(InvalidOperationError, match="zero vector"):
        await service.enroll(dana.id, episode.id, "mic:mic0")

    _write_voiceprints(store, root, [_voiceprint_entry("some-other-cluster")])
    with pytest.raises(InvalidOperationError, match="no voiceprint for cluster"):
        await service.enroll(dana.id, episode.id, "mic:mic0")


# --------------------------------------------------------------------------- API


class FakeJobQueue:
    def __init__(self) -> None:
        self.enqueued: list[dict[str, Any]] = []

    async def enqueue(
        self,
        *,
        kind: str,
        queue: str,
        job_id: UUID,
        params: dict[str, Any] | None = None,
    ) -> bool:
        self.enqueued.append(
            {"kind": kind, "queue": queue, "job_id": job_id, "params": params}
        )
        return True

    async def abort(self, *, job_id: UUID, queue: str) -> bool:
        return True


@pytest.fixture
async def client(
    uow: UnitOfWork,
) -> AsyncIterator[tuple[AsyncClient, FakeJobQueue]]:
    queue = FakeJobQueue()

    async def override_uow() -> AsyncIterator[UnitOfWork]:
        yield uow

    app.dependency_overrides[get_uow] = override_uow
    app.dependency_overrides[get_job_queue] = lambda: queue
    transport = ASGITransport(app=app)
    try:
        async with AsyncClient(
            transport=transport, base_url="http://test"
        ) as test_client:
            yield test_client, queue
    finally:
        app.dependency_overrides.clear()


async def test_match_api_status_codes_and_export_enqueue(
    client: tuple[AsyncClient, FakeJobQueue],
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    http, queue = client
    monkeypatch.setattr(settings, "voice_backend", MODEL)
    show, episode, sources, datasets, root, store = await _setup(uow, tmp_path)
    monkeypatch.setattr(settings, "datasets_dir", datasets)
    app.dependency_overrides[get_match_service] = lambda: MatchService(
        uow, datasets_dir=datasets, store=store
    )
    await _turn(uow, episode.id, "mic:mic0", 0.0, 1.0)
    dana = await _person(uow, show.id, "Dana")
    track = await _track(uow, episode.id, sources[0].id)
    _write_voiceprints(store, root, [_voiceprint_entry("mic:mic0")])

    # A rejected write rolls its transaction back and expires loaded objects,
    # so keep the ids used after the first 422.
    episode_id = episode.id
    dana_id = dana.id
    track_id = track.id

    listed = await http.get(f"/api/episodes/{episode_id}/matches")
    assert listed.status_code == 200
    assert listed.json()[0]["cluster"] == "mic:mic0"
    assert listed.json()[0]["confirmed"] is False
    assert listed.json()[0]["voiceprint"] is False

    confirmed = await http.post(
        f"/api/episodes/{episode_id}/match",
        json={
            "cluster": "mic:mic0",
            "person_id": str(dana_id),
            "face_track_id": str(track_id),
            "confirmed": True,
        },
    )
    assert confirmed.status_code == 200
    assert confirmed.json()["person_id"] == str(dana_id)
    assert confirmed.json()["method"] == "human"

    unnamed = await http.post(
        f"/api/episodes/{episode_id}/match",
        json={"cluster": "mic:mic0", "confirmed": True},
    )
    assert unnamed.status_code == 422
    assert unnamed.json()["code"] == "InvalidOperationError"

    cross_show = await http.post(
        f"/api/episodes/{episode_id}/match",
        json={"cluster": "mic:mic0", "person_id": str(new_uuid7()), "confirmed": False},
    )
    assert cross_show.status_code == 404

    enrolled = await http.post(
        f"/api/people/{dana_id}/enroll",
        json={"episode_id": str(episode_id), "cluster": "mic:mic0"},
    )
    assert enrolled.status_code == 200
    assert enrolled.json()["episode_id"] == str(episode_id)
    assert enrolled.json()["model"] == MODEL

    exported = await http.post(f"/api/episodes/{episode_id}/export")
    assert exported.status_code == 202
    job = exported.json()
    assert job["kind"] == "export_labels"
    assert job["status"] == "queued"
    assert queue.enqueued[0]["kind"] == "export_labels"
    assert queue.enqueued[0]["queue"] == "cpu"
    assert queue.enqueued[0]["params"] == {"episode_id": str(episode_id)}

    repeated = await http.post(f"/api/episodes/{episode_id}/export")
    assert repeated.status_code == 202
    assert repeated.json()["id"] == job["id"]
    # arq deduplicates by job id; the fake queue records both attempts, but
    # they must all address the same durable job row.
    assert {entry["job_id"] for entry in queue.enqueued} == {UUID(job["id"])}

    missing = await http.get(
        "/api/episodes/01a251e0-0000-7000-8000-000000000000/matches"
    )
    assert missing.status_code == 404

    missing_export = await http.post(
        "/api/episodes/01a251e0-0000-7000-8000-000000000000/export"
    )
    assert missing_export.status_code == 404


async def test_export_route_is_gated_on_clearance(
    client: tuple[AsyncClient, FakeJobQueue],
    uow: UnitOfWork,
    tmp_path: Path,
) -> None:
    http, queue = client
    show, episode, sources, _, _, store = await _setup(uow, tmp_path)
    app.dependency_overrides[get_match_service] = lambda: MatchService(
        uow, datasets_dir=tmp_path / "datasets", store=store
    )
    await _turn(uow, episode.id, "mic:moran", 0.0, 1.0)
    dana = await _person(uow, show.id, "Dana")
    track = await _track(uow, episode.id, sources[0].id)

    blocked = await http.post(f"/api/episodes/{episode.id}/export")
    assert blocked.status_code == 409
    assert blocked.json()["code"] == "ConflictError"
    assert "mic:moran" in blocked.json()["detail"]
    assert queue.enqueued == []
    # The guard runs before the durable job row is created.
    assert await uow.session.scalar(select(func.count()).select_from(Job)) == 0

    service = MatchService(uow, datasets_dir=tmp_path / "datasets", store=store)
    await service.upsert(
        episode.id,
        "mic:moran",
        person_id=dana.id,
        face_track_id=track.id,
        confirmed=True,
    )
    missing_voiceprint = await http.post(f"/api/episodes/{episode.id}/export")
    assert missing_voiceprint.status_code == 409
    assert "no voiceprint" in missing_voiceprint.json()["detail"]

    await uow.repo(VoiceprintRepository).add(
        Voiceprint(
            person_id=dana.id,
            model=MODEL,
            embedding=[1.0] + [0.0] * 191,
            quality=0.9,
            episode_id=episode.id,
        )
    )
    exported = await http.post(f"/api/episodes/{episode.id}/export")
    assert exported.status_code == 202
    assert exported.json()["kind"] == "export_labels"
    assert queue.enqueued[-1]["kind"] == "export_labels"


async def test_export_route_allows_an_episode_without_clusters(
    client: tuple[AsyncClient, FakeJobQueue],
    uow: UnitOfWork,
    tmp_path: Path,
) -> None:
    """Zero turns means nothing is unresolved; the task exports empty files."""

    http, queue = client
    _, episode, _, _, _, store = await _setup(uow, tmp_path)
    app.dependency_overrides[get_match_service] = lambda: MatchService(
        uow, datasets_dir=tmp_path / "datasets", store=store
    )
    exported = await http.post(f"/api/episodes/{episode.id}/export")
    assert exported.status_code == 202
    assert exported.json()["kind"] == "export_labels"
    assert queue.enqueued[0]["kind"] == "export_labels"


def test_export_task_is_registered_on_cpu() -> None:
    from app.queue.registry import TASK_REGISTRY

    spec = TASK_REGISTRY.get("export_labels")
    assert spec.queue == "cpu"
    assert spec.timeout_s > 0


def test_openapi_includes_mapping_routes() -> None:
    schema = app.openapi()
    assert "/api/episodes/{episode_id}/matches" in schema["paths"]
    assert "/api/episodes/{episode_id}/match" in schema["paths"]
    assert "/api/episodes/{episode_id}/export" in schema["paths"]
    assert "/api/people/{person_id}/enroll" in schema["paths"]


async def test_match_rows_are_visible_in_the_database(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    """The service writes a real ``person_match`` row (not only a DTO)."""

    show, episode, _, datasets, _, store = await _setup(uow, tmp_path)
    await _turn(uow, episode.id, "mic:mic0", 0.0, 1.0)
    dana = await _person(uow, show.id, "Dana")
    await MatchService(uow, datasets_dir=datasets, store=store).upsert(
        episode.id, "mic:mic0", person_id=dana.id, confirmed=True
    )
    count = await uow.session.scalar(
        select(func.count()).select_from(PersonMatch)
    )
    assert count == 1
