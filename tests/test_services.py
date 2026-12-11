"""Service behaviour: conflicts, missing rows, transaction boundaries."""

from __future__ import annotations

import asyncio
from uuid import UUID, uuid4

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.config import settings
from app.core.exceptions import ConflictError, InvalidOperationError, NotFoundError
from app.core.ids import new_uuid7
from app.models.episode import Episode
from app.models.face_track import FaceTrack
from app.models.faceprint import Faceprint
from app.models.person import Person
from app.models.person_match import PersonMatch
from app.models.seat import Seat
from app.models.show import Show
from app.models.source import Source
from app.models.speaker_turn import SpeakerTurn
from app.models.voiceprint import Voiceprint
from app.repositories.episode import EpisodeRepository
from app.repositories.match_event import MatchEventRepository
from app.repositories.person import FaceprintRepository
from app.repositories.track import (
    FaceTrackRepository,
    PersonMatchRepository,
    SpeakerTurnRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.episodes import EpisodeService
from app.services.matches import MatchService
from app.services.people import PersonService
from app.services.seasons import SeasonService
from app.services.shows import ShowService
from tests.fakes import FakeObjectStore


async def _episode(uow, show_id, title=""):  # type: ignore[no-untyped-def]
    """Create an episode the required-season way, for service fixtures."""

    season, _count = await SeasonService(uow).create(
        show_id, f"Season {uuid4().hex[:8]}"
    )
    return await EpisodeService(uow).create(show_id, title, season_id=season.id)


async def test_show_create_and_conflict(uow) -> None:  # type: ignore[no-untyped-def]
    service = ShowService(uow)
    show = await service.create("Morning Show")
    assert show.name == "Morning Show"

    with pytest.raises(ConflictError):
        await service.create("Morning Show")


async def test_person_create_and_conflict(uow) -> None:  # type: ignore[no-untyped-def]
    show = await ShowService(uow).create("Roster Show")
    people = PersonService(uow)

    person = await people.create(show.id, "Dana", aliases=["Dani"])
    assert person.aliases == ["Dani"]

    with pytest.raises(ConflictError):
        await people.create(show.id, "Dana")


async def test_missing_entities_raise_not_found(uow) -> None:  # type: ignore[no-untyped-def]
    missing = new_uuid7()
    with pytest.raises(NotFoundError):
        await ShowService(uow).detail(missing)
    with pytest.raises(NotFoundError):
        await EpisodeService(uow).create(missing, season_id=new_uuid7())
    with pytest.raises(NotFoundError):
        await PersonService(uow).detail(missing)
    with pytest.raises(NotFoundError):
        await PersonService(uow).update(missing, role="host")


async def test_episode_status_validation(uow) -> None:  # type: ignore[no-untyped-def]
    show = await ShowService(uow).create("Episode Show")
    episode = await _episode(uow, show.id, "Pilot")

    updated = await EpisodeService(uow).update(
        episode.id, status="ready", duration_s=12.5
    )
    assert updated.status == "ready"
    assert updated.duration_s == pytest.approx(12.5)

    with pytest.raises(InvalidOperationError):
        await EpisodeService(uow).update(episode.id, status="bogus")


async def test_commit_is_visible_to_a_new_session(uow, factory) -> None:  # type: ignore[no-untyped-def]
    show = await ShowService(uow).create("Committed Show")

    async with factory() as other:
        found = await other.get(Show, show.id)
        assert found is not None
        assert found.name == "Committed Show"


async def test_rollback_hides_writes(uow) -> None:  # type: ignore[no-untyped-def]
    shows = uow.repository(Show)
    await shows.add(Show(name="Rolled Back"))
    assert await shows.find_by(name="Rolled Back") is not None

    await uow.rollback()
    assert await shows.find_by(name="Rolled Back") is None


async def test_nested_integrity_error_is_contained(uow) -> None:  # type: ignore[no-untyped-def]
    await uow.repository(Show).add(Show(name="Existing"))

    async with uow.transaction():
        with pytest.raises(ConflictError):
            # Depth 2: the inner savepoint rolls back, the service converts the
            # IntegrityError, and the outer unit stays usable.
            await ShowService(uow).create("Existing")
        await ShowService(uow).create("After Failure")

    assert await uow.repository(Show).find_by(name="After Failure") is not None
    assert await uow.repository(Show).count() == 2


async def test_nested_services_commit_once(uow, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    calls = 0
    original = uow.commit

    async def counting_commit() -> None:
        nonlocal calls
        calls += 1
        await original()

    monkeypatch.setattr(uow, "commit", counting_commit)

    class Wrapper(BaseService):
        async def create_two(self, prefix: str) -> None:
            shows = ShowService(self._uow)
            async with self._uow.transaction():
                await shows.create(f"{prefix}-1")
                await shows.create(f"{prefix}-2")

    await Wrapper(uow).create_two("Nested")
    assert calls == 1
    assert await uow.repository(Show).count() == 2


async def test_nested_failure_rolls_back_the_unit(uow) -> None:  # type: ignore[no-untyped-def]
    class FailingWrapper(BaseService):
        async def create_then_fail(self) -> None:
            shows = ShowService(self._uow)
            async with self._uow.transaction():
                await shows.create("Nested Failure")
                raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        await FailingWrapper(uow).create_then_fail()

    assert await uow.repository(Show).find_by(name="Nested Failure") is None


async def test_delete_person_cascades_biometrics(uow) -> None:  # type: ignore[no-untyped-def]
    show = await ShowService(uow).create("Biometrics Show")
    person = await PersonService(uow).create(show.id, "Biometric Person")
    await uow.repository(Voiceprint).add(
        Voiceprint(
            person_id=person.id,
            model="eres2net",
            embedding=[0.0] * 191 + [1.0],
            quality=0.7,
        )
    )

    await PersonService(uow).delete(person.id)
    remaining = await uow.session.scalar(
        select(func.count()).select_from(Voiceprint)
    )
    assert remaining == 0


async def test_person_update_and_voiceprint_listing(uow) -> None:  # type: ignore[no-untyped-def]
    show = await ShowService(uow).create("Update Show")
    people = PersonService(uow)
    person = await people.create(show.id, "Old Name", role="guest")

    updated = await people.update(
        person.id, name="New Name", role="host", consent={"status": "granted"}
    )
    assert updated.name == "New Name"
    assert updated.role == "host"
    assert updated.consent == {"status": "granted"}
    assert await people.voiceprints(person.id) == []


async def test_person_consent_is_normalized_and_validated(uow) -> None:  # type: ignore[no-untyped-def]
    show = await ShowService(uow).create("Consent Show")
    people = PersonService(uow)

    created = await people.create(
        show.id, "Dana", consent={"granted": True, "signed": True}
    )
    assert created.consent == {"granted": True, "status": "granted"}

    updated = await people.update(
        created.id, consent={"granted": True, "scopes": ["pensieve", "labels"]}
    )
    assert updated.consent == {
        "granted": True,
        "status": "granted",
        "scopes": ["labels", "pensieve"],
    }

    cleared = await people.update(created.id, consent={})
    assert cleared.consent == {}

    contradiction = {"granted": True, "withdrawn_at": "2026-01-01T00:00:00Z"}
    with pytest.raises(InvalidOperationError, match="granted and withdrawn"):
        await people.create(show.id, "Noa", consent=contradiction)
    with pytest.raises(InvalidOperationError, match="granted and withdrawn"):
        await people.update(created.id, consent=contradiction)

async def test_merge_clusters_moves_turns_and_match(uow) -> None:  # type: ignore[no-untyped-def]
    show = await ShowService(uow).create("Merge Show")
    episode = await _episode(uow, show.id, "Merge Episode")
    person = await PersonService(uow).create(show.id, "Merge Person")
    uow.session.add_all(
        [
            SpeakerTurn(
                episode_id=episode.id,
                cluster="S0",
                start_s=0.0,
                end_s=1.0,
            ),
            SpeakerTurn(
                episode_id=episode.id,
                cluster="S1",
                start_s=1.0,
                end_s=2.0,
            ),
            PersonMatch(
                episode_id=episode.id,
                cluster="S0",
                person_id=person.id,
                confirmed=True,
                method="human",
                score=1.0,
                margin=1.0,
            ),
        ]
    )
    await uow.session.flush()

    moved = await MatchService(uow, store=FakeObjectStore()).merge_clusters(episode.id, "S1", "S0")

    assert moved == 1
    clusters = {
        turn.cluster
        for turn in await uow.repo(SpeakerTurnRepository).list_for_episode(
            episode.id
        )
    }
    assert clusters == {"S0"}


async def test_delete_person_cascades_matches_and_biometrics(uow) -> None:  # type: ignore[no-untyped-def]
    show = await ShowService(uow).create("Cascade Show")
    episode = await _episode(uow, show.id, "Cascade Episode")
    person = await PersonService(uow).create(show.id, "Cascade Person")
    uow.session.add(
        SpeakerTurn(
            episode_id=episode.id, cluster="S0", start_s=0.0, end_s=1.0
        )
    )
    await uow.session.flush()
    uow.session.add_all(
        [
            PersonMatch(
                episode_id=episode.id,
                cluster="S0",
                person_id=person.id,
                confirmed=True,
                method="human",
                score=1.0,
                margin=1.0,
            ),
            Voiceprint(
                person_id=person.id,
                model="test",
                embedding=[0.0] * 191 + [1.0],
                quality=0.5,
            ),
            Faceprint(
                person_id=person.id,
                model="test",
                embedding=[0.0] * 511 + [1.0],
                quality=0.5,
            ),
            Seat(
                person_id=person.id,
                camera_key="cam",
                cx=0.5,
                cy=0.5,
                confidence=0.5,
            ),
        ]
    )
    await uow.session.flush()

    await PersonService(uow).delete(person.id)

    for model in (PersonMatch, Voiceprint, Faceprint, Seat):
        remaining = await uow.session.scalar(
            select(func.count()).select_from(model)
        )
        assert remaining == 0, model.__name__

    dangling = await uow.session.scalar(
        select(func.count())
        .select_from(PersonMatch)
        .where(PersonMatch.confirmed.is_(True), PersonMatch.person_id.is_(None))
    )
    assert dangling == 0


async def test_merge_and_split_record_audit_events(uow) -> None:  # type: ignore[no-untyped-def]
    show = await ShowService(uow).create("Audit Show")
    episode = await _episode(uow, show.id, "Audit Episode")
    person = await PersonService(uow).create(show.id, "Audit Person")
    first = SpeakerTurn(episode_id=episode.id, cluster="S0", start_s=0.0, end_s=1.0)
    second = SpeakerTurn(episode_id=episode.id, cluster="S0", start_s=1.0, end_s=2.0)
    third = SpeakerTurn(episode_id=episode.id, cluster="S1", start_s=2.0, end_s=3.0)
    uow.session.add_all(
        [
            first,
            second,
            third,
            PersonMatch(
                episode_id=episode.id,
                cluster="S0",
                person_id=person.id,
                confirmed=True,
                method="human",
                score=1.0,
                margin=1.0,
            ),
        ]
    )
    await uow.session.flush()
    service = MatchService(uow, store=FakeObjectStore())

    moved = await service.merge_clusters(episode.id, "S0", "S1")
    assert moved == 2

    events = await uow.repo(MatchEventRepository).list_for_episode(episode.id)
    assert [event.action for event in events] == ["merge"]
    merge_event = events[0]
    assert merge_event.cluster == "S1"
    assert merge_event.from_cluster == "S0"
    assert merge_event.person_id == person.id
    assert merge_event.payload["moved_turn_ids"] == [str(first.id), str(second.id)]
    assert merge_event.payload["before"]["source"]["cluster"] == "S0"
    assert merge_event.payload["after"]["cluster"] == "S1"
    assert "embedding" not in str(merge_event.payload)

    result = await service.split_cluster(episode.id, "S1", [first.id, second.id])
    assert result.cluster == "S1:s1"
    assert result.moved == 2

    clusters = {
        turn.id: turn.cluster
        for turn in await uow.repo(SpeakerTurnRepository).list_for_episode(
            episode.id
        )
    }
    assert clusters == {first.id: "S1:s1", second.id: "S1:s1", third.id: "S1"}

    by_action = {
        event.action: event
        for event in await uow.repo(MatchEventRepository).list_for_episode(
            episode.id
        )
    }
    assert set(by_action) == {"merge", "split"}
    split_event = by_action["split"]
    assert split_event.cluster == "S1:s1"
    assert split_event.from_cluster == "S1"
    assert split_event.payload["moved_turn_ids"] == [str(first.id), str(second.id)]

    new_match = await uow.repo(PersonMatchRepository).for_cluster(
        episode.id, "S1:s1"
    )
    assert new_match is not None
    assert new_match.confirmed is False
    assert new_match.person_id is None
    assert new_match.face_track_id is None


async def test_split_rejects_foreign_turns_and_moves_nothing(uow) -> None:  # type: ignore[no-untyped-def]
    show = await ShowService(uow).create("Split Guard Show")
    episode = await _episode(uow, show.id, "Split Guard Episode")
    source = SpeakerTurn(episode_id=episode.id, cluster="S0", start_s=0.0, end_s=1.0)
    other = SpeakerTurn(episode_id=episode.id, cluster="S1", start_s=1.0, end_s=2.0)
    async with uow.transaction():
        uow.session.add_all([source, other])
        await uow.session.flush()
    service = MatchService(uow, store=FakeObjectStore())
    episode_id = episode.id
    source_id, other_id = source.id, other.id

    with pytest.raises(InvalidOperationError, match="does not belong"):
        await service.split_cluster(episode_id, "S0", [source_id, other_id])
    with pytest.raises(InvalidOperationError, match="does not belong"):
        await service.split_cluster(episode_id, "S0", [new_uuid7()])
    with pytest.raises(InvalidOperationError, match="at least one turn"):
        await service.split_cluster(episode_id, "S0", [])

    clusters = {
        turn.id: turn.cluster
        for turn in await uow.repo(SpeakerTurnRepository).list_for_episode(
            episode_id
        )
    }
    assert clusters == {source_id: "S0", other_id: "S1"}
    assert await uow.repo(PersonMatchRepository).count() == 0
    assert await uow.repo(MatchEventRepository).count() == 0


async def test_split_emptying_an_unconfirmed_cluster_deletes_its_match(uow) -> None:  # type: ignore[no-untyped-def]
    show = await ShowService(uow).create("Empty Unconfirmed Show")
    episode = await _episode(uow, show.id, "Empty Unconfirmed Episode")
    person = await PersonService(uow).create(show.id, "Solo Person")
    turn = SpeakerTurn(episode_id=episode.id, cluster="S0", start_s=0.0, end_s=1.0)
    uow.session.add(turn)
    await uow.session.flush()
    uow.session.add(
        PersonMatch(
            episode_id=episode.id,
            cluster="S0",
            person_id=person.id,
            confirmed=False,
        )
    )
    await uow.session.flush()
    service = MatchService(uow, store=FakeObjectStore())
    episode_id = episode.id
    turn_id = turn.id

    result = await service.split_cluster(episode_id, "S0", [turn_id])

    assert result.cluster == "S0:s1"
    assert result.moved == 1
    assert await uow.repo(PersonMatchRepository).for_cluster(episode_id, "S0") is None
    overview = await service.overview(episode_id)
    assert {row.cluster for row in overview} == {"S0:s1"}
    event = (await uow.repo(MatchEventRepository).list_for_episode(episode_id))[0]
    assert event.payload["source_match"] == "deleted"


async def test_split_emptying_a_confirmed_cluster_is_refused(uow) -> None:  # type: ignore[no-untyped-def]
    show = await ShowService(uow).create("Empty Confirmed Show")
    episode = await _episode(uow, show.id, "Empty Confirmed Episode")
    person = await PersonService(uow).create(show.id, "Cleared Person")
    turn = SpeakerTurn(episode_id=episode.id, cluster="S0", start_s=0.0, end_s=1.0)
    async with uow.transaction():
        uow.session.add(turn)
        await uow.session.flush()
        uow.session.add(
            PersonMatch(
                episode_id=episode.id,
                cluster="S0",
                person_id=person.id,
                confirmed=True,
                method="human",
                score=1.0,
                margin=1.0,
            )
        )
        await uow.session.flush()
    service = MatchService(uow, store=FakeObjectStore())
    episode_id = episode.id
    person_id = person.id
    turn_id = turn.id

    with pytest.raises(InvalidOperationError, match="merge"):
        await service.split_cluster(episode_id, "S0", [turn_id])

    clusters = {
        row.id: row.cluster
        for row in await uow.repo(SpeakerTurnRepository).list_for_episode(
            episode_id
        )
    }
    assert clusters == {turn_id: "S0"}
    match = await uow.repo(PersonMatchRepository).for_cluster(episode_id, "S0")
    assert match is not None
    assert match.confirmed is True
    assert match.person_id == person_id
    assert await uow.repo(PersonMatchRepository).for_cluster(
        episode_id, "S0:s1"
    ) is None
    assert await uow.repo(MatchEventRepository).count() == 0


async def test_split_into_an_existing_cluster_is_refused(uow) -> None:  # type: ignore[no-untyped-def]
    show = await ShowService(uow).create("Split Collision Show")
    episode = await _episode(uow, show.id, "Split Collision Episode")
    person = await PersonService(uow).create(show.id, "Collision Person")
    first = SpeakerTurn(episode_id=episode.id, cluster="S0", start_s=0.0, end_s=1.0)
    second = SpeakerTurn(episode_id=episode.id, cluster="S0", start_s=1.0, end_s=2.0)
    third = SpeakerTurn(episode_id=episode.id, cluster="S1", start_s=2.0, end_s=3.0)
    async with uow.transaction():
        uow.session.add_all([first, second, third])
        await uow.session.flush()
        uow.session.add(
            PersonMatch(
                episode_id=episode.id,
                cluster="S1",
                person_id=person.id,
                confirmed=True,
                method="human",
                score=1.0,
                margin=1.0,
            )
        )
        await uow.session.flush()
    service = MatchService(uow, store=FakeObjectStore())
    episode_id = episode.id
    person_id = person.id
    first_id = first.id

    with pytest.raises(InvalidOperationError, match="already exists"):
        await service.split_cluster(
            episode_id, "S0", [first_id], new_cluster="S1"
        )

    clusters = {
        row.id: row.cluster
        for row in await uow.repo(SpeakerTurnRepository).list_for_episode(
            episode_id
        )
    }
    assert clusters[first_id] == "S0"
    match = await uow.repo(PersonMatchRepository).for_cluster(episode_id, "S1")
    assert match is not None
    assert match.confirmed is True
    assert match.person_id == person_id
    assert await uow.repo(MatchEventRepository).count() == 0


async def test_merge_and_split_of_a_vanished_cluster_conflict(uow) -> None:  # type: ignore[no-untyped-def]
    show = await ShowService(uow).create("Vanished Show")
    episode = await _episode(uow, show.id, "Vanished Episode")
    turn = SpeakerTurn(episode_id=episode.id, cluster="S1", start_s=0.0, end_s=1.0)
    async with uow.transaction():
        uow.session.add(turn)
        await uow.session.flush()
    service = MatchService(uow, store=FakeObjectStore())
    episode_id = episode.id
    turn_id = turn.id

    with pytest.raises(ConflictError, match="no longer exists"):
        await service.merge_clusters(episode_id, "S0", "S1")
    with pytest.raises(ConflictError, match="no longer exists"):
        await service.split_cluster(episode_id, "S0", [turn_id])


async def test_identity_write_maps_deadlock_to_conflict(uow, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from sqlalchemy.exc import OperationalError

    show = await ShowService(uow).create("Deadlock Show")
    episode = await _episode(uow, show.id, "Deadlock Episode")
    uow.session.add(
        SpeakerTurn(
            episode_id=episode.id, cluster="S0", start_s=0.0, end_s=1.0
        )
    )
    await uow.session.flush()

    class Deadlock(Exception):
        sqlstate = "40P01"

    async def deadlock(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise OperationalError("SELECT 1", {}, Deadlock("deadlock detected"))

    monkeypatch.setattr(uow.session, "flush", deadlock)
    with pytest.raises(ConflictError, match="retry the operation"):
        await MatchService(uow, store=FakeObjectStore()).upsert(episode.id, "S0")


async def test_identity_write_maps_integrity_error_to_conflict(uow, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from sqlalchemy.exc import IntegrityError

    show = await ShowService(uow).create("Integrity Show")
    episode = await _episode(uow, show.id, "Integrity Episode")
    uow.session.add(
        SpeakerTurn(
            episode_id=episode.id, cluster="S0", start_s=0.0, end_s=1.0
        )
    )
    await uow.session.flush()

    async def duplicate(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise IntegrityError("INSERT", {}, Exception("duplicate key"))

    monkeypatch.setattr(uow.session, "flush", duplicate)
    with pytest.raises(ConflictError, match="retry the operation"):
        await MatchService(uow, store=FakeObjectStore()).upsert(episode.id, "S0")


async def test_confirm_and_merge_serialize_per_episode(engine, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Two real connections: the merge waits for the episode lock.

    The confirmation is paused after taking ``FOR UPDATE``; the merge blocks on
    the same row. Once released, the merge must read the committed stamp rather
    than the stale pre-stamp rows, so the confirmation survives on the merged
    target (or the merge loses with a 409) - never silently lost.
    """

    maker = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    setup = maker()
    show = Show(name=f"Lock {new_uuid7().hex[:8]}")
    try:
        setup.add(show)
        await setup.flush()
        episode = Episode(show_id=show.id, title="Locked")
        person = Person(show_id=show.id, name="Locked Person")
        setup.add_all([episode, person])
        await setup.flush()
        setup.add_all(
            [
                SpeakerTurn(
                    episode_id=episode.id, cluster="S0", start_s=0.0, end_s=1.0
                ),
                SpeakerTurn(
                    episode_id=episode.id, cluster="S1", start_s=1.0, end_s=2.0
                ),
                PersonMatch(
                    episode_id=episode.id,
                    cluster="S0",
                    person_id=person.id,
                    confirmed=False,
                ),
            ]
        )
        await setup.commit()
        episode_id = episode.id
        person_id = person.id
    finally:
        await setup.close()

    try:
        async with maker() as session_a, maker() as session_b:
            uow_a = UnitOfWork(session_a)
            uow_b = UnitOfWork(session_b)
            locked = asyncio.Event()
            release = asyncio.Event()
            attempting = asyncio.Event()

            repo_a = uow_a.repo(EpisodeRepository)
            acquire_a = repo_a.lock

            async def paused_lock(target: UUID) -> Episode:
                episode_row = await acquire_a(target)
                locked.set()
                await release.wait()
                return episode_row

            repo_b = uow_b.repo(EpisodeRepository)
            acquire_b = repo_b.lock

            async def waiting_lock(target: UUID) -> Episode:
                attempting.set()
                return await acquire_b(target)

            monkeypatch.setattr(repo_a, "lock", paused_lock)
            monkeypatch.setattr(repo_b, "lock", waiting_lock)

            confirm = asyncio.create_task(
                MatchService(uow_a, store=FakeObjectStore()).upsert(
                    episode_id, "S0", person_id=person_id, confirmed=True
                )
            )
            await asyncio.wait_for(locked.wait(), timeout=10)
            merge = asyncio.create_task(
                MatchService(uow_b, store=FakeObjectStore()).merge_clusters(episode_id, "S0", "S1")
            )
            await asyncio.wait_for(attempting.wait(), timeout=10)
            await asyncio.sleep(0.1)
            assert not merge.done()
            release.set()
            await asyncio.wait_for(confirm, timeout=10)
            merge_conflict = False
            try:
                await asyncio.wait_for(merge, timeout=10)
            except ConflictError:
                merge_conflict = True

        async with maker() as check:
            rows = (
                await check.scalars(
                    select(PersonMatch).where(
                        PersonMatch.episode_id == episode_id
                    )
                )
            ).all()
            survivors = {
                row.cluster: (row.confirmed, row.person_id) for row in rows
            }
        expected_cluster = "S0" if merge_conflict else "S1"
        assert survivors.get(expected_cluster) == (True, person_id)
    finally:
        async with maker() as cleanup:
            stored = await cleanup.get(Show, show.id)
            if stored is not None:
                await cleanup.delete(stored)
                await cleanup.commit()


async def _faceprint_fixture(
    uow,  # type: ignore[no-untyped-def]
    monkeypatch: pytest.MonkeyPatch,
    *,
    quality: float = 0.7,
) -> tuple[Episode, Person, FaceTrack]:
    monkeypatch.setattr(settings, "face_embed_backend", "arcface")
    show = await ShowService(uow).create(f"Faceprint Show {new_uuid7().hex[:8]}")
    episode = await _episode(uow, show.id, "Faceprint Episode")
    person = await PersonService(uow).create(show.id, "Faceprint Person")
    source = Source(episode_id=episode.id, kind="angle", key="cam0", path="cam0.mp4")
    turn = SpeakerTurn(episode_id=episode.id, cluster="S0", start_s=0.0, end_s=1.0)
    uow.session.add_all([source, turn])
    await uow.session.flush()
    track = await uow.repo(FaceTrackRepository).add(
        FaceTrack(
            episode_id=episode.id,
            source_id=source.id,
            start_s=0.0,
            end_s=1.0,
            cx=0.5,
            cy=0.5,
            w=0.2,
            h=0.2,
            cluster="cam0:c1",
            quality=quality,
            embedding=[1.0] + [0.0] * 511,
            # The fixture patches the configured backend to arcface, so the
            # track carries matching arcface provenance (raw width 512).
            embedding_model="arcface",
            embedding_dim=512,
        )
    )
    return episode, person, track


async def test_confirming_a_match_writes_exactly_one_faceprint(
    uow, monkeypatch  # type: ignore[no-untyped-def]
) -> None:
    episode, person, track = await _faceprint_fixture(uow, monkeypatch)
    service = MatchService(uow, store=FakeObjectStore())
    faceprints = uow.repo(FaceprintRepository)

    await service.upsert(
        episode.id, "S0", person_id=person.id, face_track_id=track.id, confirmed=True
    )
    first = await faceprints.list_for_scope(person.id, "arcface", episode.id)
    assert len(first) == 1
    assert first[0].episode_id == episode.id
    assert first[0].quality == pytest.approx(0.7)

    await service.upsert(
        episode.id, "S0", person_id=person.id, face_track_id=track.id, confirmed=True
    )
    repeated = await faceprints.list_for_scope(person.id, "arcface", episode.id)
    assert [row.id for row in repeated] == [first[0].id]


async def test_faceprint_dedupe_replaces_only_a_higher_quality_sample(
    uow, monkeypatch  # type: ignore[no-untyped-def]
) -> None:
    episode, person, track = await _faceprint_fixture(uow, monkeypatch, quality=0.4)
    service = MatchService(uow, store=FakeObjectStore())
    faceprints = uow.repo(FaceprintRepository)
    await service.upsert(
        episode.id, "S0", person_id=person.id, face_track_id=track.id, confirmed=True
    )
    [stored] = await faceprints.list_for_scope(person.id, "arcface", episode.id)

    # A near-duplicate with lower quality leaves the stored row untouched.
    track.quality = 0.3
    track.embedding = [1.0, 0.05] + [0.0] * 510
    await service.upsert(
        episode.id, "S0", person_id=person.id, face_track_id=track.id, confirmed=True
    )
    [unchanged] = await faceprints.list_for_scope(person.id, "arcface", episode.id)
    assert unchanged.id == stored.id
    assert unchanged.quality == pytest.approx(0.4)
    assert unchanged.embedding[1] == pytest.approx(0.0)

    # A higher-quality near-duplicate replaces both vector and quality.
    track.quality = 0.9
    track.embedding = [1.0, 0.1] + [0.0] * 510
    await service.upsert(
        episode.id, "S0", person_id=person.id, face_track_id=track.id, confirmed=True
    )
    [replaced] = await faceprints.list_for_scope(person.id, "arcface", episode.id)
    assert replaced.id == stored.id
    assert replaced.quality == pytest.approx(0.9)
    assert replaced.embedding[1] > 0.0

    # A different face is a new sample.
    track.quality = 0.95
    track.embedding = [0.0, 1.0] + [0.0] * 510
    await service.upsert(
        episode.id, "S0", person_id=person.id, face_track_id=track.id, confirmed=True
    )
    assert len(await faceprints.list_for_scope(person.id, "arcface", episode.id)) == 2


async def test_faceprint_hook_needs_confirmation_embedding_and_face_identity(
    uow, monkeypatch  # type: ignore[no-untyped-def]
) -> None:
    episode, person, track = await _faceprint_fixture(uow, monkeypatch)
    service = MatchService(uow, store=FakeObjectStore())
    faceprints = uow.repo(FaceprintRepository)

    await service.upsert(
        episode.id, "S0", person_id=person.id, face_track_id=track.id, confirmed=False
    )
    assert await faceprints.count() == 0

    track.embedding = None
    await service.upsert(
        episode.id, "S0", person_id=person.id, face_track_id=track.id, confirmed=True
    )
    assert await faceprints.count() == 0

    track.embedding = [1.0] + [0.0] * 511
    monkeypatch.setattr(settings, "face_embed_backend", None)
    await service.upsert(
        episode.id, "S0", person_id=person.id, face_track_id=track.id, confirmed=True
    )
    assert await faceprints.count() == 0


@pytest.mark.parametrize(
    ("embedding_model", "embedding_dim"),
    [
        ("sface", 128),  # set model differs from configured arcface
        (None, None),  # legacy row: only accepted for sface
        ("arcface", 128),  # same name, wrong raw width (artifact swap)
    ],
)
async def test_faceprint_sync_skips_mismatched_provenance(
    uow, monkeypatch, embedding_model, embedding_dim  # type: ignore[no-untyped-def]
) -> None:
    episode, person, track = await _faceprint_fixture(uow, monkeypatch)
    track.embedding_model = embedding_model
    track.embedding_dim = embedding_dim
    await uow.session.flush()
    service = MatchService(uow, store=FakeObjectStore())

    match = await service.upsert(
        episode.id, "S0", person_id=person.id, face_track_id=track.id, confirmed=True
    )

    # Confirmation stands; only the faceprint enrolment is skipped.
    assert match.confirmed is True
    assert await uow.repo(FaceprintRepository).count() == 0


async def test_faceprint_sync_accepts_legacy_track_for_sface(
    uow, monkeypatch  # type: ignore[no-untyped-def]
) -> None:
    episode, person, track = await _faceprint_fixture(uow, monkeypatch)
    monkeypatch.setattr(settings, "face_embed_backend", "sface")
    track.embedding_model = None
    track.embedding_dim = None
    await uow.session.flush()
    service = MatchService(uow, store=FakeObjectStore())

    await service.upsert(
        episode.id, "S0", person_id=person.id, face_track_id=track.id, confirmed=True
    )

    rows = await uow.repo(FaceprintRepository).list_for_scope(
        person.id, "sface", episode.id
    )
    assert len(rows) == 1
