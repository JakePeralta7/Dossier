"""Service behaviour: conflicts, missing rows, transaction boundaries."""

from __future__ import annotations

import pytest
from sqlalchemy import func, select

from app.core.exceptions import ConflictError, InvalidOperationError, NotFoundError
from app.core.ids import new_uuid7
from app.models.person_match import PersonMatch
from app.models.show import Show
from app.models.speaker_turn import SpeakerTurn
from app.models.voiceprint import Voiceprint
from app.repositories.track import SpeakerTurnRepository
from app.services.base import BaseService
from app.services.episodes import EpisodeService
from app.services.matches import MatchService
from app.services.people import PersonService
from app.services.shows import ShowService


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
        await EpisodeService(uow).create(missing)
    with pytest.raises(NotFoundError):
        await PersonService(uow).detail(missing)
    with pytest.raises(NotFoundError):
        await PersonService(uow).update(missing, role="host")


async def test_episode_status_validation(uow) -> None:  # type: ignore[no-untyped-def]
    show = await ShowService(uow).create("Episode Show")
    episode = await EpisodeService(uow).create(show.id, "Pilot")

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
    episode = await EpisodeService(uow).create(show.id, "Merge Episode")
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

    moved = await MatchService(uow).merge_clusters(episode.id, "S1", "S0")

    assert moved == 1
    clusters = {
        turn.cluster
        for turn in await uow.repo(SpeakerTurnRepository).list_for_episode(
            episode.id
        )
    }
    assert clusters == {"S0"}
