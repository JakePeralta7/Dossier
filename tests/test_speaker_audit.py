"""Lost-speaker audit: expected (mic truth) vs detected speech rows."""

from __future__ import annotations

import pytest

from app.models.person_match import PersonMatch
from app.models.speaker_turn import SpeakerTurn
from app.repositories.track import EpisodeSpeakerAuditRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.episodes import EpisodeService
from app.services.people import PersonService
from app.services.seasons import SeasonService
from app.services.shows import ShowService
from app.services.tracks import TrackService, _audit_reason
from tests.fakes import FakeObjectStore


def test_audit_reason_branches() -> None:
    assert _audit_reason(100.0, 100.0) == (True, "ok")
    assert _audit_reason(0.0, 10.0) == (True, "ok")
    assert _audit_reason(100.0, 5.0) == (False, "low_activity")
    assert _audit_reason(0.0, 5.0) == (False, "low_activity")
    assert _audit_reason(100.0, 0.0) == (False, "lost")
    assert _audit_reason(5.0, 0.0) == (False, "no_speech")
    assert _audit_reason(0.0, 0.0) == (False, "no_speech")


async def _audit_world(uow: UnitOfWork):  # type: ignore[no-untyped-def]
    show = await ShowService(uow).create("Audit Show")
    season, _count = await SeasonService(uow).create(show.id, "Season 1")
    episode = await EpisodeService(uow).create(
        show.id, "Audit Episode", season_id=season.id
    )
    people = {}
    for name in ("Ada", "Ben", "Cid", "Fay", "Gus"):
        people[name] = await PersonService(uow).create(show.id, name)
    return episode, people


def _turn(episode_id, cluster, start_s, end_s):  # type: ignore[no-untyped-def]
    return SpeakerTurn(
        episode_id=episode_id,
        cluster=cluster,
        start_s=start_s,
        end_s=end_s,
        origin="model",
        confidence=1.0,
        overlap=False,
    )


def _match(episode_id, cluster, person_id, confirmed=True):  # type: ignore[no-untyped-def]
    return PersonMatch(
        episode_id=episode_id,
        cluster=cluster,
        person_id=person_id,
        confirmed=confirmed,
    )


async def test_audit_episode_speakers_rows_and_reasons(uow: UnitOfWork) -> None:
    episode, people = await _audit_world(uow)
    session = uow.session
    # Ada: confirmed mic match; overlapping mic turns union to 15 s.
    session.add_all(
        [
            _turn(episode.id, "mic:ada", 0.0, 10.0),
            _turn(episode.id, "mic:ada", 5.0, 15.0),
            _match(episode.id, "mic:ada", people["Ada"].id),
        ]
    )
    # Ben: confirmed diarizer cluster with only 5 s detected.
    session.add_all(
        [
            _turn(episode.id, "S0", 0.0, 5.0),
            _match(episode.id, "S0", people["Ben"].id),
        ]
    )
    # Cid: roster only, no turns and no match.
    # Fay: 30 s of turns but the match is unconfirmed, so nothing is
    # attributed to her.
    session.add_all(
        [
            _turn(episode.id, "S1", 0.0, 30.0),
            _match(episode.id, "S1", people["Fay"].id, confirmed=False),
        ]
    )
    # Gus: confirmed mic match with 60 s of mic truth.
    session.add_all(
        [
            _turn(episode.id, "mic:gus", 0.0, 60.0),
            _match(episode.id, "mic:gus", people["Gus"].id),
        ]
    )
    await uow.commit()

    rows = await TrackService(uow, store=FakeObjectStore()).audit_episode_speakers(episode.id)
    row_by_person = {row.person_id: row for row in rows}
    by_name = {
        name: row_by_person[person.id] for name, person in people.items()
    }
    assert set(by_name) == {"Ada", "Ben", "Cid", "Fay", "Gus"}

    ada = by_name["Ada"]
    assert ada.expected_speech_s == pytest.approx(15.0)
    assert ada.detected_speech_s == pytest.approx(15.0)
    assert ada.detected is True
    assert ada.reason == "ok"

    ben = by_name["Ben"]
    assert ben.expected_speech_s == pytest.approx(0.0)
    assert ben.detected_speech_s == pytest.approx(5.0)
    assert ben.detected is False
    assert ben.reason == "low_activity"

    cid = by_name["Cid"]
    assert cid.expected_speech_s == pytest.approx(0.0)
    assert cid.detected_speech_s == pytest.approx(0.0)
    assert cid.reason == "no_speech"

    fay = by_name["Fay"]
    assert fay.detected_speech_s == pytest.approx(0.0)
    assert fay.reason == "no_speech"

    gus = by_name["Gus"]
    assert gus.expected_speech_s == pytest.approx(60.0)
    assert gus.detected_speech_s == pytest.approx(60.0)
    assert gus.reason == "ok"

    # Recompute is replace-in-place: still one row per roster person.
    await TrackService(uow, store=FakeObjectStore()).audit_episode_speakers(episode.id)
    stored = await uow.repo(EpisodeSpeakerAuditRepository).list_for_episode(
        episode.id
    )
    assert len(stored) == 5
