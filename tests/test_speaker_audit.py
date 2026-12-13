"""Lost-speaker audit: expected (mic truth) vs detected speech rows."""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from app.api.deps import get_track_service
from app.core.ids import new_uuid7
from app.main import app
from app.models.mic import Mic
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


async def test_audit_episode_speakers_rows_and_reasons(
    uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    episode, people = await _audit_world(uow)
    session = uow.session
    # Ada: confirmed mic match + Mic row; overlapping mic turns union
    # to 15 s detected, and the stubbed audio mic truth unions to 15 s
    # expected (independently of the materialised turns).
    session.add_all(
        [
            _turn(episode.id, "mic:ada", 0.0, 10.0),
            _turn(episode.id, "mic:ada", 5.0, 15.0),
            _match(episode.id, "mic:ada", people["Ada"].id),
            Mic(person_id=people["Ada"].id, track_title="ada"),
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
    # Gus: confirmed mic match + Mic row, 60 s detected and expected.
    session.add_all(
        [
            _turn(episode.id, "mic:gus", 0.0, 60.0),
            _match(episode.id, "mic:gus", people["Gus"].id),
            Mic(person_id=people["Gus"].id, track_title="gus"),
        ]
    )
    await uow.commit()

    async def fake_mic_truth(self, episode, sources):  # type: ignore[no-untyped-def]
        return {"ada": [(0.0, 10.0), (5.0, 15.0)], "gus": [(0.0, 60.0)]}

    monkeypatch.setattr(TrackService, "_mic_truth_intervals", fake_mic_truth)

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


async def test_speaker_audit_endpoint_returns_stored_rows(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    episode, people = await _audit_world(uow)
    session = uow.session
    session.add_all(
        [
            _turn(episode.id, "mic:ada", 0.0, 30.0),
            _match(episode.id, "mic:ada", people["Ada"].id),
        ]
    )
    await uow.commit()
    # No mic sources on this episode: mic truth is {} without audio work.
    await TrackService(uow, store=FakeObjectStore()).audit_episode_speakers(episode.id)

    app.dependency_overrides[get_track_service] = lambda: TrackService(
        uow, store=FakeObjectStore()
    )
    response = await client.get(f"/api/episodes/{episode.id}/speaker-audit")
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 5
    ada = next(item for item in body["items"] if item["person_name"] == "Ada")
    assert ada["detected_speech_s"] == pytest.approx(30.0)
    assert ada["detected"] is True
    assert ada["reason"] == "ok"

    missing = await client.get(f"/api/episodes/{new_uuid7()}/speaker-audit")
    assert missing.status_code == 404


async def test_mic_truth_cache_corrupt_entry_is_a_miss(uow: UnitOfWork) -> None:
    # A corrupt cache entry (non-numeric / non-finite bounds) must read as
    # a cache miss the caller recomputes -- never raise out of the read.
    import json as _json

    store = FakeObjectStore()
    service = TrackService(uow, store=store)
    source_id = new_uuid7()
    key = service._mic_truth_cache_key("ws", source_id)
    for intervals in (
        [["not-a-number", 1.0]],
        [[0.0, float("inf")]],
        [[5.0, 1.0]],
        [[0.0, 1.0], ["x", 2.0]],
    ):
        store.objects[key] = _json.dumps(
            {"fingerprint": "fp", "intervals": intervals}
        ).encode()
        assert await service._read_mic_truth_cache("ws", source_id, "fp") is None
    # A well-formed entry still hits.
    store.objects[key] = _json.dumps(
        {"fingerprint": "fp", "intervals": [[0.0, 1.5]]}
    ).encode()
    assert await service._read_mic_truth_cache("ws", source_id, "fp") == [(0.0, 1.5)]


async def test_mic_identity_fallback_includes_head_probe(uow: UnitOfWork) -> None:
    # Fallback identity (no FLAC sidecar): master digest + path + one HEAD
    # etag/size probe, so a re-PUT of the master busts the cache.
    from app.services.tracks import _SourceRef

    store = FakeObjectStore()
    store.objects["master.mov"] = b"audio-bytes"
    service = TrackService(uow, store=store)
    ref = _SourceRef(
        id=new_uuid7(),
        kind="mic",
        key="mic0",
        path="master.mov",
        role="",
        stream_index=1,
        sha256="digest-abc",
        sample_rate=48000,
    )
    identity = await service._mic_identity("ws", ref, [ref])
    assert identity is not None
    assert identity.startswith("master:digest-abc:master.mov:")
    assert "fake-opaque" in identity
    assert str(len(b"audio-bytes")) in identity