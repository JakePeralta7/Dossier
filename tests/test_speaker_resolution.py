"""Person-resolved turns: precedence, margin abstention, manual override."""

from __future__ import annotations

import json
import math
from typing import Any
from uuid import UUID

import pytest
from httpx import AsyncClient

from app.api.deps import get_track_service
from app.config import settings
from app.core.ids import new_uuid7
from app.main import app
from app.models.face_identity_match import FaceIdentityMatch
from app.models.face_track import FaceTrack
from app.models.model import Model
from app.models.person_match import PersonMatch
from app.models.source import Source
from app.models.speaker_turn import SpeakerTurn
from app.models.voiceprint import Voiceprint
from app.repositories.track import SpeakerTurnRepository, TurnSpeakerEvidenceRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.episodes import EpisodeService
from app.services.paths import analysis_key, workspace_prefix_for
from app.services.people import PersonService
from app.services.seasons import SeasonService
from app.services.shows import ShowService
from app.services.speaker_evidence import (
    ResolvedTurnRef,
    asd_assessment,
    decide_turn,
    face_voice_assessment,
    manual_assessment,
    mic_assessment,
    segment_attribution,
    voiceprint_assessment,
)
from app.services.tracks import TrackService
from tests.fakes import FakeObjectStore


def _vec(*coords: float) -> list[float]:
    vector = [0.0] * 192
    for index, value in enumerate(coords):
        vector[index] = value
    return vector


def _pid() -> UUID:
    return new_uuid7()


# --------------------------------------------------------------- pure rules


def test_decide_turn_precedence_chain() -> None:
    ada, ben = _pid(), _pid()
    enrolled = {
        ada: ("Ada", _vec(1.0), "eres2net"),
        ben: ("Ben", _vec(0.0, 1.0), "eres2net"),
    }
    voice = voiceprint_assessment(
        [(_vec(1.0), 1.0)], enrolled, floor=0.65, margin_bar=0.06, threshold_source="t"
    )
    assert voice is not None and voice.accepted and voice.person_id == ada
    # Manual beats everything, mic beats voiceprint.
    decided = decide_turn(
        manual=manual_assessment(ben, "Ben"),
        mic=mic_assessment(ada, "Ada"),
        voiceprint=voice,
    )
    assert decided.kind == "manual" and decided.person_id == ben
    decided = decide_turn(mic=mic_assessment(ada, "Ada"), voiceprint=voice)
    assert decided.kind == "mic" and decided.person_id == ada
    assert [a.kind for a in decided.attempts] == ["mic"]
    decided = decide_turn(voiceprint=voice)
    assert decided.kind == "voiceprint" and decided.person_id == ada


def test_voiceprint_margin_and_floor_abstain() -> None:
    ada, ben = _pid(), _pid()
    enrolled = {
        ada: ("Ada", _vec(1.0), "eres2net"),
        ben: ("Ben", _vec(0.0, 1.0), "eres2net"),
    }
    # Equidistant window: margin 0 < bar, so no assignment (near-chance
    # discrimination must abstain, never force the nearest neighbour).
    tied = voiceprint_assessment(
        [(_vec(1.0, 1.0), 1.0)], enrolled, floor=0.65, margin_bar=0.06, threshold_source="t"
    )
    assert tied is not None and not tied.accepted
    assert tied.detail["outcome"] == "below_margin"
    # Orthogonal to both: below the floor.
    low = voiceprint_assessment(
        [(_vec(0.0, 0.0, 1.0), 1.0)],
        enrolled,
        floor=0.65,
        margin_bar=0.06,
        threshold_source="t",
    )
    assert low is not None and not low.accepted and low.detail["outcome"] == "below_floor"
    decided = decide_turn(voiceprint=tied)
    assert decided.kind == "unattributed" and decided.person_id is None


def test_face_voice_tie_and_fraction_abstain() -> None:
    ada, ben = _pid(), _pid()
    names = {ada: "Ada", ben: "Ben"}
    tied = face_voice_assessment({ada: {"cam0": 1.0}, ben: {"cam0": 1.0}}, names)
    assert tied is not None and not tied.accepted and tied.detail["outcome"] == "tie"
    partial = face_voice_assessment({ada: {"cam0": 0.25}}, names)
    assert partial is not None and not partial.accepted
    assert partial.detail["outcome"] == "below_fraction"
    unique = face_voice_assessment({ada: {"cam0": 0.9}, ben: {"cam0": 0.2}}, names)
    assert unique is not None and unique.accepted and unique.person_id == ada


def test_asd_floor_and_unmapped_track() -> None:
    ada = _pid()
    below = asd_assessment(0.54, ada, "Ada")
    assert below is not None and not below.accepted
    above = asd_assessment(0.55, ada, "Ada")
    assert above is not None and above.accepted
    unmapped = asd_assessment(0.99, None, None)
    assert unmapped is not None and not unmapped.accepted
    assert unmapped.detail["outcome"] == "track_unassigned"
    assert asd_assessment(None, ada, "Ada") is None


def test_segment_attribution_majority_tie_and_coverage() -> None:
    ada, ben = _pid(), _pid()
    turns = [
        ResolvedTurnRef("mic:ada", 0.0, 4.0, ada, "Ada", 0.99, "mic"),
        ResolvedTurnRef("mic:ben", 0.0, 2.0, ben, "Ben", 0.99, "mic"),
    ]
    won = segment_attribution(0.0, 4.0, turns)
    assert won.person_id == ada and won.speaker_label == "Ada"
    # Ambiguity factor 4/(4+2) lowers the near-certain mic confidence.
    assert won.confidence is not None and won.confidence < 0.99
    assert math.isclose(won.confidence or 0.0, 0.99 * (4.0 / 6.0))
    tied_turns = [
        ResolvedTurnRef("mic:ada", 0.0, 4.0, ada, "Ada", 0.99, "mic"),
        ResolvedTurnRef("mic:ben", 0.0, 4.0, ben, "Ben", 0.99, "mic"),
    ]
    tied = segment_attribution(0.0, 4.0, tied_turns)
    # Identical summed and single-turn coverage: earliest start (equal
    # here), then name -- attributed, but confidence halved by the tie.
    assert tied.tie is True and tied.person_id == ada
    assert tied.confidence is not None and tied.confidence < 0.5
    # Earliest turn start breaks a saturated tie before name does.
    earlier_ben = [
        ResolvedTurnRef("mic:ada", 0.0, 4.0, ada, "Ada", 0.99, "mic"),
        ResolvedTurnRef("mic:ben", -5.0, 4.0, ben, "Ben", 0.99, "mic"),
    ]
    earliest = segment_attribution(0.0, 4.0, earlier_ben)
    assert earliest.person_id == ben and earliest.tie is True
    # Summed tie broken by the longest single covering turn (Ben's one
    # 4 s turn beats Ada's two 2 s fragments), confidence still halved.
    fragmented = [
        ResolvedTurnRef("mic:ada", 0.0, 2.0, ada, "Ada", 0.99, "mic"),
        ResolvedTurnRef("mic:ada", 2.0, 4.0, ada, "Ada", 0.99, "mic"),
        ResolvedTurnRef("mic:ben", 0.0, 4.0, ben, "Ben", 0.99, "mic"),
    ]
    secondary = segment_attribution(0.0, 4.0, fragmented)
    assert secondary.person_id == ben and secondary.tie is True
    assert secondary.confidence is not None and secondary.confidence < 0.5
    # Below the 50% coverage gate: no person, label falls back, not blank.
    stray = segment_attribution(
        10.0,
        14.0,
        [ResolvedTurnRef("mic:ada", 13.0, 20.0, ada, "Ada", 0.99, "mic")],
        stored_speaker="mic:ada",
    )
    assert stray.person_id is None and stray.speaker_label == "mic:ada"
    bare = segment_attribution(30.0, 34.0, [])
    assert bare.person_id is None and bare.speaker_label == "Unknown speaker"


def test_segment_confidence_five_way_bleed_dilutes_to_plurality_share() -> None:
    ids = [_pid() for _ in range(5)]
    names = ["Ada", "Ben", "Cid", "Dee", "Eli"]
    turns = [
        ResolvedTurnRef(f"mic:{name.lower()}", 0.0, 4.0, pid, name, 0.99, "mic")
        for pid, name in zip(ids, names, strict=True)
    ]
    result = segment_attribution(0.0, 4.0, turns)
    # Gate passes (winner union = whole segment) but the confidence is the
    # plurality share 1/5 of the competing union mass, not the pairwise cap.
    assert result.person_id is not None and result.tie is True
    assert result.confidence is not None
    assert math.isclose(result.confidence, 0.99 * 0.2, abs_tol=1e-9)


def test_segment_confidence_unattributed_competitor_dilutes() -> None:
    ada = _pid()
    turns = [
        ResolvedTurnRef("mic:ada", 0.0, 4.0, ada, "Ada", 0.99, "mic"),
        ResolvedTurnRef("S9", 0.0, 4.0, None, None, None, "unattributed"),
    ]
    result = segment_attribution(0.0, 4.0, turns)
    assert result.person_id == ada
    assert result.confidence is not None
    assert math.isclose(result.confidence, 0.99 * 0.5, abs_tol=1e-9)


def test_segment_overlap_is_union_not_sum() -> None:
    ada, ben = _pid(), _pid()
    turns = [
        ResolvedTurnRef("mic:ada", 0.0, 3.0, ada, "Ada", 0.99, "mic"),
        ResolvedTurnRef("mic:ada", 1.0, 4.0, ada, "Ada", 0.99, "mic"),
        ResolvedTurnRef("mic:ben", 0.0, 4.0, ben, "Ben", 0.99, "mic"),
    ]
    # Ada's summed overlap (5) exceeds Ben's (4) but unions tie at 4;
    # Ben's longest single turn (4 > 3) then decides. Sum semantics
    # would have picked Ada.
    result = segment_attribution(0.0, 4.0, turns)
    assert result.person_id == ben


def test_segment_gate_uses_winner_union_coverage() -> None:
    ids = [_pid() for _ in range(5)]
    names = ["Ada", "Ben", "Cid", "Dee", "Eli"]
    turns = [
        ResolvedTurnRef(f"mic:{name.lower()}", 0.0, 4.0, pid, name, 0.99, "mic")
        for pid, name in zip(ids, names, strict=True)
    ]
    # Best union covers 4/10 = 40% < 50% gate: nobody attributes, even
    # though the winner's plurality share among competitors is 1/5.
    result = segment_attribution(0.0, 10.0, turns, stored_speaker="mic:ada")
    assert result.person_id is None
    assert result.speaker_label == "mic:ada"


# --------------------------------------------------------------- service


async def _world(uow: UnitOfWork):  # type: ignore[no-untyped-def]
    show = await ShowService(uow).create("Resolution Show")
    season, _count = await SeasonService(uow).create(show.id, "Season 1")
    episode = await EpisodeService(uow).create(show.id, "Resolution Episode", season_id=season.id)
    people = {}
    for name in ("Ada", "Ben", "Cid"):
        people[name] = await PersonService(uow).create(show.id, name)
    episode.workspace = "shows/resolution/episode"
    source = Source(episode_id=episode.id, kind="angle", key="cam0", path="cam0.mp4")
    uow.session.add(source)
    await uow.commit()
    return show, episode, people, source


def _turn(episode_id: UUID, cluster: str, start_s: float, end_s: float, **kw: Any) -> SpeakerTurn:
    return SpeakerTurn(
        episode_id=episode_id,
        cluster=cluster,
        start_s=start_s,
        end_s=end_s,
        origin="model",
        confidence=1.0,
        overlap=False,
        **kw,
    )


def _face_track(episode_id: UUID, source_id: UUID, start_s: float, end_s: float) -> FaceTrack:
    return FaceTrack(
        episode_id=episode_id,
        source_id=source_id,
        start_s=start_s,
        end_s=end_s,
        cx=0.5,
        cy=0.5,
        w=0.2,
        h=0.2,
        cluster="fc",
        quality=0.9,
    )


async def _seed_voice_world(
    uow: UnitOfWork, episode: Any, people: dict[str, Any], store: FakeObjectStore
) -> None:
    prefix = workspace_prefix_for(episode.workspace or "")
    uow.session.add_all(
        [
            Voiceprint(
                person_id=people["Ada"].id, model="eres2net", embedding=_vec(1.0), quality=1.0
            ),
            Voiceprint(
                person_id=people["Ben"].id, model="eres2net", embedding=_vec(0.0, 1.0), quality=1.0
            ),
        ]
    )
    entries = [
        {
            "cluster": "S0",
            "model": "eres2net",
            "windows": [
                {"start_s": 20.0, "end_s": 24.0, "quality": 1.0, "vector": _vec(1.0)},
            ],
        },
        {
            "cluster": "S1",
            "model": "eres2net",
            "windows": [
                {"start_s": 40.0, "end_s": 44.0, "quality": 1.0, "vector": _vec(1.0, 1.0)},
            ],
        },
    ]
    store.objects[analysis_key(prefix, "voiceprints.json")] = json.dumps(entries).encode()
    store.objects[analysis_key(prefix, "transcript.json")] = json.dumps(
        {
            "version": 1,
            "backend": "test",
            "model": "test",
            "language": "en",
            "duration_s": 100.0,
            "segments": [
                {"start_s": 20.0, "end_s": 28.0, "text": "hello from somebody"},
                {"start_s": 40.0, "end_s": 48.0, "text": "an unclear remark"},
            ],
        }
    ).encode()
    await uow.commit()


async def test_resolution_precedence_and_unattributed(
    uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "match_floor", 0.65)
    monkeypatch.setattr(settings, "match_margin", 0.06)
    _show, episode, people, source = await _world(uow)
    store = FakeObjectStore()
    await _seed_voice_world(uow, episode, people, store)
    # Ada's face covers turn 40-48 fully; Ben's covers it fully too (tie).
    ada_track = _face_track(episode.id, source.id, 0.0, 100.0)
    ben_track = _face_track(episode.id, source.id, 0.0, 100.0)
    uow.session.add_all([ada_track, ben_track])
    await uow.commit()
    uow.session.add_all(
        [
            _turn(episode.id, "mic:ada", 0.0, 10.0),
            _turn(episode.id, "S0", 20.0, 28.0),
            _turn(episode.id, "S1", 40.0, 48.0, asd_score=0.9, face_track_id=ben_track.id),
            _turn(episode.id, "S2", 60.0, 68.0),
            PersonMatch(
                episode_id=episode.id, cluster="mic:ada", person_id=people["Ada"].id, confirmed=True
            ),
            FaceIdentityMatch(
                episode_id=episode.id,
                face_track_id=ada_track.id,
                person_id=people["Ada"].id,
                confirmed=True,
            ),
            FaceIdentityMatch(
                episode_id=episode.id,
                face_track_id=ben_track.id,
                person_id=people["Ben"].id,
                confirmed=True,
            ),
        ]
    )
    await uow.commit()
    service = TrackService(uow, store=store)
    outcome = await service.resolve_speaker_turns(episode.id)
    # mic:ada -> Ada mic; S0 -> Ada voiceprint (window == Ada enrolled);
    # S1 -> voiceprint tie abstains, face tie abstains, ASD Ben at 0.9 wins;
    # S2 -> unattributed.
    assert outcome.by_kind == {"mic": 1, "voiceprint": 1, "asd": 1, "unattributed": 1}
    assert outcome.unattributed == 1 and outcome.total_turns == 4
    turns = await uow.repo(SpeakerTurnRepository).list_for_episode(episode.id)
    by_cluster = {turn.cluster: turn for turn in turns}
    assert by_cluster["mic:ada"].resolved_person_id == people["Ada"].id
    assert by_cluster["mic:ada"].resolution_kind == "mic"
    assert by_cluster["S0"].resolved_person_id == people["Ada"].id
    assert by_cluster["S0"].resolution_kind == "voiceprint"
    assert by_cluster["S1"].resolved_person_id == people["Ben"].id
    assert by_cluster["S1"].resolution_kind == "asd"
    assert by_cluster["S2"].resolved_person_id is None
    assert by_cluster["S2"].resolution_kind == "unattributed"
    evidence = await uow.repo(TurnSpeakerEvidenceRepository).list_for_episode(episode.id)
    kinds_by_turn: dict[UUID, list[str]] = {}
    for row in evidence:
        kinds_by_turn.setdefault(row.turn_id, []).append(row.kind)
    assert kinds_by_turn[by_cluster["mic:ada"].id] == ["mic"]
    assert "unattributed" in kinds_by_turn[by_cluster["S2"].id]
    deciding = next(
        row for row in evidence if row.turn_id == by_cluster["S2"].id and row.kind == "unattributed"
    )
    assert deciding.person_id is None
    outcomes = {item["kind"]: item["outcome"] for item in deciding.detail["attempts"]}
    assert outcomes["voiceprint"] == "no_stored_windows_in_turn"
    # ASD fingerprint records the preliminary floor source.
    asd_rows = [row for row in evidence if row.kind == "asd"]
    assert asd_rows and "0.55" in (asd_rows[0].fingerprint or "")
    # Idempotent re-run: same counts, same evidence row count.
    before = len(evidence)
    outcome2 = await service.resolve_speaker_turns(episode.id)
    assert outcome2.by_kind == outcome.by_kind
    after = await uow.repo(TurnSpeakerEvidenceRepository).list_for_episode(episode.id)
    assert len(after) == before


async def test_voiceprint_thresholds_come_from_model_metrics(
    uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "match_floor", 0.1)
    monkeypatch.setattr(settings, "match_margin", 0.01)
    _show, episode, people, _source = await _world(uow)
    store = FakeObjectStore()
    await _seed_voice_world(uow, episode, people, store)
    # Calibrated voice model demands >= 0.99: the perfect-window turn
    # still passes (cosine 1.0), so use a window at cosine ~0.8 instead by
    # replacing the S0 window vector with Ada+Ben mix normalised-ish.
    uow.session.add(
        Model(
            kind="voice",
            name="eres2net",
            version="calibrated",
            path="model.onnx",
            metrics={"thresholds": {"match_floor": 0.99, "match_margin": 0.5}},
        )
    )
    uow.session.add(_turn(episode.id, "S0", 20.0, 28.0))
    await uow.commit()
    # Cosine 1.0 >= 0.99 but margin over Ben is 1.0 >= 0.5: accepted,
    # proving the model bar (not settings) was consulted via fingerprint.
    service = TrackService(uow, store=store)
    await service.resolve_speaker_turns(episode.id)
    evidence = await uow.repo(TurnSpeakerEvidenceRepository).list_for_episode(episode.id)
    voice_rows = [row for row in evidence if row.kind == "voiceprint"]
    assert voice_rows
    assert "floor=0.99" in (voice_rows[0].fingerprint or "")
    assert "calibrated" in (voice_rows[0].fingerprint or "")


async def test_manual_override_survives_reresolution(
    uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "match_floor", 0.65)
    monkeypatch.setattr(settings, "match_margin", 0.06)
    _show, episode, people, _source = await _world(uow)
    store = FakeObjectStore()
    uow.session.add_all(
        [
            _turn(episode.id, "mic:ada", 0.0, 10.0),
            _turn(episode.id, "S9", 20.0, 28.0),
            PersonMatch(
                episode_id=episode.id, cluster="mic:ada", person_id=people["Ada"].id, confirmed=True
            ),
        ]
    )
    await uow.commit()
    service = TrackService(uow, store=store)
    await service.resolve_speaker_turns(episode.id)
    turns = await uow.repo(SpeakerTurnRepository).list_for_episode(episode.id)
    by_cluster = {turn.cluster: turn for turn in turns}
    # Override the mic turn to Ben: manual outranks mic, and survives.
    override = await service.assign_turn_speaker(
        episode.id, by_cluster["mic:ada"].id, people["Ben"].id
    )
    assert override.kind == "manual" and override.person_name == "Ben"
    refreshed = await uow.repo(SpeakerTurnRepository).get(by_cluster["mic:ada"].id)
    assert refreshed is not None and refreshed.resolved_person_id == people["Ben"].id
    manual_before = await uow.repo(TurnSpeakerEvidenceRepository).manual_for_turns(
        [by_cluster["mic:ada"].id]
    )
    manual_id = manual_before[by_cluster["mic:ada"].id].id
    await service.resolve_speaker_turns(episode.id)
    manual_after = await uow.repo(TurnSpeakerEvidenceRepository).manual_for_turns(
        [by_cluster["mic:ada"].id]
    )
    assert manual_after[by_cluster["mic:ada"].id].id == manual_id
    final = await uow.repo(SpeakerTurnRepository).get(by_cluster["mic:ada"].id)
    assert final is not None and final.resolved_person_id == people["Ben"].id
    assert final.resolution_kind == "manual"


async def test_resolution_endpoints_and_transcript_enrichment(
    client: AsyncClient, uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "match_floor", 0.65)
    monkeypatch.setattr(settings, "match_margin", 0.06)
    _show, episode, people, _source = await _world(uow)
    store = FakeObjectStore()
    await _seed_voice_world(uow, episode, people, store)
    uow.session.add_all(
        [
            _turn(episode.id, "S0", 20.0, 28.0),
            _turn(episode.id, "S1", 40.0, 48.0),
            _turn(episode.id, "S2", 60.0, 68.0),
        ]
    )
    await uow.commit()
    app.dependency_overrides[get_track_service] = lambda: TrackService(uow, store=store)
    try:
        run = await client.post(f"/api/episodes/{episode.id}/speaker-resolution")
        assert run.status_code == 200, run.text
        body = run.json()
        assert body["by_kind"] == {"voiceprint": 1, "unattributed": 2}
        listing = await client.get(f"/api/episodes/{episode.id}/unattributed-turns")
        assert listing.status_code == 200, listing.text
        items = listing.json()["items"]
        assert len(items) == 2
        s1 = next(item for item in items if item["cluster"] == "S1")
        assert "unclear remark" in s1["snippet"]
        assert s1["candidates"], "tied voiceprint candidate should be offered"
        transcript = await client.get(f"/api/episodes/{episode.id}/transcript")
        assert transcript.status_code == 200, transcript.text
        segments = transcript.json()["segments"]
        assert segments[0]["person_name"] == "Ada"
        assert segments[0]["speaker"] == "Ada"
        assert segments[0]["speaker_confidence"] is not None
        assert segments[1]["person_id"] is None
        assert segments[1]["speaker"]  # never blank after resolution
        captions = await client.get(f"/api/episodes/{episode.id}/captions.srt")
        assert captions.status_code == 200
        assert b"Ada:" in captions.content
        # Override via endpoint: S1 turn to Cid.
        s1_turn = next(item for item in items if item["cluster"] == "S1")
        override = await client.post(
            f"/api/episodes/{episode.id}/turns/{s1_turn['turn_id']}/speaker-override",
            json={"person_id": str(people["Cid"].id)},
        )
        assert override.status_code == 200, override.text
        assert override.json()["person_name"] == "Cid"
        assert override.json()["kind"] == "manual"
        listing2 = await client.get(f"/api/episodes/{episode.id}/unattributed-turns")
        assert [item["cluster"] for item in listing2.json()["items"]] == ["S2"]
        missing = await client.post(
            f"/api/episodes/{episode.id}/turns/{new_uuid7()}/speaker-override",
            json={"person_id": str(people["Cid"].id)},
        )
        assert missing.status_code == 404
    finally:
        app.dependency_overrides.pop(get_track_service, None)


async def test_list_turns_carries_person_and_summary(
    client: AsyncClient, uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "match_floor", 0.65)
    monkeypatch.setattr(settings, "match_margin", 0.06)
    _show, episode, people, _source = await _world(uow)
    store = FakeObjectStore()
    uow.session.add_all(
        [
            _turn(episode.id, "mic:ada", 0.0, 10.0),
            PersonMatch(
                episode_id=episode.id, cluster="mic:ada", person_id=people["Ada"].id, confirmed=True
            ),
        ]
    )
    await uow.commit()
    app.dependency_overrides[get_track_service] = lambda: TrackService(uow, store=store)
    try:
        await client.post(f"/api/episodes/{episode.id}/speaker-resolution")
        listing = await client.get(f"/api/episodes/{episode.id}/turns")
        assert listing.status_code == 200, listing.text
        item = listing.json()["items"][0]
        assert item["person_name"] == "Ada"
        assert item["resolution_kind"] == "mic"
        assert item["resolution_confidence"] == pytest.approx(0.99)
        assert item["evidence_summary"]["kind"] == "mic"
    finally:
        app.dependency_overrides.pop(get_track_service, None)


async def test_refresh_after_embed_and_asd_updates_stale_turns(
    uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Re-resolution tails: a turn abstained before embed_voices/detect_asd
    # must refresh after those stages land, without any confirmation.
    monkeypatch.setattr(settings, "match_floor", 0.65)
    monkeypatch.setattr(settings, "match_margin", 0.06)
    _show, episode, people, source = await _world(uow)
    store = FakeObjectStore()
    prefix = workspace_prefix_for(episode.workspace or "")
    uow.session.add_all(
        [
            Voiceprint(
                person_id=people["Ada"].id, model="eres2net", embedding=_vec(1.0), quality=1.0
            ),
            Voiceprint(
                person_id=people["Ben"].id, model="eres2net", embedding=_vec(0.0, 1.0), quality=1.0
            ),
        ]
    )
    ada_track = _face_track(episode.id, source.id, 40.0, 100.0)
    ben_track = _face_track(episode.id, source.id, 40.0, 100.0)
    uow.session.add_all([ada_track, ben_track])
    await uow.commit()
    uow.session.add_all(
        [
            _turn(episode.id, "S0", 20.0, 28.0),
            _turn(episode.id, "S2", 60.0, 68.0),
            FaceIdentityMatch(
                episode_id=episode.id,
                face_track_id=ada_track.id,
                person_id=people["Ada"].id,
                confirmed=True,
            ),
            FaceIdentityMatch(
                episode_id=episode.id,
                face_track_id=ben_track.id,
                person_id=people["Ben"].id,
                confirmed=True,
            ),
        ]
    )
    await uow.commit()
    service = TrackService(uow, store=store)
    await service.resolve_speaker_turns(episode.id)
    turns = await uow.repo(SpeakerTurnRepository).list_for_episode(episode.id)
    by_cluster = {turn.cluster: turn for turn in turns}
    assert by_cluster["S0"].resolution_kind == "unattributed"
    assert by_cluster["S2"].resolution_kind == "unattributed"

    # embed_voices lands: stored windows now exist for S0 (Ada's vector).
    store.objects[analysis_key(prefix, "voiceprints.json")] = json.dumps(
        [
            {
                "cluster": "S0",
                "model": "eres2net",
                "windows": [{"start_s": 20.0, "end_s": 24.0, "quality": 1.0, "vector": _vec(1.0)}],
            }
        ]
    ).encode()
    await service.refresh_speaker_resolution(episode.id)
    refreshed = await uow.repo(SpeakerTurnRepository).get(by_cluster["S0"].id)
    assert refreshed is not None
    assert refreshed.resolution_kind == "voiceprint"
    assert refreshed.resolved_person_id == people["Ada"].id

    # detect_asd + backfill land: S2's materialised score/track appear.
    # (Ada and Ben face tracks both cover S2, so face_voice tied out;
    # the ASD step now decides for Ben.)
    s2 = await uow.repo(SpeakerTurnRepository).get(by_cluster["S2"].id)
    assert s2 is not None
    s2.asd_score = 0.9
    s2.face_track_id = ben_track.id
    await uow.commit()
    await service.refresh_speaker_resolution(episode.id)
    refreshed_s2 = await uow.repo(SpeakerTurnRepository).get(by_cluster["S2"].id)
    assert refreshed_s2 is not None
    assert refreshed_s2.resolution_kind == "asd"
    assert refreshed_s2.resolved_person_id == people["Ben"].id

    # A manual override then survives every later refresh pass.
    await service.assign_turn_speaker(episode.id, by_cluster["S0"].id, people["Ben"].id)
    await service.refresh_speaker_resolution(episode.id)
    final = await uow.repo(SpeakerTurnRepository).get(by_cluster["S0"].id)
    assert final is not None and final.resolution_kind == "manual"
    assert final.resolved_person_id == people["Ben"].id


async def test_refresh_speaker_resolution_swallows_failures(
    uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    _show, episode, _people, _source = await _world(uow)

    async def failing_resolve(self: TrackService, episode_id: UUID) -> Any:
        raise RuntimeError("boom")

    from app.services.track_resolution import TrackResolution

    monkeypatch.setattr(TrackResolution, "resolve_speaker_turns", failing_resolve)
    # Must not raise: the tail boundary keeps prior materialised rows.
    await TrackService(uow, store=FakeObjectStore()).refresh_speaker_resolution(episode.id)
