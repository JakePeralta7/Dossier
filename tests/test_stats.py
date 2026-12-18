"""Speaking/overlap/coverage stats: pure rules, episode stats, rollups."""

from __future__ import annotations

import json
import math
from typing import Any
from uuid import UUID

import pytest
from httpx import AsyncClient

from app.api.deps import get_stats_service
from app.core.ids import new_uuid7
from app.main import app
from app.models.face_identity_match import FaceIdentityMatch
from app.models.face_track import FaceTrack
from app.models.person_match import PersonMatch
from app.models.source import Source
from app.models.speaker_audit import EpisodeSpeakerAudit
from app.models.speaker_turn import SpeakerTurn
from app.models.voiceprint import Voiceprint
from app.repositories.unit_of_work import UnitOfWork
from app.services.episodes import EpisodeService
from app.services.paths import analysis_key, workspace_prefix_for
from app.services.people import PersonService
from app.services.seasons import SeasonService
from app.services.shows import ShowService
from app.services.stats import (
    StatsService,
    backchannel_counts,
    clip_intervals,
    interruption_counts,
    intersection_seconds,
    join_segments,
    longest_pause,
    overlapped_seconds,
    pairwise_overlap,
    response_latencies,
    union_seconds,
)
from app.services.stats_readmodel import AsdCoverageCache, StatsReadModel
from tests.fakes import FakeObjectStore


def _pid() -> UUID:
    return new_uuid7()


def _vec() -> list[float]:
    vector = [0.0] * 192
    vector[0] = 1.0
    return vector


# --------------------------------------------------------------- pure rules


def test_union_seconds_never_double_counts() -> None:
    assert union_seconds([(0.0, 10.0), (5.0, 15.0), (20.0, 22.0)]) == 17.0
    assert union_seconds([]) == 0.0


def test_join_segments_gap_boundary() -> None:
    intervals = [(0.0, 1.0), (1.3, 2.0), (2.31, 3.0)]
    # 1.3 - 1.0 = 0.3 joins; 2.31 - 2.0 = 0.31 does not.
    assert join_segments(intervals, 0.3) == [(0.0, 2.0), (2.31, 3.0)]


def test_pairwise_overlap_seconds_events_and_minimum() -> None:
    ada, ben = _pid(), _pid()
    segments = {
        ada: [(0.0, 15.0)],
        ben: [(12.0, 22.0), (30.0, 30.2)],
    }
    segments[ada].append((29.9, 31.0))
    pairs = pairwise_overlap(segments, segments)
    # Ben joins Ada at 12 for 3 s: counted event, Ben over Ada.
    assert pairs[(ben, ada)] == (3.0, 1)
    # Intersection seconds are symmetric; Ada formed no onset event.
    assert pairs[(ada, ben)] == (3.0, 0)
    # The 30-30.2 intersection is 0.2 s, below the event minimum.
    assert all(seconds < 5.0 for seconds, _events in pairs.values())


def test_overlapped_seconds_needs_two_people() -> None:
    ada, ben, cid = _pid(), _pid(), _pid()
    segments = {ada: [(0.0, 10.0)], ben: [(5.0, 15.0)], cid: [(20.0, 25.0)]}
    assert overlapped_seconds(segments) == 5.0
    assert overlapped_seconds({ada: [(0.0, 10.0)]}) == 0.0


def test_interruptions_grace_and_continue_boundaries() -> None:
    ada, ben = _pid(), _pid()
    segments = {
        ada: [(0.0, 11.0), (20.0, 30.0)],
        ben: [(10.0, 12.0), (21.0, 32.0)],
    }
    counts = interruption_counts(segments)
    # Ben@10: Ada stops at 11 (within 1.0 grace), Ben continues 1.0 past
    # the stop (12 - 11 = 1.0) -> success at both boundaries.
    # Ben@21: Ada stops at 30, 9 s after the onset -> attempt only.
    assert counts[ben] == (2, 1)
    attempts, successes = counts[ada]
    assert successes == 0
    assert attempts >= 0


def test_backchannels_need_ongoing_other_speaker() -> None:
    ada, ben = _pid(), _pid()
    segments = {
        ada: [(40.0, 40.5), (60.0, 60.5)],
        ben: [(38.0, 50.0), (59.0, 60.2)],
    }
    # Ada@40 sits inside Ben's ongoing turn -> backchannel. Ada@60 is not:
    # Ben's segment ends at 60.2, before Ada's ends at 60.5.
    assert backchannel_counts(segments)[ada] == 1


def test_overlap_seconds_come_from_raw_unions_not_gap_joined() -> None:
    ada, ben = _pid(), _pid()
    # Ada has a 0.2 s silence gap; Ben is continuous across it. Joining
    # Ada at 0.3 s would manufacture 0.2 s of overlap across the gap.
    unions = {ada: [(0.0, 10.0), (10.2, 20.0)], ben: [(0.0, 20.0)]}
    segments = {
        ada: join_segments(unions[ada], 0.3),
        ben: [(0.0, 20.0)],
    }
    assert segments[ada] == [(0.0, 20.0)]
    pairs = pairwise_overlap(unions, segments)
    assert pairs[(ada, ben)][0] == pytest.approx(19.8)
    assert pairs[(ben, ada)][0] == pytest.approx(19.8)
    assert overlapped_seconds(unions) == pytest.approx(19.8)


def test_sub_minimum_intersections_contribute_no_seconds() -> None:
    ada, ben = _pid(), _pid()
    brief = {ada: [(0.0, 10.0)], ben: [(5.0, 5.2)]}
    pairs = pairwise_overlap(brief, brief)
    assert pairs[(ada, ben)] == (0.0, 0)
    assert pairs[(ben, ada)] == (0.0, 0)
    assert overlapped_seconds(brief) == 0.0
    # Exactly 0.3 s counts, in pairwise seconds and in the headline alike.
    boundary = {ada: [(0.0, 10.0)], ben: [(0.0, 0.3)]}
    pairs = pairwise_overlap(boundary, boundary)
    assert pairs[(ben, ada)][0] == pytest.approx(0.3)
    assert pairs[(ben, ada)][1] == 1
    assert overlapped_seconds(boundary) == pytest.approx(0.3)


def test_interruptions_require_point_three_seconds_of_overlap() -> None:
    ada, ben = _pid(), _pid()
    segments = {
        ada: [(0.0, 0.3), (10.0, 10.29)],
        ben: [(0.0, 2.0), (10.0, 12.0)],
    }
    # Ben@0 overlaps Ada for exactly 0.30 s, Ada stops within grace and
    # Ben continues past the stop: success at the boundary.
    # Ben@10 overlaps Ada for 0.29 s only: attempt, no success.
    counts = interruption_counts(segments)
    assert counts[ben] == (2, 1)


def test_response_latencies_floor_changes_only() -> None:
    ada, ben = _pid(), _pid()
    sequence = [
        (0.0, 4.0, ada),
        (4.5, 6.0, ada),
        (3.0, 5.0, ben),  # overlaps previous end: not a response gap
        (7.0, 9.0, ada),
    ]
    # Only Ada@7 after Ben@5 (gap 2.0) has a non-negative floor change.
    assert response_latencies(sequence) == [2.0]


def test_silence_helpers() -> None:
    merged = [(0.0, 10.0), (12.0, 20.0), (40.0, 41.0)]
    assert longest_pause(merged) == 20.0
    assert intersection_seconds([(0.0, 10.0)], [(5.0, 20.0)]) == 5.0
    assert math.isclose(longest_pause([]), 0.0)


def test_clip_intervals_edges() -> None:
    # Partial overlaps clip to the window; fully-outside, boundary-touching
    # (no duration), zero-length and inverted intervals drop out. Order is
    # preserved and nothing is merged.
    assert clip_intervals([], 0.0, 10.0) == []
    assert clip_intervals(
        [(-5.0, 5.0), (5.0, 10.0), (10.0, 20.0), (20.0, 20.0), (15.0, 10.0), (-3.0, -1.0)],
        0.0,
        10.0,
    ) == [(0.0, 5.0), (5.0, 10.0)]
    assert clip_intervals([(0.0, 10.0)], 0.0, 10.0) == [(0.0, 10.0)]


def test_join_segments_edge_inputs() -> None:
    assert join_segments([], 0.3) == []
    # Unsorted, overlapping and contained intervals merge to their hull;
    # zero-length, inverted and non-finite intervals are dropped.
    assert join_segments(
        [(5.0, 6.0), (0.0, 10.0), (2.0, 3.0), (20.0, 20.0), (9.0, 8.0), (math.inf, 30.0)],
        0.3,
    ) == [(0.0, 10.0)]
    # A zero gap still joins intervals that merely touch.
    assert join_segments([(1.0, 2.0), (0.0, 1.0)], 0.0) == [(0.0, 2.0)]


def test_interval_helpers_empty_and_singleton_inputs() -> None:
    ada, ben = _pid(), _pid()
    # Touching intervals union without double counting; degenerate and
    # non-finite intervals contribute nothing.
    assert union_seconds([(0.0, 1.0), (1.0, 2.0), (3.0, 3.0), (5.0, 4.0), (math.nan, 9.0)]) == 2.0
    assert pairwise_overlap({}, {}) == {}
    assert pairwise_overlap({ada: [(0.0, 5.0)]}, {ada: [(0.0, 5.0)]}) == {}
    assert overlapped_seconds({}) == 0.0
    assert overlapped_seconds({ada: [], ben: []}) == 0.0
    assert response_latencies([]) == []
    assert response_latencies([(0.0, 1.0, ada)]) == []
    assert response_latencies([(0.0, 1.0, ada), (2.0, 3.0, ada)]) == []
    assert longest_pause([(0.0, 5.0)]) == 0.0


# --------------------------------------------------------------- fixtures


def _turn(
    episode_id: UUID,
    cluster: str,
    start_s: float,
    end_s: float,
    person_id: UUID | None = None,
) -> SpeakerTurn:
    return SpeakerTurn(
        episode_id=episode_id,
        cluster=cluster,
        start_s=start_s,
        end_s=end_s,
        origin="model",
        confidence=1.0,
        overlap=False,
        resolved_person_id=person_id,
        resolution_confidence=0.99 if person_id else None,
        resolution_kind="mic" if person_id else None,
    )


def _track(episode_id: UUID, source_id: UUID, start_s: float, end_s: float) -> FaceTrack:
    return FaceTrack(
        episode_id=episode_id,
        source_id=source_id,
        start_s=start_s,
        end_s=end_s,
        cx=0.5,
        cy=0.5,
        w=0.2,
        h=0.2,
        cluster="c1",
        quality=0.9,
    )


async def _world(uow: UnitOfWork, store: FakeObjectStore) -> dict[str, Any]:
    show = await ShowService(uow).create("Stats Show")
    season, _count = await SeasonService(uow).create(show.id, "Season 1")
    episode = await EpisodeService(uow).create(show.id, "Stats Episode", season_id=season.id)
    episode.duration_s = 100.0
    episode.workspace = "shows/stats/episode"
    people = {}
    for name in ("Ada", "Ben", "Cid"):
        people[name] = await PersonService(uow).create(show.id, name)
    source = Source(episode_id=episode.id, kind="angle", key="cam0", path="cam0.mp4")
    uow.session.add(source)
    await uow.commit()
    prefix = workspace_prefix_for(episode.workspace or "")
    store.objects[analysis_key(prefix, "transcript.json")] = json.dumps(
        {
            "version": 1,
            "backend": "test",
            "model": "test",
            "language": "en",
            "duration_s": 100.0,
            "segments": [
                {"start_s": 0.0, "end_s": 10.0, "text": "hello there friend"},
                {"start_s": 12.0, "end_s": 20.0, "text": "ben says a lot here"},
                {"start_s": 80.0, "end_s": 90.0, "text": "nobody is speaking"},
            ],
        }
    ).encode()

    ada_track = _track(episode.id, source.id, 0.0, 20.0)
    ada_track2 = _track(episode.id, source.id, 10.0, 30.0)
    ben_track = _track(episode.id, source.id, 35.0, 45.0)
    stray_track = _track(episode.id, source.id, 50.0, 55.0)
    uow.session.add_all([ada_track, ada_track2, ben_track, stray_track])
    await uow.session.flush()
    store.objects[analysis_key(prefix, "asd.json")] = json.dumps(
        {
            "scores": [],
            "tracks": [
                {
                    "source_id": str(source.id),
                    "track_id": str(ada_track.id),
                    "start_s": 10.0,
                    "frame_scores": [0.1] * 250,
                },
                {
                    "source_id": str(source.id),
                    "track_id": str(ben_track.id),
                    "frame_scores": [0.1] * 250,
                },
            ],
        }
    ).encode()
    uow.session.add_all(
        [
            _turn(episode.id, "mic:ada", 0.0, 10.0, people["Ada"].id),
            _turn(episode.id, "mic:ada", 5.0, 15.0, people["Ada"].id),
            _turn(episode.id, "mic:ada", 40.0, 40.5, people["Ada"].id),
            _turn(episode.id, "mic:ada", 60.0, 62.0, people["Ada"].id),
            _turn(episode.id, "mic:ben", 12.0, 22.0, people["Ben"].id),
            _turn(episode.id, "mic:ben", 38.0, 50.0, people["Ben"].id),
            _turn(episode.id, "mic:ben", 61.0, 64.0, people["Ben"].id),
            _turn(episode.id, "mic:unknown", 70.0, 72.0),
            PersonMatch(
                episode_id=episode.id,
                cluster="mic:ada",
                person_id=people["Ada"].id,
                confirmed=True,
            ),
            PersonMatch(
                episode_id=episode.id,
                cluster="mic:ben",
                person_id=people["Ben"].id,
                confirmed=True,
            ),
            Voiceprint(
                person_id=people["Ada"].id,
                model="eres2net",
                embedding=_vec(),
                quality=1.0,
            ),
            Voiceprint(
                person_id=people["Ben"].id,
                model="eres2net",
                embedding=_vec(),
                quality=1.0,
            ),
            FaceIdentityMatch(
                episode_id=episode.id,
                face_track_id=ada_track.id,
                person_id=people["Ada"].id,
                confirmed=True,
            ),
            FaceIdentityMatch(
                episode_id=episode.id,
                face_track_id=ada_track2.id,
                person_id=people["Ada"].id,
                confirmed=True,
            ),
            FaceIdentityMatch(
                episode_id=episode.id,
                face_track_id=ben_track.id,
                person_id=people["Ben"].id,
                confirmed=True,
            ),
            EpisodeSpeakerAudit(
                episode_id=episode.id,
                person_id=people["Cid"].id,
                expected_speech_s=100.0,
                detected_speech_s=0.0,
                detected=False,
                reason="lost",
            ),
        ]
    )
    await uow.commit()
    return {
        "show": show,
        "season": season,
        "episode": episode,
        "people": people,
        "source": source,
    }


async def _second_episode(uow: UnitOfWork, world: dict[str, Any]) -> Any:
    episode2 = await EpisodeService(uow).create(
        world["show"].id, "Second", season_id=world["season"].id
    )
    episode2.duration_s = 50.0
    episode2.workspace = "shows/stats/episode2"
    uow.session.add_all(
        [
            _turn(episode2.id, "mic:ada", 0.0, 30.0, world["people"]["Ada"].id),
            _turn(episode2.id, "mic:ben", 35.0, 45.0, world["people"]["Ben"].id),
        ]
    )
    await uow.commit()
    return episode2


def _override_stats(
    uow: UnitOfWork,
    store: FakeObjectStore,
    cache: AsdCoverageCache | None = None,
) -> AsdCoverageCache:
    cache = AsdCoverageCache() if cache is None else cache
    read_model = StatsReadModel(uow, store=store, asd_coverage_cache=cache)
    app.dependency_overrides[get_stats_service] = lambda: StatsService(uow, read_model=read_model)
    return cache


# --------------------------------------------------------------- endpoints


async def test_episode_stats_person_overlap_and_coverage(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    store = FakeObjectStore()
    world = await _world(uow, store)
    episode = world["episode"]
    _override_stats(uow, store)
    try:
        resp = await client.get(f"/api/episodes/{episode.id}/stats")
        assert resp.status_code == 200, resp.text
        body = resp.json()
    finally:
        app.dependency_overrides.pop(get_stats_service, None)

    assert body["runtime_s"] == 100.0
    assert body["cast_size"] == 2
    by_name = {p["person_name"]: p for p in body["persons"]}
    assert set(by_name) == {"Ada", "Ben", "Cid"}

    ada = by_name["Ada"]
    # Union, not sum: (0,10)+(5,15) overlap, so speaking is 17.5 not 22.5.
    assert ada["speaking_s"] == pytest.approx(17.5)
    assert ada["turn_count"] == 4
    assert ada["mean_turn_s"] == pytest.approx((10 + 10 + 0.5 + 2) / 4)
    assert ada["median_turn_s"] == pytest.approx(6.0)
    assert ada["longest_monologue_s"] == 10.0
    assert ada["words"] == 3
    assert ada["segment_s"] == pytest.approx(10.0)
    assert ada["words_per_minute"] == pytest.approx(18.0)
    # Screen union (0,20)+(10,30) = 30, visible while speaking 15 s.
    assert ada["screen_s"] == 30.0
    assert ada["screen_pct_runtime"] == pytest.approx(30.0)
    assert ada["speaking_visible_s"] == pytest.approx(15.0)
    assert ada["speaking_visible_share_pct"] == pytest.approx(100 * 15 / 17.5)
    assert ada["backchannels"] == 1
    assert ada["interruptions"] == 0
    assert ada["cleared"] is True
    assert ada["clusters_total"] == 1 and ada["clusters_cleared"] == 1
    assert ada["appearances_speaking"] == 1 and ada["appearances_visible"] == 1

    ben = by_name["Ben"]
    assert ben["speaking_s"] == pytest.approx(25.0)
    assert ben["median_turn_s"] == pytest.approx(10.0)
    assert ben["words"] == 5
    assert ben["words_per_minute"] == pytest.approx(37.5)
    assert ben["screen_s"] == 10.0
    assert ben["speaking_visible_s"] == pytest.approx(7.0)
    assert ben["interruptions"] == 1
    assert ben["interruption_attempts"] == 2
    assert ben["successful_interruption_rate"] == pytest.approx(0.5)
    assert ben["cleared"] is True

    total = ada["speaking_s"] + ben["speaking_s"]
    assert ada["speaking_share_pct"] == pytest.approx(100 * ada["speaking_s"] / total)
    assert body["total_speaking_s"] == pytest.approx(total)

    cid = by_name["Cid"]
    assert cid["speaking_s"] == 0.0
    assert cid["cleared"] is False
    assert cid["clearance_missing"] == ["no match"]
    assert cid["audit"] is not None
    assert cid["audit"]["reason"] == "lost"

    # Episode level: speech union (0,22)+(38,50)+(60,64)+(70,72) = 40.
    assert body["speech_s"] == pytest.approx(40.0)
    assert body["silence_s"] == pytest.approx(60.0)
    assert body["silence_ratio"] == pytest.approx(0.6)
    assert body["longest_pause_s"] == pytest.approx(16.0)
    # Overlap on gap-joined segments: 3 + 0.5 + 1 seconds.
    assert body["overlapped_s"] == pytest.approx(4.5)
    assert body["median_response_latency_s"] == pytest.approx(2.0)
    assert body["response_latency_count"] == 1

    pairs = {(p["person_name"], p["other_person_name"]): p for p in body["pairwise"]}
    assert pairs[("Ben", "Ada")]["overlap_s"] == pytest.approx(4.5)
    assert pairs[("Ben", "Ada")]["events"] == 2  # onsets at 12 and 61
    assert pairs[("Ada", "Ben")]["events"] == 1  # onset at 40

    coverage = body["coverage"]
    assert coverage["segments_total"] == 3
    assert coverage["segments_attributed"] == 2
    assert coverage["segments_attributed_pct"] == pytest.approx(200 / 3)
    assert coverage["segment_duration_s"] == pytest.approx(28.0)
    assert coverage["segment_duration_attributed_s"] == pytest.approx(18.0)
    assert coverage["unattributed_segment_s"] == pytest.approx(10.0)
    assert coverage["turns_total"] == 8
    assert coverage["turns_attributed"] == 7
    assert coverage["unattributed_s"] == pytest.approx(2.0)
    # ASD: one chunked entry covering (10,20) inside speech; one legacy.
    assert coverage["asd_chunked_entries"] == 1
    assert coverage["asd_legacy_entries"] == 1
    assert coverage["asd_frame_s"] == pytest.approx(10.0)
    assert coverage["asd_scored_share_pct"] == pytest.approx(25.0)
    assert coverage["unassigned_face_clusters"] == 1
    assert coverage["transcript_available"] is True
    assert coverage["mean_speaker_confidence"] is not None


async def test_rollups_recompute_shares_and_pool(client: AsyncClient, uow: UnitOfWork) -> None:
    store = FakeObjectStore()
    world = await _world(uow, store)
    await _second_episode(uow, world)
    _override_stats(uow, store)
    try:
        season_resp = await client.get(
            f"/api/shows/{world['show'].id}/seasons/{world['season'].id}/stats"
        )
        show_resp = await client.get(f"/api/shows/{world['show'].id}/stats")
        assert season_resp.status_code == 200, season_resp.text
        assert show_resp.status_code == 200, show_resp.text
        season_body = season_resp.json()
        show_body = show_resp.json()
        ep_resp = await client.get(f"/api/episodes/{world['episode'].id}/stats")
        assert ep_resp.status_code == 200, ep_resp.text
        ep_body = ep_resp.json()
    finally:
        app.dependency_overrides.pop(get_stats_service, None)

    assert season_body["scope"] == "season"
    assert show_body["scope"] == "show"
    assert season_body["episode_count"] == 2
    assert season_body["runtime_s"] == pytest.approx(150.0)
    assert season_body["cast_sizes"] == [2, 2]
    assert season_body["cast_size_mean"] == pytest.approx(2.0)
    assert season_body["longest_pause_s"] == pytest.approx(16.0)
    assert season_body["median_response_latency_s"] == pytest.approx(2.0)
    assert season_body["response_latency_count"] == 1
    assert season_body["audit_flag_episodes"] == 1

    by_name = {p["person_name"]: p for p in season_body["persons"]}
    ada = by_name["Ada"]
    ben = by_name["Ben"]
    ep_by_name = {p["person_name"]: p for p in ep_body["persons"]}
    # Shares recomputed from pooled totals: Ada 47.5/82.5, never averaged.
    assert ada["speaking_s"] == pytest.approx(47.5)
    assert ben["speaking_s"] == pytest.approx(35.0)
    assert ada["speaking_share_pct"] == pytest.approx(100 * 47.5 / 82.5)
    averaged = (ep_by_name["Ada"]["speaking_share_pct"] + 75.0) / 2
    assert not math.isclose(ada["speaking_share_pct"], averaged, abs_tol=0.05)
    assert ada["appearances_speaking"] == 2
    assert ada["appearances_visible"] == 1
    assert ada["longest_monologue_s"] == 30.0
    assert ada["turn_count"] == 5
    assert ada["cleared"] is None
    # Show scope sees the same two episodes here.
    assert show_body["total_speaking_s"] == pytest.approx(season_body["total_speaking_s"])
    coverage = season_body["coverage"]
    assert coverage["segments_total"] == 3
    assert coverage["turns_total"] == 10
    # ASD share recomputed from pooled covered speaking seconds.
    assert coverage["asd_chunked_entries"] == 1
    assert coverage["asd_legacy_entries"] == 1


async def test_empty_episode_stats_are_honest_zeros(client: AsyncClient, uow: UnitOfWork) -> None:
    store = FakeObjectStore()
    world = await _world(uow, store)
    empty = await EpisodeService(uow).create(
        world["show"].id, "Empty", season_id=world["season"].id
    )
    empty.duration_s = 10.0
    await uow.commit()
    _override_stats(uow, store)
    try:
        resp = await client.get(f"/api/episodes/{empty.id}/stats")
        assert resp.status_code == 200, resp.text
        body = resp.json()
    finally:
        app.dependency_overrides.pop(get_stats_service, None)
    assert body["persons"] == []
    assert body["cast_size"] == 0
    assert body["total_speaking_s"] == 0.0
    assert body["silence_s"] == pytest.approx(10.0)
    assert body["silence_ratio"] == pytest.approx(1.0)
    assert body["median_response_latency_s"] is None
    assert body["pairwise"] == []
    assert body["coverage"]["segments_total"] == 0
    assert body["coverage"]["transcript_available"] is False
    assert body["coverage"]["asd_available"] is False


async def test_stats_not_found_errors(client: AsyncClient, uow: UnitOfWork) -> None:
    store = FakeObjectStore()
    world = await _world(uow, store)
    other_show = await ShowService(uow).create("Other Show")
    other_season, _count = await SeasonService(uow).create(other_show.id, "Other Season")
    _override_stats(uow, store)
    try:
        missing_episode = await client.get(f"/api/episodes/{new_uuid7()}/stats")
        assert missing_episode.status_code == 404
        assert missing_episode.json()["code"] == "NotFoundError"
        missing_show = await client.get(f"/api/shows/{new_uuid7()}/stats")
        assert missing_show.status_code == 404
        wrong_scope = await client.get(
            f"/api/shows/{world['show'].id}/seasons/{other_season.id}/stats"
        )
        assert wrong_scope.status_code == 404
    finally:
        app.dependency_overrides.pop(get_stats_service, None)


class _CountingAsdStore(FakeObjectStore):
    """Counts HEAD/GET calls against the asd.json object only."""

    def __init__(self) -> None:
        super().__init__()
        self.asd_gets = 0
        self.asd_heads = 0

    async def head(self, key: str) -> Any:
        if key.endswith("asd.json"):
            self.asd_heads += 1
        return await super().head(key)

    async def get_stream(self, key: str) -> Any:
        if key.endswith("asd.json"):
            self.asd_gets += 1
        return await super().get_stream(key)


async def test_asd_coverage_cached_by_head_etag(client: AsyncClient, uow: UnitOfWork) -> None:
    from app.storage.base import ObjectHead

    store = _CountingAsdStore()
    world = await _world(uow, store)
    episode = world["episode"]
    _override_stats(uow, store)
    try:
        resp = await client.get(f"/api/episodes/{episode.id}/stats")
        assert resp.status_code == 200, resp.text
        first = resp.json()["coverage"]
        assert first["asd_available"] is True
        assert store.asd_gets == 1
        assert store.asd_heads == 1

        resp = await client.get(f"/api/episodes/{episode.id}/stats")
        assert resp.status_code == 200, resp.text
        assert resp.json()["coverage"]["asd_chunked_entries"] == first["asd_chunked_entries"]
        assert store.asd_gets == 1  # served from the HEAD-keyed cache
        assert store.asd_heads == 2  # HEAD still validates every call

        # ETag change invalidates: a fresh GET reflects the new object.
        prefix = workspace_prefix_for(episode.workspace or "")
        asd_key = analysis_key(prefix, "asd.json")
        store.objects[asd_key] = json.dumps({"tracks": []}).encode()
        store.head_override[asd_key] = ObjectHead(
            key=asd_key, size_bytes=len(store.objects[asd_key]), etag='"v2"'
        )
        resp = await client.get(f"/api/episodes/{episode.id}/stats")
        assert resp.status_code == 200, resp.text
        assert store.asd_gets == 2
        assert resp.json()["coverage"]["asd_chunked_entries"] == 0

        # Missing object: unavailable and never cached (re-HEADs each call).
        store.head_override.pop(asd_key)
        del store.objects[asd_key]
        heads_before = store.asd_heads
        resp = await client.get(f"/api/episodes/{episode.id}/stats")
        assert resp.status_code == 200, resp.text
        assert resp.json()["coverage"]["asd_available"] is False
        resp = await client.get(f"/api/episodes/{episode.id}/stats")
        assert resp.status_code == 200, resp.text
        assert resp.json()["coverage"]["asd_available"] is False
        assert store.asd_heads == heads_before + 2
    finally:
        app.dependency_overrides.pop(get_stats_service, None)
