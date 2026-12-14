"""Faceprint enrolment, seed proposals, fitted auto-assign and derived seats.

Service-level tests follow the world built in ``test_face_clusters``: tracks
carry operator labels so the intended clusters stay separate groups, and
embeddings are sparse 512-wide vectors with known cosines.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

import pytest
from httpx import AsyncClient

from app.api.deps import get_match_service
from app.core.exceptions import InvalidOperationError
from app.core.ids import new_uuid7
from app.edit.plan import choose_angle
from app.models.face_track import FaceTrack
from app.models.model import Model
from app.models.source import Source
from app.models.speaker_turn import SpeakerTurn
from app.repositories.episode import SourceRepository
from app.repositories.match_event import MatchEventRepository
from app.repositories.model import ModelRepository
from app.repositories.person import FaceprintRepository, SeatRepository
from app.repositories.track import (
    FaceIdentityMatchRepository,
    FaceTrackRepository,
    SpeakerTurnRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.episodes import EpisodeService
from app.services.face_scoring import (
    asd_vote_counts,
    corroboration_boosts,
    decide,
    fit_floor_margin,
    mic_lift,
    precision_recall_at_gate,
)
from app.services.matches import MatchService
from app.services.people import PersonService
from app.services.seasons import SeasonService
from app.services.shows import ShowService
from app.services.tracks import TrackService
from app.services.thresholds import (
    resolve_auto_assign_thresholds,
    resolve_face_thresholds,
)
from tests.fakes import FakeObjectStore


@pytest.fixture
def api_overrides(uow: UnitOfWork) -> dict[Any, Any]:
    return {
        get_match_service: lambda: MatchService(uow, store=FakeObjectStore()),
    }


def _emb(*pairs: tuple[int, float]) -> tuple[float, ...]:
    vector = [0.0] * 512
    for index, value in pairs:
        vector[index] = value
    return tuple(vector)


async def _enable_auto_assign(uow: UnitOfWork) -> None:
    """Explicitly opt in: absence of the flag is now suggest-only."""
    models = await uow.repo(ModelRepository).list_by_kind("face")
    assert models
    async with uow.transaction():
        model = models[0]
        model.metrics = {
            **model.metrics,
            "thresholds": {
                **model.metrics["thresholds"],
                "auto_assign_enabled": True,
            },
        }
        await uow.session.flush()


def _track_row(
    episode_id: UUID,
    source_id: UUID,
    cluster: str,
    embedding: tuple[float, ...] | None,
    *,
    operator: str | None = None,
    ts: tuple[float, ...] = (1.0, 2.0),
    centres: list[tuple[float, float]] | None = None,
) -> FaceTrack:
    if centres is None:
        detections: list[dict[str, Any]] = [{"ts": value, "cx": 0.5, "cy": 0.5} for value in ts]
    else:
        detections = [
            {"ts": stamp, "cx": cx, "cy": cy}
            for stamp, (cx, cy) in zip(ts, centres, strict=True)
        ]
    return FaceTrack(
        episode_id=episode_id,
        source_id=source_id,
        start_s=0.0,
        end_s=120.0,
        cx=centres[0][0] if centres else 0.5,
        cy=centres[0][1] if centres else 0.5,
        w=0.1,
        h=0.1,
        cluster=cluster,
        quality=0.9,
        embedding=list(embedding) if embedding is not None else None,
        embedding_model="sface" if embedding is not None else None,
        embedding_dim=128 if embedding is not None else None,
        operator_cluster=operator,
        detections=detections,
    )


async def _world(uow: UnitOfWork):  # type: ignore[no-untyped-def]
    show = await ShowService(uow).create(f"Auto Show {new_uuid7().hex[:8]}")
    season, _count = await SeasonService(uow).create(show.id, "Season 1")
    episode = await EpisodeService(uow).create(
        show.id, "Auto Episode", season_id=season.id
    )
    sources = {}
    for key in ("wide", "close"):
        sources[key] = await uow.repo(SourceRepository).add(
            Source(episode_id=episode.id, kind="angle", key=key, path=f"{key}/file")
        )
    person_a = await PersonService(uow).create(show.id, "Moran")
    person_b = await PersonService(uow).create(show.id, "Vera")
    tracks = {
        "a_wide": _track_row(
            episode.id, sources["wide"].id, "wide:c1", _emb((0, 1.0), (1, 0.02)),
            operator="op-a", ts=(1.0, 2.0, 3.0),
            centres=[(0.30, 0.40), (0.32, 0.42), (0.28, 0.38)],
        ),
        "b_wide": _track_row(
            episode.id, sources["wide"].id, "wide:c2", _emb((1, 1.0)),
            operator="op-b", ts=(100.0, 101.0),
        ),
        "a_close": _track_row(
            episode.id, sources["close"].id, "close:c1", _emb((0, 1.0), (1, 0.08)),
            operator="op-a2", ts=(1.0, 2.0), centres=[(0.70, 0.50), (0.70, 0.50)],
        ),
        "u_close": _track_row(
            episode.id, sources["close"].id, "close:c2", _emb((0, 1.0), (1, 0.05)),
            operator="op-u", ts=(1.0, 2.0, 3.0),
        ),
        "u_wide": _track_row(
            episode.id, sources["wide"].id, "wide:c3", _emb((2, 1.0)),
            operator="op-u2", ts=(1.0, 2.0),
        ),
    }
    async with uow.transaction():
        for track in tracks.values():
            uow.session.add(track)
        uow.session.add(
            SpeakerTurn(episode_id=episode.id, cluster="mic:moran", start_s=0.0, end_s=10.0)
        )
        uow.session.add(
            SpeakerTurn(episode_id=episode.id, cluster="mic:vera", start_s=100.0, end_s=110.0)
        )
        await uow.session.flush()
    return show, episode, sources, person_a, person_b, tracks


async def _key_for(service: MatchService, episode_id: UUID, track_id: UUID) -> str:
    overview = await service.face_clusters(episode_id)
    return next(c.key for c in overview.clusters if track_id in c.track_ids)


async def _enrol_ab(uow: UnitOfWork, episode_id: UUID, tracks: dict[str, FaceTrack], a: UUID, b: UUID) -> MatchService:  # type: ignore[override]
    service = MatchService(uow, store=FakeObjectStore())
    await service.enrol_face_exemplar(
        episode_id, await _key_for(service, episode_id, tracks["a_wide"].id), person_id=a
    )
    await service.enrol_face_exemplar(
        episode_id, await _key_for(service, episode_id, tracks["b_wide"].id), person_id=b
    )
    return service


# --------------------------------------------------------------------- pure


def test_mic_lift_is_per_camera_normalized() -> None:
    lift = mic_lift(
        {"wide": [1.0, 2.0]},
        {"wide": [1.0, 2.0, 3.0, 100.0]},
        [(0.0, 10.0)],
    )
    assert lift == pytest.approx(0.25)
    assert mic_lift({"wide": []}, {"wide": [1.0]}, [(0.0, 10.0)]) is None


def test_boosts_are_capped_and_cannot_sole_trigger() -> None:
    mic_boost, asd_boost, total = corroboration_boosts(5.0, 99)
    assert mic_boost == pytest.approx(0.03)
    assert asd_boost == pytest.approx(0.02)
    assert total == pytest.approx(0.05)
    # Far below the floor: even maximal corroboration cannot assign.
    assert not decide(0.59, margin=0.9, floor=0.65, margin_bar=0.1, total_boost=total)
    # Within the boost band and clear on margin: assigns.
    assert decide(0.63, margin=0.9, floor=0.65, margin_bar=0.1, total_boost=total)
    # Margin is never boosted.
    assert not decide(0.99, margin=0.05, floor=0.65, margin_bar=0.1, total_boost=total)


def test_fit_floor_margin_midpoint_and_empty() -> None:
    floor, margin = fit_floor_margin([0.9, 0.8], [0.5, 0.2], [0.3, 0.9])
    assert floor == pytest.approx(0.65)
    assert margin == pytest.approx(0.15)
    with pytest.raises(ValueError, match="no genuine"):
        fit_floor_margin([], [0.1], [0.1])


def test_precision_recall_at_gate_counts() -> None:
    precision, recall, separable = precision_recall_at_gate(
        [0.9, 0.8], [0.4, 0.3], [0.5, 0.85], 0.65, 0.15
    )
    assert precision == pytest.approx(2 / 3)
    assert recall == pytest.approx(1.0)
    assert separable is False
    precision, recall, separable = precision_recall_at_gate(
        [0.9], [0.4], [0.5], 0.65, 0.15
    )
    assert (precision, recall, separable) == (1.0, 1.0, True)


def test_asd_vote_counts_use_preliminary_floor() -> None:
    track_id = new_uuid7()
    turns = [
        ("mic:moran", track_id, 0.55),
        ("mic:moran", track_id, 0.54),
        ("mic:moran", track_id, None),
        ("mic:vera", track_id, 0.99),
    ]
    votes, linked, available = asd_vote_counts(turns, {track_id}, "mic:moran")
    assert (votes, linked, available) == (1, 2, True)
    assert asd_vote_counts(turns, {track_id}, None) == (0, 0, False)


# ------------------------------------------------------------------ service


async def test_enrol_exemplar_is_idempotent(uow: UnitOfWork) -> None:
    _show, episode, _sources, person_a, _person_b, tracks = await _world(uow)
    service = MatchService(uow, store=FakeObjectStore())
    key = await _key_for(service, episode.id, tracks["a_wide"].id)
    first = await service.enrol_face_exemplar(episode.id, key, person_id=person_a.id)
    assert first.faceprint_created is True
    assert first.deduped is False
    assert first.cluster.confirmed is True
    assert first.cluster.assignment_method == "enrol"
    second = await service.enrol_face_exemplar(episode.id, key, person_id=person_a.id)
    assert second.faceprint_created is False
    assert second.deduped is True
    prints = await uow.repo(FaceprintRepository).list_for_person(person_a.id)
    assert len(prints) == 1


async def test_enrol_without_embedding_names_embed_faces(uow: UnitOfWork) -> None:
    _show, episode, sources, person_a, _person_b, _tracks = await _world(uow)
    bare = _track_row(
        episode.id, sources["close"].id, "close:bare", None, operator="op-bare"
    )
    async with uow.transaction():
        uow.session.add(bare)
        await uow.session.flush()
    service = MatchService(uow, store=FakeObjectStore())
    key = await _key_for(service, episode.id, bare.id)
    with pytest.raises(InvalidOperationError, match="embed_faces"):
        await service.enrol_face_exemplar(episode.id, key, person_id=person_a.id)


async def test_seed_proposals_rank_by_mic_lift(uow: UnitOfWork) -> None:
    _show, episode, _sources, person_a, person_b, tracks = await _world(uow)
    service = MatchService(uow, store=FakeObjectStore())
    await service.upsert(episode.id, "mic:moran", person_id=person_a.id, confirmed=True)
    await service.upsert(episode.id, "mic:vera", person_id=person_b.id, confirmed=True)
    proposals = {p.person_name: p for p in await service.seed_proposals(episode.id)}
    a_key = await _key_for(service, episode.id, tracks["a_wide"].id)
    b_key = await _key_for(service, episode.id, tracks["b_wide"].id)
    assert proposals["Moran"].candidates[0].cluster_key == a_key
    assert proposals["Moran"].candidates[0].mic_lift is not None
    assert proposals["Moran"].candidates[0].mic_lift > 0
    assert proposals["Vera"].candidates[0].cluster_key == b_key


async def test_fit_stores_face_keys_without_touching_match_keys(
    uow: UnitOfWork,
) -> None:
    _show, episode, _sources, person_a, person_b, tracks = await _world(uow)
    service = await _enrol_ab(uow, episode.id, tracks, person_a.id, person_b.id)
    a_close_key = await _key_for(service, episode.id, tracks["a_close"].id)
    await service.assign_face_cluster(
        episode.id, a_close_key, person_id=person_a.id, confirmed=True
    )
    fit = await service.fit_auto_assign_thresholds(episode.id)
    assert fit.genuine_n >= 1
    assert fit.genuine_distinct_n == 1
    assert fit.fit_precision == pytest.approx(1.0)
    assert fit.fit_recall == pytest.approx(1.0)
    assert fit.separable is True
    # Opt-in only: a fresh separable fit stores disabled until explicitly enabled.
    assert fit.enabled is False
    assert fit.impostor_n >= 2
    assert fit.genuine_min is not None and fit.impostor_max is not None
    assert fit.impostor_max < fit.floor < fit.genuine_min
    # Absent flag resolves disabled (suggest-only by default).
    assert (await resolve_auto_assign_thresholds(uow, None)).enabled is False
    await _enable_auto_assign(uow)
    resolved = await resolve_auto_assign_thresholds(uow, None)
    assert resolved.floor == pytest.approx(fit.floor)
    assert resolved.margin == pytest.approx(fit.margin)
    assert resolved.enabled is True
    # Clustering bars still resolve from match keys / settings, untouched.
    cluster_floor, _cluster_margin, _src = await resolve_face_thresholds(uow, None)
    assert cluster_floor != pytest.approx(fit.floor)
    models = await uow.repo(ModelRepository).list_by_kind("face")
    assert len(models) == 1
    thresholds = models[0].metrics["thresholds"]
    assert thresholds["face_floor"] == pytest.approx(fit.floor)
    assert "match_floor" not in thresholds


async def test_auto_assign_at_bar_queues_rest_and_revokes(uow: UnitOfWork) -> None:
    _show, episode, _sources, person_a, person_b, tracks = await _world(uow)
    service = await _enrol_ab(uow, episode.id, tracks, person_a.id, person_b.id)
    a_close_key = await _key_for(service, episode.id, tracks["a_close"].id)
    await service.assign_face_cluster(
        episode.id, a_close_key, person_id=person_a.id, confirmed=True
    )
    await service.fit_auto_assign_thresholds(episode.id)
    await _enable_auto_assign(uow)
    u_key = await _key_for(service, episode.id, tracks["u_close"].id)
    queued_key = await _key_for(service, episode.id, tracks["u_wide"].id)

    run = await service.auto_assign_faces(episode.id)
    routes = {row.cluster_key: row for row in run.results}
    assert routes[u_key].route == "auto_assigned"
    assert routes[u_key].person_id == person_a.id
    assert routes[u_key].score is not None and routes[u_key].score >= run.floor
    assert routes[queued_key].route == "queued"

    rows = await uow.repo(FaceIdentityMatchRepository).list_for_episode(episode.id)
    u_row = next(r for r in rows if r.face_track_id == tracks["u_close"].id)
    assert u_row.person_id == person_a.id and u_row.confirmed is True
    assert all(r.face_track_id != tracks["u_wide"].id for r in rows)

    events = await uow.repo(MatchEventRepository).list_for_episode(episode.id)
    auto_events = [
        e for e in events if (e.payload or {}).get("provenance") == "auto"
    ]
    assert len(auto_events) == 1
    assert auto_events[0].action == "face_confirm"
    assert auto_events[0].payload["score"] == pytest.approx(routes[u_key].score)
    assert "margin" in auto_events[0].payload

    overview = await service.face_clusters(episode.id)
    u_overview = next(c for c in overview.clusters if c.key == u_key)
    assert u_overview.assignment_method == "auto"
    assert u_overview.auto_score is not None

    # Revocation goes through the ordinary manual withdraw.
    await service.assign_face_cluster(episode.id, u_key, person_id=None)
    after = await service.face_clusters(episode.id)
    revoked = next(c for c in after.clusters if c.key == u_key)
    assert revoked.person_id is None
    assert revoked.assignment_method is None


async def test_enrol_and_exclude_refresh_speaker_resolution(uow: UnitOfWork) -> None:
    """Face mutations re-materialise turn resolution with no other trigger."""
    _show, episode, _sources, person_a, _person_b, tracks = await _world(uow)
    store = FakeObjectStore()

    async def _resolve(episode_id: UUID) -> None:
        await TrackService(uow, store=store).resolve_speaker_turns(episode_id)

    wired = MatchService(
        uow, store=store, resolution_recomputer=_resolve
    )
    episode.workspace = f"shows/auto-{episode.id}/episode"
    await uow.commit()
    await _resolve(episode.id)
    turns = await uow.repo(SpeakerTurnRepository).list_for_episode(episode.id)
    moran = next(t for t in turns if t.cluster == "mic:moran")
    assert moran.resolution_kind == "unattributed"

    key = await _key_for(wired, episode.id, tracks["a_wide"].id)
    await wired.enrol_face_exemplar(episode.id, key, person_id=person_a.id)
    refreshed = await uow.repo(SpeakerTurnRepository).get(moran.id)
    assert refreshed is not None
    assert refreshed.resolution_kind == "face_voice"
    assert refreshed.resolved_person_id == person_a.id

    await wired.set_face_track_excluded(episode.id, tracks["a_wide"].id, True)
    refreshed = await uow.repo(SpeakerTurnRepository).get(moran.id)
    assert refreshed is not None
    assert refreshed.resolution_kind == "unattributed"
    assert refreshed.resolved_person_id is None

async def test_auto_assign_kill_switch_is_suggest_only(uow: UnitOfWork) -> None:
    _show, episode, _sources, person_a, person_b, tracks = await _world(uow)
    service = await _enrol_ab(uow, episode.id, tracks, person_a.id, person_b.id)
    async with uow.transaction():
        await uow.repo(ModelRepository).add(
            Model(
                id=new_uuid7(),
                kind="face",
                name="sface",
                version="kill-switch-test",
                path="",
                metrics={
                    "thresholds": {
                        "face_floor": 0.65,
                        "face_margin": 0.06,
                        "auto_assign_enabled": False,
                    }
                },
            )
        )
    resolved = await resolve_auto_assign_thresholds(uow, None)
    assert resolved.enabled is False
    run = await service.auto_assign_faces(episode.id)
    u_key = await _key_for(service, episode.id, tracks["u_close"].id)
    row = next(r for r in run.results if r.cluster_key == u_key)
    assert row.route == "suggest_only"
    rows = await uow.repo(FaceIdentityMatchRepository).list_for_episode(episode.id)
    assert all(r.face_track_id != tracks["u_close"].id for r in rows)


async def test_absent_flag_resolves_disabled_and_suggests_only(uow: UnitOfWork) -> None:
    _show, episode, _sources, person_a, person_b, tracks = await _world(uow)
    service = await _enrol_ab(uow, episode.id, tracks, person_a.id, person_b.id)
    async with uow.transaction():
        await uow.repo(ModelRepository).add(
            Model(
                id=new_uuid7(),
                kind="face",
                name="sface",
                version="absent-flag-test",
                path="",
                metrics={
                    "thresholds": {"face_floor": 0.65, "face_margin": 0.06}
                },
            )
        )
    resolved = await resolve_auto_assign_thresholds(uow, None)
    assert resolved.enabled is False
    run = await service.auto_assign_faces(episode.id)
    assert run.enabled is False
    u_key = await _key_for(service, episode.id, tracks["u_close"].id)
    row = next(r for r in run.results if r.cluster_key == u_key)
    assert row.route == "suggest_only"
    rows = await uow.repo(FaceIdentityMatchRepository).list_for_episode(episode.id)
    assert all(r.face_track_id != tracks["u_close"].id for r in rows)


async def test_derive_seats_median_and_builder_reads(uow: UnitOfWork) -> None:
    show, episode, _sources, person_a, person_b, tracks = await _world(uow)
    service = await _enrol_ab(uow, episode.id, tracks, person_a.id, person_b.id)
    a_close_key = await _key_for(service, episode.id, tracks["a_close"].id)
    await service.assign_face_cluster(
        episode.id, a_close_key, person_id=person_a.id, confirmed=True
    )
    derived = await service.derive_seats(episode.id)
    assert derived.removed == ()
    by_camera = {s.camera_key: s for s in derived.seats if s.person_id == person_a.id}
    assert set(by_camera) == {"wide", "close"}
    assert by_camera["wide"].cx == pytest.approx(0.30)
    assert by_camera["wide"].cy == pytest.approx(0.40)
    assert by_camera["wide"].samples == 3
    assert by_camera["close"].cx == pytest.approx(0.70)
    again = await service.derive_seats(episode.id)
    assert all(not s.created for s in again.seats)


    # What the rough-cut builder reads (EditBuildService seat_map construction).
    seats = await uow.repo(SeatRepository).list_for_show(show.id)
    seat_map: dict[UUID, list[str]] = {}
    for seat in seats:
        seat_map.setdefault(seat.person_id, []).append(seat.camera_key)
    assert set(seat_map[person_a.id]) == {"wide", "close"}
    choice = choose_angle(
        "S0",
        matches={"S0": person_a.id},
        seats=seat_map,
        angles=["wide", "close"],
        program="wide",
    )
    assert choice.from_seat
    assert choice.camera_key in {"wide", "close"}


async def test_person_set_seat_upserts(uow: UnitOfWork) -> None:
    _show, _episode, _sources, person_a, _person_b, _tracks = await _world(uow)
    service = PersonService(uow)
    first = await service.set_seat(person_a.id, "wide", 0.3, 0.4, 0.5)
    second = await service.set_seat(person_a.id, "wide", 0.6, 0.7, 0.9)
    assert first.person_id == second.person_id
    detail = await service.detail(person_a.id)
    assert len(detail.seats) == 1
    assert detail.seats[0].cx == pytest.approx(0.6)
    with pytest.raises(InvalidOperationError, match="confidence"):
        await service.set_seat(person_a.id, "wide", 0.5, 0.5, 1.5)


async def test_auto_assign_refuses_when_unfitted(uow: UnitOfWork) -> None:
    _show, episode, _sources, person_a, person_b, tracks = await _world(uow)
    service = await _enrol_ab(uow, episode.id, tracks, person_a.id, person_b.id)
    with pytest.raises(InvalidOperationError, match="not fitted"):
        await resolve_auto_assign_thresholds(uow, None)
    with pytest.raises(InvalidOperationError, match="not fitted"):
        await service.auto_assign_faces(episode.id)


async def test_fit_preserves_disabled_kill_switch(uow: UnitOfWork) -> None:
    _show, episode, _sources, person_a, person_b, tracks = await _world(uow)
    service = await _enrol_ab(uow, episode.id, tracks, person_a.id, person_b.id)
    a_close_key = await _key_for(service, episode.id, tracks["a_close"].id)
    await service.assign_face_cluster(
        episode.id, a_close_key, person_id=person_a.id, confirmed=True
    )
    first = await service.fit_auto_assign_thresholds(episode.id)
    assert first.enabled is False
    models = await uow.repo(ModelRepository).list_by_kind("face")
    assert len(models) == 1
    async with uow.transaction():
        model = models[0]
        model.metrics = {
            **model.metrics,
            "thresholds": {
                **model.metrics["thresholds"],
                "auto_assign_enabled": False,
            },
        }
        await uow.session.flush()
    refit = await service.fit_auto_assign_thresholds(episode.id)
    assert refit.enabled is False
    assert (await resolve_auto_assign_thresholds(uow, None)).enabled is False


async def test_fit_overlap_disables_and_reports_precision(uow: UnitOfWork) -> None:
    import math

    def vec(angle: float) -> tuple[float, ...]:
        return _emb((0, math.cos(angle)), (1, math.sin(angle)))

    _show, episode, sources, person_a, person_b, _tracks = await _world(uow)
    extra = {
        "a1": _track_row(
            episode.id, sources["wide"].id, "wide:x1", vec(0.0), operator="op-x1"
        ),
        "a2": _track_row(
            episode.id, sources["close"].id, "close:x2", vec(0.9), operator="op-x2"
        ),
        "b1": _track_row(
            episode.id, sources["wide"].id, "wide:x3", vec(0.7), operator="op-x3"
        ),
    }
    async with uow.transaction():
        for track in extra.values():
            uow.session.add(track)
        await uow.session.flush()
    service = MatchService(uow, store=FakeObjectStore())
    await service.enrol_face_exemplar(
        episode.id,
        await _key_for(service, episode.id, extra["a1"].id),
        person_id=person_a.id,
    )
    await service.enrol_face_exemplar(
        episode.id,
        await _key_for(service, episode.id, extra["b1"].id),
        person_id=person_b.id,
    )
    await service.assign_face_cluster(
        episode.id,
        await _key_for(service, episode.id, extra["a2"].id),
        person_id=person_a.id,
        confirmed=True,
    )
    fit = await service.fit_auto_assign_thresholds(episode.id)
    assert fit.genuine_distinct_n == 1
    assert fit.separable is False
    assert fit.fit_precision < 1.0
    assert fit.enabled is False
    models = await uow.repo(ModelRepository).list_by_kind("face")
    assert models[0].metrics["thresholds"]["auto_assign_enabled"] is False
    assert models[0].metrics["thresholds"]["calibration"]["preliminary"] is True
    run = await service.auto_assign_faces(episode.id)
    assert run.enabled is False
    assert all(row.route != "auto_assigned" for row in run.results)


async def test_revoke_cascades_derived_seat_removal(uow: UnitOfWork) -> None:
    _show, episode, _sources, person_a, person_b, tracks = await _world(uow)
    service = await _enrol_ab(uow, episode.id, tracks, person_a.id, person_b.id)
    a_close_key = await _key_for(service, episode.id, tracks["a_close"].id)
    await service.assign_face_cluster(
        episode.id, a_close_key, person_id=person_a.id, confirmed=True
    )
    result = await service.derive_seats(episode.id)
    assert {s.camera_key for s in result.seats if s.person_id == person_a.id} == {
        "wide",
        "close",
    }
    repo = uow.repo(SeatRepository)
    wide_seat = await repo.get(person_a.id, "wide")
    assert wide_seat is not None and wide_seat.origin == "derived"
    a_wide_key = await _key_for(service, episode.id, tracks["a_wide"].id)
    await service.assign_face_cluster(episode.id, a_wide_key, person_id=None)
    assert await repo.get(person_a.id, "wide") is None
    assert await repo.get(person_a.id, "close") is not None


async def test_manual_seat_survives_rederivation_and_revoke(
    uow: UnitOfWork,
) -> None:
    _show, episode, _sources, person_a, person_b, tracks = await _world(uow)
    service = await _enrol_ab(uow, episode.id, tracks, person_a.id, person_b.id)
    await service.derive_seats(episode.id)
    people = PersonService(uow)
    await people.set_seat(person_a.id, "wide", 0.11, 0.22, 0.5)
    result = await service.derive_seats(episode.id)
    assert all(s.camera_key != "wide" for s in result.seats if s.person_id == person_a.id)
    repo = uow.repo(SeatRepository)
    seat = await repo.get(person_a.id, "wide")
    assert seat is not None and seat.cx == pytest.approx(0.11)
    assert seat.origin == "manual"
    a_wide_key = await _key_for(service, episode.id, tracks["a_wide"].id)
    await service.assign_face_cluster(episode.id, a_wide_key, person_id=None)
    seat = await repo.get(person_a.id, "wide")
    assert seat is not None and seat.cx == pytest.approx(0.11)
async def test_seat_cascade_is_show_wide_across_episodes(uow: UnitOfWork) -> None:
    show, episode_a, _sources, person_a, _person_b, tracks = await _world(uow)
    service = await _enrol_ab(uow, episode_a.id, tracks, person_a.id, _person_b.id)
    season_b, _count = await SeasonService(uow).create(show.id, "Season 2")
    episode_b = await EpisodeService(uow).create(
        show.id, "B Episode", season_id=season_b.id
    )
    source_b = await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode_b.id, kind="angle", key="close-b", path="close-b/file"
        )
    )
    track_b = _track_row(
        episode_b.id,
        source_b.id,
        "close-b:c1",
        _emb((0, 1.0), (1, 0.02)),
        operator="op-b1",
        centres=[(0.6, 0.5), (0.6, 0.5)],
    )
    async with uow.transaction():
        uow.session.add(track_b)
        await uow.session.flush()
    repo = uow.repo(SeatRepository)
    key_b = await _key_for(service, episode_b.id, track_b.id)
    await service.assign_face_cluster(
        episode_b.id, key_b, person_id=person_a.id, confirmed=True
    )
    seat_b = await repo.get(person_a.id, "close-b")
    assert seat_b is not None and seat_b.origin == "derived"
    # A cascade in episode A must not delete episode B's derived seat.
    a_key = await _key_for(service, episode_a.id, tracks["a_wide"].id)
    await service.assign_face_cluster(episode_a.id, a_key, person_id=None)
    assert await repo.get(person_a.id, "close-b") is not None
    assert await repo.get(person_a.id, "wide") is None
    # Revoking the last assignment deriving the seat (in episode B) deletes it.
    await service.assign_face_cluster(episode_b.id, key_b, person_id=None)
    assert await repo.get(person_a.id, "close-b") is None
    # A manual seat in the touched set survives the same revoke path.
    await service.assign_face_cluster(
        episode_b.id, key_b, person_id=person_a.id, confirmed=True
    )
    assert await repo.get(person_a.id, "close-b") is not None
    await PersonService(uow).set_seat(person_a.id, "close-b", 0.11, 0.22, 0.5)
    await service.assign_face_cluster(episode_b.id, key_b, person_id=None)
    manual = await repo.get(person_a.id, "close-b")
    assert manual is not None and manual.origin == "manual"
    assert manual.cx == pytest.approx(0.11)


async def test_fit_excludes_auto_assigned_clusters_from_labels(
    uow: UnitOfWork,
) -> None:
    _show, episode, _sources, person_a, person_b, tracks = await _world(uow)
    service = await _enrol_ab(uow, episode.id, tracks, person_a.id, person_b.id)
    a_close_key = await _key_for(service, episode.id, tracks["a_close"].id)
    await service.assign_face_cluster(
        episode.id, a_close_key, person_id=person_a.id, confirmed=True
    )
    first = await service.fit_auto_assign_thresholds(episode.id)
    assert first.genuine_distinct_n == 1
    assert first.impostor_n == 3
    await _enable_auto_assign(uow)
    run = await service.auto_assign_faces(episode.id)
    assert any(row.route == "auto_assigned" for row in run.results)
    second = await service.fit_auto_assign_thresholds(episode.id)
    # The auto-assigned cluster must not become fit evidence for itself.
    assert second.genuine_distinct_n == 1
    assert second.impostor_n == 3
    assert second.floor == pytest.approx(first.floor)
    assert second.enabled is True
    models = await uow.repo(ModelRepository).list_by_kind("face")
    calibration = models[0].metrics["thresholds"]["calibration"]
    assert calibration["auto_clusters_excluded_n"] == 1
    assert calibration["operator_labelled_only"] is True
async def test_seat_union_paginates_beyond_first_page(
    uow: UnitOfWork,
) -> None:
    show, episode_old, _sources, person_a, person_b, tracks = await _world(uow)
    service = await _enrol_ab(uow, episode_old.id, tracks, person_a.id, person_b.id)
    await service.derive_seats(episode_old.id)
    repo = uow.repo(SeatRepository)
    old_seat = await repo.get(person_a.id, "wide")
    assert old_seat is not None and old_seat.cx == pytest.approx(0.30)
    # Newest episode derives the same (person, camera) seat at a new centre.
    season_b, _count = await SeasonService(uow).create(show.id, "Season 2")
    episode_new = await EpisodeService(uow).create(
        show.id, "New Episode", season_id=season_b.id
    )
    source_new = await uow.repo(SourceRepository).add(
        Source(episode_id=episode_new.id, kind="angle", key="wide", path="wide/new")
    )
    track_new = _track_row(
        episode_new.id,
        source_new.id,
        "wide:n1",
        _emb((0, 1.0), (1, 0.02)),
        operator="op-new",
        centres=[(0.8, 0.8), (0.8, 0.8)],
    )
    async with uow.transaction():
        uow.session.add(track_new)
        await uow.session.flush()
    key_new = await _key_for(service, episode_new.id, track_new.id)
    await service.assign_face_cluster(
        episode_new.id, key_new, person_id=person_a.id, confirmed=True
    )
    moved = await repo.get(person_a.id, "wide")
    assert moved is not None and moved.cx == pytest.approx(0.8)
    # 99 filler episodes: the old episode is now beyond the first page
    # (repository order is created_at desc, id desc; 101 episodes total).
    for index in range(99):
        await EpisodeService(uow).create(
            show.id, f"Filler {index}", season_id=season_b.id
        )
    # Revoking in the newest episode must consult the oldest episode too:
    # the seat survives and falls back to the old episode's centre.
    await service.assign_face_cluster(episode_new.id, key_new, person_id=None)
    surviving = await repo.get(person_a.id, "wide")
    assert surviving is not None
    assert surviving.cx == pytest.approx(0.30)
    assert surviving.origin == "derived"


async def test_show_episode_pagination_cap_is_loud(
    uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    _show, episode, _sources, _a, _b, _tracks = await _world(uow)
    import app.services.matches as matches_module
    from app.repositories.episode import EpisodeRepository

    monkeypatch.setattr(matches_module, "_SHOW_EPISODE_MAX_PAGES", 2)

    async def endless(self, show_id, *, limit=100, offset=0):  # type: ignore[no-untyped-def]
        return [
            type("Ep", (), {"id": new_uuid7()})() for _ in range(limit)
        ]

    monkeypatch.setattr(EpisodeRepository, "list_for_show", endless)
    service = MatchService(uow, store=FakeObjectStore())
    with pytest.raises(InvalidOperationError, match="cap"):
        await service._all_show_episodes(episode.show_id)

async def test_api_enrol_fit_auto_assign_seats(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    _show, episode, _sources, person_a, person_b, tracks = await _world(uow)
    track_rows = await uow.repo(FaceTrackRepository).list_for_episode(episode.id)
    assert {t.id for t in track_rows}
    listing = await client.get(f"/api/episodes/{episode.id}/face-clusters")
    assert listing.status_code == 200, listing.text
    keys = {
        track_id: c["key"]
        for c in listing.json()["clusters"]
        for track_id in c["track_ids"]
    }
    a_key = keys[str(tracks["a_wide"].id)]
    b_key = keys[str(tracks["b_wide"].id)]
    proposals = await client.get(
        f"/api/episodes/{episode.id}/face-clusters/seed-proposals"
    )
    assert proposals.status_code == 200, proposals.text
    assert proposals.json()["proposals"]

    enrolled = await client.post(
        f"/api/episodes/{episode.id}/face-clusters/{a_key}/enrol",
        json={"person_id": str(person_a.id)},
    )
    assert enrolled.status_code == 200, enrolled.text
    assert enrolled.json()["faceprint_created"] is True
    again = await client.post(
        f"/api/episodes/{episode.id}/face-clusters/{a_key}/enrol",
        json={"person_id": str(person_a.id)},
    )
    assert again.json()["deduped"] is True
    enrolled_b = await client.post(
        f"/api/episodes/{episode.id}/face-clusters/{b_key}/enrol",
        json={"person_id": str(person_b.id)},
    )
    assert enrolled_b.status_code == 200, enrolled_b.text

    a_close_key = keys[str(tracks["a_close"].id)]
    assigned = await client.post(
        f"/api/episodes/{episode.id}/face-clusters/{a_close_key}/assign",
        json={"person_id": str(person_a.id), "confirmed": True},
    )
    assert assigned.status_code == 200, assigned.text

    fit = await client.post(
        f"/api/episodes/{episode.id}/face-clusters/auto-assign/fit", json={}
    )
    assert fit.status_code == 200, fit.text
    assert fit.json()["genuine_n"] >= 1
    assert fit.json()["genuine_distinct_n"] >= 1
    assert fit.json()["preliminary"] is True
    assert fit.json()["enabled"] is False
    assert "golden" in fit.json()["caveat"]
    await _enable_auto_assign(uow)

    run = await client.post(
        f"/api/episodes/{episode.id}/face-clusters/auto-assign", json={}
    )
    assert run.status_code == 200, run.text
    routes = {r["cluster_key"]: r["route"] for r in run.json()["results"]}
    assert routes[keys[str(tracks["u_close"].id)]] == "auto_assigned"
    assert routes[keys[str(tracks["u_wide"].id)]] == "queued"

    seats = await client.post(f"/api/episodes/{episode.id}/seats/derive", json={})
    assert seats.status_code == 200, seats.text
    person_seats = [
        s for s in seats.json()["seats"] if s["person_id"] == str(person_a.id)
    ]
    assert {s["camera_key"] for s in person_seats} == {"wide", "close"}

    adjusted = await client.put(
        f"/api/people/{person_a.id}/seats/wide",
        json={"cx": 0.5, "cy": 0.5, "confidence": 0.5},
    )
    assert adjusted.status_code == 200, adjusted.text
    assert adjusted.json()["cx"] == 0.5