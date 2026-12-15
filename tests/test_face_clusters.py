"""Face identity clustering and separate face-to-person attachment.

Covers the pure constrained-agglomeration policy (average linkage with a
min-pair guard and margin rule, same-frame cannot-links, operator
chunklets), the service-level face-cluster reads/writes (grouping separate
from person mapping), clearance through a separately attached face, label
export of face-cluster faces, and migration 0019's shape lives in
``test_migrations``.
"""

from __future__ import annotations

import pytest

from app.config import settings
from app.core.exceptions import InvalidOperationError
from app.core.ids import new_uuid7
from app.models.episode import Episode
from app.models.face_identity_match import FaceIdentityMatch
from app.models.face_track import FaceTrack
from app.models.person_match import PersonMatch
from app.models.source import Source
from app.models.speaker_turn import SpeakerTurn
from app.models.voiceprint import Voiceprint
from app.repositories.episode import SourceRepository
from app.repositories.person import FaceprintRepository
from app.repositories.track import (
    FaceIdentityMatchRepository,
    FaceTrackRepository,
    PersonMatchRepository,
)
from app.services.episodes import EpisodeService
from app.services.face_clusters import (
    FaceClusterTrack,
    cannot_link,
    compute_face_clusters,
    pair_scores,
    unit_vector,
)
from app.services.labels import _clearance_rows, _faces_labels
from app.services.matches import MatchService
from app.services.people import PersonService
from app.services.seasons import SeasonService
from app.services.shows import ShowService
from tests.fakes import FakeObjectStore


def _emb(*pairs: tuple[int, float]) -> tuple[float, ...]:
    vector = [0.0] * 512
    for index, value in pairs:
        vector[index] = value
    return tuple(vector)


def _track(
    *,
    source_key: str = "wide",
    start_s: float = 0.0,
    end_s: float = 10.0,
    embedding: tuple[float, ...] | None = None,
    timestamps: frozenset[float] = frozenset({0.0, 2.0}),
    operator_cluster: str | None = None,
    quality: float = 0.9,
) -> FaceClusterTrack:
    return FaceClusterTrack(
        id=new_uuid7(),
        source_id=new_uuid7(),
        source_key=source_key,
        start_s=start_s,
        end_s=end_s,
        cx=0.5,
        cy=0.5,
        quality=quality,
        embedding=embedding,
        timestamps=timestamps,
        operator_cluster=operator_cluster,
    )


def _groups(result) -> list[set]:  # type: ignore[no-untyped-def]
    return [{track.id for track in group} for group in result.groups]


# --------------------------------------------------------------------- pure


def test_identical_embeddings_merge_across_sources() -> None:
    wide = _track(embedding=_emb((0, 1.0)))
    close = _track(
        source_key="close", embedding=_emb((0, 1.0), (1, 0.05)), timestamps=frozenset({5.0})
    )
    result = compute_face_clusters([wide, close], t_avg=0.8, t_min=0.65, margin=0.06)
    assert _groups(result) == [{wide.id, close.id}]


def test_same_source_shared_frame_never_merges_even_when_identical() -> None:
    first = _track(embedding=_emb((0, 1.0)))
    second = _track(embedding=_emb((0, 1.0)), start_s=1.0, end_s=11.0)
    second = FaceClusterTrack(
        id=second.id,
        source_id=first.source_id,
        source_key=second.source_key,
        start_s=second.start_s,
        end_s=second.end_s,
        cx=second.cx,
        cy=second.cy,
        quality=second.quality,
        embedding=second.embedding,
        timestamps=second.timestamps,
        operator_cluster=second.operator_cluster,
    )
    result = compute_face_clusters([first, second], t_avg=0.8, t_min=0.65, margin=0.06)
    assert len(result.groups) == 2


def test_margin_rule_blocks_an_ambiguous_best_pair() -> None:
    # a sits between two different people (b at 0.86, c at 0.85) that are not
    # similar to each other: picking either is a coin flip, so nothing merges.
    import math

    def vec(angle: float) -> tuple[float, ...]:
        return _emb((0, math.cos(angle)), (1, math.sin(angle)))

    a = _track(source_key="a", embedding=vec(0.0))
    b = _track(source_key="b", embedding=vec(0.54))
    c = _track(source_key="c", embedding=vec(-0.55))
    blocked = compute_face_clusters([a, b, c], t_avg=0.8, t_min=0.65, margin=0.06)
    assert len(blocked.groups) == 3
    allowed = compute_face_clusters([a, b, c], t_avg=0.8, t_min=0.65, margin=0.0)
    # a-b clear the bar; c then misses the average bar against the merged pair.
    assert sorted(len(group) for group in allowed.groups) == [1, 2]


def test_three_cameras_of_one_person_merge_despite_tighter_pairs() -> None:
    """A sibling merge (same person, another camera) is not an alternative."""

    import math

    def vec(angle: float) -> tuple[float, ...]:
        return _emb((0, math.cos(angle)), (1, math.sin(angle)))

    # Three tracks of one face across three cameras, all within 0.01 of each
    # other, plus a fourth track of somebody else.
    one = _track(source_key="cam-a", embedding=vec(0.0))
    two = _track(source_key="cam-b", embedding=vec(0.1))
    three = _track(source_key="cam-c", embedding=vec(-0.08))
    other = _track(source_key="cam-d", embedding=_emb((0, 0.0), (1, 1.0)))

    result = compute_face_clusters([one, two, three, other], t_avg=0.8, t_min=0.65, margin=0.06)

    groups = _groups(result)
    assert {one.id, two.id, three.id} in groups
    assert {other.id} in groups


def test_operator_chunklet_merges_and_label_separation_blocks() -> None:
    one = _track(source_key="a", embedding=_emb((0, 1.0)), operator_cluster="op-1")
    two = _track(
        source_key="b",
        embedding=_emb((1, 1.0)),
        operator_cluster="op-1",
        timestamps=frozenset({9.0}),
    )
    three = _track(
        source_key="c",
        embedding=_emb((0, 1.0)),
        operator_cluster="op-2",
        timestamps=frozenset({9.0}),
    )
    result = compute_face_clusters([one, two, three], t_avg=0.8, t_min=0.65, margin=0.06)
    assert {one.id, two.id} in _groups(result)
    assert {three.id} in _groups(result)


def test_operator_chunklet_conflict_is_surfaced_not_merged() -> None:
    first = _track(embedding=_emb((0, 1.0)), operator_cluster="op-1")
    second = _track(embedding=_emb((0, 1.0)), operator_cluster="op-1", start_s=1.0, end_s=11.0)
    second = FaceClusterTrack(
        id=second.id,
        source_id=first.source_id,
        source_key=second.source_key,
        start_s=second.start_s,
        end_s=second.end_s,
        cx=second.cx,
        cy=second.cy,
        quality=second.quality,
        embedding=second.embedding,
        timestamps=second.timestamps,
        operator_cluster=second.operator_cluster,
    )
    result = compute_face_clusters([first, second], t_avg=0.8, t_min=0.65, margin=0.06)
    # Canonical member order (same source, earlier start first) pins the pair.
    assert result.conflicts == ((first.id, second.id),)
    assert len(result.groups) == 2


def test_min_pair_guard_blocks_average_only_merge() -> None:
    # a-b identical, a-c identical, b-c orthogonal: averaging {a,b} with {c}
    # is ~0.7 but the min pair is 0.0, so the guard keeps them apart at
    # t_min=0.65 even though the average rule ordering would try.
    a = _track(source_key="a", embedding=_emb((0, 1.0)))
    b = _track(source_key="b", embedding=_emb((0, 1.0)))
    c = _track(source_key="c", embedding=_emb((1, 1.0)))
    result = compute_face_clusters([a, b, c], t_avg=0.5, t_min=0.65, margin=0.0)
    assert {a.id, b.id} in _groups(result)
    assert {c.id} in _groups(result)


def test_compute_face_clusters_empty_single_and_unscoreable() -> None:
    empty = compute_face_clusters([], t_avg=0.8, t_min=0.65, margin=0.06)
    assert empty.groups == ()
    assert empty.conflicts == ()
    solo = _track(embedding=_emb((0, 1.0)))
    assert _groups(compute_face_clusters([solo], t_avg=0.8, t_min=0.65, margin=0.06)) == [{solo.id}]
    # No embedding, a zero embedding, or mismatched widths are unscoreable:
    # none of them may auto-merge even across different sources.
    plain = _track(source_key="a", embedding=None)
    plain_pair = _track(source_key="b", embedding=None)
    zero = _track(source_key="c", embedding=(0.0,) * 512)
    narrow = _track(source_key="d", embedding=(1.0, 0.0))
    wide = _track(source_key="e", embedding=_emb((0, 1.0)))
    result = compute_face_clusters(
        [plain, plain_pair, zero, narrow, wide], t_avg=0.8, t_min=0.65, margin=0.06
    )
    assert len(result.groups) == 5
    assert all(len(group) == 1 for group in result.groups)


def test_cannot_link_rules_and_legacy_hull_fallback() -> None:
    from dataclasses import replace

    emb = _emb((0, 1.0))
    shared_a = _track(embedding=emb)
    shared_b = replace(_track(embedding=emb), source_id=shared_a.source_id)
    assert cannot_link(shared_a, shared_b) is True
    # Different sources never cannot-link, even at a shared timestamp.
    assert cannot_link(shared_a, _track(embedding=emb)) is False
    disjoint_ts = replace(shared_b, timestamps=frozenset({9.0}))
    assert cannot_link(shared_a, disjoint_ts) is False
    # Legacy rows without timestamps fall back to hull overlap, endpoints
    # inclusive: touching hulls still cannot link.
    legacy_a = replace(shared_a, timestamps=frozenset(), start_s=0.0, end_s=10.0)
    legacy_overlap = replace(shared_b, timestamps=frozenset(), start_s=5.0, end_s=15.0)
    legacy_touching = replace(shared_b, timestamps=frozenset(), start_s=10.0, end_s=20.0)
    legacy_disjoint = replace(shared_b, timestamps=frozenset(), start_s=20.0, end_s=30.0)
    assert cannot_link(legacy_a, legacy_overlap) is True
    assert cannot_link(legacy_a, legacy_touching) is True
    assert cannot_link(legacy_a, legacy_disjoint) is False
    # The same fallback gates merging: overlapping legacy hulls stay apart,
    # disjoint ones merge on identical embeddings.
    blocked = compute_face_clusters([legacy_a, legacy_overlap], t_avg=0.8, t_min=0.65, margin=0.06)
    assert len(blocked.groups) == 2
    merged = compute_face_clusters([legacy_a, legacy_disjoint], t_avg=0.8, t_min=0.65, margin=0.06)
    assert _groups(merged) == [{legacy_a.id, legacy_disjoint.id}]


def test_pair_scores_and_unit_vector_edges() -> None:
    assert unit_vector(None) is None
    assert unit_vector(()) is None
    assert unit_vector((0.0, 0.0)) is None
    assert unit_vector((float("nan"), 1.0)) is None
    assert unit_vector((float("inf"), 1.0)) is None
    assert unit_vector((3.0, 4.0)) == pytest.approx((0.6, 0.8))
    x_axis = _track(embedding=_emb((0, 1.0)))
    y_axis = _track(source_key="other", embedding=_emb((1, 1.0)))
    assert pair_scores([], [x_axis]) is None
    assert pair_scores([_track(embedding=None)], [x_axis]) is None
    assert pair_scores([x_axis], [_track(embedding=(1.0, 0.0))]) is None
    assert pair_scores([x_axis], [x_axis]) == pytest.approx((1.0, 1.0))
    # Average and minimum over every cross pair, hand computed: 1.0 and 0.0.
    assert pair_scores([x_axis], [x_axis, y_axis]) == pytest.approx((0.5, 0.0))


def test_compute_face_clusters_is_order_independent() -> None:
    tracks = [
        _track(source_key="cam-a", embedding=_emb((0, 1.0))),
        _track(source_key="cam-b", embedding=_emb((0, 1.0), (1, 0.05))),
        _track(source_key="cam-c", embedding=_emb((1, 1.0))),
    ]
    forward = compute_face_clusters(tracks, t_avg=0.8, t_min=0.65, margin=0.06)
    reversed_result = compute_face_clusters(
        list(reversed(tracks)), t_avg=0.8, t_min=0.65, margin=0.06
    )
    assert {frozenset(group) for group in _groups(forward)} == {
        frozenset(group) for group in _groups(reversed_result)
    }
    assert {tracks[0].id, tracks[1].id} in _groups(forward)
    assert {tracks[2].id} in _groups(forward)


# ------------------------------------------------------------------ service


async def _world(uow):  # type: ignore[no-untyped-def]
    show = await ShowService(uow).create(f"Face Show {new_uuid7().hex[:8]}")
    season, _count = await SeasonService(uow).create(show.id, "Season 1")
    episode = await EpisodeService(uow).create(show.id, "Face Episode", season_id=season.id)
    sources = {}
    for kind, key in (("angle", "wide"), ("angle", "close"), ("mic", "moran")):
        sources[key] = await uow.repo(SourceRepository).add(
            Source(episode_id=episode.id, kind=kind, key=key, path=f"{key}/file")
        )
    person = await PersonService(uow).create(show.id, "Moran")
    return show, episode, sources, person


def _face_track(episode_id, source_id, cluster, embedding, ts=(0.0, 2.0), quality=0.9):  # type: ignore[no-untyped-def]
    return FaceTrack(
        episode_id=episode_id,
        source_id=source_id,
        start_s=0.0,
        end_s=10.0,
        cx=0.5,
        cy=0.5,
        w=0.1,
        h=0.1,
        cluster=cluster,
        quality=quality,
        embedding=list(embedding),
        embedding_model="sface",
        embedding_dim=128,
        detections=[{"ts": value} for value in ts],
    )


async def _seed_faces(uow, episode, sources):  # type: ignore[no-untyped-def]
    wide_a = _face_track(episode.id, sources["wide"].id, "wide:c1", _emb((0, 1.0), (1, 0.02)))
    close_a = _face_track(
        episode.id,
        sources["close"].id,
        "close:c1",
        _emb((0, 1.0), (1, 0.06)),
        ts=(5.0,),
        quality=0.8,
    )
    wide_b = _face_track(episode.id, sources["wide"].id, "wide:c2", _emb((1, 1.0)), quality=0.85)
    async with uow.transaction():
        for track in (wide_a, close_a, wide_b):
            uow.session.add(track)
        await uow.session.flush()
    return wide_a, close_a, wide_b


async def test_face_clusters_group_assign_and_clear_separately(uow) -> None:  # type: ignore[no-untyped-def]
    _show, episode, sources, person = await _world(uow)
    wide_a, close_a, wide_b = await _seed_faces(uow, episode, sources)
    service = MatchService(uow, store=FakeObjectStore())

    overview = await service.face_clusters(episode.id)
    grouped = [set(cluster.track_ids) for cluster in overview.clusters]
    assert {wide_a.id, close_a.id} in grouped
    assert {wide_b.id} in grouped
    key = next(
        cluster.key
        for cluster in overview.clusters
        if set(cluster.track_ids) == {wide_a.id, close_a.id}
    )

    # Voice side: confirmed mic match with NO face track on the row.
    async with uow.transaction():
        uow.session.add(
            SpeakerTurn(episode_id=episode.id, cluster="mic:moran", start_s=0.0, end_s=10.0)
        )
        uow.session.add(
            Voiceprint(
                person_id=person.id,
                model=settings.voice_backend,
                embedding=[0.01] * 192,
                quality=0.9,
                episode_id=episode.id,
            )
        )
        await uow.session.flush()
    await service.upsert(episode.id, "mic:moran", person_id=person.id, confirmed=True)
    row = (await service.overview(episode.id))[0]
    assert row.mic_key == "moran"
    assert row.face is False
    with pytest.raises(Exception, match="no face"):
        await service.require_cleared(episode.id)

    assigned = await service.assign_face_cluster(
        episode.id, key, person_id=person.id, confirmed=True
    )
    assert assigned.person_id == person.id
    assert assigned.confirmed is True
    assert assigned.person_name == "Moran"

    rows = await uow.repo(FaceIdentityMatchRepository).list_for_episode(episode.id)
    assert {row.face_track_id for row in rows} == {wide_a.id, close_a.id}
    assert all(row.person_id == person.id and row.confirmed for row in rows)
    if settings.face_embed_backend:
        prints = await uow.repo(FaceprintRepository).list_for_person(person.id)
        assert len(prints) >= 1

    row = (await service.overview(episode.id))[0]
    assert row.face is True
    await service.require_cleared(episode.id)


async def test_face_cluster_merge_split_and_exclude(uow) -> None:  # type: ignore[no-untyped-def]
    _show, episode, sources, person = await _world(uow)
    wide_a, close_a, wide_b = await _seed_faces(uow, episode, sources)
    service = MatchService(uow, store=FakeObjectStore())
    # Cache plain ids up front: the refused merge below rolls its transaction
    # back, which expires every ORM instance in the session (the same reason
    # test_services caches ids before expected-failure calls).
    episode_id = episode.id
    wide_a_id, close_a_id, wide_b_id = wide_a.id, close_a.id, wide_b.id

    overview = await service.face_clusters(episode_id)
    key_ab = next(
        cluster.key
        for cluster in overview.clusters
        if set(cluster.track_ids) == {wide_a_id, close_a_id}
    )
    key_b = next(
        cluster.key for cluster in overview.clusters if set(cluster.track_ids) == {wide_b_id}
    )

    # wide_b is co-visible with wide_a in the wide angle: cannot merge.
    with pytest.raises(InvalidOperationError, match="share a frame"):
        await service.merge_face_clusters(episode_id, key_b, key_ab)

    # Split close_a out; the split must survive re-clustering.
    split = await service.split_face_cluster(episode_id, key_ab, [close_a_id])
    assert set(split.track_ids) == {close_a_id}
    overview = await service.face_clusters(episode_id)
    grouped = [set(cluster.track_ids) for cluster in overview.clusters]
    assert {close_a_id} in grouped
    assert {wide_a_id} in grouped

    # Operator merge across sources is allowed even below the cosine bar.
    key_close = next(
        cluster.key for cluster in overview.clusters if set(cluster.track_ids) == {close_a_id}
    )
    key_wide = next(
        cluster.key for cluster in overview.clusters if set(cluster.track_ids) == {wide_a_id}
    )
    merged = await service.merge_face_clusters(episode_id, key_close, key_wide)
    assert {wide_a_id, close_a_id} <= set(merged.track_ids)

    # Exclude a phantom track: it leaves the clusters entirely.
    after = await service.set_face_track_excluded(episode_id, wide_b_id, True)
    assert wide_b_id in after.excluded_track_ids
    assert all(wide_b_id not in cluster.track_ids for cluster in after.clusters)
    row = await uow.repo(FaceTrackRepository).require(wide_b_id)
    assert row.excluded is True


async def test_face_cluster_assign_requires_same_show_person(uow) -> None:  # type: ignore[no-untyped-def]
    _show, episode, sources, _person = await _world(uow)
    await _seed_faces(uow, episode, sources)
    other_show = await ShowService(uow).create(f"Other {new_uuid7().hex[:8]}")
    outsider = await PersonService(uow).create(other_show.id, "Outsider")
    service = MatchService(uow, store=FakeObjectStore())
    # Cache plain ids: the refused assign rolls back and expires ORM rows.
    episode_id = episode.id
    outsider_id = outsider.id
    key = (await service.face_clusters(episode_id)).clusters[0].key
    with pytest.raises(InvalidOperationError, match="different show"):
        await service.assign_face_cluster(episode_id, key, person_id=outsider_id, confirmed=True)
    with pytest.raises(InvalidOperationError, match="must name a person"):
        await service.assign_face_cluster(episode_id, key, confirmed=True)


async def test_excluded_legacy_face_track_no_longer_clears(uow) -> None:  # type: ignore[no-untyped-def]
    # Regression: a phantom track the operator excluded must not satisfy
    # clearance through the legacy face_track_id on a confirmed voice match.
    _show, episode, sources, person = await _world(uow)
    wide_a, _close_a, _wide_b = await _seed_faces(uow, episode, sources)
    service = MatchService(uow, store=FakeObjectStore())
    episode_id = episode.id
    person_id = person.id
    wide_a_id = wide_a.id

    async with uow.transaction():
        uow.session.add(
            SpeakerTurn(episode_id=episode_id, cluster="mic:moran", start_s=0.0, end_s=10.0)
        )
        uow.session.add(
            Voiceprint(
                person_id=person_id,
                model=settings.voice_backend,
                embedding=[0.01] * 192,
                quality=0.9,
                episode_id=episode_id,
            )
        )
        await uow.session.flush()
    await service.upsert(
        episode_id,
        "mic:moran",
        person_id=person_id,
        face_track_id=wide_a_id,
        confirmed=True,
    )
    row = (await service.overview(episode_id))[0]
    assert row.face is True
    await service.require_cleared(episode_id)

    await service.set_face_track_excluded(episode_id, wide_a_id, True)

    row = (await service.overview(episode_id))[0]
    assert row.face is False
    with pytest.raises(Exception, match="no face"):
        await service.require_cleared(episode_id)

    # The export omits the phantom from face labels and clearance rows.
    matches = await uow.repo(PersonMatchRepository).list_for_episode(episode_id)
    tracks = await uow.repo(FaceTrackRepository).list_for_episode(episode_id)
    assignments = await uow.repo(FaceIdentityMatchRepository).list_for_episode(episode_id)
    source_rows = await uow.repo(SourceRepository).list_for_episode(episode_id)
    assert _faces_labels(matches, tracks, source_rows, assignments) == []
    clearance = _clearance_rows(matches, {person_id}, tracks, assignments)
    assert clearance[0].face_track_id is None


# ------------------------------------------------------------------- labels


def test_faces_labels_include_separately_attached_face_cluster() -> None:
    episode_id = new_uuid7()
    person_id = new_uuid7()
    source = Source(id=new_uuid7(), episode_id=episode_id, kind="angle", key="wide", path="w")
    track = FaceTrack(
        id=new_uuid7(),
        episode_id=episode_id,
        source_id=source.id,
        start_s=0.0,
        end_s=5.0,
        cx=0.5,
        cy=0.5,
        w=0.1,
        h=0.1,
        cluster="wide:c1",
        quality=0.9,
    )
    match = PersonMatch(
        id=new_uuid7(),
        episode_id=episode_id,
        cluster="mic:moran",
        person_id=person_id,
        confirmed=True,
        method="human",
        score=1.0,
        margin=1.0,
    )
    assignment = FaceIdentityMatch(
        id=new_uuid7(),
        episode_id=episode_id,
        face_track_id=track.id,
        person_id=person_id,
        confirmed=True,
    )
    labels = _faces_labels([match], [track], [source], [assignment])
    assert [(row.person_id, row.track_id) for row in labels] == [(str(person_id), str(track.id))]
    rows = _clearance_rows([match], set(), [track], [assignment])
    assert rows[0].face_track_id == str(track.id)


async def test_overview_mic_key_only_for_dedicated_mic_clusters(uow) -> None:  # type: ignore[no-untyped-def]
    _show, episode, _sources, _person = await _world(uow)
    async with uow.transaction():
        uow.session.add_all(
            [
                SpeakerTurn(episode_id=episode.id, cluster="SPEAKER_00", start_s=0.0, end_s=1.0),
                SpeakerTurn(episode_id=episode.id, cluster="mic:yotam", start_s=0.0, end_s=1.0),
            ]
        )
        await uow.session.flush()
    rows = {
        row.cluster: row
        for row in await MatchService(uow, store=FakeObjectStore()).overview(episode.id)
    }
    assert rows["SPEAKER_00"].mic_key is None
    assert rows["mic:yotam"].mic_key == "yotam"
    assert isinstance(episode, Episode)
