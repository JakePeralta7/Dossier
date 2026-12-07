"""Repository behaviour against Postgres: CRUD, eager loads, vectors, HNSW."""

from __future__ import annotations

import pytest
from sqlalchemy.exc import IntegrityError, InvalidRequestError

from app.core.exceptions import NotFoundError
from app.core.ids import new_uuid7
from app.models.episode import Episode
from app.models.face_track import FaceTrack
from app.models.person import Person
from app.models.show import Show
from app.models.source import Source
from app.models.voiceprint import Voiceprint
from app.repositories.episode import EpisodeRepository, SourceRepository
from app.repositories.person import PersonRepository
from app.repositories.show import ShowRepository
from app.repositories.track import FaceTrackRepository
from tests.factories import EpisodeFactory, PersonFactory, ShowFactory, SourceFactory


def _vector(index: int, dimension: int = 512) -> list[float]:
    vector = [0.0] * dimension
    vector[index] = 1.0
    return vector


async def test_generic_crud(uow) -> None:  # type: ignore[no-untyped-def]
    shows = uow.repository(Show)
    show = await shows.add(ShowFactory.build())

    assert show.id is not None
    assert await shows.exists(show.id)
    assert await shows.require(show.id) is show
    assert await shows.get(show.id) is show
    assert await shows.find_by(name=show.name) is show
    assert await shows.count() == 1
    assert [item.id for item in await shows.list()] == [show.id]


async def test_require_missing_raises(uow) -> None:  # type: ignore[no-untyped-def]
    missing = new_uuid7()
    with pytest.raises(NotFoundError):
        await uow.repository(Show).require(missing)


async def test_eager_load_with_people_and_prints(uow) -> None:  # type: ignore[no-untyped-def]
    show = await uow.repository(Show).add(ShowFactory.build())
    person = await uow.repository(Person).add(
        PersonFactory.build(show_id=show.id, name="Dana")
    )
    await uow.repository(Voiceprint).add(
        Voiceprint(
            person_id=person.id,
            model="eres2net",
            embedding=[1.0] * 192,
            quality=0.9,
        )
    )

    loaded = await uow.repo(ShowRepository).with_people(show.id)
    assert loaded is not None
    assert [p.id for p in loaded.people] == [person.id]

    detailed = await uow.repo(PersonRepository).with_prints(person.id)
    assert detailed is not None
    assert [v.id for v in detailed.voiceprints]
    assert detailed.seats == []
    assert detailed.mics == []


async def test_unloaded_relationship_raises(uow) -> None:  # type: ignore[no-untyped-def]
    show = await uow.repository(Show).add(ShowFactory.build())
    await uow.repository(Person).add(PersonFactory.build(show_id=show.id))

    with pytest.raises(InvalidRequestError):
        _ = show.people


async def test_episode_with_sources(uow) -> None:  # type: ignore[no-untyped-def]
    show = await uow.repository(Show).add(ShowFactory.build())
    episode = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id)
    )
    source = await uow.repository(Source).add(
        SourceFactory.build(episode_id=episode.id, kind="angle", key="cam-a")
    )
    await uow.repository(Source).add(
        SourceFactory.build(episode_id=episode.id, kind="mic", key="mic-1")
    )

    loaded = await uow.repo(EpisodeRepository).with_sources(episode.id)
    assert loaded is not None
    assert {s.id for s in loaded.sources} >= {source.id}

    sources = await uow.repo(SourceRepository).list_for_episode(episode.id)
    assert [s.kind for s in sources] == ["angle", "mic"]
    assert await uow.repo(EpisodeRepository).count_for_show(show.id) == 1
    assert await uow.repo(EpisodeRepository).list_for_show(show.id)


async def test_vector_round_trip(uow) -> None:  # type: ignore[no-untyped-def]
    show = await uow.repository(Show).add(ShowFactory.build())
    person = await uow.repository(Person).add(
        PersonFactory.build(show_id=show.id)
    )
    vector = _vector(3, 192)
    voiceprint = await uow.repository(Voiceprint).add(
        Voiceprint(person_id=person.id, model="eres2net", embedding=vector, quality=0.5)
    )

    loaded = await uow.repository(Voiceprint).require(voiceprint.id)
    assert len(loaded.embedding) == 192
    assert float(list(loaded.embedding)[3]) == pytest.approx(1.0)


async def test_filtered_hnsw_nearest(uow) -> None:  # type: ignore[no-untyped-def]
    show = await uow.repository(Show).add(ShowFactory.build())
    episode = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id)
    )
    other = await uow.repository(Episode).add(EpisodeFactory.build(show_id=show.id))
    source = await uow.repository(Source).add(
        SourceFactory.build(episode_id=episode.id)
    )
    other_source = await uow.repository(Source).add(
        SourceFactory.build(episode_id=other.id)
    )

    tracks = []
    for index in range(3):
        tracks.append(
            await uow.repository(FaceTrack).add(
                FaceTrack(
                    episode_id=episode.id,
                    source_id=source.id,
                    start_s=float(index),
                    end_s=float(index) + 1.0,
                    cx=0.5,
                    cy=0.5,
                    w=0.1,
                    h=0.1,
                    quality=0.8,
                    embedding=_vector(index),
                )
            )
        )
    await uow.repository(FaceTrack).add(
        FaceTrack(
            episode_id=other.id,
            source_id=other_source.id,
            start_s=0.0,
            end_s=1.0,
            cx=0.5,
            cy=0.5,
            w=0.1,
            h=0.1,
            embedding=_vector(0),
        )
    )

    nearest = await uow.repo(FaceTrackRepository).nearest(
        episode.id, _vector(0), limit=3
    )
    assert [track.id for track in nearest] == [tracks[0].id, tracks[1].id, tracks[2].id]
    assert all(track.episode_id == episode.id for track in nearest)


async def test_partial_unique_source_hash(uow) -> None:  # type: ignore[no-untyped-def]
    show = await uow.repository(Show).add(ShowFactory.build())
    # Null hashes are exempt from the partial unique index.
    await uow.repository(Episode).add(EpisodeFactory.build(show_id=show.id))
    await uow.repository(Episode).add(EpisodeFactory.build(show_id=show.id))

    await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, source_hash="abc")
    )
    with pytest.raises(IntegrityError):
        await uow.repository(Episode).add(
            EpisodeFactory.build(show_id=show.id, source_hash="abc")
        )
