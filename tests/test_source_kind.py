"""Operator override of the ingest mic/program-mix classification."""

from __future__ import annotations

from uuid import UUID, uuid4

import pytest
from httpx import AsyncClient

from app.core.exceptions import InvalidOperationError, NotFoundError
from app.core.ids import new_uuid7
from app.models.episode import Episode
from app.models.job import Job
from app.models.show import Show
from app.models.source import Source
from app.repositories.episode import SourceRepository
from app.repositories.job import JobRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.episodes import EpisodeService
from tests.factories import EpisodeFactory, ShowFactory, SourceFactory

WORKSPACE = "shows/test/show-episode"


def _source(episode: Episode, kind: str, key: str) -> Source:
    path = (
        "analysis/audio/program-mix.wav"
        if key == "program-mix"
        else "angles/multi.mov"
    )
    return SourceFactory.build(
        episode_id=episode.id,
        kind=kind,
        key=key,
        path=path,
        stream_index=1 if kind == "mic" else None,
    )


async def _seed(uow: UnitOfWork, kinds: list[tuple[str, str]]) -> Episode:
    show = await uow.repository(Show).add(ShowFactory.build())
    episode = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace=WORKSPACE)
    )
    for kind, key in kinds:
        await uow.repo(SourceRepository).add(_source(episode, kind, key))
    await uow.commit()
    uow.session.expunge(show)
    uow.session.expunge(episode)
    return episode


async def _by_key(uow: UnitOfWork, episode_id: UUID) -> dict[str, Source]:
    rows = await uow.repo(SourceRepository).list_for_episode(episode_id)
    return {row.key: row for row in rows}


async def test_mic_and_mix_flip_both_ways(uow: UnitOfWork) -> None:
    episode = await _seed(uow, [("angle", "cam"), ("mic", "illor"), ("mic", "shani")])
    service = EpisodeService(uow)
    illor = (await _by_key(uow, episode.id))["illor"]

    promoted = await service.set_source_kind(episode.id, illor.id, "mixed")
    assert promoted.kind == "mixed"

    demoted = await service.set_source_kind(episode.id, illor.id, "mic")
    assert demoted.kind == "mic"


async def test_a_second_real_mix_is_refused(uow: UnitOfWork) -> None:
    episode = await _seed(uow, [("mixed", "program"), ("mic", "illor")])
    service = EpisodeService(uow)
    illor = (await _by_key(uow, episode.id))["illor"]

    with pytest.raises(InvalidOperationError, match="already the program mix"):
        await service.set_source_kind(episode.id, illor.id, "mixed")


async def test_promoting_a_mic_replaces_the_synthesized_mix(uow: UnitOfWork) -> None:
    episode = await _seed(
        uow, [("mic", "illor"), ("mic", "shani"), ("mixed", "program-mix")]
    )
    service = EpisodeService(uow)
    illor = (await _by_key(uow, episode.id))["illor"]

    promoted = await service.set_source_kind(episode.id, illor.id, "mixed")

    assert promoted.kind == "mixed"
    kinds = {key: row.kind for key, row in (await _by_key(uow, episode.id)).items()}
    assert kinds == {"illor": "mixed", "shani": "mic"}


async def test_the_synthesized_mix_itself_cannot_be_reclassified(
    uow: UnitOfWork,
) -> None:
    episode = await _seed(uow, [("mic", "illor"), ("mic", "shani"), ("mixed", "program-mix")])
    service = EpisodeService(uow)
    synth = (await _by_key(uow, episode.id))["program-mix"]

    with pytest.raises(InvalidOperationError, match="synthesized program mix"):
        await service.set_source_kind(episode.id, synth.id, "mic")


async def test_angles_and_last_audio_source_are_refused(uow: UnitOfWork) -> None:
    episode = await _seed(uow, [("angle", "cam"), ("mixed", "program")])
    service = EpisodeService(uow)
    rows = await _by_key(uow, episode.id)

    with pytest.raises(InvalidOperationError, match="cannot be reclassified"):
        await service.set_source_kind(episode.id, rows["cam"].id, "mic")
    with pytest.raises(InvalidOperationError, match="no audio source"):
        await service.set_source_kind(episode.id, rows["program"].id, "mic")


async def test_unknown_source_and_same_kind(uow: UnitOfWork) -> None:
    episode = await _seed(uow, [("mic", "illor")])
    service = EpisodeService(uow)
    illor = (await _by_key(uow, episode.id))["illor"]

    with pytest.raises(NotFoundError):
        await service.set_source_kind(episode.id, new_uuid7(), "mixed")

    unchanged = await service.set_source_kind(episode.id, illor.id, "mic")
    assert unchanged.kind == "mic"


async def test_active_job_blocks_reclassification(uow: UnitOfWork) -> None:
    episode = await _seed(uow, [("mic", "illor"), ("mic", "shani")])
    async with uow.transaction():
        await uow.repo(JobRepository).add(
            Job(
                episode_id=episode.id,
                kind="transcribe",
                status="queued",
                input_hash=uuid4().hex,
                params={},
            )
        )
    service = EpisodeService(uow)
    illor = (await _by_key(uow, episode.id))["illor"]

    with pytest.raises(InvalidOperationError, match="queued or running jobs"):
        await service.set_source_kind(episode.id, illor.id, "mixed")


async def test_kind_endpoint(client: AsyncClient, uow: UnitOfWork) -> None:
    episode = await _seed(uow, [("mic", "illor"), ("mic", "shani")])
    illor = (await _by_key(uow, episode.id))["illor"]
    url = f"/api/episodes/{episode.id}/sources/{illor.id}/kind"

    promoted = await client.patch(url, json={"kind": "mixed"})
    assert promoted.status_code == 200, promoted.text
    assert promoted.json()["kind"] == "mixed"
    assert promoted.json()["key"] == "illor"

    invalid = await client.patch(url, json={"kind": "angle"})
    assert invalid.status_code == 422

    unknown = await client.patch(
        f"/api/episodes/{episode.id}/sources/{new_uuid7()}/kind",
        json={"kind": "mic"},
    )
    assert unknown.status_code == 404
    assert unknown.json()["code"] == "NotFoundError"
