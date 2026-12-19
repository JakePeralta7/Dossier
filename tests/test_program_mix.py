"""Synthesized program mix: one shared audio source for ASR and the cut."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from app.models.episode import Episode
from app.models.show import Show
from app.models.source import Source
from app.repositories.episode import SourceRepository
from app.services.paths import audio_cache_file
from app.services.tracks import TrackService
from tests.factories import EpisodeFactory, ShowFactory
from tests.fakes import FakeObjectStore

WORKSPACE = "shows/test/show-episode"


def _mic(episode: Episode, index: int) -> Source:
    return Source(
        episode_id=episode.id,
        kind="mic",
        key=f"mic-{index}",
        path="angles/multi.mov",
        stream_index=index + 1,
    )


async def _seed(uow, *, mics: int) -> Episode:  # type: ignore[no-untyped-def]
    show = await uow.repository(Show).add(ShowFactory.build())
    episode = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace=WORKSPACE)
    )
    for index in range(mics):
        await uow.repo(SourceRepository).add(_mic(episode, index))
    await uow.commit()
    uow.session.expunge(show)
    uow.session.expunge(episode)
    return episode


def _install_fake_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fake the FLAC caches and the decode of each cached microphone."""

    import app.services.tracks as tracks_module

    async def fake_caches(self, root, sources, **_kwargs):  # noqa: ANN001, ANN202
        for source in sources:
            path = audio_cache_file(root, source.id)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"cached")

    def fake_decode(path, **_kwargs):  # noqa: ANN001, ANN202
        return np.full(16_000, 0.1, dtype=np.float32)

    from app.services.track_audio import TrackAudio

    monkeypatch.setattr(TrackAudio, "_ensure_audio_caches", fake_caches)
    monkeypatch.setattr(tracks_module, "decode_audio", fake_decode)


async def test_a_mix_is_synthesized_and_registered_once(  # type: ignore[no-untyped-def]
    uow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    episode = await _seed(uow, mics=2)
    store = FakeObjectStore()
    service = TrackService(uow, datasets_dir=tmp_path / "datasets", store=store)
    _install_fake_audio(monkeypatch)

    first = await service.ensure_program_mix(episode.id)

    assert first is not None
    assert (first.kind, first.key) == ("mixed", "program-mix")
    assert first.sample_rate == 16_000
    assert first.path == f"{WORKSPACE}/analysis/audio/program-mix.wav"
    assert first.sha256
    # The row records the workspace-relative path, but every reader (ASR, the
    # cut) fetches the datasets-prefixed key; a store key without the prefix
    # passes a fake-store assertion and fails against S3.
    assert set(store.objects) == {f"datasets/{first.path}"}

    published = tmp_path / "published.wav"
    published.write_bytes(store.objects[f"datasets/{first.path}"])
    with wave.open(str(published), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getframerate() == 16_000
        assert wav.getnframes() > 0

    assert await service.ensure_program_mix(episode.id) is None
    rows = await uow.repo(SourceRepository).list_for_episode(episode.id)
    assert len([row for row in rows if row.kind == "mixed"]) == 1


async def test_a_registered_mix_whose_object_vanished_is_rebuilt(  # type: ignore[no-untyped-def]
    uow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row whose object is gone must not strand ASR on unreadable audio."""

    episode = await _seed(uow, mics=2)
    store = FakeObjectStore()
    service = TrackService(uow, datasets_dir=tmp_path / "datasets", store=store)
    _install_fake_audio(monkeypatch)

    first = await service.ensure_program_mix(episode.id)
    assert first is not None
    store.objects.clear()

    rebuilt = await service.ensure_program_mix(episode.id)

    assert rebuilt is not None
    assert rebuilt.id != first.id
    assert f"datasets/{rebuilt.path}" in store.objects
    rows = await uow.repo(SourceRepository).list_for_episode(episode.id)
    assert len([row for row in rows if row.kind == "mixed"]) == 1


async def test_one_microphone_is_never_mixed(  # type: ignore[no-untyped-def]
    uow, tmp_path: Path
) -> None:
    episode = await _seed(uow, mics=1)
    service = TrackService(uow, datasets_dir=tmp_path / "datasets", store=FakeObjectStore())

    assert await service.ensure_program_mix(episode.id) is None
    rows = await uow.repo(SourceRepository).list_for_episode(episode.id)
    assert [row.kind for row in rows] == ["mic"]
