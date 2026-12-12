"""Multi-track recordings: the mix is recognised by content, not titles."""

from __future__ import annotations

import io
import shutil
from pathlib import Path

import numpy as np
import pytest

import app.media.bundle as bundle_module
from app.media.audio import decode_audio, extract_audio_stream, extract_audio_streams
from app.media.bundle import (
    KIND_ANGLE,
    KIND_MIC,
    KIND_MIXED,
    ROLE_PROGRAM,
    discover,
)
from app.media.probe import ProbeResult, VideoInfo, probe
from app.media.storage import UploadItem
from app.services.ingest import IngestService
from app.services.seasons import SeasonService
from app.services.shows import ShowService
from tests.fakes import FakeObjectStore
from tests.media_fixtures import (
    make_multitrack_video,
    make_sum_mix_multitrack_video,
    make_video,
)


def _service(uow, tmp_path: Path) -> IngestService:  # type: ignore[no-untyped-def]
    service = IngestService(
        uow,
        datasets_dir=tmp_path / "datasets",
        upload_dir=tmp_path / "uploads",
        store=FakeObjectStore(),
    )
    service.fake_store = service._store  # type: ignore[attr-defined]
    return service


def _upload_items(source: Path) -> list[UploadItem]:
    return [
        UploadItem(
            filename=f"bundle/{path.relative_to(source).as_posix()}",
            stream=io.BytesIO(path.read_bytes()),
        )
        for path in sorted(source.rglob("*"))
        if path.is_file()
    ]


def _video_result(
    path: Path,
    *,
    index: int,
    disposition: frozenset[str] = frozenset(),
) -> ProbeResult:
    return ProbeResult(
        path=path,
        format_name="mp4",
        duration_s=1.0,
        size_bytes=path.stat().st_size,
        video=VideoInfo(
            index=index,
            codec="h264",
            width=160,
            height=120,
            fps=10.0,
            disposition=disposition,
        ),
        audio=None,
    )


def test_discover_named_tracks_without_a_mix_are_all_mics(tmp_path: Path) -> None:
    folder = tmp_path / "E10"
    make_multitrack_video(folder / "all.mp4", speakers=("Illor", "Vered", "Shani"))

    bundle = discover(folder)

    angles = [source for source in bundle.sources if source.kind == KIND_ANGLE]
    mics = [source for source in bundle.sources if source.kind == KIND_MIC]
    assert len(angles) == 1
    assert angles[0].role == ROLE_PROGRAM
    # No stream reconstructs the others (this 1s fixture is also below the
    # classifier's minimum), so the default disposition and the titles are not
    # evidence of a mix: every named track stays a microphone, Illor included.
    assert [source.key for source in mics] == ["illor", "vered", "shani"]
    assert [source.stream_index for source in mics] == [1, 2, 3]
    assert bundle.mixed == ()
    assert any("not enough audio to compare the streams" in w for w in bundle.warnings)
    assert {source.path for source in mics} == {angles[0].path}


def test_discover_mixed_program_and_mics(tmp_path: Path) -> None:
    folder = tmp_path / "E10"
    # The first audio stream is the exact sum of the two speaker tracks, so
    # the content classifier (not its "Program Mix" title) proves it is a mix.
    make_sum_mix_multitrack_video(folder / "all.mp4", speakers=("Illor", "Vered"))

    bundle = discover(folder)

    angles = bundle.angles
    mics = bundle.mics
    assert len(angles) == 1
    assert angles[0].role == ROLE_PROGRAM
    assert [source.key for source in mics] == ["illor", "vered"]
    assert [source.stream_index for source in mics] == [2, 3]
    # The program mix (stream 1) is the one mixed source, never a microphone.
    assert [source.key for source in bundle.mixed] == ["program-mix"]
    assert [source.stream_index for source in bundle.mixed] == [1]
    assert 1 not in {source.stream_index for source in mics}
    assert {source.path for source in mics} == {angles[0].path}
    assert any("reconstructs the others" in w for w in bundle.warnings)


def test_generic_track_title_falls_back_to_the_stream_index(tmp_path: Path) -> None:
    folder = tmp_path / "E10"
    make_multitrack_video(
        folder / "all.mp4", speakers=("Mix", "track 2", "Shani")
    )

    bundle = discover(folder)

    # Nothing reconstructs the others, so even the first ("Mix"-titled) stream
    # is a microphone; only the generic "track 2" title falls back to its index.
    assert [source.key for source in bundle.mics] == ["mix", "audio2", "shani"]
    assert [source.stream_index for source in bundle.mics] == [1, 2, 3]
    assert bundle.mixed == ()


@pytest.mark.parametrize(
    ("first_index", "second_index", "second_disposition"),
    [
        # Default disposition wins even at a higher stream index.
        (0, 5, frozenset({"default"})),
        # No default: the lowest video index wins.
        (3, 1, frozenset()),
    ],
)
def test_program_angle_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first_index: int,
    second_index: int,
    second_disposition: frozenset[str],
) -> None:
    root = tmp_path / "bundle"
    (root / "angles").mkdir(parents=True)
    first = root / "angles" / "a.mp4"
    second = root / "angles" / "b.mp4"
    first.write_bytes(b"a")
    second.write_bytes(b"b")
    results = {
        "a.mp4": _video_result(first, index=first_index),
        "b.mp4": _video_result(second, index=second_index, disposition=second_disposition),
    }
    monkeypatch.setattr(bundle_module, "probe", lambda path: results[path.name])

    bundle = discover(root)

    assert bundle.program is not None
    assert bundle.program.path == second.resolve()


def test_duplicate_angle_files_collapse_with_a_warning(tmp_path: Path) -> None:
    folder = tmp_path / "bundle"
    (folder / "angles").mkdir(parents=True)
    make_video(folder / "angles" / "cam0.mp4")
    shutil.copyfile(folder / "angles" / "cam0.mp4", folder / "angles" / "cam1.mp4")

    bundle = discover(folder)

    assert len(bundle.angles) == 1
    warnings = " ".join(bundle.warnings)
    assert "duplicate content ignored" in warnings
    assert "cam0.mp4" in warnings
    assert "cam1.mp4" in warnings


def test_extract_stream_to_local_cache(tmp_path: Path) -> None:
    video = make_multitrack_video(
        tmp_path / "all.mp4", speakers=("Illor", "Vered"), duration=1.0
    )
    cache = tmp_path / "analysis" / "audio" / "speaker.flac"
    other = tmp_path / "analysis" / "audio" / "other.flac"

    extract_audio_stream(video, cache, stream_index=1)
    extract_audio_streams(video, {2: other})

    assert cache.is_file()
    assert other.is_file()
    assert probe(cache).audio is not None
    samples = decode_audio(cache)
    assert samples.size > 0
    # Speakers in make_multitrack_video are 300/340/380 Hz tones: stream 1
    # (Illor, extracted above) dominates at ~300 Hz, stream 2 at ~340 Hz.
    def dominant_hz(values: np.ndarray) -> float:
        spectrum = np.abs(np.fft.rfft(values))
        frequencies = np.fft.rfftfreq(values.size, 1 / 16_000)
        return float(frequencies[int(np.argmax(spectrum))])

    assert dominant_hz(samples) == pytest.approx(300, abs=5)
    assert dominant_hz(decode_audio(video, stream_index=2)) == pytest.approx(340, abs=5)


async def test_ingest_persists_stream_indexes(uow, tmp_path) -> None:  # type: ignore[no-untyped-def]
    datasets = tmp_path / "datasets"
    source = datasets / "incoming" / "E10"
    make_multitrack_video(source / "all.mp4", speakers=("Illor", "Vered", "Moran"))
    show = await ShowService(uow).create("Multitrack Show")
    season, _count = await SeasonService(uow).create(show.id, "Season 7")

    service = _service(uow, tmp_path)
    episode, _dup = await service.create_from_upload(
        show.id, "S7E10", _upload_items(source), season_id=season.id
    )

    assert episode.status == "ready"
    mics = [item for item in episode.sources if item.kind == KIND_MIC]
    # No stream reconstructs the others, so all three tracks persist as mics,
    # the first (Illor) included; there is no mixed source to persist instead.
    assert [item.key for item in mics] == ["illor", "vered", "moran"]
    assert [item.stream_index for item in mics] == [1, 2, 3]
    assert [item for item in episode.sources if item.kind == KIND_MIXED] == []
    assert all(item.sha256 == "" for item in mics)
    assert len({item.path for item in mics}) == 1
    angle = next(item for item in episode.sources if item.kind == KIND_ANGLE)
    assert angle.sha256 == episode.source_hash

    manifest = datasets / episode.workspace / "episode.toml"
    text = manifest.read_text(encoding="utf-8")
    assert "stream = 1" in text
    assert "stream = 2" in text
    assert "stream = 3" in text
    # Folded in from datasets_workspaces: the manifest is also the store object.
    store = service.fake_store  # type: ignore[attr-defined]
    assert store.objects[f"datasets/{episode.workspace}/episode.toml"] == manifest.read_bytes()
