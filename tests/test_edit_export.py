"""Render, export and proxy tasks: command shapes, gates, publishing and cleanup.

The unit tests exercise the FilmCraft/ffmpeg mechanics with a fake runner and a
canned probe; the service tests add real Postgres rows (and a stored revision)
so the whole resolve -> run -> validate -> publish path runs without media.
Optional integration tests drive the real FilmCraft CLI and ffmpeg on a
synthetic clip and skip cleanly when a binary is absent.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import shutil
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pytest
from httpx import AsyncClient

from app.config import settings
from app.core.exceptions import (
    ConflictError,
    InvalidOperationError,
    NotFoundError,
)
from app.edit import proxy as proxy_module
from app.edit.export import (
    ExportError,
    export_params,
    read_sequence,
    run_export,
    validate_export,
)
from app.edit.render import default_times, requested_times
from app.edit.runner import FilmCraftResult, FilmCraftRunner
from app.edit.ticks import rate_fraction, seconds_to_ticks
from app.main import app
from app.media.probe import AudioInfo, MediaError, ProbeResult, VideoInfo, probe_async
from app.models.episode import Episode
from app.models.show import Show
from app.models.source import Source
from app.repositories.episode import SourceRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.edit_exports import EditExportService
from app.services.edit_projects import EditProjectService
from app.services.paths import (
    edit_dir,
    export_marker_key,
    proxy_marker_key,
    proxy_media_key,
    workspace_prefix_for,
)
from app.storage.base import ObjectHead
from tests.factories import EpisodeFactory, ShowFactory
from tests.fakes import FakeObjectStore
from tests.filmcraft_fakes import FakeRunner

WORKSPACE = "episodes/ep-one"
PREFIX = workspace_prefix_for(WORKSPACE)


# ------------------------------------------------------------------ fixtures


@pytest.fixture
def datasets_dir(tmp_path: Path) -> Path:
    return tmp_path / "datasets"


@pytest.fixture
def exports_dir(tmp_path: Path) -> Path:
    return tmp_path / "exports"


class ProbeStub:
    """A canned probe: one result repeats, several are consumed in order."""

    def __init__(self, *results: ProbeResult) -> None:
        self.results = list(results)
        self.calls: list[Path] = []

    async def __call__(self, path: Path | str) -> ProbeResult:
        self.calls.append(Path(path))
        if not self.results:
            raise MediaError("no canned probe result")
        if len(self.results) == 1:
            return self.results[0]
        return self.results.pop(0)


@pytest.fixture
def probe() -> ProbeStub:
    return ProbeStub()


@pytest.fixture
def runner() -> FakeRunner:
    return FakeRunner()


@pytest.fixture
def fake_store() -> FakeObjectStore:
    return FakeObjectStore()


@pytest.fixture
def service(
    uow: UnitOfWork,
    datasets_dir: Path,
    exports_dir: Path,
    runner: FakeRunner,
    probe: ProbeStub,
    fake_store: FakeObjectStore,
) -> EditExportService:
    return EditExportService(
        uow,
        datasets_dir=datasets_dir,
        runner=runner,  # type: ignore[arg-type] - the fake has run/run_script
        probe=probe,  # type: ignore[arg-type] - a callable probe
        store=fake_store,
        exports_store=fake_store,
        resources_store=fake_store,
    )


@pytest.fixture
async def episode(uow: UnitOfWork) -> Episode:
    show = await uow.repository(Show).add(ShowFactory.build(name="Test Show"))
    row = await uow.repository(Episode).add(
        EpisodeFactory.build(
            show_id=show.id, workspace=WORKSPACE, title="Episode One"
        )
    )
    await uow.commit()
    uow.session.expunge(show)
    uow.session.expunge(row)
    return row


def project_document(
    *,
    width: int = 640,
    height: int = 360,
    fps: float = 30.0,
    duration_s: float = 3.0,
    cuts: Sequence[float] = (0.0, 1.0),
    has_audio: bool = True,
    sequence_id: str = "4",
) -> dict[str, Any]:
    """A v19 project with one sequence, cut boundaries and optional audio."""

    rate = rate_fraction(fps)
    boundaries = [*cuts, duration_s]
    video_items = [
        {
            "start": seconds_to_ticks(start),
            "duration": seconds_to_ticks(end - start),
        }
        for start, end in itertools.pairwise(boundaries)
    ]
    audio_items = (
        [{"start": 0, "duration": seconds_to_ticks(duration_s)}]
        if has_audio
        else []
    )
    return {
        "format": "filmcraft.project",
        "schema_version": 19,
        "project": {
            "items": {
                "1": {
                    "kind": {
                        "Media": {
                            "media": {"File": {"path": "never/a/host/path.mp4"}}
                        }
                    }
                },
                sequence_id: {
                    "kind": {
                        "Sequence": {
                            "settings": {
                                "width": width,
                                "height": height,
                                "frame_rate": {
                                    "num": rate.numerator,
                                    "den": rate.denominator,
                                },
                                "sample_rate": 48_000,
                            },
                            "video_tracks": [{"items": video_items}],
                            "audio_tracks": (
                                [{"items": audio_items}] if has_audio else []
                            ),
                            "caption_tracks": [],
                        }
                    }
                },
            }
        },
    }


def project_bytes(**overrides: Any) -> bytes:
    return json.dumps(project_document(**overrides)).encode("utf-8")


async def store_revision(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    fake: FakeObjectStore,
    *,
    content: bytes | None = None,
) -> int:
    service = EditProjectService(
        uow, store=fake, exports_store=fake
    )
    head = await service.head(episode.id)
    row = await service.store(
        episode.id,
        content=project_bytes() if content is None else content,
        source="worker",
        base_revision=None,
        schema_version=19,
        expected_head=None if head is None else head.head_revision,
    )
    return row.revision


@pytest.fixture
async def revision(
    uow: UnitOfWork, episode: Episode, datasets_dir: Path, fake_store: FakeObjectStore
) -> int:
    return await store_revision(uow, episode, datasets_dir, fake_store)


def probe_result(
    *,
    duration_s: float = 3.0,
    fps: float = 30.0,
    width: int = 640,
    height: int = 360,
    video_codec: str = "h264",
    audio: bool = True,
    pix_fmt: str = "yuv420p",
    start_s: float = 0.0,
    extra_videos: int = 0,
) -> ProbeResult:
    return ProbeResult(
        path=Path("media.bin"),
        format_name="mov,mp4,m4a,3gp,3g2,mj2",
        duration_s=duration_s,
        size_bytes=1024,
        video=VideoInfo(
            index=0,
            codec=video_codec,
            width=width,
            height=height,
            fps=fps,
            start_s=start_s,
            pix_fmt=pix_fmt,
        ),
        audio=(
            AudioInfo(index=1, codec="aac", sample_rate=48_000, channels=2)
            if audio
            else None
        ),
        extra_video_streams=tuple(
            VideoInfo(index=index + 2, codec="h264", width=width, height=height, fps=fps)
            for index in range(extra_videos)
        ),
    )


def media_file(datasets_dir: Path, relative: str) -> Path:
    path = datasets_dir / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(f"fake source media:{relative}".encode())
    return path


async def add_source(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    *,
    key: str,
    path: str,
    fake: FakeObjectStore | None = None,
) -> Source:
    media_file(datasets_dir, path)
    data = (datasets_dir / path).read_bytes()
    if fake is not None:
        fake.objects[f"datasets/{path}"] = data
    source = await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode.id,
            kind="angle",
            key=key,
            path=path,
            sha256=hashlib.sha256(data).hexdigest(),
        )
    )
    await uow.commit()
    return source


# ------------------------------------------------------------------ export facts


def test_read_sequence_returns_the_export_facts() -> None:
    facts = read_sequence(project_bytes())

    assert (facts.id, facts.width, facts.height, facts.fps) == (4, 640, 360, 30.0)
    assert facts.sample_rate == 48_000
    assert facts.duration_s == pytest.approx(3.0)
    assert facts.cut_starts == (0.0, 1.0)
    assert facts.has_audio is True
    assert facts.frame_s == pytest.approx(1 / 30)


def test_read_sequence_facts_for_an_audio_free_project() -> None:
    facts = read_sequence(project_bytes(has_audio=False))
    assert facts.has_audio is False
    assert facts.cut_starts == (0.0, 1.0)


@pytest.mark.parametrize(
    ("document", "message"),
    [
        (
            {"format": "filmcraft.project", "schema_version": 19, "project": {}},
            "no project items",
        ),
        (
            {"format": "filmcraft.project", "schema_version": 19, "project": {"items": {}}},
            "exactly one sequence",
        ),
    ],
)
def test_read_sequence_rejects_a_project_without_items(
    document: Mapping[str, Any], message: str
) -> None:
    with pytest.raises(ExportError, match=message):
        read_sequence(json.dumps(document).encode("utf-8"))


def test_read_sequence_rejects_no_sequence() -> None:
    document = project_document()
    del document["project"]["items"]["4"]
    with pytest.raises(ExportError, match="exactly one sequence"):
        read_sequence(json.dumps(document).encode("utf-8"))


def test_read_sequence_rejects_two_sequences() -> None:
    document = project_document()
    document["project"]["items"]["9"] = document["project"]["items"]["4"]
    with pytest.raises(ExportError, match="exactly one sequence"):
        read_sequence(json.dumps(document).encode("utf-8"))


def test_read_sequence_rejects_invalid_json() -> None:
    with pytest.raises(ExportError, match="not valid JSON"):
        read_sequence(b"{not json")


def test_export_params_are_the_software_h264_deliverable() -> None:
    facts = read_sequence(project_bytes())
    target = Path("out.mp4")

    params = export_params(facts, target)

    assert params == {
        "path": str(target),
        "format": "h264",
        "audioCodec": "aac",
        "audio": True,
        "sequence": 4,
        "range": "entire",
        "wait": True,
        "hardwareEncoding": "off",
        "width": 640,
        "height": 360,
        "fps": 30.0,
    }


async def test_run_export_rejects_offline_media(tmp_path: Path) -> None:
    facts = read_sequence(project_bytes())
    runner = FakeRunner(export_offline=True)

    with pytest.raises(ExportError, match="could not read 1 media item"):
        await run_export(
            runner,
            project=tmp_path / "probe.fcproj",
            target=tmp_path / "out.mp4",
            facts=facts,
            timeout_s=5,
        )


class ShortResultRunner(FakeRunner):
    async def run_script(
        self,
        commands: Iterable[Mapping[str, Any]],
        *,
        timeout_s: float,
        log_path: Path | None = None,
    ) -> list[dict[str, Any]]:
        await super().run_script(commands, timeout_s=timeout_s, log_path=log_path)
        return []


async def test_run_export_requires_one_result_per_command(tmp_path: Path) -> None:
    facts = read_sequence(project_bytes())
    with pytest.raises(ExportError, match="results for"):
        await run_export(
            ShortResultRunner(),
            project=tmp_path / "probe.fcproj",
            target=tmp_path / "out.mp4",
            facts=facts,
            timeout_s=5,
        )


# ------------------------------------------------------------------ export validation


async def test_validate_export_accepts_a_matching_file(tmp_path: Path) -> None:
    path = tmp_path / "out.mp4"
    path.write_bytes(b"x")
    facts = read_sequence(project_bytes())
    expected = probe_result()
    probe = ProbeStub(expected)

    assert await validate_export(path, facts, max_bytes=10, probe=probe) is expected


@pytest.mark.parametrize(
    ("canned", "message"),
    [
        (probe_result(video_codec="hevc"), "codec"),
        (probe_result(width=320), "320x360"),
        (probe_result(fps=25.0), "fps"),
        (probe_result(duration_s=9.0), "long"),
        (probe_result(audio=False), "no audio"),
        (probe_result(extra_videos=1), "exactly one video stream"),
    ],
)
async def test_validate_export_rejects_a_bad_stream(
    tmp_path: Path, canned: ProbeResult, message: str
) -> None:
    path = tmp_path / "out.mp4"
    path.write_bytes(b"x")
    facts = read_sequence(project_bytes())

    with pytest.raises(ExportError, match=message):
        await validate_export(
            path, facts, max_bytes=10, probe=ProbeStub(canned)
        )


async def test_validate_export_rejects_an_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "out.mp4"
    path.write_bytes(b"")
    with pytest.raises(ExportError, match="empty"):
        await validate_export(
            path,
            read_sequence(project_bytes()),
            max_bytes=10,
            probe=ProbeStub(probe_result()),
        )


async def test_validate_export_rejects_a_file_over_the_cap(tmp_path: Path) -> None:
    path = tmp_path / "out.mp4"
    path.write_bytes(b"x" * 11)
    with pytest.raises(ExportError, match="limit is 10"):
        await validate_export(
            path,
            read_sequence(project_bytes()),
            max_bytes=10,
            probe=ProbeStub(probe_result()),
        )


async def test_validate_export_rejects_unreadable_media(tmp_path: Path) -> None:
    path = tmp_path / "out.mp4"
    path.write_bytes(b"x")
    with pytest.raises(ExportError, match="cannot be read as media"):
        await validate_export(
            path,
            read_sequence(project_bytes()),
            max_bytes=10,
            probe=ProbeStub(),  # raises MediaError
        )


# ------------------------------------------------------------------ render times


def test_default_times_include_cuts_and_evenly_spaced_frames() -> None:
    facts = read_sequence(project_bytes())

    assert default_times(facts) == (0.0, 0.5, 1.0, 1.5, 2.5)


def test_default_times_are_bounded_on_a_long_episode() -> None:
    facts = read_sequence(
        project_bytes(duration_s=3600.0, cuts=tuple(float(i) for i in range(0, 3600, 60)))
    )

    times = default_times(facts, max_stills=8)

    assert len(times) <= 8
    assert times[0] == 0.0
    assert all(0.0 <= value <= 3600.0 for value in times)
    # A tiny cap still yields distinct, in-range stills.
    assert default_times(facts, max_stills=2) == (0.0, 1800.0)


def test_requested_times_are_validated_and_deduplicated() -> None:
    facts = read_sequence(project_bytes())

    assert requested_times([2.5, 0.5, 0.5], facts) == (0.5, 2.5)
    with pytest.raises(ValueError, match="outside the sequence"):
        requested_times([-1.0], facts)
    with pytest.raises(ValueError, match="outside the sequence"):
        requested_times([9.0], facts)
    with pytest.raises(ValueError, match="numbers"):
        requested_times(["1"], facts)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="at least one"):
        requested_times([], facts)
    with pytest.raises(ValueError, match="at most"):
        requested_times([0.1 * index for index in range(1, 10)], facts)


# ------------------------------------------------------------------ proxy facts


def test_proxy_dimensions_bound_width_and_keep_even_aspect() -> None:
    video = VideoInfo(index=0, codec="h264", width=1920, height=1080, fps=30.0)
    assert proxy_module.proxy_dimensions(video, max_width=1280) == (1280, 720)

    small = VideoInfo(index=0, codec="h264", width=640, height=360, fps=30.0)
    assert proxy_module.proxy_dimensions(small, max_width=1280) == (640, 360)

    odd = VideoInfo(index=0, codec="h264", width=641, height=361, fps=30.0)
    assert proxy_module.proxy_dimensions(odd, max_width=1280) == (640, 360)


async def test_proxy_encode_requires_at_least_one_stream(tmp_path: Path) -> None:
    with pytest.raises(proxy_module.ProxyError, match="no audio or video"):
        await proxy_module.encode_proxy(
            source=tmp_path / "source.bin",
            target=tmp_path / "proxy.mp4",
            probe=replace(probe_result(), video=None, audio=None),
            max_width=1280,
            crf=23,
            audio_bitrate_k=128,
            timeout_s=60,
        )
    assert not (tmp_path / "proxy.mp4").exists()


def test_check_proxy_accepts_a_matching_proxy() -> None:
    source = probe_result(width=1920, height=1080, fps=30.0, duration_s=3.0)
    proxy = probe_result(width=1280, height=720, fps=30.0, duration_s=3.0)

    proxy_module.check_proxy(source, proxy, max_width=1280)


@pytest.mark.parametrize(
    ("canned", "message"),
    [
        (probe_result(width=1280, height=720, fps=30.0, duration_s=9.0), "long"),
        (probe_result(width=1280, height=720, fps=25.0, duration_s=3.0), "fps"),
        (
            probe_result(width=1280, height=720, fps=30.0, start_s=1.0),
            "starts at",
        ),
        (
            probe_result(width=1280, height=720, video_codec="hevc"),
            "video codec",
        ),
        (
            probe_result(width=1280, height=720, pix_fmt="yuv444p"),
            "pixel format",
        ),
        (probe_result(width=1280, height=720, audio=False), "no audio"),
    ],
)
def test_check_proxy_rejects_a_drifted_proxy(
    canned: ProbeResult, message: str
) -> None:
    source = probe_result(width=1920, height=1080, fps=30.0, duration_s=3.0)
    with pytest.raises(proxy_module.ProxyError, match=message):
        proxy_module.check_proxy(source, canned, max_width=1280)


def test_check_proxy_rejects_a_video_proxy_of_a_video_less_source() -> None:
    source = replace(probe_result(), video=None)
    with pytest.raises(proxy_module.ProxyError, match="added a video stream"):
        proxy_module.check_proxy(source, probe_result(), max_width=1280)


def test_sidecar_matches_reuses_only_an_identical_pair() -> None:
    source = probe_result(width=1920, height=1080, fps=30.0, duration_s=3.0)
    proxy = probe_result(width=1280, height=720, fps=30.0, duration_s=3.0)
    source_id = uuid4()
    document = proxy_module.sidecar_document(
        source_id=source_id,
        source=source,
        proxy=proxy,
        max_width=1280,
        created_at="2026-01-01T00:00:00+00:00",
    )

    assert proxy_module.sidecar_matches(
        document, source_id=source_id, source=source, proxy=proxy, max_width=1280
    )
    # The serialized sidecar is stable JSON: key order never changes the bytes.
    assert proxy_module.sidecar_bytes(document) == proxy_module.sidecar_bytes(
        dict(reversed(list(document.items())))
    )
    # A changed source (re-ingest), another source id, another width cap or a
    # corrupted proxy all make the sidecar stale.
    assert not proxy_module.sidecar_matches(
        document,
        source_id=source_id,
        source=probe_result(width=1920, height=1080, fps=25.0, duration_s=3.0),
        proxy=proxy,
        max_width=1280,
    )
    assert not proxy_module.sidecar_matches(
        document, source_id=uuid4(), source=source, proxy=proxy, max_width=1280
    )
    assert not proxy_module.sidecar_matches(
        document, source_id=source_id, source=source, proxy=proxy, max_width=1920
    )
    assert not proxy_module.sidecar_matches(
        "not a document",
        source_id=source_id,
        source=source,
        proxy=proxy,
        max_width=1280,
    )


def test_probe_cache_round_trips_a_probe_result() -> None:
    result = probe_result(width=1280, height=720, fps=30.0, duration_s=3.0, extra_videos=1)
    result = replace(
        result,
        video=replace(
            result.video,  # type: ignore[arg-type]
            language="und",
            disposition=frozenset({"default", "forced"}),
        ),
        audio=replace(result.audio, title="main", language="heb"),  # type: ignore[arg-type]
        warnings=("header note",),
    )

    restored = proxy_module._probe_from_json(proxy_module._probe_to_json(result))  # noqa: SLF001

    assert restored == result


class _CountingProbe:
    def __init__(self, result: ProbeResult) -> None:
        self.result = result
        self.calls = 0

    async def __call__(self, _path: Path) -> ProbeResult:
        self.calls += 1
        return self.result


def _seed_store_proxy(
    store: FakeObjectStore,
    *,
    episode_id: Any,
    source_id: Any,
    source: ProbeResult,
    proxy: ProbeResult,
) -> tuple[str, str]:
    generation = "gen-cache-1"
    document = proxy_module.sidecar_document(
        source_id=source_id,
        source=source,
        proxy=proxy,
        max_width=1280,
        created_at="2026-01-01T00:00:00+00:00",
    )
    marker_key = proxy_marker_key(episode_id, source_id)
    media_key = proxy_media_key(episode_id, source_id, generation)
    store.objects[marker_key] = proxy_module.sidecar_bytes(
        {**document, "generation": generation}
    )
    store.objects[media_key] = b"proxy-bytes"
    return marker_key, media_key


async def test_store_gate_caches_the_probe_by_object_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A repeat gate must not re-download a generation it already probed."""

    monkeypatch.setattr(settings, "storage_cache_dir", tmp_path)
    store = FakeObjectStore()
    episode_id, source_id = uuid4(), uuid4()
    source = probe_result(width=1920, height=1080, fps=30.0, duration_s=3.0)
    proxy = probe_result(width=1280, height=720, fps=30.0, duration_s=3.0)
    marker_key, _media_key = _seed_store_proxy(
        store, episode_id=episode_id, source_id=source_id, source=source, proxy=proxy
    )
    counting = _CountingProbe(proxy)

    async def gate() -> bool:
        return await proxy_module.proxy_pair_matches_store(
            counting,  # type: ignore[arg-type]
            store=store,
            marker_key=marker_key,
            media_key_for_generation=lambda generation: proxy_media_key(
                episode_id, source_id, generation
            ),
            source_probe=source,
            source_id=source_id,
            max_width=1280,
        )

    assert await gate()
    assert await gate()
    assert counting.calls == 1
    assert len(list((tmp_path / "proxy-probes").glob("*.json"))) == 1


async def test_store_gate_reprobes_when_identity_changes_or_cache_corrupts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "storage_cache_dir", tmp_path)
    store = FakeObjectStore()
    episode_id, source_id = uuid4(), uuid4()
    source = probe_result(width=1920, height=1080, fps=30.0, duration_s=3.0)
    proxy = probe_result(width=1280, height=720, fps=30.0, duration_s=3.0)
    marker_key, media_key = _seed_store_proxy(
        store, episode_id=episode_id, source_id=source_id, source=source, proxy=proxy
    )
    counting = _CountingProbe(proxy)

    async def gate() -> bool:
        return await proxy_module.proxy_pair_matches_store(
            counting,  # type: ignore[arg-type]
            store=store,
            marker_key=marker_key,
            media_key_for_generation=lambda generation: proxy_media_key(
                episode_id, source_id, generation
            ),
            source_probe=source,
            source_id=source_id,
            max_width=1280,
        )

    assert await gate()
    assert counting.calls == 1

    # A replaced object (size moved) is a new identity: probe it again.
    store.objects[media_key] = b"proxy-bytes-grown"
    assert await gate()
    assert counting.calls == 2

    # A corrupt cache entry is a miss, not a failure: reprobe and rewrite.
    for cached in (tmp_path / "proxy-probes").glob("*.json"):
        cached.write_text("not json", encoding="utf-8")
    assert await gate()
    assert counting.calls == 3
    assert await gate()
    assert counting.calls == 3


async def test_store_gate_skips_the_cache_without_a_strong_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No ETag and no mtime means no cache: every gate probes afresh."""

    monkeypatch.setattr(settings, "storage_cache_dir", tmp_path)
    store = FakeObjectStore()
    episode_id, source_id = uuid4(), uuid4()
    source = probe_result(width=1920, height=1080, fps=30.0, duration_s=3.0)
    proxy = probe_result(width=1280, height=720, fps=30.0, duration_s=3.0)
    marker_key, media_key = _seed_store_proxy(
        store, episode_id=episode_id, source_id=source_id, source=source, proxy=proxy
    )
    store.head_override[media_key] = ObjectHead(
        key=media_key,
        size_bytes=len(store.objects[media_key]),
        last_modified=None,
        etag=None,
    )
    counting = _CountingProbe(proxy)

    async def gate() -> bool:
        return await proxy_module.proxy_pair_matches_store(
            counting,  # type: ignore[arg-type]
            store=store,
            marker_key=marker_key,
            media_key_for_generation=lambda generation: proxy_media_key(
                episode_id, source_id, generation
            ),
            source_probe=source,
            source_id=source_id,
            max_width=1280,
        )

    assert await gate()
    assert await gate()
    assert counting.calls == 2
    assert not (tmp_path / "proxy-probes").exists()


# ------------------------------------------------------------------ export service


async def test_export_publishes_the_media_and_its_manifest(
    service: EditExportService,
    episode: Episode,
    revision: int,
    exports_dir: Path,
    datasets_dir: Path,
    runner: FakeRunner,
    probe: ProbeStub,
    fake_store: FakeObjectStore,
) -> None:
    probe.results[:] = [probe_result()]

    outcome = await service.export(episode.id, revision)

    assert outcome.name == "episode-one-1.mp4"
    assert outcome.sha256 == hashlib.sha256(b"fake-export").hexdigest()
    assert (outcome.width, outcome.height, outcome.fps) == (640, 360, 30.0)
    assert (outcome.video_codec, outcome.audio_codec) == ("h264", "aac")

    manifest = json.loads(
        fake_store.objects[export_marker_key(episode.id, 1, "episode-one-1.mp4")]
    )
    media_key = f"exports/{episode.id}/1/generations/{manifest['generation']}/episode-one-1.mp4"
    assert fake_store.objects[media_key] == b"fake-export"
    assert manifest["name"] == "episode-one-1.mp4"
    assert manifest["revision"] == 1
    assert manifest["sha256"] == outcome.sha256
    assert manifest["video"]["width"] == 640
    assert manifest["sequence"]["fps"] == 30.0
    rendered = json.dumps(manifest)
    assert str(datasets_dir) not in rendered
    assert str(exports_dir) not in rendered
    # The temporary export and the staged project copy are gone.
    assert sorted(
        key.rsplit("/", 1)[-1] if "/generations/" not in key else f"gen/{key.rsplit('/', 1)[-1]}"
        for key in fake_store.objects
        if key.startswith(f"exports/{episode.id}/1/")
    ) == ["episode-one-1.mp4.json", "gen/episode-one-1.mp4"]
    assert list((edit_dir(datasets_dir / WORKSPACE) / ".staging").glob("*")) == []

    script = runner.scripts[-1]
    assert [command["id"] for command in script] == ["file.open", "file.exportMedia"]
    # The opened project is the staged copy of the stored revision.
    assert Path(script[0]["params"]["path"]).suffix == ".fcproj"
    params = script[1]["params"]
    assert params["sequence"] == 4
    assert params["range"] == "entire"
    assert params["wait"] is True
    assert params["hardwareEncoding"] == "off"
    assert params["audio"] is True
    assert Path(params["path"]).suffix == ".mp4"
    assert "tmp" in Path(params["path"]).name


async def test_export_uses_an_explicit_name(
    service: EditExportService,
    episode: Episode,
    revision: int,
    exports_dir: Path,
    fake_store: FakeObjectStore,
    probe: ProbeStub,
) -> None:
    probe.results[:] = [probe_result()]

    outcome = await service.export(episode.id, revision, name="deliverable.mp4")

    assert outcome.name == "deliverable.mp4"
    assert any(key.endswith("/deliverable.mp4") for key in fake_store.objects)


@pytest.mark.parametrize("seeded_marker", [b"old", b"{}"], ids=["plain-marker", "sidecar-json"])
async def test_an_existing_export_is_a_conflict(
    service: EditExportService,
    episode: Episode,
    revision: int,
    exports_dir: Path,
    fake_store: FakeObjectStore,
    runner: FakeRunner,
    probe: ProbeStub,
    seeded_marker: bytes,
) -> None:
    marker_key = export_marker_key(episode.id, 1, "episode-one-1.mp4")
    fake_store.objects[marker_key] = seeded_marker

    with pytest.raises(ConflictError):
        await service.export(episode.id, revision)

    assert fake_store.objects[marker_key] == seeded_marker
    assert runner.scripts == []
    assert probe.calls == []


@pytest.mark.parametrize(
    "name",
    [
        "../escape.mp4",
        "nested/clip.mp4",
        "nested\\clip.mp4",
        "",
        ".hidden.mp4",
        "clip.json",
        "clip.txt",
        "C:/clip.mp4",
        "clip" + "x" * 200 + ".mp4",
    ],
)
async def test_an_unsafe_export_name_is_rejected(
    service: EditExportService,
    episode: Episode,
    revision: int,
    runner: FakeRunner,
    name: str,
) -> None:
    with pytest.raises(InvalidOperationError):
        await service.export(episode.id, revision, name=name)
    assert runner.scripts == []


@pytest.mark.parametrize(
    ("canned", "export_bytes"),
    [
        (probe_result(duration_s=9.0), None),
        (probe_result(fps=25.0), None),
        (probe_result(width=320), None),
        (probe_result(video_codec="hevc"), None),
        # An empty render fails validation before the probe is even consulted.
        (probe_result(), b""),
    ],
)
async def test_a_failed_export_validation_publishes_nothing(
    service: EditExportService,
    episode: Episode,
    revision: int,
    exports_dir: Path,
    datasets_dir: Path,
    probe: ProbeStub,
    runner: FakeRunner,
    canned: ProbeResult,
    export_bytes: bytes | None,
) -> None:
    probe.results[:] = [canned]
    if export_bytes is not None:
        runner.export_bytes = export_bytes

    with pytest.raises(InvalidOperationError, match="failed validation"):
        await service.export(episode.id, revision)

    assert not [
        key for key in service._store.objects if key.startswith(f"exports/{episode.id}/")  # noqa: SLF001
    ]
    assert list((edit_dir(datasets_dir / WORKSPACE) / ".staging").glob("*")) == []


async def test_a_failed_export_command_publishes_nothing(
    service: EditExportService,
    episode: Episode,
    revision: int,
    exports_dir: Path,
    datasets_dir: Path,
    runner: FakeRunner,
) -> None:
    runner.fail_on = (0, 2)

    with pytest.raises(InvalidOperationError, match="FilmCraft export failed"):
        await service.export(episode.id, revision)

    assert not [
        key for key in service._store.objects if key.startswith(f"exports/{episode.id}/")  # noqa: SLF001
    ]
    assert list((edit_dir(datasets_dir / WORKSPACE) / ".staging").glob("*")) == []


async def test_an_unknown_revision_is_not_found(
    service: EditExportService, episode: Episode
) -> None:
    with pytest.raises(NotFoundError):
        await service.export(episode.id, 99)


class BlockingExportRunner(FakeRunner):
    """A runner that starts the export and then hangs until cancelled."""

    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()

    async def run_script(
        self,
        commands: Iterable[Mapping[str, Any]],
        *,
        timeout_s: float,
        log_path: Path | None = None,
    ) -> list[dict[str, Any]]:
        self.started.set()
        await asyncio.sleep(3600)
        return []


async def test_cancelling_an_export_leaves_nothing(
    uow: UnitOfWork,
    episode: Episode,
    revision: int,
    datasets_dir: Path,
    exports_dir: Path,
    fake_store: FakeObjectStore,
    probe: ProbeStub,
) -> None:
    runner = BlockingExportRunner()
    service = EditExportService(
        uow,
        datasets_dir=datasets_dir,
        runner=runner,  # type: ignore[arg-type] - the fake has run/run_script
        probe=probe,  # type: ignore[arg-type] - a callable probe
        store=fake_store,
        exports_store=fake_store,
        resources_store=fake_store,
    )

    task = asyncio.create_task(service.export(episode.id, revision))
    await runner.started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert not [
        key for key in service._store.objects if key.startswith(f"exports/{episode.id}/")  # noqa: SLF001
    ]
    assert list((edit_dir(datasets_dir / WORKSPACE) / ".staging").glob("*")) == []


# ------------------------------------------------------------------ render service


async def test_render_publishes_validated_stills(
    service: EditExportService,
    episode: Episode,
    revision: int,
    datasets_dir: Path,
    runner: FakeRunner,
) -> None:
    outcome = await service.render(
        episode.id, revision, seconds=[0.5, 1.5], name="qc-check"
    )

    assert outcome.revision == 1
    assert outcome.directory == "analysis/edit/qc/000001/qc-check"
    assert [still.seconds for still in outcome.stills] == [0.5, 1.5]
    assert all(still.width == 640 and still.size_bytes > 0 for still in outcome.stills)
    assert outcome.generation is not None
    bucket_stills = sorted(
        key.rsplit("/", 1)[-1]
        for key in service._store.objects  # noqa: SLF001
        if key.startswith(f"{PREFIX}/analysis/edit/qc/000001/qc-check/generations/")
        and key.endswith(".png")
    )
    assert bucket_stills == sorted(still.name for still in outcome.stills)
    assert str(datasets_dir) not in outcome.directory
    # Every render opened the staged copy, never the stored revision.
    stored = edit_dir(datasets_dir / WORKSPACE) / "revisions" / "000001.fcproj"
    original = service._store.objects[f"{PREFIX}/analysis/edit/revisions/000001.fcproj"]  # noqa: SLF001
    assert all(str(stored) not in render for render in runner.renders)
    assert service._store.objects[f"{PREFIX}/analysis/edit/revisions/000001.fcproj"] == original  # noqa: SLF001


async def test_render_replaces_only_its_own_set(
    service: EditExportService,
    episode: Episode,
    revision: int,
    datasets_dir: Path,
) -> None:
    gate_key = f"{PREFIX}/analysis/edit/qc/000001/qc-00-000.000.png"
    service._store.objects[gate_key] = b"gate"  # noqa: SLF001

    first = await service.render(episode.id, revision, seconds=[0.5])
    second = await service.render(episode.id, revision, seconds=[1.0])

    current = service._store.objects[  # noqa: SLF001
        f"{PREFIX}/analysis/edit/qc/000001/render/current"
    ].decode()
    target_prefix = f"{PREFIX}/analysis/edit/qc/000001/render/generations/{current}/"
    assert [
        key.removeprefix(target_prefix)
        for key in sorted(service._store.objects)  # noqa: SLF001
        if key.startswith(target_prefix) and key.endswith(".png")
    ] == [second.stills[0].name]
    assert first.stills[0].name != second.stills[0].name
    # The build's gate still is untouched.
    assert service._store.objects[gate_key] == b"gate"  # noqa: SLF001


@pytest.mark.parametrize(
    ("seconds", "name"),
    [
        ([9.0], None),
        ([-0.5], None),
        ([0.1 * index for index in range(1, 10)], None),
        ([0.5], "../escape"),
    ],
)
async def test_render_rejects_bad_input(
    service: EditExportService,
    episode: Episode,
    revision: int,
    runner: FakeRunner,
    seconds: list[float],
    name: str | None,
) -> None:
    with pytest.raises(InvalidOperationError):
        await service.render(episode.id, revision, seconds=seconds, name=name)
    assert runner.renders == []


async def test_a_failed_render_removes_partial_stills(
    service: EditExportService,
    episode: Episode,
    revision: int,
    datasets_dir: Path,
    runner: FakeRunner,
) -> None:
    runner.render_empty_at = 1.5

    with pytest.raises(InvalidOperationError, match="FilmCraft render failed"):
        await service.render(episode.id, revision, seconds=[0.5, 1.5])

    assert not [
        key
        for key in service._store.objects  # noqa: SLF001
        if key.startswith(f"{PREFIX}/analysis/edit/qc/000001/render/")
    ]


class BlockingRenderRunner(FakeRunner):
    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()

    async def run(
        self,
        args: Iterable[str],
        *,
        timeout_s: float,
        log_path: Path | None = None,
    ) -> FilmCraftResult:
        self.started.set()
        await asyncio.sleep(3600)
        return FilmCraftResult(exit_code=0, stdout="", stderr="", lines=[])


async def test_cancelling_a_render_removes_partial_stills(
    uow: UnitOfWork,
    episode: Episode,
    revision: int,
    datasets_dir: Path,
    fake_store: FakeObjectStore,
    probe: ProbeStub,
) -> None:
    runner = BlockingRenderRunner()
    service = EditExportService(
        uow,
        datasets_dir=datasets_dir,
        runner=runner,  # type: ignore[arg-type] - the fake has run/run_script
        probe=probe,  # type: ignore[arg-type] - a callable probe
        store=fake_store,
        exports_store=fake_store,
        resources_store=fake_store,
    )

    task = asyncio.create_task(service.render(episode.id, revision, seconds=[0.5]))
    await runner.started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert not [
        key
        for key in service._store.objects  # noqa: SLF001
        if key.startswith(f"{PREFIX}/analysis/edit/qc/000001/render/")
    ]


# ------------------------------------------------------------------ proxy service


_FFMPEG_MISSING = shutil.which("ffmpeg") is None


def proxy_service(
    uow: UnitOfWork,
    datasets_dir: Path,
    fake: FakeObjectStore,
) -> EditExportService:
    # The encode is the real PyAV one; only the store is fake.
    return EditExportService(
        uow,
        datasets_dir=datasets_dir,
        probe=probe_async,
        store=fake,
        exports_store=fake,
        resources_store=fake,
    )


async def add_clip_source(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    fake: FakeObjectStore,
    data: bytes,
    *,
    key: str,
    rel: str,
) -> Source:
    target = datasets_dir / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    fake.objects[f"datasets/{rel}"] = data
    source = await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode.id,
            kind="angle",
            key=key,
            path=rel,
            sha256=hashlib.sha256(data).hexdigest(),
        )
    )
    await uow.commit()
    return source


@pytest.mark.skipif(_FFMPEG_MISSING, reason="ffmpeg is required to build the clip")
async def test_proxy_is_generated_validated_and_then_reused(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    fake_store: FakeObjectStore,
    tmp_path: Path,
) -> None:
    clip = synthetic_clip(tmp_path / "source.mp4", seconds=2.0)
    source = await add_clip_source(
        uow,
        episode,
        datasets_dir,
        fake_store,
        clip.read_bytes(),
        key="cam-1",
        rel="angles/cam-1.mp4",
    )
    service = proxy_service(uow, datasets_dir, fake_store)

    first = await service.proxy(episode.id, source_ids=[source.id])

    assert (first.generated, first.reused) == (1, 0)
    marker = json.loads(fake_store.objects[proxy_marker_key(episode.id, source.id)])
    generation = marker["generation"]
    media_key = f"exports/{episode.id}/proxies/generations/{generation}/{source.id}.mp4"
    media = fake_store.objects[media_key]
    assert media[4:8] == b"ftyp"
    assert marker["source_id"] == str(source.id)
    assert marker["source"]["video"]["width"] == 640
    assert marker["proxy"]["video"]["width"] == 640
    assert marker["proxy"]["video"]["codec"] == "h264"
    assert marker["proxy"]["video"]["pix_fmt"] == "yuv420p"
    assert marker["proxy"]["audio"]["codec"] == "aac"
    assert str(datasets_dir) not in json.dumps(marker)

    second = await service.proxy(episode.id, source_ids=[source.id])

    assert (second.generated, second.reused) == (0, 1)
    marker_after = json.loads(
        fake_store.objects[proxy_marker_key(episode.id, source.id)]
    )
    assert marker_after["generation"] == generation  # reused: no re-encode
    assert not [key for key in fake_store.objects if ".tmp-" in key]


@pytest.mark.skipif(_FFMPEG_MISSING, reason="ffmpeg is required to build the clip")
async def test_proxy_encodes_a_shared_file_once_for_duplicate_rows(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    fake_store: FakeObjectStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = synthetic_clip(tmp_path / "source.mp4", seconds=2.0)
    data = clip.read_bytes()
    angle = await add_clip_source(
        uow, episode, datasets_dir, fake_store, data, key="cam-1", rel="angles/cam-1.mp4"
    )
    # A second row backed by the same stored file (embedded-stream mic):
    # the encoder ignores stream_index, so both rows encode identically.
    # Real embedded rows are kind="mic" with no file hash of their own.
    mic = await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode.id,
            kind="mic",
            key="mic-1",
            path="angles/cam-1.mp4",
            sha256="",
            stream_index=2,
        )
    )
    await uow.commit()
    service = proxy_service(uow, datasets_dir, fake_store)

    real_encode = proxy_module.encode_proxy
    encode_calls: list[int] = []

    async def counting_encode(*args: object, **kwargs: object) -> None:
        encode_calls.append(1)
        await real_encode(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(proxy_module, "encode_proxy", counting_encode)

    outcome = await service.proxy(episode.id)

    assert len(encode_calls) == 1
    assert outcome.generated == 2
    media_by_source: dict[object, bytes] = {}
    for source in (angle, mic):
        marker = json.loads(fake_store.objects[proxy_marker_key(episode.id, source.id)])
        assert marker["source_id"] == str(source.id)
        generation = marker["generation"]
        media_by_source[source.id] = fake_store.objects[
            f"exports/{episode.id}/proxies/generations/{generation}/{source.id}.mp4"
        ]
    assert media_by_source[angle.id] == media_by_source[mic.id]


@pytest.mark.skipif(_FFMPEG_MISSING, reason="ffmpeg is required to build the clip")
async def test_a_stale_proxy_is_replaced(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    fake_store: FakeObjectStore,
    tmp_path: Path,
) -> None:
    clip = synthetic_clip(tmp_path / "source.mp4", seconds=2.0)
    source = await add_clip_source(
        uow,
        episode,
        datasets_dir,
        fake_store,
        clip.read_bytes(),
        key="cam-1",
        rel="angles/cam-1.mp4",
    )
    service = proxy_service(uow, datasets_dir, fake_store)

    await service.proxy(episode.id, source_ids=[source.id])
    marker = json.loads(fake_store.objects[proxy_marker_key(episode.id, source.id)])
    old_generation = marker["generation"]
    old_media_key = (
        f"exports/{episode.id}/proxies/generations/{old_generation}/{source.id}.mp4"
    )
    # The stored generation no longer matches its sidecar (a 25 fps / 3 s clip
    # where the marker records the 30 fps / 2 s proxy): the pair is stale.
    tampered = synthetic_clip(tmp_path / "other.mp4", seconds=3.0, rate=25).read_bytes()
    fake_store.objects[old_media_key] = tampered

    outcome = await service.proxy(episode.id, source_ids=[source.id])

    assert outcome.generated == 1
    document = json.loads(fake_store.objects[proxy_marker_key(episode.id, source.id)])
    assert document["generation"] != old_generation
    assert document["proxy"]["video"]["fps"] == pytest.approx(30.0)
    # The previous generation object is left behind for in-flight readers.
    assert fake_store.objects[old_media_key] == tampered


@pytest.mark.skipif(_FFMPEG_MISSING, reason="ffmpeg is required to build the clip")
async def test_a_proxy_that_fails_the_gate_publishes_nothing(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    fake_store: FakeObjectStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = synthetic_clip(tmp_path / "source.mp4", seconds=2.0)
    source = await add_clip_source(
        uow,
        episode,
        datasets_dir,
        fake_store,
        clip.read_bytes(),
        key="cam-1",
        rel="angles/cam-1.mp4",
    )
    service = proxy_service(uow, datasets_dir, fake_store)

    def drifted_gate(source_probe: object, proxy_probe: object, *, max_width: int) -> None:
        raise proxy_module.ProxyError("the proxy runs at 25 fps; the source is 30 fps")

    monkeypatch.setattr(proxy_module, "check_proxy", drifted_gate)

    with pytest.raises(InvalidOperationError, match="failed its gate"):
        await service.proxy(episode.id, source_ids=[source.id])

    assert proxy_marker_key(episode.id, source.id) not in fake_store.objects
    assert not [
        key
        for key in fake_store.objects
        if key.startswith(f"exports/{episode.id}/proxies/")
    ]


async def test_an_unknown_source_id_is_not_found(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    fake_store: FakeObjectStore,
) -> None:
    service = proxy_service(uow, datasets_dir, fake_store)

    with pytest.raises(NotFoundError):
        await service.proxy(episode.id, source_ids=[uuid4()])


@pytest.mark.skipif(_FFMPEG_MISSING, reason="ffmpeg is required to build the clip")
async def test_proxy_only_builds_the_requested_sources(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    fake_store: FakeObjectStore,
    tmp_path: Path,
) -> None:
    first_clip = synthetic_clip(tmp_path / "first.mp4", seconds=2.0, rate=30)
    second_clip = synthetic_clip(tmp_path / "second.mp4", seconds=2.0, rate=25)
    first = await add_clip_source(
        uow,
        episode,
        datasets_dir,
        fake_store,
        first_clip.read_bytes(),
        key="cam-1",
        rel="angles/cam-1.mp4",
    )
    await add_clip_source(
        uow,
        episode,
        datasets_dir,
        fake_store,
        second_clip.read_bytes(),
        key="cam-2",
        rel="angles/cam-2.mp4",
    )
    service = proxy_service(uow, datasets_dir, fake_store)

    outcome = await service.proxy(episode.id, source_ids=[first.id])

    assert [item.source_id for item in outcome.items] == [first.id]
    built = sorted(
        key.rsplit("/", 1)[-1]
        for key in fake_store.objects
        if key.startswith(f"exports/{episode.id}/proxies/generations/")
        and key.endswith(".mp4")
    )
    assert built == [f"{first.id}.mp4"]


@pytest.mark.skipif(_FFMPEG_MISSING, reason="ffmpeg is required to build the clip")
async def test_cancelling_a_proxy_leaves_nothing(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    fake_store: FakeObjectStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = synthetic_clip(tmp_path / "source.mp4", seconds=2.0)
    source = await add_clip_source(
        uow,
        episode,
        datasets_dir,
        fake_store,
        clip.read_bytes(),
        key="cam-1",
        rel="angles/cam-1.mp4",
    )
    service = proxy_service(uow, datasets_dir, fake_store)
    started = asyncio.Event()

    async def blocking_encode(**kwargs: object) -> None:
        started.set()
        await asyncio.sleep(3600)

    monkeypatch.setattr(proxy_module, "encode_proxy", blocking_encode)

    task = asyncio.create_task(service.proxy(episode.id, source_ids=[source.id]))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert proxy_marker_key(episode.id, source.id) not in fake_store.objects
    assert not [
        key
        for key in fake_store.objects
        if key.startswith(f"exports/{episode.id}/proxies/")
    ]


# ------------------------------------------------------------------ real media

REAL_CLI = shutil.which("filmcraft-cli") or (
    str(settings.filmcraft_cli_path)
    if Path(settings.filmcraft_cli_path).is_file()
    else None
)


def synthetic_clip(path: Path, *, seconds: float = 3.0, rate: int = 30) -> Path:
    """A short H.264/AAC clip with both streams, made with ffmpeg."""

    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size=640x360:rate={rate}:duration={seconds:g}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=48000:duration={seconds:g}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
        check=True,
    )
    return path


@pytest.mark.skipif(REAL_CLI is None, reason="filmcraft-cli is not installed")
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
async def test_real_cli_exports_a_stored_revision_that_the_endpoint_serves(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    exports_dir: Path,
    fake_store: FakeObjectStore,
    tmp_path: Path,
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.edit.build import (
        MediaImport,
        RoughCutBuilder,
        SequenceSettings,
    )
    from app.edit.plan import TurnSpan, build_plan

    # The download endpoint resolves the configured roots, not the service's.
    monkeypatch.setattr(settings, "datasets_dir", datasets_dir)
    monkeypatch.setattr(settings, "exports_dir", exports_dir)
    clip = synthetic_clip(tmp_path / "clip.mp4")
    plan = build_plan(
        turns=[TurnSpan("S0", 0.0, 3.0)],
        matches={},
        seats={},
        angles=["program"],
        program="program",
        duration_s=3.0,
        fps=30.0,
    )
    staging = tmp_path / "staging" / "real.fcproj"
    staging.parent.mkdir()
    assert REAL_CLI is not None
    built = await RoughCutBuilder(
        FilmCraftRunner(REAL_CLI), staging=staging, timeout_s=120
    ).build(
        plan,
        imports=(MediaImport(key="program", path="clip.mp4", media_path=clip),),
        audio_key="program",
        sequence=SequenceSettings(
            name="Rough cut", width=640, height=360, fps=30.0, sample_rate=48_000
        ),
        project_name="Real export test",
    )
    projects = EditProjectService(
        uow,  
        store=fake_store, exports_store=fake_store,
    )
    stored = await projects.store(
        episode.id,
        content=built.content,
        source="worker",
        base_revision=None,
        schema_version=19,
        expected_head=None,
    )

    service = EditExportService(
        uow,
        datasets_dir=datasets_dir,
        runner=FilmCraftRunner(REAL_CLI),
        probe=probe_async,
        store=fake_store,
        exports_store=fake_store,
        resources_store=fake_store,
    )
    outcome = await service.export(episode.id, stored.revision, name="real.mp4")

    assert outcome.video_codec == "h264"
    assert outcome.audio_codec == "aac"
    assert outcome.duration_s == pytest.approx(3.0, abs=0.2)
    assert outcome.size_bytes > 0
    resolved = await projects.resolve_export(episode.id, stored.revision, "real.mp4")
    assert resolved.path is None and resolved.key is not None
    assert resolved.size_bytes == outcome.size_bytes
    served_bytes = fake_store.objects[resolved.key]

    from app.api.deps import get_edit_project_service

    app.dependency_overrides[get_edit_project_service] = lambda: EditProjectService(
        uow,  
        store=fake_store, exports_store=fake_store,
    )
    # The Task 12 endpoint range-serves exactly the published bytes.
    response = await client.get(
        f"/api/episodes/{episode.id}/edit/exports/{stored.revision}/real.mp4",
        headers={"Range": "bytes=0-15"},
    )
    assert response.status_code == 206, response.text
    assert response.content == served_bytes[:16]
    assert response.headers["accept-ranges"] == "bytes"
    assert response.headers["content-range"].startswith("bytes 0-15/")
    assert str(exports_dir) not in response.text


@pytest.mark.skipif(_FFMPEG_MISSING, reason="ffmpeg is required to build the clip")
async def test_real_pyav_builds_a_browser_proxy(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    fake_store: FakeObjectStore,
    tmp_path: Path,
) -> None:
    clip = synthetic_clip(tmp_path / "source.mp4", seconds=2.0)
    media_file(datasets_dir, "angles/source.mp4")
    shutil.copy2(clip, datasets_dir / "angles" / "source.mp4")
    fake_store.objects["datasets/angles/source.mp4"] = clip.read_bytes()
    source = await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode.id,
            kind="angle",
            key="cam-1",
            path="angles/source.mp4",
        )
    )
    await uow.commit()
    service = EditExportService(
        uow,
        datasets_dir=datasets_dir,
        probe=probe_async,
        store=fake_store,
        exports_store=fake_store,
        resources_store=fake_store,
    )

    first = await service.proxy(episode.id, source_ids=[source.id])

    assert first.generated == 1
    document = json.loads(fake_store.objects[proxy_marker_key(episode.id, source.id)])
    generation = document["generation"]
    media_key = f"exports/{episode.id}/proxies/generations/{generation}/{source.id}.mp4"
    assert fake_store.objects[media_key]
    assert document["proxy"]["video"]["codec"] == "h264"
    assert document["proxy"]["video"]["pix_fmt"] == "yuv420p"
    assert document["proxy"]["audio"]["codec"] == "aac"
    assert document["proxy"]["video"]["width"] <= settings.proxy_max_width
    assert document["source"]["duration_s"] == pytest.approx(
        document["proxy"]["duration_s"], abs=0.1
    )
    second = await service.proxy(episode.id, source_ids=[source.id])

    assert second.reused == 1
    assert (
        json.loads(fake_store.objects[proxy_marker_key(episode.id, source.id)])[
            "generation"
        ]
        == generation
    )  # no re-encode: same generation marker


@pytest.mark.skipif(_FFMPEG_MISSING, reason="ffmpeg is required to build the clip")
async def test_proxy_encode_converts_a_full_range_source_to_limited_yuv420p(
    tmp_path: Path,
) -> None:
    # Real phone/consumer encodes are often full-range; a bare yuv420p
    # conversion keeps the `pc` tag, the probe reports yuvj420p, and the proxy
    # gate would reject every such source. A solid white frame proves the
    # samples were converted (255 -> ~235), not merely retagged.
    source = tmp_path / "full_range.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=white:size=320x240:rate=25:duration=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuvj420p",
            "-color_range",
            "pc",
            str(source),
        ],
        check=True,
    )
    source_probe = await probe_async(source)
    assert source_probe.video is not None
    assert source_probe.video.pix_fmt == "yuvj420p"

    target = tmp_path / "proxy.mp4"
    await proxy_module.encode_proxy(
        source=source,
        target=target,
        probe=source_probe,
        max_width=settings.proxy_max_width,
        crf=settings.proxy_crf,
        audio_bitrate_k=settings.proxy_audio_bitrate_k,
        timeout_s=60,
    )

    proxy_probe = await probe_async(target)
    assert proxy_probe.video is not None
    assert proxy_probe.video.pix_fmt == "yuv420p"
    proxy_module.check_proxy(
        source_probe, proxy_probe, max_width=settings.proxy_max_width
    )

    # yuv420p is planar: the first byte of the first plane is the luma of the
    # first pixel (white converted to limited range lands near 235).
    import av

    container = av.open(str(target))
    try:
        luma = None
        for packet in container.demux(container.streams.video[0]):
            decoded = packet.decode()
            if decoded:
                luma = memoryview(decoded[0].planes[0])[0]
                break
    finally:
        container.close()
    assert luma is not None, "the proxy produced no frame"
    assert 230 <= luma <= 240, f"white luma {luma} is not limited range"


@pytest.mark.skipif(_FFMPEG_MISSING, reason="ffmpeg is required to build the clip")
async def test_proxy_encode_scales_and_passes_the_gate(tmp_path: Path) -> None:
    source = synthetic_clip(tmp_path / "source.mp4", seconds=2.0)
    target = tmp_path / "proxy.mp4"
    source_probe = await probe_async(source)

    await proxy_module.encode_proxy(
        source=source,
        target=target,
        probe=source_probe,
        max_width=320,
        crf=23,
        audio_bitrate_k=128,
        timeout_s=120,
    )

    proxy_probe = await probe_async(target)
    proxy_module.check_proxy(source_probe, proxy_probe, max_width=320)
    assert proxy_probe.video is not None
    assert (proxy_probe.video.width, proxy_probe.video.height) == (320, 180)
    assert proxy_probe.video.codec == "h264"
    assert proxy_probe.video.pix_fmt == "yuv420p"
    assert proxy_probe.audio is not None and proxy_probe.audio.codec == "aac"
    data = target.read_bytes()
    assert 0 < data.find(b"moov") < data.find(b"mdat")  # faststart


@pytest.mark.skipif(_FFMPEG_MISSING, reason="ffmpeg is required to build the clip")
async def test_proxy_encode_audio_only(tmp_path: Path) -> None:
    source = tmp_path / "voice.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=330:sample_rate=48000:duration=2",
            "-c:a",
            "pcm_s16le",
            str(source),
        ],
        check=True,
    )
    target = tmp_path / "proxy.mp4"
    source_probe = await probe_async(source)

    await proxy_module.encode_proxy(
        source=source,
        target=target,
        probe=source_probe,
        max_width=settings.proxy_max_width,
        crf=settings.proxy_crf,
        audio_bitrate_k=settings.proxy_audio_bitrate_k,
        timeout_s=120,
    )

    proxy_probe = await probe_async(target)
    proxy_module.check_proxy(
        source_probe, proxy_probe, max_width=settings.proxy_max_width
    )
    assert proxy_probe.video is None
    assert proxy_probe.audio is not None and proxy_probe.audio.codec == "aac"


@pytest.mark.skipif(_FFMPEG_MISSING, reason="ffmpeg is required to build the clip")
async def test_proxy_encode_timeout_leaves_no_partial(tmp_path: Path) -> None:
    source = synthetic_clip(tmp_path / "source.mp4", seconds=2.0)
    target = tmp_path / "proxy.mp4"
    source_probe = await probe_async(source)

    with pytest.raises(proxy_module.ProxyError, match="timed out"):
        await proxy_module.encode_proxy(
            source=source,
            target=target,
            probe=source_probe,
            max_width=320,
            crf=23,
            audio_bitrate_k=128,
            timeout_s=0,
        )

    assert not target.exists()


@pytest.mark.skipif(_FFMPEG_MISSING, reason="ffmpeg is required to build the clip")
async def test_proxy_encode_cancel_event_aborts(tmp_path: Path) -> None:
    import threading

    source = synthetic_clip(tmp_path / "source.mp4", seconds=2.0)
    target = tmp_path / "proxy.mp4"
    source_probe = await probe_async(source)
    cancelled = threading.Event()
    cancelled.set()

    with pytest.raises(proxy_module.ProxyError, match="cancelled"):
        # The preset event trips the first packet-loop bound check.
        proxy_module._encode_proxy_sync(  # noqa: SLF001
            source,
            target,
            source_probe,
            max_width=320,
            crf=23,
            audio_bitrate_k=128,
            timeout_s=120,
            cancel_event=cancelled,
        )

    assert not target.exists()


def _luma_at(path: Path, x: int, y: int) -> int:
    """One luma sample of the first frame, read through the plane stride."""

    import av

    container = av.open(str(path))
    try:
        for packet in container.demux(container.streams.video[0]):
            decoded = packet.decode()
            if decoded:
                plane = decoded[0].planes[0]
                samples = np.frombuffer(memoryview(plane), dtype=np.uint8).reshape(
                    plane.height, plane.line_size
                )
                return int(samples[y, x])
    finally:
        container.close()
    raise AssertionError("the file produced no frame")


def _solid_clip(path: Path, *, color: str, pix_fmt: str, size: str) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:size={size}:rate=25:duration=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            pix_fmt,
            "-color_range",
            "pc",
            str(path),
        ],
        check=True,
    )
    return path


@pytest.mark.skipif(_FFMPEG_MISSING, reason="ffmpeg is required to build the clip")
@pytest.mark.parametrize(
    ("color", "expected_low", "expected_high"),
    [("white", 230, 240), ("black", 12, 20)],
)
async def test_proxy_encode_converts_10bit_full_range_samples(
    tmp_path: Path, color: str, expected_low: int, expected_high: int
) -> None:
    # A pc-tagged 10-bit source (yuv420p10le) must have its samples converted
    # (white 1023 -> ~235, black 0 -> ~16 at 8-bit), not merely retagged: the
    # gate only sees the resulting yuv420p tag either way.
    source = _solid_clip(
        tmp_path / f"{color}10.mp4",
        color=color,
        pix_fmt="yuv420p10le",
        size="320x240",
    )
    source_probe = await probe_async(source)
    assert source_probe.video is not None
    assert source_probe.video.pix_fmt == "yuv420p10le"

    target = tmp_path / "proxy.mp4"
    await proxy_module.encode_proxy(
        source=source,
        target=target,
        probe=source_probe,
        max_width=settings.proxy_max_width,
        crf=settings.proxy_crf,
        audio_bitrate_k=settings.proxy_audio_bitrate_k,
        timeout_s=120,
    )

    proxy_probe = await probe_async(target)
    assert proxy_probe.video is not None
    assert proxy_probe.video.pix_fmt == "yuv420p"
    proxy_module.check_proxy(
        source_probe, proxy_probe, max_width=settings.proxy_max_width
    )
    for x, y in ((0, 0), (319, 0), (0, 239), (160, 120)):
        luma = _luma_at(target, x, y)
        assert expected_low <= luma <= expected_high, (
            f"{color} luma at {(x, y)} is {luma}, expected "
            f"{expected_low}..{expected_high}"
        )


@pytest.mark.skipif(_FFMPEG_MISSING, reason="ffmpeg is required to build the clip")
async def test_proxy_encode_odd_width_full_range_converts_everywhere(
    tmp_path: Path,
) -> None:
    # 321x241 pads every plane stride; the conversion must land on the right
    # rows/columns at the edges and centre, not just the first byte.
    source = _solid_clip(
        tmp_path / "white_odd.mp4",
        color="white",
        pix_fmt="yuvj444p",
        size="321x241",
    )
    source_probe = await probe_async(source)
    assert source_probe.video is not None
    assert (source_probe.video.width, source_probe.video.height) == (321, 241)

    target = tmp_path / "proxy.mp4"
    await proxy_module.encode_proxy(
        source=source,
        target=target,
        probe=source_probe,
        max_width=settings.proxy_max_width,
        crf=settings.proxy_crf,
        audio_bitrate_k=settings.proxy_audio_bitrate_k,
        timeout_s=120,
    )

    proxy_probe = await probe_async(target)
    proxy_module.check_proxy(
        source_probe, proxy_probe, max_width=settings.proxy_max_width
    )
    assert proxy_probe.video is not None
    width, height = proxy_probe.video.width, proxy_probe.video.height
    assert (width, height) == (320, 240)
    for x, y in ((0, 0), (width - 1, 0), (0, height - 1), (width // 2, height // 2)):
        luma = _luma_at(target, x, y)
        assert 230 <= luma <= 240, f"white luma at {(x, y)} is {luma}"


def test_limit_full_range_writes_every_row_at_odd_width() -> None:
    # Stride proof: a per-pixel pattern through the conversion must match the
    # LUT at every position (packed-row writes shift or overflow here).
    import av

    frame = av.VideoFrame(321, 241, "yuvj420p")
    for index, plane in enumerate(frame.planes):
        raw = np.zeros((plane.height, plane.line_size), dtype=np.uint8)
        xs = np.arange(plane.width, dtype=np.int32)[None, :]
        ys = np.arange(plane.height, dtype=np.int32)[:, None]
        raw[:, : plane.width] = ((xs * 7 + ys * 13 + index * 40) % 256).astype(
            np.uint8
        )
        plane.update(raw.tobytes())

    limited = proxy_module._limit_full_range(frame)  # noqa: SLF001

    def read(source: object, index: int) -> np.ndarray:
        plane = source.planes[index]  # type: ignore[attr-defined]
        return np.frombuffer(memoryview(plane), dtype=np.uint8).reshape(
            plane.height, plane.line_size
        )[:, : plane.width].copy()

    luts = (
        proxy_module._LUMA_FULL_TO_LIMITED,  # noqa: SLF001
        proxy_module._CHROMA_FULL_TO_LIMITED,  # noqa: SLF001
        proxy_module._CHROMA_FULL_TO_LIMITED,  # noqa: SLF001
    )
    for index, lut in enumerate(luts):
        assert np.array_equal(read(limited, index), lut[read(frame, index)])


def _filled_frame(
    fmt: str, *, luma: int, chroma: int, color_range: int, wide: bool = False
) -> Any:
    import av

    frame = av.VideoFrame(64, 64, fmt)
    for index, plane in enumerate(frame.planes):
        value = luma if index == 0 else chroma
        if wide:
            raw = np.zeros((plane.height, plane.line_size // 2), dtype="<u2")
            raw[:, : plane.width] = value
        else:
            raw = np.zeros((plane.height, plane.line_size), dtype=np.uint8)
            raw[:, : plane.width] = value
        plane.update(raw.tobytes())
    frame.color_range = color_range
    return frame


@pytest.mark.parametrize(
    ("label", "frame", "expected_low", "expected_high"),
    [
        (
            "nv12 pc-tagged",
            _filled_frame("nv12", luma=255, chroma=128, color_range=2),
            230,
            240,
        ),
        (
            "yuvj with unspecified range",
            _filled_frame("yuvj420p", luma=255, chroma=128, color_range=0),
            230,
            240,
        ),
        (
            "10-bit pc white",
            _filled_frame(
                "yuv420p10le", luma=1023, chroma=512, color_range=2, wide=True
            ),
            230,
            240,
        ),
        (
            "10-bit pc black",
            _filled_frame(
                "yuv420p10le", luma=0, chroma=512, color_range=2, wide=True
            ),
            12,
            20,
        ),
    ],
)
def test_proxy_frame_converts_full_range_at_any_depth_or_layout(
    label: str, frame: Any, expected_low: int, expected_high: int
) -> None:
    converted = proxy_module._proxy_video_frame(frame, 64, 64)  # noqa: SLF001

    assert converted.format.name == "yuv420p", label
    luma = int(memoryview(converted.planes[0])[0])
    assert expected_low <= luma <= expected_high, (
        f"{label}: luma {luma} is not the limited-range conversion"
    )
