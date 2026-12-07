"""Discovery and probing: spec first, then scan, then a single file."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.media.bundle import (
    KIND_ANGLE,
    KIND_MIC,
    ROLE_ANGLE,
    ROLE_PROGRAM,
    BundleError,
    BundlePathError,
    discover,
)
from app.media.probe import MediaError, probe
from tests.media_fixtures import make_audio, make_bundle, make_video, require_ffmpeg


def test_probe_reports_container_and_streams(tmp_path: Path) -> None:
    require_ffmpeg()
    clip = make_video(tmp_path / "clip.mp4", audio=True)

    result = probe(clip)

    assert result.has_video
    assert result.video is not None
    assert (result.video.width, result.video.height) == (160, 120)
    assert result.video.fps == pytest.approx(10.0)
    assert result.has_audio
    assert result.audio is not None
    assert result.audio.sample_rate == 44100
    assert result.audio.channels == 1
    assert result.duration_s == pytest.approx(1.0, abs=0.2)
    assert result.size_bytes == clip.stat().st_size
    assert "mp4" in result.format_name


def test_probe_rejects_unreadable_input(tmp_path: Path) -> None:
    require_ffmpeg()
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"this is not media")

    with pytest.raises(MediaError):
        probe(bad)


def test_discover_from_spec(tmp_path: Path) -> None:
    bundle_dir = make_bundle(tmp_path / "bundle", spec=True)

    bundle = discover(bundle_dir)

    assert bundle.kind == "multicam"
    assert bundle.title == "Episode 12"
    assert bundle.language == "he"
    assert bundle.suggested_title == "Episode 12"
    assert [source.kind for source in bundle.angles] == [KIND_ANGLE, KIND_ANGLE]
    assert [source.role for source in bundle.angles] == [ROLE_PROGRAM, ROLE_ANGLE]
    assert [source.key for source in bundle.mics] == ["speaker0", "speaker1"]
    assert bundle.program is not None
    assert bundle.program.key == "cam0"
    assert bundle.duration_s == pytest.approx(1.0, abs=0.2)


def test_discover_from_scan(tmp_path: Path) -> None:
    bundle_dir = make_bundle(tmp_path / "bundle", spec=False)

    bundle = discover(bundle_dir)

    assert bundle.kind == "multicam"
    assert [source.kind for source in bundle.angles] == [KIND_ANGLE, KIND_ANGLE]
    assert [source.kind for source in bundle.mics] == [KIND_MIC, KIND_MIC]
    assert bundle.program is not None
    assert bundle.program.role == ROLE_PROGRAM
    assert len(bundle.sources) == 4
    assert bundle.suggested_title == "bundle"


def test_discover_single_file_with_embedded_audio(tmp_path: Path) -> None:
    clip = make_video(tmp_path / "clip.mp4", audio=True)

    bundle = discover(clip)

    assert bundle.kind == "program"
    assert len(bundle.angles) == 1
    assert len(bundle.mixed) == 1
    assert bundle.program is not None
    assert bundle.program.key == "clip"
    assert bundle.suggested_title == "clip"


def test_discover_audio_only(tmp_path: Path) -> None:
    root = tmp_path / "audio-only"
    make_audio(root / "audio" / "dana.wav")
    make_audio(root / "audio" / "aviv.wav", frequency=360)

    bundle = discover(root)

    assert bundle.angles == ()
    assert [source.kind for source in bundle.sources] == [KIND_MIC, KIND_MIC]
    assert any("audio-only" in warning for warning in bundle.warnings)


def test_spec_path_escape_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "bundle"
    (root / "angles").mkdir(parents=True)
    make_video(tmp_path / "outside.mp4")
    (root / "episode.toml").write_text(
        'kind = "program"\n\n[[angles]]\nkey = "wide"\npath = "../outside.mp4"\n',
        encoding="utf-8",
    )

    with pytest.raises(BundlePathError):
        discover(root)


def test_multicam_needs_two_angles(tmp_path: Path) -> None:
    root = tmp_path / "bundle"
    make_video(root / "angles" / "wide.mp4")
    (root / "episode.toml").write_text(
        'kind = "multicam"\n\n[[angles]]\nkey = "wide"\npath = "angles/wide.mp4"\n',
        encoding="utf-8",
    )

    with pytest.raises(BundleError, match="at least two angles"):
        discover(root)


def test_unknown_toml_key_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "bundle"
    make_video(root / "angles" / "wide.mp4")
    (root / "episode.toml").write_text(
        'kind = "program"\nbogus = 1\n\n[[angles]]\n'
        'key = "wide"\npath = "angles/wide.mp4"\n',
        encoding="utf-8",
    )

    with pytest.raises(BundleError, match="unknown key"):
        discover(root)


def test_duplicate_angle_key_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "bundle"
    make_video(root / "angles" / "a.mp4")
    make_video(root / "angles" / "b.mp4")
    (root / "episode.toml").write_text(
        'kind = "multicam"\n\n[[angles]]\nkey = "cam"\npath = "angles/a.mp4"\n\n'
        '[[angles]]\nkey = "cam"\npath = "angles/b.mp4"\n',
        encoding="utf-8",
    )

    with pytest.raises(BundleError, match="duplicate angle key"):
        discover(root)


def test_missing_spec_file_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "bundle"
    make_video(root / "angles" / "wide.mp4")
    (root / "episode.toml").write_text(
        'kind = "program"\n\n[[angles]]\nkey = "wide"\npath = "angles/missing.mp4"\n',
        encoding="utf-8",
    )

    with pytest.raises(BundleError, match="missing"):
        discover(root)


def test_mixed_source_shares_the_angle_file(tmp_path: Path) -> None:
    clip = make_video(tmp_path / "clip.mp4", audio=True)

    bundle = discover(clip)

    angle = bundle.angles[0]
    mixed = bundle.mixed[0]
    assert mixed.path == angle.path
    assert mixed.key != angle.key
