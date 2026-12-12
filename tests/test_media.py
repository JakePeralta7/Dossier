"""Discovery and probing: spec first, then scan, then a single file."""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

import av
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
from app.media.probe import (
    AudioInfo,
    MediaError,
    ProbeResult,
    ProgramInfo,
    VideoInfo,
    probe,
)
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
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"this is not media")

    with pytest.raises(MediaError):
        probe(bad)


def _ffmpeg(argv: list[str]) -> None:
    subprocess.run(argv, check=True, capture_output=True)


def test_probe_reads_language_disposition_and_titles(tmp_path: Path) -> None:
    require_ffmpeg()
    clip = tmp_path / "titled.mp4"
    _ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=160x120:rate=10:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=300:duration=1",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-map",
            "2:a",
            "-ac:a:0",
            "2",
            "-metadata:s:a:0",
            "handler_name=Program Mix",
            "-metadata:s:a:0",
            "language=eng",
            "-metadata:s:a:1",
            "handler_name=Illor",
            "-metadata:s:a:1",
            "language=heb",
            "-disposition:a:0",
            "default",
            "-disposition:a:1",
            "comment",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(clip),
        ]
    )

    result = probe(clip)

    assert result.video is not None
    assert result.video.language == "und"
    assert result.video.disposition == frozenset({"default"})
    assert result.audio is not None
    assert result.audio.title == "Program Mix"
    assert result.audio.language == "eng"
    assert result.audio.disposition == frozenset({"default"})
    assert result.extra_audio_streams[0].title == "Illor"
    assert result.extra_audio_streams[0].language == "heb"
    assert result.extra_audio_streams[0].disposition == frozenset({"comment"})


def test_probe_reads_mpegts_programs(tmp_path: Path) -> None:
    require_ffmpeg()
    clip = tmp_path / "program.mts"
    _ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=160x120:rate=10:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(clip),
        ]
    )

    result = probe(clip)

    assert result.programs == (
        ProgramInfo(
            program_id=1,
            video_stream_indices=(0,),
            audio_stream_indices=(1,),
        ),
    )
    # Containers without programmes simply report none.
    assert probe(make_video(tmp_path / "clip.mp4", audio=True)).programs == ()


def test_probe_ignores_attached_picture_cover_art(tmp_path: Path) -> None:
    require_ffmpeg()
    clip = tmp_path / "cover.mp3"
    _ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=330:duration=1",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:size=64x64:rate=1:duration=1",
            "-map",
            "0:a",
            "-map",
            "1:v",
            "-c:a",
            "libmp3lame",
            "-c:v",
            "mjpeg",
            "-disposition:v",
            "attached_pic",
            "-frames:v",
            "1",
            str(clip),
        ]
    )

    result = probe(clip)

    # The cover is a video stream flagged attached_pic, never the picture.
    assert result.video is None
    assert result.extra_video_streams == ()
    assert result.audio is not None
    assert result.audio.codec == "mp3"


def test_probe_times_out_on_a_hanging_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip = make_video(tmp_path / "clip.mp4", audio=True)

    def hanging_open(*_args: object, **_kwargs: object) -> None:
        time.sleep(30)

    monkeypatch.setattr(av, "open", hanging_open)

    started = time.monotonic()
    with pytest.raises(MediaError, match="timed out"):
        probe(clip, timeout_s=0.25)
    assert time.monotonic() - started < 10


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
    # The embedded mix shares the angle's file under its own key.
    angle = bundle.angles[0]
    mixed = bundle.mixed[0]
    assert mixed.path == angle.path
    assert mixed.key != angle.key


def test_discover_audio_only(tmp_path: Path) -> None:
    root = tmp_path / "audio-only"
    make_audio(root / "audio" / "dana.wav")
    make_audio(root / "audio" / "aviv.wav", frequency=360)

    bundle = discover(root)

    assert bundle.angles == ()
    assert [source.kind for source in bundle.sources] == [KIND_MIC, KIND_MIC]
    assert any("audio-only" in warning for warning in bundle.warnings)


def test_duplicate_mic_files_collapse_with_a_warning(tmp_path: Path) -> None:
    root = tmp_path / "audio-only"
    original = make_audio(root / "audio" / "dana.wav")
    shutil.copyfile(original, root / "audio" / "dana-copy.wav")

    bundle = discover(root)

    assert [source.kind for source in bundle.sources] == [KIND_MIC]
    warnings = " ".join(bundle.warnings)
    assert "dana.wav" in warnings
    assert "dana-copy.wav" in warnings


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


def test_discover_excludes_the_owning_programs_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Program-owned audio is never a microphone; unlisted video → first program."""

    import app.media.bundle as bundle_module

    path = tmp_path / "synthetic.mkv"
    path.write_bytes(b"x")
    holder: dict[str, ProbeResult] = {}

    def result_for(video_index: int) -> ProbeResult:
        return ProbeResult(
            path=path.resolve(),
            format_name="matroska,webm",
            duration_s=1.0,
            size_bytes=1,
            video=VideoInfo(
                index=video_index, codec="h264", width=1, height=1, fps=1.0
            ),
            audio=AudioInfo(index=1, codec="aac", sample_rate=48000, channels=2),
            extra_audio_streams=(
                AudioInfo(index=3, codec="aac", sample_rate=48000, channels=1),
            ),
            programs=(
                ProgramInfo(
                    program_id=1,
                    video_stream_indices=(0,),
                    audio_stream_indices=(1,),
                ),
                ProgramInfo(
                    program_id=2,
                    video_stream_indices=(2,),
                    audio_stream_indices=(3,),
                ),
            ),
        )

    monkeypatch.setattr(bundle_module, "probe", lambda _path: holder["result"])

    # Video 2 belongs to program 2 (audio 3): stream 1 is the microphone.
    holder["result"] = result_for(2)
    bundle = discover(path)
    assert [source.stream_index for source in bundle.mics] == [1]

    # A video no program lists falls back to the first program (audio 1).
    holder["result"] = result_for(99)
    bundle = discover(path)
    assert [source.stream_index for source in bundle.mics] == [3]


def _program_only_result(path: Path) -> ProbeResult:
    """One program owning every audio stream: no microphone candidates."""

    return ProbeResult(
        path=path.resolve(),
        format_name="mp4",
        duration_s=1.0,
        size_bytes=1,
        video=VideoInfo(
            index=0,
            codec="h264",
            width=160,
            height=120,
            fps=10.0,
            disposition=frozenset({"default"}),
        ),
        audio=AudioInfo(
            index=1,
            codec="aac",
            sample_rate=48000,
            channels=2,
            title="Program Mix",
            disposition=frozenset({"default"}),
        ),
        extra_audio_streams=(
            AudioInfo(index=2, codec="aac", sample_rate=48000, channels=1),
        ),
        programs=(
            ProgramInfo(
                program_id=1,
                video_stream_indices=(0,),
                audio_stream_indices=(1, 2),
            ),
        ),
    )


def test_discover_keeps_a_person_track_the_program_group_owns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A camera with isolated tracks and no mix names its first track after a person.

    That stream belongs to the program group but is still a microphone; treating
    it as the mix silently drops one speaker from the roster.
    """

    import app.media.bundle as bundle_module

    path = tmp_path / "synthetic.mov"
    path.write_bytes(b"x")
    result = ProbeResult(
        path=path.resolve(),
        format_name="mov",
        duration_s=1.0,
        size_bytes=1,
        video=VideoInfo(
            index=0,
            codec="hevc",
            width=1,
            height=1,
            fps=1.0,
            disposition=frozenset({"default"}),
        ),
        audio=AudioInfo(
            index=1, codec="pcm_s24le", sample_rate=48000, channels=1, title="Illor"
        ),
        extra_audio_streams=(
            AudioInfo(index=2, codec="pcm_s24le", sample_rate=48000, channels=1, title="Vered"),
            AudioInfo(index=3, codec="pcm_s24le", sample_rate=48000, channels=1, title="Shani"),
        ),
        programs=(
            ProgramInfo(
                program_id=1,
                video_stream_indices=(0,),
                audio_stream_indices=(1,),
            ),
        ),
    )
    monkeypatch.setattr(bundle_module, "probe", lambda _path: result)

    bundle = discover(path)

    assert [source.stream_index for source in bundle.mics] == [1, 2, 3]
    assert [source.key for source in bundle.mics] == ["illor", "vered", "shani"]
    assert any("no separate program mix" in warning for warning in bundle.warnings)


def test_a_mix_titled_stream_is_never_a_microphone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.media.bundle as bundle_module

    path = tmp_path / "synthetic.mov"
    path.write_bytes(b"x")
    result = ProbeResult(
        path=path.resolve(),
        format_name="mov",
        duration_s=1.0,
        size_bytes=1,
        video=VideoInfo(index=0, codec="hevc", width=1, height=1, fps=1.0),
        audio=AudioInfo(
            index=1,
            codec="pcm_s24le",
            sample_rate=48000,
            channels=2,
            title="Program Mix",
            disposition=frozenset({"default"}),
        ),
        extra_audio_streams=(
            AudioInfo(
                index=2, codec="pcm_s24le", sample_rate=48000, channels=2, title="Mixdown"
            ),
        ),
    )
    monkeypatch.setattr(bundle_module, "probe", lambda _path: result)

    bundle = discover(path)

    assert bundle.mics == ()
    assert [source.stream_index for source in bundle.mixed] == [1]


@pytest.mark.parametrize("layout", ["file", "scan"])
def test_program_audio_without_candidates_keeps_the_mixed_path(
    layout: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.media.bundle as bundle_module

    if layout == "file":
        path = tmp_path / "clip.mp4"
        target = path
    else:
        root = tmp_path / "bundle"
        (root / "angles").mkdir(parents=True)
        path = root / "angles" / "cam0.mp4"
        target = root
    path.write_bytes(b"x")
    result = _program_only_result(path)
    monkeypatch.setattr(bundle_module, "probe", lambda _path: result)

    bundle = discover(target)

    assert bundle.mics == ()
    assert [source.stream_index for source in bundle.mixed] == [1]
