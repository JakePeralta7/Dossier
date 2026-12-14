"""Discovery and probing: spec first, then scan, then a single file."""

from __future__ import annotations

import shutil
import subprocess
import time
import traceback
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
from tests.media_fixtures import (
    make_audio,
    make_bundle,
    make_sum_mix_multitrack_video,
    make_video,
    require_ffmpeg,
)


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


def _install_failing_av(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    import sys
    from types import SimpleNamespace

    opened: list[str] = []

    def _open(target: object, **_kwargs: object) -> None:
        opened.append(str(target))
        raise RuntimeError(f"moov atom not found while opening {target}")

    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=_open))
    return opened


def test_probe_url_error_never_leaks_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened = _install_failing_av(monkeypatch)
    url = "https://s3.example.test/bucket/master.mov?X-Amz-Signature=SIGNATURESECRET"

    with pytest.raises(MediaError) as caught:
        probe(url)

    message = str(caught.value)
    assert opened == [url]
    assert "master.mov" in message
    assert "SIGNATURESECRET" not in message
    assert "X-Amz-Signature" not in message
    assert caught.value.__cause__ is None
    formatted = "".join(traceback.format_exception(caught.value))
    assert "SIGNATURESECRET" not in formatted
    assert "X-Amz-Signature" not in formatted


async def test_probe_async_passes_url_verbatim(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.media.probe import probe_async

    opened = _install_failing_av(monkeypatch)
    url = "https://s3.example.test/bucket/master.mov?X-Amz-Signature=SIGNATURESECRET"

    with pytest.raises(MediaError) as caught:
        await probe_async(url)

    assert opened == [url]
    assert "SIGNATURESECRET" not in str(caught.value)
    assert caught.value.__cause__ is None
    formatted = "".join(traceback.format_exception(caught.value))
    assert "SIGNATURESECRET" not in formatted
    assert "X-Amz-Signature" not in formatted



def test_probe_url_describe_error_never_leaks_signature_or_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import SimpleNamespace

    url = "https://s3.example.test/bucket/master.mov?X-Amz-Signature=SIGNATURESECRET"

    class EvilIndex:
        def __int__(self) -> int:
            raise RuntimeError(f"index exploded for {url}")

    class EvilStream:
        index = EvilIndex()
        type = "video"
        id = 1

    class FakeContainer:
        format = None
        duration = 1_000_000
        size = 0
        streams = [EvilStream()]

        def close(self) -> None:
            pass

    opened: list[str] = []

    def _open(target: object, **_kwargs: object) -> FakeContainer:
        opened.append(str(target))
        return FakeContainer()

    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=_open))

    with pytest.raises(MediaError) as caught:
        probe(url)

    assert opened == [url]
    assert "master.mov" in str(caught.value)
    assert "SIGNATURESECRET" not in str(caught.value)
    assert caught.value.__cause__ is None
    formatted = "".join(traceback.format_exception(caught.value))
    assert "SIGNATURESECRET" not in formatted
    assert "X-Amz-Signature" not in formatted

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


def _three_stream_result(path: Path, *, titles: tuple[str, ...]) -> ProbeResult:
    return ProbeResult(
        path=path.resolve(),
        format_name="mov",
        duration_s=1.0,
        size_bytes=1,
        video=VideoInfo(
            index=0,
            codec="hevc",
            width=160,
            height=120,
            fps=10.0,
            disposition=frozenset({"default"}),
        ),
        audio=AudioInfo(
            index=1,
            codec="pcm_s24le",
            sample_rate=48000,
            channels=1,
            title=titles[0],
            disposition=frozenset({"default"}),
        ),
        extra_audio_streams=(
            AudioInfo(
                index=2, codec="pcm_s24le", sample_rate=48000, channels=1, title=titles[1]
            ),
            AudioInfo(
                index=3, codec="pcm_s24le", sample_rate=48000, channels=1, title=titles[2]
            ),
        ),
        programs=(
            ProgramInfo(
                program_id=1,
                video_stream_indices=(0,),
                audio_stream_indices=(1,),
            ),
        ),
    )


def test_discover_splits_streams_by_the_content_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mix is whichever stream reconstructs the others; names are only keys."""

    import app.media.bundle as bundle_module
    from app.media.mix_detect import MixVerdict

    path = tmp_path / "synthetic.mov"
    path.write_bytes(b"x")
    result = _three_stream_result(path, titles=("Program Mix", "Illor", "Vered"))
    monkeypatch.setattr(bundle_module, "probe", lambda _path: result)
    monkeypatch.setattr(
        bundle_module,
        "detect_mix_streams",
        lambda _path, _indexes: MixVerdict(1, reason="stream 1 reconstructs the others"),
    )

    bundle = discover(path)

    assert [
        (source.kind, source.stream_index)
        for source in bundle.sources
        if source.kind != "angle"
    ] == [("mixed", 1), ("mic", 2), ("mic", 3)]
    assert [source.key for source in bundle.mics] == ["illor", "vered"]
    assert any("reconstructs the others" in warning for warning in bundle.warnings)


def test_discover_keeps_every_stream_when_no_mix_is_detected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Isolated tracks that do not reconstruct each other are all microphones.

    A person-titled stream in the program group is not evidence of a mix.
    """

    import app.media.bundle as bundle_module
    from app.media.mix_detect import MixVerdict

    path = tmp_path / "synthetic.mov"
    path.write_bytes(b"x")
    result = _three_stream_result(path, titles=("Illor", "Vered", "Shani"))
    monkeypatch.setattr(bundle_module, "probe", lambda _path: result)
    monkeypatch.setattr(
        bundle_module,
        "detect_mix_streams",
        lambda _path, _indexes: MixVerdict(None, reason="no stream reconstructs the others"),
    )

    bundle = discover(path)

    assert [
        source.kind for source in bundle.sources if source.kind != "angle"
    ] == ["mic", "mic", "mic"]
    assert [source.stream_index for source in bundle.mics] == [1, 2, 3]
    assert [source.key for source in bundle.mics] == ["illor", "vered", "shani"]
    assert bundle.mixed == ()


def test_discover_falls_back_to_all_mics_when_comparison_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A decode failure must never drop a stream from the roster."""

    import app.media.bundle as bundle_module
    from app.media.probe import MediaError

    path = tmp_path / "synthetic.mov"
    path.write_bytes(b"x")
    result = _three_stream_result(path, titles=("Illor", "Vered", "Shani"))
    monkeypatch.setattr(bundle_module, "probe", lambda _path: result)

    def boom(_path: Path, _indexes: object) -> object:
        raise MediaError("invalid media data")

    monkeypatch.setattr(bundle_module, "detect_mix_streams", boom)

    bundle = discover(path)

    assert [
        source.kind for source in bundle.sources if source.kind != "angle"
    ] == ["mic", "mic", "mic"]
    assert any("could not compare the audio tracks" in warning for warning in bundle.warnings)


def _single_audio_stream_result(path: Path) -> ProbeResult:
    """One audio stream: no comparison is possible, so it is the mix."""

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
        programs=(
            ProgramInfo(
                program_id=1,
                video_stream_indices=(0,),
                audio_stream_indices=(1,),
            ),
        ),
    )


def test_discover_uses_the_verdict_for_a_titled_mix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A titled mix is excluded because the content proves it, not because of the title."""

    import app.media.bundle as bundle_module
    from app.media.mix_detect import MixVerdict

    path = tmp_path / "synthetic.mov"
    path.write_bytes(b"x")
    result = _three_stream_result(path, titles=("Program Mix", "Illor", "Vered"))
    monkeypatch.setattr(bundle_module, "probe", lambda _path: result)
    monkeypatch.setattr(
        bundle_module,
        "detect_mix_streams",
        lambda _path, _indexes: MixVerdict(1, reason="stream 1 reconstructs the others"),
    )

    bundle = discover(path)

    assert [
        (source.kind, source.stream_index)
        for source in bundle.sources
        if source.kind != "angle"
    ] == [("mixed", 1), ("mic", 2), ("mic", 3)]
    assert [source.key for source in bundle.mixed] == ["program-mix"]


def test_a_real_derived_mix_is_found_in_the_container(tmp_path: Path) -> None:
    """The classifier decodes aligned windows and finds a real sum mix."""

    from app.media.mix_detect import detect_mix_streams

    clip = make_sum_mix_multitrack_video(tmp_path / "mix.mov", duration=30.0)
    result = probe(clip)

    verdict = detect_mix_streams(clip, [stream.index for stream in result.audio_streams])

    assert verdict.mix_index is not None
    # The mix is the first audio stream the fixture muxed.
    assert verdict.mix_index == result.audio_streams[0].index
    assert verdict.scores[verdict.mix_index].r2 >= 0.95


@pytest.mark.parametrize("layout", ["file", "scan"])
def test_a_single_audio_stream_is_the_mixed_source(
    layout: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing to compare: the file's only stream is the program mix."""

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
    result = _single_audio_stream_result(path)
    monkeypatch.setattr(bundle_module, "probe", lambda _path: result)

    bundle = discover(target)

    assert bundle.mics == ()
    # A single-file bundle keeps the file as the mix (no stream index); the
    # scan path names the program stream it selected.
    expected = [None] if layout == "file" else [1]
    assert [source.stream_index for source in bundle.mixed] == expected

def test_error_reason_strips_query_tail() -> None:
    from app.media.probe import _error_reason

    source = "https://store.example.test/clip.mp4?X-Amz-Signature=SOURCESECRET"
    foreign = "https://other.example.test/clip.mp4?X-Amz-Signature=FOREIGNSECRET"
    reason = _error_reason(RuntimeError(f"failed to open {foreign} badly"), source)
    assert "?" not in reason
    assert "FOREIGNSECRET" not in reason
    assert "X-Amz-Signature" not in reason

    class StrErr(Exception):
        strerror = "cannot open https://other.example.test/c.mp4?sig=STRSECRET"

    reason = _error_reason(StrErr(), source)
    assert "?" not in reason
    assert "STRSECRET" not in reason


def test_failure_reason_strips_query_tail() -> None:
    from app.media.thumbnails import _failure_reason

    source = "https://store.example.test/clip.mp4?X-Amz-Signature=SOURCESECRET"
    foreign = "https://other.example.test/clip.mp4?X-Amz-Signature=FOREIGNSECRET"
    reason = _failure_reason(RuntimeError(f"failed to open {foreign} badly"), source)
    assert "?" not in reason
    assert "FOREIGNSECRET" not in reason
    assert "X-Amz-Signature" not in reason

    class StrErr(Exception):
        strerror = "cannot open https://other.example.test/c.mp4?sig=STRSECRET"

    reason = _failure_reason(StrErr(), source)
    assert "?" not in reason
    assert "STRSECRET" not in reason