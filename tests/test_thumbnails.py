"""Frame thumbnails: PyAV seek/decode, crop geometry, JPEG output, failures.

Fixtures are real clips/images built through the ffmpeg binary (the suite's
media-fixture pattern); the thumbnail code under test never shells out.
"""

from __future__ import annotations

import traceback
from pathlib import Path

import numpy as np
import pytest

from app.media import resources as resources_module
from app.media.thumbnails import (
    ThumbnailError,
    ThumbnailTimeoutError,
    crop_geometry,
    grab_frame,
    write_thumbnail,
    write_thumbnail_async,
)
from tests.media_fixtures import make_image, make_video, require_ffmpeg


def _jpeg_size_and_pixels(path: Path) -> tuple[tuple[int, int], np.ndarray]:
    import av

    container = av.open(str(path))
    try:
        frame = next(container.decode(container.streams.video[0]))
        return (frame.width, frame.height), frame.to_ndarray(format="rgb24")
    finally:
        container.close()


def _clip(tmp_path: Path) -> Path:
    require_ffmpeg()
    return make_video(tmp_path / "clip.mp4", audio=False, duration=3.0, size=(160, 120), fps=10)


# ------------------------------------------------------------------ geometry


def test_crop_geometry_centres_and_clamps() -> None:
    assert crop_geometry(640, 360, cx=0.5, cy=0.5, w=0.2, h=0.2) == (192, 108, 224, 126)
    # A box at the corner is clamped inside the frame.
    crop_w, crop_h, x, y = crop_geometry(100, 100, cx=0.0, cy=1.0, w=0.4, h=0.4)
    assert (crop_w, crop_h) == (60, 60)
    assert (x, y) == (0, 40)
    with pytest.raises(ValueError, match="positive"):
        crop_geometry(0, 100, cx=0.5, cy=0.5, w=0.2, h=0.2)


# ------------------------------------------------------------------ face crops


def test_write_thumbnail_writes_the_crop_at_the_seeked_frame(tmp_path: Path) -> None:
    clip = _clip(tmp_path)
    target = tmp_path / "thumb.jpg"

    write_thumbnail(
        clip,
        target,
        timestamp_s=1.0,
        width=160,
        height=120,
        cx=0.5,
        cy=0.5,
        w=0.5,
        h=0.5,
    )

    assert target.read_bytes()[:2] == b"\xff\xd8"
    (width, height), _pixels = _jpeg_size_and_pixels(target)
    assert (width, height) == crop_geometry(160, 120, cx=0.5, cy=0.5, w=0.5, h=0.5)[:2]


def test_grab_frame_picks_the_first_frame_at_or_after_the_timestamp(
    tmp_path: Path,
) -> None:
    clip = _clip(tmp_path)

    at_zero = grab_frame(clip, 0.0)
    at_one = grab_frame(clip, 1.0)
    past_one = grab_frame(clip, 1.05)

    assert at_zero.time == pytest.approx(0.0, abs=0.051)
    assert at_one.time == pytest.approx(1.0, abs=0.051)
    # 1.05 falls between frames, so the next frame (1.1 s at 10 fps) wins.
    assert past_one.time == pytest.approx(1.1, abs=0.051)


def test_thumbnail_frame_content_changes_with_the_timestamp(tmp_path: Path) -> None:
    clip = _clip(tmp_path)
    early = tmp_path / "early.jpg"
    late = tmp_path / "late.jpg"
    for target, stamp in ((early, 0.0), (late, 2.0)):
        write_thumbnail(
            clip,
            target,
            timestamp_s=stamp,
            width=160,
            height=120,
            cx=0.5,
            cy=0.5,
            w=0.5,
            h=0.5,
        )

    _size, early_pixels = _jpeg_size_and_pixels(early)
    _size, late_pixels = _jpeg_size_and_pixels(late)
    assert early_pixels.shape == late_pixels.shape
    assert not np.array_equal(early_pixels, late_pixels)


async def test_write_thumbnail_async_writes_the_same_crop(tmp_path: Path) -> None:
    clip = _clip(tmp_path)
    target = tmp_path / "async.jpg"

    await write_thumbnail_async(
        clip,
        target,
        timestamp_s=0.5,
        width=160,
        height=120,
        cx=0.5,
        cy=0.5,
        w=0.25,
        h=0.25,
    )

    (width, height), _pixels = _jpeg_size_and_pixels(target)
    assert (width, height) == crop_geometry(160, 120, cx=0.5, cy=0.5, w=0.25, h=0.25)[:2]


def test_write_thumbnail_missing_source_has_no_host_path(tmp_path: Path) -> None:
    missing = tmp_path / "gone.mp4"

    with pytest.raises(ThumbnailError, match="source file is missing") as caught:
        write_thumbnail(
            missing,
            tmp_path / "x.jpg",
            timestamp_s=0.0,
            width=100,
            height=100,
            cx=0.5,
            cy=0.5,
            w=0.5,
            h=0.5,
        )

    assert str(tmp_path) not in str(caught.value)


def test_write_thumbnail_beyond_the_end_fails_without_a_path(tmp_path: Path) -> None:
    clip = _clip(tmp_path)

    with pytest.raises(ThumbnailError, match="no frame at the requested timestamp") as caught:
        write_thumbnail(
            clip,
            tmp_path / "x.jpg",
            timestamp_s=99.0,
            width=160,
            height=120,
            cx=0.5,
            cy=0.5,
            w=0.5,
            h=0.5,
        )

    assert str(tmp_path) not in str(caught.value)


def test_write_thumbnail_corrupt_source_fails_without_a_path(tmp_path: Path) -> None:
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not media at all")

    with pytest.raises(ThumbnailError) as caught:
        write_thumbnail(
            bad,
            tmp_path / "x.jpg",
            timestamp_s=0.0,
            width=100,
            height=100,
            cx=0.5,
            cy=0.5,
            w=0.5,
            h=0.5,
        )

    assert str(tmp_path) not in str(caught.value)


def test_write_thumbnail_rejects_a_frame_smaller_than_reported(tmp_path: Path) -> None:
    clip = _clip(tmp_path)

    with pytest.raises(ThumbnailError, match="does not match"):
        write_thumbnail(
            clip,
            tmp_path / "x.jpg",
            timestamp_s=0.0,
            width=320,
            height=240,
            cx=0.95,
            cy=0.95,
            w=0.5,
            h=0.5,
        )


def _install_failing_av(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    import sys
    from types import SimpleNamespace

    opened: list[str] = []

    def _open(target: object, **_kwargs: object) -> None:
        opened.append(str(target))
        raise RuntimeError(f"cannot open {target}")

    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=_open))
    return opened


def test_grab_frame_opens_url_verbatim_and_redacts_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened = _install_failing_av(monkeypatch)
    url = "https://s3.example.test/bucket/clip.mp4?X-Amz-Signature=SIGNATURESECRET"

    with pytest.raises(ThumbnailError) as caught:
        grab_frame(url, 0.0)

    message = str(caught.value)
    assert opened == [url]
    assert "SIGNATURESECRET" not in message
    assert "X-Amz-Signature" not in message
    assert caught.value.__cause__ is None
    formatted = "".join(traceback.format_exception(caught.value))
    assert "SIGNATURESECRET" not in formatted
    assert "X-Amz-Signature" not in formatted


def test_write_thumbnail_accepts_url_without_missing_source_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    opened = _install_failing_av(monkeypatch)
    url = "https://s3.example.test/bucket/clip.mp4?X-Amz-Signature=SIGNATURESECRET"

    with pytest.raises(ThumbnailError) as caught:
        write_thumbnail(
            url,
            tmp_path / "x.jpg",
            timestamp_s=0.0,
            width=100,
            height=100,
            cx=0.5,
            cy=0.5,
            w=0.5,
            h=0.5,
        )

    message = str(caught.value)
    assert opened == [url]
    assert "source file is missing" not in message
    assert "SIGNATURESECRET" not in message
    assert "X-Amz-Signature" not in message
    assert "x.jpg" in message
    assert caught.value.__cause__ is None
    formatted = "".join(traceback.format_exception(caught.value))
    assert "SIGNATURESECRET" not in formatted
    assert "X-Amz-Signature" not in formatted


def test_grab_frame_url_typeerror_fallback_never_chains_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import SimpleNamespace

    url = "https://s3.example.test/bucket/clip.mp4?X-Amz-Signature=SIGNATURESECRET"
    opened: list[str] = []

    def _open(target: object, **kwargs: object) -> None:
        opened.append(str(target))
        if kwargs:
            raise TypeError(f"unexpected kwargs for {target}")
        raise RuntimeError(f"cannot open {target}")

    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=_open))

    with pytest.raises(ThumbnailError) as caught:
        grab_frame(url, 0.0)

    assert opened == [url, url]
    assert "SIGNATURESECRET" not in str(caught.value)
    assert caught.value.__cause__ is None
    formatted = "".join(traceback.format_exception(caught.value))
    assert "SIGNATURESECRET" not in formatted
    assert "X-Amz-Signature" not in formatted


def test_grab_frame_url_stream_failure_never_chains_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import SimpleNamespace

    url = "https://s3.example.test/bucket/clip.mp4?X-Amz-Signature=SIGNATURESECRET"

    class BadContainer:
        @property
        def streams(self) -> None:
            raise RuntimeError(f"streams exploded for {url}")

        def close(self) -> None:
            pass

    def _open(target: object, **_kwargs: object) -> BadContainer:
        return BadContainer()

    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=_open))

    with pytest.raises(ThumbnailError) as caught:
        grab_frame(url, 0.0)

    assert "SIGNATURESECRET" not in str(caught.value)
    assert caught.value.__cause__ is None
    formatted = "".join(traceback.format_exception(caught.value))
    assert "SIGNATURESECRET" not in formatted
    assert "X-Amz-Signature" not in formatted


def test_write_thumbnail_url_decode_failure_never_chains_cause(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import sys
    from types import SimpleNamespace

    url = "https://s3.example.test/bucket/clip.mp4?X-Amz-Signature=SIGNATURESECRET"

    class BadFrame:
        def to_ndarray(self, format: str | None = None) -> None:
            raise RuntimeError(f"decode exploded for {url}")

    class Packet:
        def decode(self) -> list[BadFrame]:
            return [BadFrame()]

    class Stream:
        type = "video"

    class Container:
        streams = [Stream()]

        def demux(self, _stream: object):
            return iter([Packet()])

        def close(self) -> None:
            pass

    def _open(target: object, **_kwargs: object) -> Container:
        return Container()

    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=_open))

    with pytest.raises(ThumbnailError) as caught:
        write_thumbnail(
            url,
            tmp_path / "x.jpg",
            timestamp_s=0.0,
            width=100,
            height=100,
            cx=0.5,
            cy=0.5,
            w=0.5,
            h=0.5,
        )

    assert "SIGNATURESECRET" not in str(caught.value)
    assert "X-Amz-Signature" not in str(caught.value)
    assert caught.value.__cause__ is None
    formatted = "".join(traceback.format_exception(caught.value))
    assert "SIGNATURESECRET" not in formatted
    assert "X-Amz-Signature" not in formatted


def test_grab_frame_timeout_is_a_thumbnail_timeout(tmp_path: Path) -> None:
    clip = _clip(tmp_path)

    with pytest.raises(ThumbnailTimeoutError, match="took too long"):
        grab_frame(clip, 0.0, timeout_s=0)


# -------------------------------------------------------------- resource thumbs


def test_resource_thumbnail_caps_width_and_never_upscales(tmp_path: Path) -> None:
    require_ffmpeg()
    root = tmp_path / "resources"
    big = make_image(tmp_path / "big.png", size=(800, 600))
    small = make_image(tmp_path / "small.png", size=(160, 120))
    clip = _clip(tmp_path)

    big_thumb = resources_module._write_resource_thumbnail(  # noqa: SLF001
        root, big, "a" * 64
    )
    small_thumb = resources_module._write_resource_thumbnail(  # noqa: SLF001
        root, small, "b" * 64
    )
    video_thumb = resources_module._write_resource_thumbnail(  # noqa: SLF001
        root, clip, "c" * 64
    )

    assert _jpeg_size_and_pixels(big_thumb)[0] == (480, 360)
    assert _jpeg_size_and_pixels(small_thumb)[0] == (160, 120)
    assert _jpeg_size_and_pixels(video_thumb)[0] == (160, 120)
    for thumb in (big_thumb, small_thumb, video_thumb):
        assert thumb.read_bytes()[:2] == b"\xff\xd8"


def test_resource_thumbnail_failure_mapping(tmp_path: Path) -> None:
    require_ffmpeg()
    root = tmp_path / "resources"
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")

    with pytest.raises(resources_module.ThumbnailError, match="could not be decoded"):
        resources_module._write_resource_thumbnail(root, bad, "d" * 64)  # noqa: SLF001
    with pytest.raises(resources_module.ThumbnailError, match="the resource file is missing"):
        resources_module._write_resource_thumbnail(  # noqa: SLF001
            root, tmp_path / "gone.png", "e" * 64
        )


def test_resource_thumbnail_timeout_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    require_ffmpeg()
    clip = _clip(tmp_path)
    monkeypatch.setattr(resources_module, "_THUMBNAIL_TIMEOUT_S", 0.0)

    with pytest.raises(resources_module.ThumbnailError, match="took too long to build"):
        resources_module._write_resource_thumbnail(  # noqa: SLF001
            tmp_path / "resources", clip, "f" * 64
        )
