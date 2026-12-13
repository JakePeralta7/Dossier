"""Browser proxies: the PyAV encode, a verified sidecar and the stream gate.

The web editor can only play H.264/AAC with faststart, so every non-conforming
source gets a proxy: H.264 8-bit 4:2:0 at most ``proxy_max_width`` wide, the
source frame rate passed through unchanged, and AAC audio, written with the
moov atom first. The proxy is only usable when its timebase matches the source:
the sidecar records both probes, and the gate rejects a proxy whose streams,
rate, duration or start offset drifted.

Encoding runs in-process through PyAV (libx264/AAC): packets are demuxed,
decoded, scaled and re-encoded in one pass. There is no subprocess to kill on
timeout or cancellation, so the packet loop checks a deadline and a cancel
event instead; a failed encode removes the partial target. ``av`` is imported
lazily inside the encode helpers, so importing this module stays light.

Nothing here decides where a proxy lives; the service owns the workspace
paths, the reuse check and the atomic replacement. Errors never carry a host
path.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import time
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from fractions import Fraction
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO
from uuid import uuid4

import anyio
import numpy as np

from app.config import settings
from app.core.exceptions import StorageError
from app.media.probe import (
    AudioInfo,
    MediaError,
    ProbeResult,
    ProgramInfo,
    VideoInfo,
)

if TYPE_CHECKING:
    from app.storage.base import ObjectHead, ObjectStore

SIDECAR_VERSION = 1
# Probed rates are rounded to three decimals.
FPS_TOLERANCE = 0.01
# Timestamp arithmetic on rounded seconds needs a little room.
TIME_SLACK_S = 0.001
_FALLBACK_FPS = 25.0


class ProxyError(Exception):
    """A proxy could not be produced or does not match its source."""


# Full-range (pc) sources are converted to limited (tv) range by scaling the
# samples themselves: the old CLI's ``-color_range tv`` both retagged and
# converted (white 255 -> ~235). Relying on the scaler for that is fragile
# (its same-layout fast path and int-range handling can retag without
# scaling), so the conversion is spelled out with lookup tables
# (Y: 16..235, chroma: 16..240) applied plane by plane after normalizing any
# non-8-bit/non-planar layout to 8-bit planar YUV at full range. A format
# that cannot be normalized is rejected, never silently retagged.
_LEVELS = np.arange(256, dtype=np.float64)
_LUMA_FULL_TO_LIMITED = np.rint(
    _LEVELS * (219.0 / 255.0) + 16.0
).clip(0, 255).astype(np.uint8)
_CHROMA_FULL_TO_LIMITED = np.rint(
    (_LEVELS - 128.0) * (219.0 / 255.0) + 128.0
).clip(0, 255).astype(np.uint8)
# AVColorRange.JPEG (full range) as the raw integer libav reports.
_COLOR_RANGE_FULL = 2
_COLOR_RANGE_LIMITED = 1
_ATTACHED_PIC = 0x400


def _failure_reason(exc: BaseException, path: Path) -> str:
    """The exception's short reason, without the host path it may carry."""

    strerror = getattr(exc, "strerror", None)
    if isinstance(strerror, str) and strerror.strip():
        return strerror.strip()
    message = str(exc).strip()
    for candidate in {str(path), path.as_posix()}:
        message = message.replace(candidate, "")
    message = re.sub(r"\s+", " ", message).strip(" :'\"")
    return message or "invalid media data"


def _check_bounds(deadline: float | None, cancel_event: threading.Event | None) -> None:
    """Abort the encode once cancelled or past ``deadline`` (checked per packet)."""

    if cancel_event is not None and cancel_event.is_set():
        raise ProxyError("the proxy encode was cancelled")
    if deadline is not None and time.monotonic() >= deadline:
        raise ProxyError("the proxy encode timed out")


def _is_attached_pic(stream: Any) -> bool:
    disposition = getattr(stream, "disposition", None)
    if isinstance(disposition, Mapping):
        return bool(disposition.get("attached_pic"))
    if type(disposition) is int:
        return bool(disposition & _ATTACHED_PIC)
    try:
        return any(
            member == "attached_pic" or getattr(member, "name", None) == "attached_pic"
            for member in disposition or ()
        )
    except Exception:  # noqa: BLE001 - an unreadable disposition counts as absent
        return False


def _stream_kind(stream: Any) -> str:
    return str(getattr(stream, "type", "") or "").lower().rsplit(".", 1)[-1]


def _is_stream(packet_stream: Any, stream: Any) -> bool:
    """Whether a demuxed packet belongs to ``stream`` (identity, else index)."""

    if stream is None or packet_stream is None:
        return False
    if packet_stream is stream:
        return True
    index = getattr(packet_stream, "index", None)
    return index is not None and index == getattr(stream, "index", None)


def _select_stream(container: Any, index: int | None, kind: str) -> Any | None:
    """The stream at ``index`` if it is ``kind``, else the first of ``kind``.

    The probed index is authoritative (the probe's first video/audio stream);
    the fallback covers a container whose indices moved since the probe.
    """

    streams = list(container.streams)
    if index is not None:
        for stream in streams:
            if getattr(stream, "index", None) == index and _stream_kind(stream) == kind:
                return stream
    for stream in streams:
        if _stream_kind(stream) == kind and not _is_attached_pic(stream):
            return stream
    return None


def _output_rate(stream: Any, fallback_fps: float) -> Fraction:
    """The output frame rate: the source stream's own average rate if it has one."""

    for name in ("average_rate", "base_rate"):
        value = getattr(stream, name, None)
        if value:
            try:
                rate = Fraction(value)
            except (TypeError, ValueError, ZeroDivisionError):
                continue
            if rate > 0:
                return rate
    if fallback_fps and fallback_fps > 0:
        return Fraction(fallback_fps).limit_denominator(1001)
    return Fraction(_FALLBACK_FPS)


# ------------------------------------------------------------------ encoding


def proxy_dimensions(video: VideoInfo, *, max_width: int) -> tuple[int, int]:
    """The proxy frame size: bounded width, aspect kept, both sides even.

    yuv420p needs even dimensions; rounding down by at most one pixel keeps the
    picture inside the source frame instead of padding it.
    """

    if video.width <= 0 or video.height <= 0:
        raise ProxyError("the source has no readable video dimensions")
    width = min(max_width, video.width)
    height = round(video.height * width / video.width)
    width -= width % 2
    height -= height % 2
    if width < 2 or height < 2:
        raise ProxyError(
            f"the source {video.width}x{video.height} is too small for a proxy"
        )
    return width, height


def _limit_full_range(frame: Any) -> Any:
    """A limited-range copy of a full-range 8-bit planar YUV frame.

    Destination planes are written through a padded ``(height, line_size)``
    buffer: odd sizes pad the stride, and writing width-packed rows would
    either overflow the plane or shift every row after the first.
    """

    import av

    name = str(frame.format.name)
    out_name = name.replace("yuvj", "yuv", 1) if name.startswith("yuvj") else name
    limited = av.VideoFrame(frame.width, frame.height, out_name)
    for index, (source_plane, dest_plane) in enumerate(
        zip(frame.planes, limited.planes, strict=True)
    ):
        plane = np.frombuffer(memoryview(source_plane), dtype=np.uint8).reshape(
            source_plane.height, source_plane.line_size
        )[:, : source_plane.width]
        lut = _LUMA_FULL_TO_LIMITED if index == 0 else _CHROMA_FULL_TO_LIMITED
        padded = np.zeros(
            (dest_plane.height, dest_plane.line_size), dtype=np.uint8
        )
        padded[:, : dest_plane.width] = lut[plane]
        dest_plane.update(padded.tobytes())
    with suppress(Exception):
        limited.color_range = _COLOR_RANGE_LIMITED
    return limited


def _is_8bit_planar_yuv(name: str) -> bool:
    """Whether ``name`` is an 8-bit planar YUV layout the LUT can scale directly."""

    return name.startswith("yuv") and not any(
        depth in name for depth in ("10", "12", "16")
    )


def _is_full_range(frame: Any) -> bool:
    """Whether the frame's samples are full-range (pc).

    The ``yuvj`` formats are full-range by definition even when the stream
    carries no range tag; every other layout needs an explicit JPEG tag.
    """

    if str(frame.format.name).startswith("yuvj"):
        return True
    color_range = getattr(frame, "color_range", None)
    return color_range is not None and int(color_range) == _COLOR_RANGE_FULL


def _convert_full_range(frame: Any) -> Any:
    """A limited-range copy of any full-range frame, at any depth/layout.

    8-bit planar layouts scale in place. Anything else (10-bit, semi-planar
    like nv12, …) is first normalized to 8-bit planar yuv444p *at full
    range* — the range-preserving reformat neither scales nor retags to
    limited — and then scaled by the same LUT. A layout that cannot be
    normalized is rejected outright: retagging full-range samples as
    limited would ship a washed-out proxy the gate cannot see.
    """

    if _is_8bit_planar_yuv(str(frame.format.name)):
        return _limit_full_range(frame)
    try:
        normalized = frame.reformat(format="yuv444p", dst_color_range="JPEG")
    except Exception as exc:
        raise ProxyError(
            "the full-range source format "
            f"{str(frame.format.name)!r} cannot be converted for a proxy"
        ) from exc
    return _limit_full_range(normalized)


def _proxy_video_frame(frame: Any, width: int, height: int) -> Any:
    """One decoded frame as limited-range yuv420p at the proxy size.

    Full-range sources have their samples converted first (see
    :func:`_convert_full_range`); every source is then scaled/converted with
    the destination tagged limited range. Timestamps are the caller's to set:
    this returns a frame to stamp with the source frame's own pts.
    """

    if _is_full_range(frame):
        frame = _convert_full_range(frame)
    converted = frame.reformat(
        width=width, height=height, format="yuv420p", dst_color_range="MPEG"
    )
    with suppress(Exception):
        converted.color_range = _COLOR_RANGE_LIMITED
    return converted


def _open_input(path: Path, timeout_s: float) -> Any:
    import av

    try:
        return av.open(str(path), metadata_errors="ignore", timeout=timeout_s)
    except TypeError:
        return av.open(str(path))


def _open_output(path: Path) -> Any:
    """Open the mp4 output with the moov atom first (faststart)."""

    import av

    try:
        return av.open(
            str(path), mode="w", format="mp4", options={"movflags": "+faststart"}
        )
    except TypeError:
        return av.open(str(path), mode="w", format="mp4")


def _encode_proxy_sync(
    source: Path,
    target: Path,
    probe: ProbeResult,
    *,
    max_width: int,
    crf: int,
    audio_bitrate_k: int,
    timeout_s: float,
    cancel_event: threading.Event | None = None,
) -> None:
    """Encode one browser-safe proxy in-process; blocking.

    The first video and first audio stream (by the probe's indices) are kept;
    subtitles, data and extra audio never reach the proxy, and no source
    metadata is copied. Video is libx264 at ``crf``/``veryfast``, scaled to
    :func:`proxy_dimensions`, yuv420p limited range, with source timestamps
    passed through (the output timebase is the source stream's). Audio is AAC
    at the source rate/layout. The packet loop checks ``cancel_event`` and
    the deadline on every packet, and any failure removes the partial target.
    """

    import av

    if probe.video is None and probe.audio is None:
        raise ProxyError("the source has no audio or video stream")
    dimensions = (
        proxy_dimensions(probe.video, max_width=max_width)
        if probe.video is not None
        else None
    )
    deadline = time.monotonic() + timeout_s
    _check_bounds(deadline, cancel_event)

    source_path = Path(source)
    target_path = Path(target)
    in_container: Any = None
    out_container: Any = None

    def _close_all() -> None:
        for container in (out_container, in_container):
            if container is not None:
                with suppress(Exception):
                    container.close()

    try:
        try:
            in_container = _open_input(source_path, timeout_s)
        except Exception as exc:
            raise ProxyError(
                f"could not encode the proxy: {_failure_reason(exc, source_path)}"
            ) from exc
        in_video = (
            _select_stream(
                in_container,
                probe.video.index if probe.video is not None else None,
                "video",
            )
            if probe.video is not None
            else None
        )
        if probe.video is not None and in_video is None:
            raise ProxyError("the source has no video stream")
        in_audio = (
            _select_stream(
                in_container,
                probe.audio.index if probe.audio is not None else None,
                "audio",
            )
            if probe.audio is not None
            else None
        )
        if probe.audio is not None and in_audio is None:
            raise ProxyError("the source has no audio stream")

        out_container = _open_output(target_path)
        out_video: Any = None
        video_fallback_pts = 0
        video_pts_step = 1
        if in_video is not None and dimensions is not None:
            rate = _output_rate(
                in_video, probe.video.fps if probe.video is not None else 0.0
            )
            out_video = out_container.add_stream(
                "libx264",
                rate=rate,
                options={"crf": str(crf), "preset": "veryfast"},
            )
            out_video.width, out_video.height = dimensions
            out_video.pix_fmt = "yuv420p"
            if getattr(in_video, "time_base", None) is not None:
                out_video.time_base = in_video.time_base
                step = Fraction(in_video.time_base) / rate
                video_pts_step = max(1, round(step))
            with suppress(Exception):
                out_video.codec_context.color_range = _COLOR_RANGE_LIMITED

        out_audio: Any = None
        audio_rate = 0
        audio_layout = "mono"
        if in_audio is not None:
            audio_context = in_audio.codec_context
            audio_rate = int(getattr(audio_context, "sample_rate", 0) or 0)
            if audio_rate <= 0:
                raise ProxyError("the source audio has no readable sample rate")
            layout = getattr(audio_context, "layout", None)
            audio_layout = str(getattr(layout, "name", "") or "")
            channels = int(getattr(audio_context, "channels", 0) or 0)
            if not audio_layout or re.fullmatch(r"\d+ channels", audio_layout):
                # Unnamed layouts (a WAV's "1 channels") are rejected by the
                # AAC encoder; the canonical names for 1/2 channels are not.
                audio_layout = {1: "mono", 2: "stereo"}.get(
                    channels,
                    "stereo" if channels > 2 else "mono",
                )
            out_audio = out_container.add_stream(
                "aac", rate=audio_rate, layout=audio_layout
            )
            out_audio.bit_rate = int(audio_bitrate_k) * 1000
            out_audio.time_base = Fraction(1, audio_rate)
        # Decoded audio is normalised to the encoder's planar float layout
        # through a resampler (identity when the source already matches).
        audio_resampler = (
            av.AudioResampler(format="fltp", layout=audio_layout, rate=audio_rate)
            if out_audio is not None
            else None
        )

        streams = [s for s in (in_video, in_audio) if s is not None]
        video_frames = 0
        audio_frames = 0
        audio_samples: int | None = None
        decode_error: BaseException | None = None
        demux_error: BaseException | None = None
        packet_iter = iter(in_container.demux(streams))
        while True:
            try:
                packet = next(packet_iter)
            except StopIteration:
                break
            except Exception as exc:  # noqa: BLE001 - partial encode is gated later
                demux_error = exc
                break
            _check_bounds(deadline, cancel_event)
            packet_stream = packet.stream
            if (
                in_video is not None
                and _is_stream(packet_stream, in_video)
                and out_video is not None
                and dimensions is not None
            ):
                try:
                    decoded = packet.decode()
                except Exception as exc:  # noqa: BLE001 - skip this packet
                    decode_error = decode_error or exc
                    continue
                for frame in decoded:
                    converted = _proxy_video_frame(frame, dimensions[0], dimensions[1])
                    pts = frame.best_effort_timestamp
                    if pts is None:
                        pts = frame.pts
                    if pts is None:
                        pts = video_fallback_pts
                    converted.pts = int(pts)
                    video_fallback_pts = int(pts) + video_pts_step
                    converted.time_base = in_video.time_base
                    for encoded in out_video.encode(converted):
                        out_container.mux(encoded)
                    video_frames += 1
            elif (
                in_audio is not None
                and _is_stream(packet_stream, in_audio)
                and out_audio is not None
                and audio_resampler is not None
            ):
                try:
                    decoded = packet.decode()
                except Exception as exc:  # noqa: BLE001 - skip this packet
                    decode_error = decode_error or exc
                    continue
                for frame in decoded:
                    if frame.samples <= 0:
                        continue
                    if audio_samples is None:
                        stamp = frame.best_effort_timestamp
                        if stamp is None:
                            stamp = frame.pts
                        tb = frame.time_base or in_audio.time_base
                        start_s = (
                            float(stamp) * float(tb)
                            if stamp is not None and tb
                            else 0.0
                        )
                        audio_samples = int(round(start_s * audio_rate))
                    for converted in audio_resampler.resample(frame):
                        if converted.samples <= 0:
                            continue
                        converted.pts = audio_samples
                        converted.time_base = Fraction(1, audio_rate)
                        audio_samples += converted.samples
                        for encoded in out_audio.encode(converted):
                            out_container.mux(encoded)
                        audio_frames += 1
        # Flush the resampler tail before judging whether audio was encoded.
        if (
            out_audio is not None
            and audio_resampler is not None
            and audio_samples is not None
        ):
            for converted in audio_resampler.resample(None):
                if converted.samples <= 0:
                    continue
                converted.pts = audio_samples
                converted.time_base = Fraction(1, audio_rate)
                audio_samples += converted.samples
                for encoded in out_audio.encode(converted):
                    out_container.mux(encoded)
                audio_frames += 1
        failure = decode_error or demux_error
        if in_video is not None and video_frames == 0:
            detail = (
                f": {_failure_reason(failure, source_path)}" if failure is not None else ""
            )
            raise ProxyError(f"no video frame could be encoded{detail}")
        if in_audio is not None and audio_frames == 0:
            detail = (
                f": {_failure_reason(failure, source_path)}" if failure is not None else ""
            )
            raise ProxyError(f"no audio frame could be encoded{detail}")
        _check_bounds(deadline, cancel_event)
        if out_video is not None:
            for encoded in out_video.encode(None):
                out_container.mux(encoded)
        if out_audio is not None:
            for encoded in out_audio.encode(None):
                out_container.mux(encoded)
    except ProxyError:
        _close_all()
        with suppress(OSError):
            target_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        _close_all()
        with suppress(OSError):
            target_path.unlink(missing_ok=True)
        raise ProxyError(
            f"could not encode the proxy: {_failure_reason(exc, source_path)}"
        ) from exc
    _close_all()
    if not target_path.is_file() or target_path.stat().st_size == 0:
        with suppress(OSError):
            target_path.unlink(missing_ok=True)
        raise ProxyError("could not encode the proxy: no output was written")


async def encode_proxy(
    *,
    source: Path,
    target: Path,
    probe: ProbeResult,
    max_width: int,
    crf: int,
    audio_bitrate_k: int,
    timeout_s: float,
) -> None:
    """Encode one proxy on a worker thread; a failure is a :class:`ProxyError`.

    Cancelling the awaiting task sets the encode's cancel event and abandons
    the thread (it stops at its next packet check and removes the partial
    target); the deadline bounds it the same way. Errors never carry a host
    path or decoder detail beyond a short sanitized reason.
    """

    cancel_event = threading.Event()
    try:
        await anyio.to_thread.run_sync(
            partial(
                _encode_proxy_sync,
                source,
                target,
                probe,
                max_width=max_width,
                crf=crf,
                audio_bitrate_k=audio_bitrate_k,
                timeout_s=timeout_s,
                cancel_event=cancel_event,
            ),
            abandon_on_cancel=True,
        )
    except anyio.get_cancelled_exc_class():
        cancel_event.set()
        raise


# ------------------------------------------------------------------ facts


def stream_facts(result: ProbeResult) -> dict[str, Any]:
    """The probe facts a sidecar records, as plain JSON values."""

    return {
        "format": result.format_name,
        "duration_s": result.duration_s,
        "video": (
            None
            if result.video is None
            else {
                "codec": result.video.codec,
                "width": result.video.width,
                "height": result.video.height,
                "fps": result.video.fps,
                "start_s": result.video.start_s,
                "pix_fmt": result.video.pix_fmt,
            }
        ),
        "audio": (
            None
            if result.audio is None
            else {
                "codec": result.audio.codec,
                "sample_rate": result.audio.sample_rate,
                "channels": result.audio.channels,
                "start_s": result.audio.start_s,
            }
        ),
    }


def sidecar_document(
    *,
    source_id: object,
    source: ProbeResult,
    proxy: ProbeResult,
    max_width: int,
    created_at: str,
) -> dict[str, Any]:
    """The JSON sidecar: source/proxy stream facts and the timebase they share."""

    return {
        "version": SIDECAR_VERSION,
        "source_id": str(source_id),
        "max_width": max_width,
        "created_at": created_at,
        "source": stream_facts(source),
        "proxy": stream_facts(proxy),
    }


def check_proxy(
    source: ProbeResult, proxy: ProbeResult, *, max_width: int
) -> None:
    """Gate one proxy against its source; raises :class:`ProxyError`.

    The proxy keeps the source's stream kinds (video iff source video, audio
    iff source audio), is H.264 8-bit 4:2:0 at most ``max_width`` wide without
    upscaling, keeps the source rate, and stays within one frame on duration
    and half a frame on start time.
    """

    if source.video is not None and proxy.video is None:
        raise ProxyError("the proxy has no video stream")
    if source.video is None and proxy.video is not None:
        raise ProxyError("the proxy added a video stream the source does not have")
    if source.audio is not None and proxy.audio is None:
        raise ProxyError("the proxy has no audio stream")
    if source.audio is None and proxy.audio is not None:
        raise ProxyError("the proxy added an audio stream the source does not have")

    fps = (
        source.video.fps
        if source.video is not None and source.video.fps > 0
        else _FALLBACK_FPS
    )
    frame_s = 1.0 / fps

    if proxy.video is not None:
        video = proxy.video
        if video.codec != "h264":
            raise ProxyError(
                f"the proxy video codec is {video.codec!r}, expected h264"
            )
        if video.pix_fmt and video.pix_fmt != "yuv420p":
            raise ProxyError(
                f"the proxy pixel format is {video.pix_fmt!r}, expected yuv420p"
            )
        if video.width <= 0 or video.height <= 0:
            raise ProxyError("the proxy has no readable frame size")
        if video.width % 2 or video.height % 2:
            raise ProxyError(
                f"the proxy frame {video.width}x{video.height} is not even"
            )
        if video.width > max_width:
            raise ProxyError(
                f"the proxy is {video.width}px wide; the limit is {max_width}"
            )
        if source.video is not None:
            if video.width > source.video.width:
                raise ProxyError("the proxy is wider than its source")
            if abs(video.fps - source.video.fps) > FPS_TOLERANCE:
                raise ProxyError(
                    f"the proxy runs at {video.fps:g} fps; "
                    f"the source is {source.video.fps:g} fps"
                )
            if abs(video.start_s - source.video.start_s) > frame_s / 2 + TIME_SLACK_S:
                raise ProxyError(
                    f"the proxy starts at {video.start_s:g}s; "
                    f"the source starts at {source.video.start_s:g}s"
                )
            source_ratio = source.video.width / source.video.height
            proxy_ratio = video.width / video.height
            if abs(proxy_ratio - source_ratio) > 0.01 * max(1.0, source_ratio):
                raise ProxyError("the proxy does not keep the source aspect ratio")

    if proxy.audio is not None and proxy.audio.codec != "aac":
        raise ProxyError(
            f"the proxy audio codec is {proxy.audio.codec!r}, expected aac"
        )

    if abs(proxy.duration_s - source.duration_s) > frame_s + TIME_SLACK_S:
        raise ProxyError(
            f"the proxy is {proxy.duration_s:g}s long; the source is "
            f"{source.duration_s:g}s (one frame is {frame_s:g}s)"
        )


def sidecar_matches(
    document: object,
    *,
    source_id: object,
    source: ProbeResult,
    proxy: ProbeResult,
    max_width: int,
) -> bool:
    """Whether an existing sidecar still describes this source and proxy.

    A sidecar from another source, another encoder run or a source that was
    re-ingested since does not match, so the caller replaces the proxy. The
    gate runs first: a proxy that drifted is stale even with a matching file.
    """

    if not isinstance(document, Mapping):
        return False
    if document.get("version") != SIDECAR_VERSION:
        return False
    if document.get("source_id") != str(source_id):
        return False
    if document.get("max_width") != max_width:
        return False
    try:
        check_proxy(source, proxy, max_width=max_width)
    except ProxyError:
        return False
    return _facts_match(document.get("source"), stream_facts(source)) and _facts_match(
        document.get("proxy"), stream_facts(proxy)
    )


def sidecar_bytes(document: Mapping[str, Any]) -> bytes:
    """Stable UTF-8 JSON for the sidecar (sorted keys, trailing newline)."""

    return (
        json.dumps(dict(document), sort_keys=True, indent=2, ensure_ascii=False)
        + "\n"
    ).encode("utf-8")


# The async probe the gate needs; ``probe_async`` accepts a wider input type,
# so it satisfies this narrower alias.
ProbeCallable = Callable[[Path], Awaitable[ProbeResult]]


async def proxy_pair_matches(
    probe: ProbeCallable,
    *,
    source_probe: ProbeResult,
    target: Path,
    sidecar: Path,
    source_id: object,
    max_width: int,
) -> bool:
    """Whether an existing proxy pair still passes the sidecar gate.

    This is the one definition of a reusable proxy, shared by the proxy task
    (which may encode a replacement) and the editor session (which only asks
    whether playback is ready). Both files must exist, the sidecar must be
    readable JSON for this source and width cap, the proxy must probe as media
    and :func:`sidecar_matches` must accept the stored facts against the fresh
    probes. Any missing, corrupt or drifted piece is simply "not reusable".
    """

    exists = await anyio.to_thread.run_sync(partial(_pair_exists, target, sidecar))
    if not exists:
        return False
    try:
        document = await anyio.to_thread.run_sync(partial(_read_json, sidecar))
    except (OSError, ValueError):
        return False
    try:
        proxy_probe = await probe(target)
    except MediaError:
        return False
    return sidecar_matches(
        document,
        source_id=source_id,
        source=source_probe,
        proxy=proxy_probe,
        max_width=max_width,
    )


# The store gate materializes the whole proxy object to probe it, which
# costs a multi-hundred-megabyte download per check, and an editor session
# re-checks every source on every open. Probe facts are therefore cached on
# disk keyed by the object's identity (key, ETag, size, last-modified):
# generation objects are immutable, so a hit is exactly the bytes probed
# before. The cache only engages when the working-set root already exists
# (the mounted cache volume) and the store reports a strong identity; every
# miss or failure falls back to the download-and-probe path unchanged.
_PROXY_PROBE_CACHE_DIR = "proxy-probes"


def _probe_cache_path(media_key: str, head: ObjectHead) -> Path | None:
    if head.etag is None and head.last_modified is None:
        return None
    root = settings.storage_cache_dir
    if not root.is_dir():
        return None
    material = "\0".join(
        [
            media_key,
            head.etag or "",
            str(head.size_bytes),
            head.last_modified.isoformat() if head.last_modified is not None else "",
        ]
    )
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
    return root / _PROXY_PROBE_CACHE_DIR / f"{digest}.json"


def _video_probe_json(video: VideoInfo | None) -> dict[str, Any] | None:
    if video is None:
        return None
    return {
        "index": video.index,
        "codec": video.codec,
        "width": video.width,
        "height": video.height,
        "fps": video.fps,
        "language": video.language,
        "disposition": sorted(video.disposition),
        "start_s": video.start_s,
        "pix_fmt": video.pix_fmt,
    }


def _audio_probe_json(audio: AudioInfo | None) -> dict[str, Any] | None:
    if audio is None:
        return None
    return {
        "index": audio.index,
        "codec": audio.codec,
        "sample_rate": audio.sample_rate,
        "channels": audio.channels,
        "title": audio.title,
        "language": audio.language,
        "disposition": sorted(audio.disposition),
        "start_s": audio.start_s,
    }


def _probe_to_json(result: ProbeResult) -> dict[str, Any]:
    return {
        "path": str(result.path),
        "format_name": result.format_name,
        "duration_s": result.duration_s,
        "size_bytes": result.size_bytes,
        "video": _video_probe_json(result.video),
        "audio": _audio_probe_json(result.audio),
        "extra_video_streams": [
            _video_probe_json(video) for video in result.extra_video_streams
        ],
        "extra_audio_streams": [
            _audio_probe_json(audio) for audio in result.extra_audio_streams
        ],
        "warnings": list(result.warnings),
        "programs": [
            {
                "program_id": program.program_id,
                "video_stream_indices": list(program.video_stream_indices),
                "audio_stream_indices": list(program.audio_stream_indices),
            }
            for program in result.programs
        ],
    }


def _optional_str(value: object) -> str | None:
    return None if value is None else str(value)


def _video_from_json(data: object) -> VideoInfo | None:
    if data is None:
        return None
    if not isinstance(data, Mapping):
        raise ValueError("video facts must be an object")
    return VideoInfo(
        index=int(data["index"]),
        codec=str(data["codec"]),
        width=int(data["width"]),
        height=int(data["height"]),
        fps=float(data["fps"]),
        language=_optional_str(data.get("language")),
        disposition=frozenset(
            str(value) for value in data.get("disposition", [])
        ),
        start_s=float(data.get("start_s", 0.0)),
        pix_fmt=str(data.get("pix_fmt", "")),
    )


def _audio_from_json(data: object) -> AudioInfo | None:
    if data is None:
        return None
    if not isinstance(data, Mapping):
        raise ValueError("audio facts must be an object")
    return AudioInfo(
        index=int(data["index"]),
        codec=str(data["codec"]),
        sample_rate=int(data["sample_rate"]),
        channels=int(data["channels"]),
        title=_optional_str(data.get("title")),
        language=_optional_str(data.get("language")),
        disposition=frozenset(
            str(value) for value in data.get("disposition", [])
        ),
        start_s=float(data.get("start_s", 0.0)),
    )


def _probe_from_json(data: object) -> ProbeResult:
    if not isinstance(data, Mapping):
        raise ValueError("probe cache entry must be an object")
    extra_videos: list[VideoInfo] = []
    for entry in data.get("extra_video_streams", []):
        video = _video_from_json(entry)
        if video is not None:
            extra_videos.append(video)
    extra_audios: list[AudioInfo] = []
    for entry in data.get("extra_audio_streams", []):
        audio = _audio_from_json(entry)
        if audio is not None:
            extra_audios.append(audio)
    programs: list[ProgramInfo] = []
    for entry in data.get("programs", []):
        if not isinstance(entry, Mapping):
            raise ValueError("program facts must be an object")
        programs.append(
            ProgramInfo(
                program_id=entry.get("program_id"),
                video_stream_indices=tuple(
                    int(value)
                    for value in entry.get("video_stream_indices", [])
                ),
                audio_stream_indices=tuple(
                    int(value)
                    for value in entry.get("audio_stream_indices", [])
                ),
            )
        )
    return ProbeResult(
        path=Path(str(data.get("path", ""))),
        format_name=str(data["format_name"]),
        duration_s=float(data["duration_s"]),
        size_bytes=int(data["size_bytes"]),
        video=_video_from_json(data.get("video")),
        audio=_audio_from_json(data.get("audio")),
        extra_audio_streams=tuple(extra_audios),
        extra_video_streams=tuple(extra_videos),
        warnings=tuple(
            str(value) for value in data.get("warnings", [])
        ),
        programs=tuple(programs),
    )


def _read_probe_cache(path: Path) -> ProbeResult | None:
    try:
        return _probe_from_json(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _write_probe_cache(path: Path, result: ProbeResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(_probe_to_json(result), sort_keys=True), encoding="utf-8"
        )
        os.replace(temporary, path)
    except BaseException:
        with suppress(OSError):
            temporary.unlink(missing_ok=True)
        raise


async def _probe_store_media(
    probe: ProbeCallable, store: ObjectStore, media_key: str
) -> ProbeResult | None:
    """Download one store object to a temporary, probe it, delete it."""

    try:
        streamed = await store.get_stream(media_key)
    except StorageError:
        return None
    temporary = _proxy_temp_path()
    try:
        await anyio.to_thread.run_sync(partial(_copy_stream, streamed.stream, temporary))
    except Exception:  # noqa: BLE001 - a failed materialization is not reusable
        with anyio.CancelScope(shield=True), suppress(Exception):
            await anyio.to_thread.run_sync(partial(Path.unlink, temporary, missing_ok=True))
        return None
    finally:
        with anyio.CancelScope(shield=True), suppress(Exception):
            await anyio.to_thread.run_sync(partial(_close_quietly, streamed.stream))
    try:
        return await probe(temporary)
    except MediaError:
        return None
    finally:
        with anyio.CancelScope(shield=True), suppress(Exception):
            await anyio.to_thread.run_sync(partial(Path.unlink, temporary, missing_ok=True))


async def _probe_store_media_cached(
    probe: ProbeCallable, store: ObjectStore, media_key: str
) -> ProbeResult | None:
    """Probe one store object, serving the on-disk cache when identity matches."""

    try:
        head = await store.head(media_key)
    except StorageError:
        return None
    if head is None:
        return None
    cache_path = _probe_cache_path(media_key, head)
    if cache_path is not None:
        cached = await anyio.to_thread.run_sync(partial(_read_probe_cache, cache_path))
        if cached is not None:
            return cached
    result = await _probe_store_media(probe, store, media_key)
    if result is not None and cache_path is not None:
        with suppress(OSError):
            await anyio.to_thread.run_sync(partial(_write_probe_cache, cache_path, result))
    return result


async def proxy_pair_matches_store(
    probe: ProbeCallable,
    *,
    store: ObjectStore,
    marker_key: str,
    media_key_for_generation: Callable[[str], str],
    source_probe: ProbeResult,
    source_id: object,
    max_width: int,
) -> bool:
    """The store twin of :func:`proxy_pair_matches` (see its contract).

    The sidecar marker is read from the store and names the generation
    object; probing needs a seekable file, so the media bytes are
    materialized to a worker-local temporary, probed, and deleted in a
    shielded ``finally`` - never persisted. Probe facts are cached on disk
    by object identity (see :func:`_probe_store_media_cached`), so repeat
    gates do not re-download unchanged generations. Any missing, malformed
    or drifted piece is simply "not reusable", exactly like the local gate.
    """

    try:
        marker = await _read_store_bytes(store, marker_key)
        document = json.loads(marker)
    except (StorageError, ValueError, UnicodeDecodeError):
        return False
    if not isinstance(document, Mapping):
        return False
    generation = document.get("generation")
    if not _safe_generation_segment(generation):
        return False
    media_key = media_key_for_generation(str(generation))
    proxy_probe = await _probe_store_media_cached(probe, store, media_key)
    if proxy_probe is None:
        return False
    return sidecar_matches(
        document,
        source_id=source_id,
        source=source_probe,
        proxy=proxy_probe,
        max_width=max_width,
    )


def _safe_generation_segment(value: object) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and len(value) <= 64
        and value not in {".", ".."}
        and "/" not in value
        and "\\" not in value
        and all(32 <= ord(char) < 127 for char in value)
    )


def _proxy_temp_path() -> Path:
    descriptor, name = tempfile.mkstemp(prefix="dossier-proxy-probe-", suffix=".mp4")
    os.close(descriptor)
    return Path(name)


def _copy_stream(stream: BinaryIO, target: Path) -> None:
    with target.open("wb") as handle:
        while chunk := stream.read(1024 * 1024):
            handle.write(chunk)


async def _read_store_bytes(store: ObjectStore, key: str) -> bytes:
    streamed = await store.get_stream(key)
    try:
        return await anyio.to_thread.run_sync(partial(_read_all_bytes, streamed.stream))
    finally:
        with anyio.CancelScope(shield=True), suppress(Exception):
            await anyio.to_thread.run_sync(partial(_close_quietly, streamed.stream))


def _read_all_bytes(stream: BinaryIO) -> bytes:
    chunks: list[bytes] = []
    while chunk := stream.read(64 * 1024):
        chunks.append(chunk)
    return b"".join(chunks)


def _close_quietly(stream: BinaryIO) -> None:
    with suppress(Exception):
        stream.close()


def _pair_exists(target: Path, sidecar: Path) -> bool:
    return target.is_file() and sidecar.is_file()


def _read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def _facts_match(stored: object, current: Mapping[str, Any]) -> bool:
    """Compare a stored fact block with a fresh probe, tolerating float noise."""

    if not isinstance(stored, Mapping):
        return False
    if stored.get("format") != current["format"]:
        return False
    if abs(_float(stored.get("duration_s")) - float(current["duration_s"])) > 0.01:
        return False
    for kind in ("video", "audio"):
        left = stored.get(kind)
        right = current[kind]
        if (left is None) != (right is None):
            return False
        if left is None or right is None:
            continue
        if not isinstance(left, Mapping):
            return False
        for key in ("codec", "width", "height", "pix_fmt", "sample_rate", "channels"):
            if key in right and left.get(key) != right[key]:
                return False
        for key in ("fps", "start_s"):
            if key in right and abs(_float(left.get(key)) - float(right[key])) > 0.01:
                return False
    return True


def _float(value: object) -> float:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return 0.0
    return 0.0


__all__ = [
    "FPS_TOLERANCE",
    "ProbeCallable",
    "ProxyError",
    "SIDECAR_VERSION",
    "TIME_SLACK_S",
    "check_proxy",
    "encode_proxy",
    "proxy_dimensions",
    "proxy_pair_matches",
    "proxy_pair_matches_store",
    "sidecar_bytes",
    "sidecar_document",
    "sidecar_matches",
    "stream_facts",
]
