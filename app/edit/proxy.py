"""Browser proxies: ffmpeg arguments, a verified sidecar and the stream gate.

The web editor can only play H.264/AAC with faststart, so every non-conforming
source gets a proxy: H.264 8-bit 4:2:0 at most ``proxy_max_width`` wide, the
source frame rate passed through unchanged, and AAC audio, written with the
moov atom first. The proxy is only usable when its timebase matches the source:
the sidecar records both probes, and the gate rejects a proxy whose streams,
rate, duration or start offset drifted.

Nothing here decides where a proxy lives; the service owns the workspace
paths, the reuse check and the atomic replacement. Errors never carry a host
path.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Protocol

import anyio

from app.core.exceptions import StorageError
from app.edit.runner import FilmCraftResult
from app.media.probe import MediaError, ProbeResult, VideoInfo

if TYPE_CHECKING:
    from app.storage.base import ObjectStore

SIDECAR_VERSION = 1
# ffprobe rates are rounded to three decimals.
FPS_TOLERANCE = 0.01
# Timestamp arithmetic on rounded seconds needs a little room.
TIME_SLACK_S = 0.001
_FALLBACK_FPS = 25.0


class ProxyError(Exception):
    """A proxy could not be produced or does not match its source."""


class ProcessRunner(Protocol):
    """The runner surface ffmpeg needs; ``FilmCraftRunner`` satisfies it."""

    async def run(
        self,
        args: Sequence[str],
        *,
        timeout_s: float,
        log_path: Path | None = None,
    ) -> FilmCraftResult: ...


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


def ffmpeg_args(
    source: Path,
    target: Path,
    *,
    probe: ProbeResult,
    max_width: int,
    crf: int,
    audio_bitrate_k: int,
) -> list[str]:
    """The ffmpeg argv for one browser-safe proxy of ``source``.

    The first video and first audio stream are kept; subtitles, data and extra
    audio never reach the proxy. Metadata is dropped so the source's tags (which
    may name a host path) are not copied into the derived file.
    """

    if probe.video is None and probe.audio is None:
        raise ProxyError("the source has no audio or video stream")
    args = ["-nostdin", "-hide_banner", "-v", "error", "-y", "-i", str(source)]
    if probe.video is not None:
        width, height = proxy_dimensions(probe.video, max_width=max_width)
        args += [
            "-map",
            "0:v:0",
            "-vf",
            f"scale={width}:{height}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            # Full-range sources (yuvj420p) keep a `pc` tag with `-pix_fmt`
            # alone, which ffprobe reports as yuvj420p and the gate rejects;
            # this also converts the samples to limited range.
            "-color_range",
            "tv",
            "-fps_mode",
            "passthrough",
        ]
    if probe.audio is not None:
        args += [
            "-map",
            "0:a:0",
            "-c:a",
            "aac",
            "-b:a",
            f"{audio_bitrate_k}k",
        ]
    args += ["-map_metadata", "-1", "-movflags", "+faststart", str(target)]
    return args


async def encode_proxy(
    runner: ProcessRunner,
    *,
    source: Path,
    target: Path,
    probe: ProbeResult,
    max_width: int,
    crf: int,
    audio_bitrate_k: int,
    timeout_s: float,
    log_path: Path | None = None,
) -> None:
    """Run ffmpeg for one proxy; a nonzero exit is a :class:`ProxyError`.

    The runner kills the whole ffmpeg tree on timeout or cancellation, so the
    caller's cleanup always sees a stopped process and can remove the partial
    file. ffmpeg's stderr goes to the log, never into the error: it names the
    source path.
    """

    args = ffmpeg_args(
        source,
        target,
        probe=probe,
        max_width=max_width,
        crf=crf,
        audio_bitrate_k=audio_bitrate_k,
    )
    result = await runner.run(args, timeout_s=timeout_s, log_path=log_path)
    if result.exit_code != 0:
        raise ProxyError(f"ffmpeg exited with code {result.exit_code}")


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
    object; ffprobe needs a seekable file, so the media bytes are
    materialized to a worker-local temporary, probed, and deleted in a
    shielded ``finally`` - never persisted. Any missing, malformed or
    drifted piece is simply "not reusable", exactly like the local gate.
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
    try:
        media_key = media_key_for_generation(str(generation))
        streamed = await store.get_stream(media_key)
    except StorageError:
        return False
    temporary = _proxy_temp_path()
    try:
        await anyio.to_thread.run_sync(partial(_copy_stream, streamed.stream, temporary))
    except Exception:  # noqa: BLE001 - a failed materialization is not reusable
        with anyio.CancelScope(shield=True), suppress(Exception):
            await anyio.to_thread.run_sync(partial(Path.unlink, temporary, missing_ok=True))
        return False
    finally:
        with anyio.CancelScope(shield=True), suppress(Exception):
            await anyio.to_thread.run_sync(partial(_close_quietly, streamed.stream))
    try:
        proxy_probe = await probe(temporary)
    except MediaError:
        return False
    finally:
        with anyio.CancelScope(shield=True), suppress(Exception):
            await anyio.to_thread.run_sync(partial(Path.unlink, temporary, missing_ok=True))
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
    "ProcessRunner",
    "ProxyError",
    "SIDECAR_VERSION",
    "TIME_SLACK_S",
    "check_proxy",
    "encode_proxy",
    "ffmpeg_args",
    "proxy_dimensions",
    "proxy_pair_matches",
    "proxy_pair_matches_store",
    "sidecar_bytes",
    "sidecar_document",
    "sidecar_matches",
    "stream_facts",
]
