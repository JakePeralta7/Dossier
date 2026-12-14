"""Probe one media file with PyAV (libavformat, in-process).

The previous implementation shelled out to the ``ffprobe`` binary and parsed
its JSON; this one reads the same libavformat header through PyAV and maps it
onto the same dataclasses, so every caller keeps the shapes it already had.
Parity notes from diffing the fixture corpus against the old JSON output:

* ``format.name`` is the old ``format_name`` verbatim (``mov,mp4,...``,
  ``matroska,webm``, ``png_pipe``), which the resource validator token-matches.
* Video width/height are the coded dimensions. Rotation display-matrix side
  data is ignored, exactly as the JSON reader ignored ``side_data_list``, so a
  rotated phone clip still reports its stored frame size.
* Full-range 8-bit YUV reports the ``yuvj`` pixel formats (``yuvj420p`` and
  friends) when the colour range is ``pc``.
* Frame rate prefers the average rate and falls back to the base
  (``r_frame_rate``) rate, rounded to three decimals as before.
* PyAV's floating-point MP3 decoder is named ``mp3float`` where the old JSON
  said ``mp3``; the alias below keeps the reported codec stable.
* PyAV does not expose MPEG-TS programs, so for ``mpegts`` containers the
  PAT/PMT is read directly (bounded to the usual probe-size window) to keep
  ``ProbeResult.programs`` populated for bundle discovery.

Opening and reading the header runs on a daemon worker thread joined with
``timeout_s``: a corrupt container that hangs libavformat fails the probe at
the deadline instead of blocking the caller forever (the old subprocess
timeout's equivalent). ``av.open`` also gets the same IO timeout.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit

import anyio

# ``AV_DISPOSITION_ATTACHED_PIC``: cover art that looks like a video stream.
_ATTACHED_PIC = 0x400
_DEFAULT_TIMEOUT_S = 120.0
_MICROSECONDS_PER_SECOND = 1_000_000

_CODEC_NAME_ALIASES = {"mp3float": "mp3"}

# AV_DISPOSITION_* bits, for disposition values that arrive as a plain int
# (the flag form is iterated by member name below).
_DISPOSITION_BITS = (
    (0x0001, "default"),
    (0x0002, "dub"),
    (0x0004, "original"),
    (0x0008, "comment"),
    (0x0010, "lyrics"),
    (0x0020, "karaoke"),
    (0x0040, "forced"),
    (0x0080, "hearing_impaired"),
    (0x0100, "visual_impaired"),
    (0x0200, "clean_effects"),
    (0x0400, "attached_pic"),
    (0x0800, "timed_thumbnails"),
    (0x1000, "non_diegetic"),
    (0x10000, "captions"),
    (0x20000, "descriptions"),
    (0x40000, "metadata"),
    (0x80000, "dependent"),
    (0x100000, "still_image"),
    (0x200000, "multilayer"),
)

# Full-range (pc) 8-bit YUV formats carry the ``j`` suffix, as the old JSON
# reader reported them; limited-range streams keep the plain names.
_YUVJ_PIX_FMTS = {
    "yuv420p": "yuvj420p",
    "yuv422p": "yuvj422p",
    "yuv444p": "yuvj444p",
}

# MPEG-TS programme tables live at the head of the file; the old probe read
# at most libavformat's default 5 MB analysis window, and so does this.
_TS_PROBE_LIMIT_BYTES = 5_000_000
_TS_SYNC_BYTE = 0x47


class MediaError(ValueError):
    """The file cannot be read as media."""


@dataclass(frozen=True, slots=True)
class VideoInfo:
    index: int
    codec: str
    width: int
    height: int
    fps: float
    language: str | None = None
    disposition: frozenset[str] = frozenset()
    # The stream's first presentation instant, in seconds.
    start_s: float = 0.0
    # Pixel layout (``yuv420p``, ``yuvj420p`` for a full-range source); empty
    # when the container does not report one.
    pix_fmt: str = ""


@dataclass(frozen=True, slots=True)
class AudioInfo:
    index: int
    codec: str
    sample_rate: int
    channels: int
    title: str | None = None
    language: str | None = None
    disposition: frozenset[str] = frozenset()
    start_s: float = 0.0


@dataclass(frozen=True, slots=True)
class ProgramInfo:
    """One container program (MPEG-TS and friends) and the streams it carries."""

    program_id: int | None
    video_stream_indices: tuple[int, ...] = ()
    audio_stream_indices: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class ProbeResult:
    # Local inputs keep their Path; URL inputs carry the URL string in
    # memory only (a presigned bearer URL - results are never persisted).
    path: Path | str
    format_name: str
    duration_s: float
    size_bytes: int
    video: VideoInfo | None
    audio: AudioInfo | None
    extra_audio_streams: tuple[AudioInfo, ...] = ()
    extra_video_streams: tuple[VideoInfo, ...] = ()
    warnings: tuple[str, ...] = ()
    programs: tuple[ProgramInfo, ...] = ()

    @property
    def audio_streams(self) -> tuple[AudioInfo, ...]:
        """Every audio stream, with the primary stream first."""

        return ((self.audio,) if self.audio else ()) + self.extra_audio_streams

    @property
    def video_streams(self) -> tuple[VideoInfo, ...]:
        """Every real video stream, with the primary stream first."""

        return ((self.video,) if self.video else ()) + self.extra_video_streams

    @property
    def has_video(self) -> bool:
        return self.video is not None

    @property
    def has_audio(self) -> bool:
        return self.audio is not None


def _is_url(value: object) -> bool:
    """True for http(s) URL strings (presigned object-store URLs)."""

    return isinstance(value, str) and value.lower().startswith(
        ("http://", "https://")
    )


def _display_name(source: Path | str) -> str:
    """The only part of a source that may appear in errors or thread names.

    For a URL that is the basename of the URL path (query stripped), so a
    presigned URL's signature is unrecoverable from any raised message.
    """

    if isinstance(source, str) and _is_url(source):
        return urlsplit(source).path.rsplit("/", 1)[-1] or "media"
    return Path(source).name


def probe(path: Path | str, *, timeout_s: float = _DEFAULT_TIMEOUT_S) -> ProbeResult:
    """Read container and stream facts for one file or http(s) URL.

    URL inputs (presigned object-store URLs) skip the local-file gate and
    are handed to libavformat verbatim; only the query-stripped basename
    ever appears in errors - the full URL is unrecoverable from them.
    Raises :class:`MediaError` for a missing file, a container libavformat
    cannot open, a probe that exceeds ``timeout_s``, or a media file with no
    streams at all.
    """

    is_url = isinstance(path, str) and _is_url(path)
    source: Path | str = path if is_url else Path(path).expanduser()
    if not is_url and isinstance(source, Path) and not source.is_file():
        raise MediaError(f"media file is missing: {source}")
    display_name = _display_name(source)
    if timeout_s is not None and timeout_s <= 0:
        raise MediaError(f"timed out reading {display_name}")

    outcome: dict[str, Any] = {}

    def _run() -> None:
        try:
            outcome["result"] = _probe_with_pyav(source, timeout_s)
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller thread
            outcome["error"] = exc

    worker = threading.Thread(
        target=_run,
        daemon=True,
        name=f"dossier-probe-{display_name}"[:64],
    )
    worker.start()
    worker.join(timeout_s)
    if worker.is_alive():
        raise MediaError(f"timed out reading {display_name}")
    error = outcome.get("error")
    if isinstance(error, BaseException):
        raise error
    result = outcome.get("result")
    if not isinstance(result, ProbeResult):
        raise MediaError(f"could not read {display_name}: invalid media data")
    return result


def _probe_with_pyav(source: Path | str, timeout_s: float) -> ProbeResult:
    # URL sources: never chain provider errors - they can echo the full
    # presigned URL, and a traceback would log the bearer credential.
    is_url = isinstance(source, str) and _is_url(source)
    try:
        container = _open_container(source, timeout_s)
    except MediaError:
        raise
    except Exception as exc:
        raise MediaError(
            f"could not read {_display_name(source)}: {_error_reason(exc, source)}"
        ) from (None if is_url else exc)
    try:
        return _describe(source, container)
    except MediaError:
        raise
    except Exception as exc:
        raise MediaError(
            f"could not read {_display_name(source)}: {_error_reason(exc, source)}"
        ) from (None if is_url else exc)
    finally:
        with suppress(Exception):
            container.close()


def _open_container(source: Path | str, timeout_s: float) -> Any:
    """Open with PyAV; fall back to a plain open on builds without the kwargs."""

    # Imported here, not at module scope: importing ``app.media.probe`` for its
    # dataclasses (bundle discovery, the ASR services) must not pull libav in.
    # The import-laziness harness in tests/test_backends.py pins that.
    import av

    try:
        if timeout_s is None:
            return av.open(str(source), metadata_errors="ignore")
        return av.open(str(source), metadata_errors="ignore", timeout=timeout_s)
    except TypeError:
        return av.open(str(source))


def _describe(source: Path | str, container: Any) -> ProbeResult:
    display_name = _display_name(source)
    raw_streams = _safe_attr(container, "streams") or []
    try:
        streams = list(raw_streams)
    except Exception:
        streams = []

    format_obj = _safe_attr(container, "format")
    format_name = str(_safe_attr(format_obj, "name") or "")

    videos: list[VideoInfo] = []
    audio: list[AudioInfo] = []
    streams_by_id: dict[int, tuple[int, str]] = {}
    stream_duration_s = 0.0
    for stream in streams:
        index = _int_value(_safe_attr(stream, "index"))
        kind = _stream_kind(stream)
        stream_id = _safe_attr(stream, "id")
        if isinstance(stream_id, int) and not isinstance(stream_id, bool):
            streams_by_id.setdefault(stream_id, (index, kind))
        stream_duration_s = max(stream_duration_s, _stream_duration_s(stream))
        if kind == "video":
            disposition = _disposition(stream)
            attached = "attached_pic" in disposition or bool(
                _int_value(_safe_attr(stream, "disposition")) & _ATTACHED_PIC
            )
            if not attached:
                videos.append(_video(stream, disposition))
        elif kind == "audio":
            audio.append(_audio(stream))

    video = videos[0] if videos else None
    if video is None and not audio:
        raise MediaError(f"{display_name} has no audio or video streams")

    duration_us = _safe_attr(container, "duration")
    duration = 0.0
    if isinstance(duration_us, (int, float)) and not isinstance(duration_us, bool):
        duration = float(duration_us) / _MICROSECONDS_PER_SECOND
    if duration <= 0:
        duration = stream_duration_s
    duration = round(duration, 3)

    size = _int_value(_safe_attr(container, "size"))
    if not size and isinstance(source, Path):
        with suppress(OSError):
            size = source.stat().st_size
    warnings: list[str] = []
    if video is None:
        warnings.append("no video stream; audio-only input")
    if not audio:
        warnings.append("no audio stream")
    elif len(audio) > 1:
        warnings.append(f"{len(audio)} audio streams in the container")
    if duration <= 0:
        warnings.append("duration unavailable from the container")

    programs: tuple[ProgramInfo, ...] = ()
    # The PAT/PMT scan reads local bytes directly; a URL source is probed
    # over HTTP by libavformat, which exposes no programs to PyAV either way.
    if "mpegts" in format_name.split(",") and isinstance(source, Path):
        programs = _mpegts_programs(source, streams_by_id)

    return ProbeResult(
        path=source,
        format_name=format_name,
        duration_s=duration,
        size_bytes=size,
        video=video,
        audio=audio[0] if audio else None,
        extra_audio_streams=tuple(audio[1:]),
        extra_video_streams=tuple(videos[1:]),
        warnings=tuple(warnings),
        programs=programs,
    )


def _video(stream: Any, disposition: frozenset[str]) -> VideoInfo:
    codec_context = _safe_attr(stream, "codec_context")
    return VideoInfo(
        index=_int_value(_safe_attr(stream, "index")),
        codec=_codec_name(codec_context),
        width=_int_value(_safe_attr(codec_context, "width")),
        height=_int_value(_safe_attr(codec_context, "height")),
        fps=_rate(stream),
        language=_language(stream),
        disposition=disposition,
        start_s=_start_s(stream),
        pix_fmt=_pix_fmt(codec_context),
    )


def _audio(stream: Any) -> AudioInfo:
    codec_context = _safe_attr(stream, "codec_context")
    metadata = _metadata(stream)
    title = (
        str(metadata.get("handler_name") or metadata.get("title") or "").strip() or None
    )
    channels = _int_value(_safe_attr(codec_context, "channels"))
    if not channels:
        layout = _safe_attr(codec_context, "layout")
        channels = _int_value(_safe_attr(layout, "nb_channels"))
    return AudioInfo(
        index=_int_value(_safe_attr(stream, "index")),
        codec=_codec_name(codec_context),
        sample_rate=_int_value(_safe_attr(codec_context, "sample_rate")),
        channels=channels,
        title=title,
        language=_language(stream),
        disposition=_disposition(stream),
        start_s=_start_s(stream),
    )


def _metadata(stream: Any) -> dict[str, Any]:
    metadata = _safe_attr(stream, "metadata")
    if isinstance(metadata, Mapping):
        return dict(metadata)
    return {}


def _language(stream: Any) -> str | None:
    value = _metadata(stream).get("language")
    if value is not None:
        return str(value).strip() or None
    return None


def _disposition(stream: Any) -> frozenset[str]:
    value = _safe_attr(stream, "disposition")
    if value is None:
        return frozenset()
    if isinstance(value, Mapping):
        return frozenset(str(name) for name, flag in value.items() if flag)
    if type(value) is int:
        return frozenset(
            name for bit, name in _DISPOSITION_BITS if value & bit
        )
    try:
        names = frozenset(
            str(member if isinstance(member, str) else member.name)
            for member in value
            if isinstance(member, str) or getattr(member, "name", None)
        )
    except Exception:
        names = frozenset()
    if names or not _int_value(value):
        return names
    return frozenset(name for bit, name in _DISPOSITION_BITS if _int_value(value) & bit)


def _rate(stream: Any) -> float:
    # The average rate is what the frames actually average to; the base rate
    # (``r_frame_rate``) is the fallback for containers that omit the former.
    for name in ("average_rate", "average_frame_rate", "base_rate"):
        rate = _float_value(_safe_attr(stream, name))
        if rate > 0:
            return round(rate, 3)
    return 0.0


def _pix_fmt(codec_context: Any) -> str:
    pix_fmt = str(_safe_attr(codec_context, "pix_fmt") or "")
    if pix_fmt and _int_value(_safe_attr(codec_context, "color_range")) == 2:
        # AVColorRange.JPEG: full-range 8-bit YUV carries the ``j`` suffix.
        return _YUVJ_PIX_FMTS.get(pix_fmt, pix_fmt)
    return pix_fmt


def _codec_name(codec_context: Any) -> str:
    name = str(_safe_attr(codec_context, "name") or "unknown")
    return _CODEC_NAME_ALIASES.get(name, name)


def _stream_kind(stream: Any) -> str:
    kind = str(_safe_attr(stream, "type") or "").lower()
    return kind.rsplit(".", 1)[-1]


def _start_s(stream: Any) -> float:
    return _timestamps_s(stream, "start_time")


def _stream_duration_s(stream: Any) -> float:
    return _timestamps_s(stream, "duration")


def _timestamps_s(stream: Any, attribute: str) -> float:
    ticks = _safe_attr(stream, attribute)
    time_base = _safe_attr(stream, "time_base")
    if ticks is None or time_base is None:
        return 0.0
    try:
        value = float(cast(Any, ticks)) * float(cast(Any, time_base))
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return round(value, 6)


def _safe_attr(obj: Any, name: str) -> Any:
    """``getattr`` that also absorbs PyAV getters raising non-AttributeError."""

    if obj is None:
        return None
    try:
        return getattr(obj, name, None)
    except Exception:
        return None


def _int_value(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    try:
        return int(value)  # Fraction and other integral-ish values
    except (TypeError, ValueError, OverflowError):
        pass
    if isinstance(value, str):
        try:
            return int(float(value))
        except ValueError:
            return 0
    return 0


def _float_value(value: Any) -> float:
    if isinstance(value, bool) or value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        numerator, separator, denominator = value.partition("/")
        try:
            top = float(numerator)
            bottom = float(denominator) if separator else 1.0
        except ValueError:
            return 0.0
        return top / bottom if bottom else 0.0
    try:
        return float(value)  # Fraction
    except (TypeError, ValueError, OverflowError):
        return 0.0


def _error_reason(exc: BaseException, source: Path | str) -> str:
    """The exception's short reason, without the host path it may carry."""

    strerror = getattr(exc, "strerror", None)
    if isinstance(strerror, str) and strerror.strip():
        return strerror.strip().split("?", 1)[0].strip() or "invalid media data"
    message = str(exc).strip()
    candidates: set[str] = set()
    if isinstance(source, Path):
        candidates = {str(source), source.as_posix()}
    elif isinstance(source, str) and source:
        # A URL source: strip the full URL (and its query) so a presigned
        # URL's signature is unrecoverable from the reason.
        candidates = {source}
        parts = urlsplit(source)
        if parts.query:
            candidates.add("?" + parts.query)
            candidates.add(parts._replace(query="", fragment="").geturl())
    for candidate in sorted(candidates, key=len, reverse=True):
        message = message.replace(candidate, "")
    message = message.split("?", 1)[0]
    message = re.sub(r"\s+", " ", message).strip(" :'\"")
    return message or "invalid media data"


# ---------------------------------------------------------------------------
# MPEG-TS programs
#
# PyAV exposes streams but not the PAT/PMT programme tables libavformat
# parsed, so for ``mpegts`` containers the first complete, CRC-valid PAT and
# PMT sections are read directly from the bounded head of the file and their
# elementary PIDs mapped onto stream indices via ``AVStream.id`` (the PID).


def _mpegts_programs(
    path: Path, streams_by_id: dict[int, tuple[int, str]]
) -> tuple[ProgramInfo, ...]:
    try:
        with path.open("rb") as handle:
            data = handle.read(_TS_PROBE_LIMIT_BYTES)
    except OSError:
        return ()

    layout = _ts_packet_layout(data)
    if layout is None:
        return ()
    packet_size, first_packet = layout
    header_offset = packet_size - 188

    completed: dict[int, bytes] = {}
    buffers: dict[int, bytearray] = {}

    def _check_complete(pid: int) -> None:
        buffer = buffers.get(pid)
        if buffer is None or len(buffer) < 3:
            return
        total = 3 + (((buffer[1] & 0x0F) << 8) | buffer[2])
        if total >= 3 and len(buffer) >= total:
            completed.setdefault(pid, bytes(buffer[:total]))
            del buffers[pid]

    needed_pids: set[int] | None = None
    for start in range(first_packet, len(data) - packet_size + 1, packet_size):
        packet = data[start : start + packet_size]
        header = packet[header_offset : header_offset + 4]
        if len(header) < 4 or header[0] != _TS_SYNC_BYTE:
            continue
        adaptation = (header[3] >> 4) & 0x03
        if adaptation == 0:
            continue
        position = header_offset + 4
        if adaptation in (2, 3):
            position += 1 + packet[position]
            if position > len(packet) or adaptation == 2:
                continue
        payload = packet[position:]
        if not payload:
            continue
        pid = ((header[1] & 0x1F) << 8) | header[2]
        if pid in completed:
            continue
        if header[1] >> 6 & 0x01:
            # Payload-unit-start: a pointer field precedes the new section
            # and may carry the tail of the previous one.
            pointer = payload[0]
            tail_end = 1 + pointer
            if tail_end > len(payload):
                continue
            if pointer and pid in buffers:
                buffers[pid].extend(payload[1:tail_end])
                _check_complete(pid)
                if pid in completed:
                    continue
            buffers[pid] = bytearray(payload[tail_end:])
        elif pid in buffers:
            buffers[pid].extend(payload)
        else:
            continue
        _check_complete(pid)

        if needed_pids is None and 0 in completed:
            needed_pids = {
                pid for _program, pid in _parse_pat(completed[0])
            }
        if needed_pids is not None and needed_pids <= completed.keys():
            break

    pat = completed.get(0)
    if pat is None:
        return ()
    programs: list[ProgramInfo] = []
    for program_number, pmt_pid in _parse_pat(pat):
        video: list[int] = []
        audio: list[int] = []
        pmt = completed.get(pmt_pid)
        if pmt is not None:
            for elementary_pid in _parse_pmt(pmt):
                stream = streams_by_id.get(elementary_pid)
                if stream is None:
                    continue
                index, kind = stream
                if kind == "video":
                    video.append(index)
                elif kind == "audio":
                    audio.append(index)
        programs.append(
            ProgramInfo(
                program_id=program_number,
                video_stream_indices=tuple(video),
                audio_stream_indices=tuple(audio),
            )
        )
    return tuple(programs)


def _ts_packet_layout(data: bytes) -> tuple[int, int] | None:
    """``(packet_size, first_packet_offset)`` for 188- or 192-byte packets."""

    search_limit = min(len(data), 1_000_000)
    for packet_size in (188, 192):
        sync_offset = 0 if packet_size == 188 else 4
        position = data.find(b"\x47", 0, search_limit)
        while position != -1:
            first_packet = position - sync_offset
            if first_packet >= 0:
                second = position + packet_size
                third = position + 2 * packet_size
                if (
                    second < len(data)
                    and data[second] == _TS_SYNC_BYTE
                    and third < len(data)
                    and data[third] == _TS_SYNC_BYTE
                ):
                    return packet_size, first_packet
            position = data.find(b"\x47", position + 1, search_limit)
    return None


def _section_crc_ok(section: bytes) -> bool:
    return len(section) >= 7 and _mpeg_crc32(section) == 0


def _parse_pat(section: bytes) -> list[tuple[int, int]]:
    if len(section) < 12 or section[0] != 0x00 or not _section_crc_ok(section):
        return []
    entries: list[tuple[int, int]] = []
    end = len(section) - 4
    position = 8
    while position + 4 <= end:
        program_number = (section[position] << 8) | section[position + 1]
        pid = ((section[position + 2] & 0x1F) << 8) | section[position + 3]
        if program_number != 0:
            entries.append((program_number, pid))
        position += 4
    return entries


def _parse_pmt(section: bytes) -> list[int]:
    if len(section) < 16 or section[0] != 0x02 or not _section_crc_ok(section):
        return []
    program_info_length = ((section[10] & 0x0F) << 8) | section[11]
    position = 12 + program_info_length
    end = len(section) - 4
    pids: list[int] = []
    while position + 5 <= end:
        elementary_pid = ((section[position + 1] & 0x1F) << 8) | section[position + 2]
        es_info_length = ((section[position + 3] & 0x0F) << 8) | section[position + 4]
        pids.append(elementary_pid)
        position += 5 + es_info_length
    return pids


def _mpeg_crc32(data: bytes) -> int:
    """CRC-32/MPEG-2 (poly 0x04C11DB7, no reflection, no final XOR)."""

    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte << 24
        for _ in range(8):
            shifted = (crc << 1) & 0xFFFFFFFF
            crc = shifted ^ (0x04C11DB7 if crc & 0x80000000 else 0)
    return crc


async def probe_async(path: Path | str) -> ProbeResult:
    """Run the blocking probe on a worker thread.

    ``anyio`` is already an application dependency through FastAPI; the wrapper
    keeps every caller off the event loop without adding a thread pool.
    """

    return await anyio.to_thread.run_sync(probe, path)


__all__ = [
    "AudioInfo",
    "MediaError",
    "ProbeResult",
    "ProgramInfo",
    "VideoInfo",
    "probe",
    "probe_async",
]
