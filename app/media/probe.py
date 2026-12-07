"""Probe one media file with ``ffprobe``.

``ffprobe`` is invoked as an argv list (never a shell string) and asked for JSON
so a filename can never be interpreted as a command. The blocking call has a
small async wrapper; callers in the service layer always use the async form.

The result is deliberately smaller than Pensieve's: Dossier needs the first
real video stream, the first audio stream, and enough facts to fill a ``source``
row in M2.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anyio

# ``AV_DISPOSITION_ATTACHED_PIC``: cover art that looks like a video stream.
_ATTACHED_PIC = 0x400
_DEFAULT_TIMEOUT_S = 120.0


class MediaError(ValueError):
    """The file cannot be read as media."""


@dataclass(frozen=True, slots=True)
class VideoInfo:
    index: int
    codec: str
    width: int
    height: int
    fps: float


@dataclass(frozen=True, slots=True)
class AudioInfo:
    index: int
    codec: str
    sample_rate: int
    channels: int
    title: str | None = None


@dataclass(frozen=True, slots=True)
class ProbeResult:
    path: Path
    format_name: str
    duration_s: float
    size_bytes: int
    video: VideoInfo | None
    audio: AudioInfo | None
    extra_audio_streams: tuple[AudioInfo, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def audio_streams(self) -> tuple[AudioInfo, ...]:
        """Every audio stream, with the primary stream first."""

        return ((self.audio,) if self.audio else ()) + self.extra_audio_streams

    @property
    def has_video(self) -> bool:
        return self.video is not None

    @property
    def has_audio(self) -> bool:
        return self.audio is not None


def probe(path: Path | str, *, timeout_s: float = _DEFAULT_TIMEOUT_S) -> ProbeResult:
    """Read container and stream facts for one file.

    Raises :class:`MediaError` for a missing file, a non-zero ``ffprobe`` exit,
    an unreadable JSON document, or a media file with no streams at all.
    """

    media_path = Path(path).expanduser()
    if not media_path.is_file():
        raise MediaError(f"media file is missing: {media_path}")

    argv = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(media_path),
    ]
    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            check=False,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
    except FileNotFoundError as exc:
        raise MediaError("ffprobe was not found on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaError(f"ffprobe timed out reading {media_path.name}") from exc
    except OSError as exc:
        raise MediaError(f"could not run ffprobe: {exc}") from exc

    if completed.returncode != 0:
        detail = (completed.stderr or "").strip().splitlines()
        reason = detail[-1] if detail else "ffprobe failed"
        raise MediaError(f"could not read {media_path.name}: {reason}")

    try:
        payload = json.loads(completed.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise MediaError(f"ffprobe returned invalid JSON for {media_path.name}") from exc
    if not isinstance(payload, dict):
        raise MediaError(f"ffprobe returned an unexpected document for {media_path.name}")
    return _describe(media_path, payload)


def _describe(path: Path, payload: dict[str, Any]) -> ProbeResult:
    streams = payload.get("streams")
    if not isinstance(streams, list):
        streams = []
    container = payload.get("format")
    if not isinstance(container, dict):
        container = {}

    video: VideoInfo | None = None
    audio: list[AudioInfo] = []
    for raw in streams:
        if not isinstance(raw, dict):
            continue
        kind = raw.get("codec_type")
        if kind == "video" and video is None:
            disposition = raw.get("disposition")
            attached = bool(
                isinstance(disposition, dict) and int(disposition.get("attached_pic", 0) or 0)
            )
            if not attached:
                video = _video(raw)
        elif kind == "audio":
            audio.append(_audio(raw))

    if video is None and not audio:
        raise MediaError(f"{path.name} has no audio or video streams")

    duration = _float(container.get("duration"))
    if duration <= 0:
        for raw in streams:
            if isinstance(raw, dict):
                duration = max(duration, _float(raw.get("duration")))
    duration = round(duration, 3)

    size = _int(container.get("size")) or path.stat().st_size
    warnings: list[str] = []
    if video is None:
        warnings.append("no video stream; audio-only input")
    if not audio:
        warnings.append("no audio stream")
    elif len(audio) > 1:
        warnings.append(f"{len(audio)} audio streams in the container")
    if duration <= 0:
        warnings.append("duration unavailable from the container")

    return ProbeResult(
        path=path,
        format_name=str(container.get("format_name") or ""),
        duration_s=duration,
        size_bytes=size,
        video=video,
        audio=audio[0] if audio else None,
        extra_audio_streams=tuple(audio[1:]),
        warnings=tuple(warnings),
    )


def _video(raw: dict[str, Any]) -> VideoInfo:
    codec = str(raw.get("codec_name") or "unknown")
    return VideoInfo(
        index=_int(raw.get("index")),
        codec=codec,
        width=_int(raw.get("width")),
        height=_int(raw.get("height")),
        fps=_rate(raw),
    )


def _audio(raw: dict[str, Any]) -> AudioInfo:
    tags = raw.get("tags")
    title = None
    if isinstance(tags, dict):
        title = str(tags.get("handler_name") or tags.get("title") or "").strip() or None
    return AudioInfo(
        index=_int(raw.get("index")),
        codec=str(raw.get("codec_name") or "unknown"),
        sample_rate=_int(raw.get("sample_rate")),
        channels=_int(raw.get("channels")),
        title=title,
    )


def _rate(raw: dict[str, Any]) -> float:
    # average_rate is what the frames actually average to; r_frame_rate is the
    # base rate and is the fallback for containers that omit the former.
    for key in ("avg_frame_rate", "r_frame_rate"):
        value = _ratio(raw.get(key))
        if value > 0:
            return round(value, 3)
    return 0.0


def _ratio(value: object) -> float:
    if value is None:
        return 0.0
    numerator, separator, denominator = str(value).partition("/")
    try:
        top = float(numerator)
        bottom = float(denominator) if separator else 1.0
    except ValueError:
        return 0.0
    if bottom == 0:
        return 0.0
    return top / bottom


def _int(value: object) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        try:
            return int(float(value))
        except ValueError:
            return 0
    return 0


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


async def probe_async(path: Path | str) -> ProbeResult:
    """Run the blocking probe on a worker thread.

    ``anyio`` is already an application dependency through FastAPI; the wrapper
    keeps every caller off the event loop without adding a thread pool.
    """

    return await anyio.to_thread.run_sync(probe, Path(path))


__all__ = [
    "AudioInfo",
    "MediaError",
    "ProbeResult",
    "VideoInfo",
    "probe",
    "probe_async",
]
