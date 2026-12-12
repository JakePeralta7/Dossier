"""FilmCraft media export: sequence facts, the export script and validation.

One export opens a stored revision, asks FilmCraft to render its sequence to a
sibling temporary file (H.264/AAC at the sequence size and rate, the entire
range, software encoding, waiting for completion), and validates the result
with the PyAV probe before anything is published. Nothing here decides where an
export lives: the service owns the exports directory, the collision rule and
the sidecar manifest.

The project is FilmCraft JSON (schema 19). Reading it here, rather than in the
service, keeps the format knowledge next to the command that consumes it.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from app.edit.ticks import ticks_to_seconds
from app.media.probe import MediaError, ProbeResult, probe_async

# FilmCraft reports rates rounded to three decimals; a tenth of a frame is a
# generous tolerance that still rejects a different sequence rate.
FPS_TOLERANCE = 0.01
# AAC priming can push the container a few milliseconds past the sequence.
DURATION_SLACK_S = 0.05
# A fallback rate when a project has no readable frame rate.
_FALLBACK_FPS = 25.0

Probe = Callable[[Path], Awaitable[ProbeResult]]


class ExportRunner(Protocol):
    """The runner surface an export needs; ``FilmCraftRunner`` satisfies it."""

    async def run_script(
        self,
        commands: Iterable[Mapping[str, Any]],
        *,
        timeout_s: float,
        log_path: Path | None = None,
    ) -> list[dict[str, Any]]: ...


class ExportError(Exception):
    """The stored project cannot be exported or its output is not publishable."""


@dataclass(frozen=True, slots=True)
class SequenceFacts:
    """What an export needs to know about the stored project's sequence."""

    id: int
    width: int
    height: int
    fps: float
    sample_rate: int
    duration_s: float
    cut_starts: tuple[float, ...]
    has_audio: bool

    @property
    def frame_s(self) -> float:
        """One frame in seconds at the sequence rate."""

        return 1.0 / self.fps if self.fps > 0 else 1.0 / _FALLBACK_FPS


# ------------------------------------------------------------------ reading


def read_sequence(content: bytes) -> SequenceFacts:
    """The single sequence's id, geometry, rate, duration and cut starts.

    Raises :class:`ExportError` for a project that is not JSON, has no
    ``project.items``, or does not carry exactly one sequence with timed items.
    """

    try:
        payload = json.loads(content)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ExportError("the stored project is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise ExportError("the stored project must be a JSON object")
    project = payload.get("project")
    items = project.get("items") if isinstance(project, dict) else None
    if not isinstance(items, dict):
        raise ExportError("the stored project has no project items")

    found: list[tuple[str, dict[str, Any]]] = []
    for key, item in items.items():
        sequence = _sequence_body(item)
        if sequence is not None:
            found.append((str(key), sequence))
    if len(found) != 1:
        raise ExportError(
            "the stored project must contain exactly one sequence, "
            f"found {len(found)}"
        )
    key, sequence = found[0]
    try:
        sequence_id = int(key)
    except ValueError as exc:
        raise ExportError("the sequence id is not an integer") from exc

    settings = sequence.get("settings")
    if not isinstance(settings, dict):
        raise ExportError("the sequence has no settings")
    width = _int(settings.get("width"))
    height = _int(settings.get("height"))
    if width <= 0 or height <= 0:
        raise ExportError("the sequence has no readable frame size")
    fps = _rate(settings.get("frame_rate")) or _FALLBACK_FPS
    sample_rate = _int(settings.get("sample_rate")) or 48_000

    duration_ticks, cut_starts, has_audio = _timeline(sequence)
    if duration_ticks <= 0:
        raise ExportError("the sequence has no timed items")
    return SequenceFacts(
        id=sequence_id,
        width=width,
        height=height,
        fps=fps,
        sample_rate=sample_rate,
        duration_s=ticks_to_seconds(duration_ticks),
        cut_starts=cut_starts,
        has_audio=has_audio,
    )


def _sequence_body(item: object) -> dict[str, Any] | None:
    """The ``Sequence`` payload of one project item, if it is a sequence."""

    if not isinstance(item, dict):
        return None
    kind = item.get("kind")
    if not isinstance(kind, dict):
        return None
    sequence = kind.get("Sequence")
    return sequence if isinstance(sequence, dict) else None


def _timeline(
    sequence: dict[str, Any],
) -> tuple[int, tuple[float, ...], bool]:
    """(duration ticks, video cut starts, whether any audio is placed)."""

    end = 0
    starts: set[int] = set()
    has_audio = False
    video_tracks = sequence.get("video_tracks")
    if isinstance(video_tracks, list):
        for track in video_tracks:
            for clip in _clips(track):
                start = _int(clip.get("start"))
                end = max(end, start + _int(clip.get("duration")))
                starts.add(start)
    audio_tracks = sequence.get("audio_tracks")
    if isinstance(audio_tracks, list):
        for track in audio_tracks:
            for clip in _clips(track):
                has_audio = True
                end = max(end, _int(clip.get("start")) + _int(clip.get("duration")))
    caption_tracks = sequence.get("caption_tracks")
    if isinstance(caption_tracks, list):
        for track in caption_tracks:
            for clip in _clips(track):
                end = max(end, _int(clip.get("start")) + _int(clip.get("duration")))
    cut_starts = tuple(
        sorted({round(ticks_to_seconds(start), 3) for start in starts})
    )
    return end, cut_starts, has_audio


def _clips(track: object) -> list[dict[str, Any]]:
    if not isinstance(track, dict):
        return []
    items = track.get("items")
    if not isinstance(items, list):
        return []
    return [item for item in items if isinstance(item, dict)]


# ------------------------------------------------------------------ command


def export_commands(
    facts: SequenceFacts, *, project: Path, target: Path
) -> list[dict[str, Any]]:
    """The JSONL commands of one export: open the revision, render it."""

    return [
        {"id": "file.open", "params": {"path": str(project)}},
        {"id": "file.exportMedia", "params": export_params(facts, target)},
    ]


def export_params(facts: SequenceFacts, target: Path) -> dict[str, Any]:
    """``file.exportMedia`` parameters for a validated deliverable.

    H.264 with AAC audio at the sequence's size and rate, over the entire
    range, on the software encoder, and waiting for the render to finish so a
    nonzero exit or a missing file is reported by this call.
    """

    return {
        "path": str(target),
        "format": "h264",
        "audioCodec": "aac",
        "audio": facts.has_audio,
        "sequence": facts.id,
        "range": "entire",
        "wait": True,
        "hardwareEncoding": "off",
        "width": facts.width,
        "height": facts.height,
        "fps": facts.fps,
    }


async def run_export(
    runner: ExportRunner,
    *,
    project: Path,
    target: Path,
    facts: SequenceFacts,
    timeout_s: float,
    log_path: Path | None = None,
) -> None:
    """Run the export script and reject a result that cannot be the deliverable.

    ``runner`` is the Task 10 runner surface (``run_script``); the service
    supplies a real :class:`~app.edit.runner.FilmCraftRunner` or a fake.
    """

    commands = export_commands(facts, project=project, target=target)
    results = await runner.run_script(
        commands, timeout_s=timeout_s, log_path=log_path
    )
    if len(results) != len(commands):
        raise ExportError(
            f"FilmCraft returned {len(results)} results for {len(commands)} commands"
        )
    payload = results[-1].get("result")
    payload = payload if isinstance(payload, dict) else {}
    offline = payload.get("offlineMedia")
    if offline:
        count = len(offline) if isinstance(offline, list) else 1
        raise ExportError(
            f"FilmCraft could not read {count} media item(s) during the export"
        )
    written = payload.get("result")
    if (
        isinstance(written, dict)
        and written.get("path") is not None
        and Path(str(written["path"])).resolve() != target.resolve()
    ):
        raise ExportError("FilmCraft wrote the export to an unexpected path")


# ------------------------------------------------------------------ validation


async def validate_export(
    path: Path,
    facts: SequenceFacts,
    *,
    max_bytes: int,
    probe: Probe = probe_async,
) -> ProbeResult:
    """Prove the exported file is a playable, correctly timed deliverable.

    The file must be non-empty and below the size cap, carry exactly one video
    stream (H.264) at the sequence size and rate, an AAC stream when the
    sequence has audio, and a duration within one frame of the sequence.
    """

    try:
        size = path.stat().st_size
    except OSError as exc:
        raise ExportError("the exported file is missing") from exc
    if size <= 0:
        raise ExportError("the exported file is empty")
    if size > max_bytes:
        raise ExportError(
            f"the exported file is {size} bytes; the limit is {max_bytes}"
        )
    try:
        result = await probe(path)
    except MediaError as exc:
        raise ExportError("the exported file cannot be read as media") from exc

    videos = result.video_streams
    if len(videos) != 1:
        raise ExportError(
            f"the export must have exactly one video stream, found {len(videos)}"
        )
    video = videos[0]
    if video.codec != "h264":
        raise ExportError(f"the export video codec is {video.codec!r}, expected h264")
    if (video.width, video.height) != (facts.width, facts.height):
        raise ExportError(
            f"the export is {video.width}x{video.height}; "
            f"the sequence is {facts.width}x{facts.height}"
        )
    if abs(video.fps - facts.fps) > FPS_TOLERANCE:
        raise ExportError(
            f"the export runs at {video.fps:g} fps; the sequence is {facts.fps:g} fps"
        )
    tolerance = facts.frame_s + DURATION_SLACK_S
    if abs(result.duration_s - facts.duration_s) > tolerance:
        raise ExportError(
            f"the export is {result.duration_s:g}s long; "
            f"the sequence is {facts.duration_s:g}s (one frame is {facts.frame_s:g}s)"
        )
    if facts.has_audio:
        if result.audio is None:
            raise ExportError("the export has no audio stream")
        if result.audio.codec != "aac":
            raise ExportError(
                f"the export audio codec is {result.audio.codec!r}, expected aac"
            )
    return result


# ------------------------------------------------------------------ helpers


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


def _rate(value: object) -> float:
    """A frame rate from ``{"num": n, "den": d}`` or a plain number."""

    if isinstance(value, dict):
        numerator = _int(value.get("num"))
        denominator = _int(value.get("den")) or 1
        return round(numerator / denominator, 3) if numerator > 0 else 0.0
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return round(float(value), 3)
    return 0.0


__all__ = [
    "DURATION_SLACK_S",
    "FPS_TOLERANCE",
    "ExportError",
    "ExportRunner",
    "Probe",
    "SequenceFacts",
    "export_commands",
    "export_params",
    "read_sequence",
    "run_export",
    "validate_export",
]
