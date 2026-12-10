"""Decode media audio and run a small energy VAD.

Everything here is deliberately model-free. ``ffmpeg`` is invoked as an argv
list (never a shell string) and asked for raw little-endian float32 samples, so
the returned array can go straight into sherpa-onnx or the ASD front end.
Importing this module does not require ffmpeg: only the functions do.
"""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import anyio
import numpy as np

from app.media.probe import MediaError, probe

DEFAULT_SAMPLE_RATE = 16_000
_DEFAULT_TIMEOUT_S = 600.0
# The adaptive gate never rises closer than this to the loudest window: a
# recording that is entirely speech has no quiet frames to estimate noise from,
# and without the cap the margin would reject every window.
_ADAPTIVE_PEAK_HEADROOM_DB = 3.0


def decode_audio(
    path: Path | str,
    *,
    stream_index: int | None = None,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
) -> np.ndarray:
    """Decode any audio or video file to mono float32 at ``sample_rate``.

    ``stream_index`` selects an absolute ffprobe stream (the per-speaker tracks
    in a multi-track recording); without it the first audio stream is used. A
    file with no audio returns an empty array, which keeps "probe and find out"
    callers simple. Every failure is a
    :class:`~app.media.probe.MediaError` with the last ffmpeg line as detail.
    """

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if stream_index is not None and stream_index < 0:
        raise ValueError("stream_index must be non-negative")
    media_path = Path(path).expanduser()
    if not media_path.is_file():
        raise MediaError(f"media file is missing: {media_path}")

    argv = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(media_path),
        "-vn",
    ]
    if stream_index is not None:
        argv.extend(["-map", f"0:{stream_index}"])
    argv.extend(
        [
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "pipe:1",
        ]
    )
    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            check=False,
            timeout=timeout_s,
        )
    except FileNotFoundError as exc:
        raise MediaError("ffmpeg was not found on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaError(f"ffmpeg timed out decoding {media_path.name}") from exc
    except OSError as exc:
        raise MediaError(f"could not run ffmpeg: {exc}") from exc

    if completed.returncode != 0:
        detail = (completed.stderr or b"").decode("utf-8", "replace").strip().splitlines()
        reason = detail[-1] if detail else "ffmpeg failed"
        raise MediaError(f"could not decode audio from {media_path.name}: {reason}")

    raw = completed.stdout or b""
    if not raw:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)


async def decode_audio_async(
    path: Path | str,
    *,
    stream_index: int | None = None,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
) -> np.ndarray:
    """Run :func:`decode_audio` on a worker thread."""

    return await anyio.to_thread.run_sync(
        lambda: decode_audio(
            path,
            stream_index=stream_index,
            sample_rate=sample_rate,
            timeout_s=timeout_s,
        )
    )


def extract_audio_stream(
    path: Path | str,
    destination: Path | str,
    *,
    stream_index: int,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    timeout_s: float = 3600.0,
) -> Path:
    """Extract one embedded audio stream to a small local FLAC cache.

    The original multi-track container can be huge and on a network mount; VAD
    and voice embedding should read it once, not once per speaker. The cache is
    derived data under the episode workspace and can be deleted safely.
    """

    if stream_index < 0:
        raise ValueError("stream_index must be non-negative")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    media_path = Path(path).expanduser()
    if not media_path.is_file():
        raise MediaError(f"media file is missing: {media_path}")
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Keep the real suffix: ffmpeg chooses the muxer from the output extension.
    temporary = target.with_name(f".{target.stem}.tmp{target.suffix}")
    if temporary.exists():
        temporary.unlink()

    argv = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-i",
        str(media_path),
        "-map",
        f"0:{stream_index}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "flac",
        str(temporary),
    ]
    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            check=False,
            timeout=timeout_s,
        )
    except FileNotFoundError as exc:
        raise MediaError("ffmpeg was not found on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaError(f"ffmpeg timed out extracting {media_path.name}") from exc
    except OSError as exc:
        raise MediaError(f"could not run ffmpeg: {exc}") from exc

    if completed.returncode != 0:
        temporary.unlink(missing_ok=True)
        detail = (completed.stderr or b"").decode("utf-8", "replace").strip().splitlines()
        reason = detail[-1] if detail else "ffmpeg failed"
        raise MediaError(
            f"could not extract stream {stream_index} from {media_path.name}: {reason}"
        )
    temporary.replace(target)
    return target


def extract_audio_streams(
    path: Path | str,
    destinations: dict[int, Path],
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    timeout_s: float = 3600.0,
) -> dict[int, Path]:
    """Extract several streams from one container in a single ffmpeg pass.

    A multi-track master is usually on a slow mount. Reading it once and writing
    one small FLAC per speaker beats invoking ffmpeg once per track.
    """

    if not destinations:
        return {}
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    media_path = Path(path).expanduser()
    if not media_path.is_file():
        raise MediaError(f"media file is missing: {media_path}")

    temporary: dict[int, Path] = {}
    argv = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(media_path)]
    for stream_index, destination in destinations.items():
        if stream_index < 0:
            raise ValueError("stream_index must be non-negative")
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(f".{target.stem}.tmp{target.suffix}")
        temp.unlink(missing_ok=True)
        temporary[stream_index] = temp
        argv += [
            "-map",
            f"0:{stream_index}",
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-c:a",
            "flac",
            str(temp),
        ]

    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            check=False,
            timeout=timeout_s,
        )
    except FileNotFoundError as exc:
        raise MediaError("ffmpeg was not found on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaError(f"ffmpeg timed out extracting {media_path.name}") from exc
    except OSError as exc:
        raise MediaError(f"could not run ffmpeg: {exc}") from exc

    if completed.returncode != 0:
        for temp in temporary.values():
            temp.unlink(missing_ok=True)
        detail = (
            (completed.stderr or b"").decode("utf-8", "replace").strip().splitlines()
        )
        reason = detail[-1] if detail else "ffmpeg failed"
        raise MediaError(f"could not extract streams from {media_path.name}: {reason}")

    result: dict[int, Path] = {}
    for stream_index, temp in temporary.items():
        temp.replace(Path(destinations[stream_index]))
        result[stream_index] = Path(destinations[stream_index])
    return result


def extract_wav(
    path: Path | str,
    destination: Path | str,
    *,
    stream_index: int | None = None,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    timeout_s: float = 3600.0,
) -> Path:
    """Extract one audio stream as a mono 16-bit PCM WAV at ``sample_rate``.

    Speech recognition reads this small local copy instead of decoding a master
    that may sit on a slow mount. ``stream_index`` selects an absolute ffprobe
    stream of a multi-track container; without it ffmpeg keeps the file's
    default audio stream. ``destination`` is a scratch file the caller owns and
    removes; a failed run leaves nothing behind.
    """

    if stream_index is not None and stream_index < 0:
        raise ValueError("stream_index must be non-negative")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    media_path = Path(path).expanduser()
    if not media_path.is_file():
        raise MediaError(f"media file is missing: {media_path}")
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)

    argv = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(media_path)]
    if stream_index is not None:
        argv += ["-map", f"0:{stream_index}"]
    argv += [
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        str(target),
    ]
    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            check=False,
            timeout=timeout_s,
        )
    except FileNotFoundError as exc:
        raise MediaError("ffmpeg was not found on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaError(f"ffmpeg timed out extracting {media_path.name}") from exc
    except OSError as exc:
        raise MediaError(f"could not run ffmpeg: {exc}") from exc

    if completed.returncode != 0:
        target.unlink(missing_ok=True)
        detail = (completed.stderr or b"").decode("utf-8", "replace").strip().splitlines()
        reason = detail[-1] if detail else "ffmpeg failed"
        raise MediaError(f"could not extract audio from {media_path.name}: {reason}")
    return target


def read_pcm16_wav(path: Path | str) -> tuple[int, np.ndarray]:
    """Read a 16-bit PCM WAV file as mono float32 samples at its own rate.

    Stereo (or wider) input is averaged to mono. A file that is not 16-bit PCM
    raises ``ValueError``; a missing or unreadable file raises ``OSError``.
    """

    try:
        with wave.open(str(path), "rb") as handle:
            if handle.getcomptype() != "NONE" or handle.getsampwidth() != 2:
                raise ValueError("expected uncompressed 16-bit PCM")
            sample_rate = handle.getframerate()
            channels = handle.getnchannels()
            raw = handle.readframes(handle.getnframes())
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"not a readable WAV file: {Path(path).name}") from exc
    if sample_rate <= 0 or channels <= 0:
        raise ValueError("WAV file has no audio frames")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return sample_rate, samples.reshape(-1)


def duration(path: Path | str) -> float:
    """Container duration in seconds, through the shared ffprobe helper."""

    return probe(path).duration_s


async def duration_async(path: Path | str) -> float:
    """Run :func:`duration` on a worker thread."""

    return await anyio.to_thread.run_sync(duration, path)


def energy_vad(
    samples: np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    window_s: float = 0.03,
    threshold_db: float | None = None,
    absolute_floor: float = 1e-5,
    min_speech_s: float = 0.25,
    min_gap_s: float = 0.15,
    margin_db: float = 6.0,
    noise_percentile: float = 10.0,
) -> list[tuple[float, float]]:
    """Return speech intervals from a windowed RMS energy gate.

    Windowing is non-overlapping and deliberately simple; M3c uses this for
    per-microphone turns where one speaker owns a physical mic. Short runs are
    dropped and nearby runs are merged so a breath does not split a turn.

    ``threshold_db`` keeps the original fixed gate in dBFS. When it is ``None``
    (the default) the gate adapts to the recording: the ``noise_percentile``-th
    percentile of per-window RMS in dB plus ``margin_db``, clamped by
    ``absolute_floor``. A fixed threshold is therefore still available for
    callers that know their noise floor.
    """

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if window_s <= 0:
        raise ValueError("window_s must be positive")
    if min_speech_s < 0 or min_gap_s < 0:
        raise ValueError("min_speech_s and min_gap_s must be non-negative")
    if margin_db < 0:
        raise ValueError("margin_db must be non-negative")
    if not 0.0 <= noise_percentile <= 100.0:
        raise ValueError("noise_percentile must be between 0 and 100")

    wave = np.asarray(samples, dtype=np.float32).reshape(-1)
    if wave.size == 0:
        return []

    window = max(1, int(round(sample_rate * window_s)))
    # Pad the tail so the last partial window is still measured.
    padded = np.pad(wave, (0, (-wave.size) % window))
    frames = padded.reshape(-1, window)
    rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    if threshold_db is None:
        # Absolute floor as a dB value keeps digital silence finite and lets
        # a completely silent recording resolve to "nothing is speech".
        levels = 20.0 * np.log10(np.maximum(rms, absolute_floor))
        noise_db = float(np.percentile(levels, noise_percentile))
        threshold_db = min(
            noise_db + margin_db,
            float(levels.max()) - _ADAPTIVE_PEAK_HEADROOM_DB,
        )
    threshold = max(absolute_floor, float(10.0 ** (threshold_db / 20.0)))
    voiced = rms >= threshold

    runs: list[list[float]] = []
    start: int | None = None
    for index, is_voiced in enumerate(voiced):
        if is_voiced and start is None:
            start = index
        elif not is_voiced and start is not None:
            runs.append([start * window_s, index * window_s])
            start = None
    if start is not None:
        runs.append([start * window_s, min(wave.size / sample_rate, voiced.size * window_s)])

    merged: list[list[float]] = []
    for run in runs:
        if merged and run[0] - merged[-1][1] < min_gap_s:
            merged[-1][1] = run[1]
        else:
            merged.append(run)

    return [
        (round(start_s, 3), round(end_s, 3))
        for start_s, end_s in merged
        if end_s - start_s >= min_speech_s
    ]


__all__ = [
    "DEFAULT_SAMPLE_RATE",
    "decode_audio",
    "decode_audio_async",
    "duration",
    "duration_async",
    "energy_vad",
    "extract_audio_stream",
    "extract_audio_streams",
    "extract_wav",
    "read_pcm16_wav",
]
