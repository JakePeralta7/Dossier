"""Decode media audio and run a small energy VAD.

Everything here is deliberately model-free. Decoding and encoding go through
PyAV (libavformat/libavcodec, in-process): packets are demuxed, decoded and
resampled to mono at the requested rate with ``AudioResampler``, then either
returned as float32 samples or encoded to WAV (pcm_s16le) / FLAC. Importing
this module requires neither a subprocess binary nor libav: ``av`` is imported
lazily inside the decode helpers, so import-light callers stay light.
"""

from __future__ import annotations

import time
import wave
from contextlib import suppress
from fractions import Fraction
from functools import partial
from pathlib import Path
from typing import Any

import anyio
import numpy as np

from app.core.redact import redact_reason
from app.media.probe import MediaError, probe

DEFAULT_SAMPLE_RATE = 16_000
_DEFAULT_TIMEOUT_S = 600.0
# Hard safety budget for untrusted decode: cap total decoded mono samples so a
# malformed/hostile container cannot force unbounded memory or disk use. Sized
# generously above the default timeouts (120 min at 48 kHz mono float32).
MAX_DECODED_AUDIO_SAMPLES = 48_000 * 60 * 120
MAX_DECODED_AUDIO_BYTES = MAX_DECODED_AUDIO_SAMPLES * 4
# Decoded frames are batched through an AudioFifo before resampling: feeding
# the resampler ~65k-sample chunks instead of one packet-sized frame at a time
# roughly halves the decode/resample wall time on long files (the resampler's
# per-call overhead and small-block inefficiency dominate otherwise).
_BATCH_SAMPLES = 65_536
# The adaptive gate never rises closer than this to the loudest window: a
# recording that is entirely speech has no quiet frames to estimate noise from,
# and without the cap the margin would reject every window.
_ADAPTIVE_PEAK_HEADROOM_DB = 3.0


def _make_deadline(timeout_s: float) -> float | None:
    return None if timeout_s is None else time.monotonic() + timeout_s


def _check_deadline(deadline: float | None, action: str) -> None:
    """Raise the shared timeout :class:`MediaError` once ``action`` overruns.

    ``action`` names what was being done (``decoding clip.mp4``) for the
    message; the wording is the one the old subprocess timeout produced.
    """

    if deadline is not None and time.monotonic() >= deadline:
        raise MediaError(f"timed out {action}")


def _open_container(path: Path, timeout_s: float) -> Any:
    """Open an input container with PyAV; fall back to a plain open if needed."""

    # Imported here, not at module scope: importing this module (the ASR and
    # service import surfaces) must not pull libav in. The import-laziness
    # harness in tests/test_backends.py pins that.
    import av

    try:
        if timeout_s is None:
            return av.open(str(path), metadata_errors="ignore")
        return av.open(str(path), metadata_errors="ignore", timeout=timeout_s)
    except TypeError:
        return av.open(str(path))


def _open_input(path: Path, timeout_s: float, prefix: str) -> Any:
    try:
        return _open_container(path, timeout_s)
    except MediaError:
        raise
    except Exception as exc:
        raise MediaError(f"{prefix}: {redact_reason(exc, path)}") from exc


def _select_audio_stream(container: Any, stream_index: int | None) -> tuple[Any | None, str | None]:
    """Resolve ``stream_index`` to an audio stream, or explain why not.

    An explicit index must name an audio stream (the per-speaker tracks in a
    multi-track recording); without one, the first audio stream in the
    container is used, matching the probe's primary audio stream.
    """

    streams = list(container.streams)
    if stream_index is not None:
        for stream in streams:
            if stream.index == stream_index:
                kind = str(stream.type or "").lower().rsplit(".", 1)[-1]
                if kind != "audio":
                    return None, f"stream {stream_index} is not an audio stream"
                return stream, None
        return None, f"stream {stream_index} not found"
    for stream in streams:
        kind = str(stream.type or "").lower().rsplit(".", 1)[-1]
        if kind == "audio":
            return stream, None
    return None, "no audio stream"


def _mono_float_samples(frame: Any) -> np.ndarray:
    """Copy a mono packed-float frame's samples out of its plane buffer.

    ``to_ndarray`` rebuilds a stacked array through several NumPy dispatch
    layers per frame; for the single plane a mono ``flt`` frame has, reading
    the plane directly is measurably cheaper on long files and identical.
    """

    plane = frame.planes[0]
    buffer = getattr(plane, "buffer", None)
    if buffer is None:
        buffer = memoryview(plane)
    return np.frombuffer(buffer, dtype="<f4", count=frame.samples).copy()


def _decode_stream(
    container: Any,
    stream: Any,
    *,
    sample_rate: int,
    deadline: float | None,
    action: str,
    media_path: Path,
    prefix: str,
    max_samples: int | None = None,
) -> np.ndarray:
    """Demux + decode + resample one stream to mono float32 at ``sample_rate``.

    ``max_samples`` stops demuxing once that many samples are collected; the
    caller truncates. It never changes the samples that are collected, so a
    short window stays aligned across the streams of one container.
    """

    import av

    chunks: list[np.ndarray] = []
    decoded_frames = 0
    collected = 0
    # Per-packet decode failures are skipped, as the old CLI pipeline skipped
    # a corrupt packet and kept the rest; a stream that yields nothing at all
    # because every packet failed (or the container stopped) is an error.
    decode_error: BaseException | None = None
    demux_error: BaseException | None = None

    try:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sample_rate)
        fifo = av.AudioFifo()

        def drain(frame: Any) -> None:
            nonlocal collected
            for converted in resampler.resample(frame):
                samples = _mono_float_samples(converted)
                chunks.append(samples)
                collected += int(samples.size)

        packet_iter = iter(container.demux(stream))
        while True:
            try:
                packet = next(packet_iter)
            except StopIteration:
                break
            except Exception as exc:  # noqa: BLE001 - handled below as partial/failed
                demux_error = exc
                break
            _check_deadline(deadline, action)
            try:
                decoded = packet.decode()
            except Exception as exc:  # noqa: BLE001 - skip this packet, keep going
                decode_error = decode_error or exc
                continue
            for frame in decoded:
                decoded_frames += 1
                if frame.samples <= 0:
                    continue
                fifo.write(frame)
                while fifo.samples >= _BATCH_SAMPLES:
                    drain(fifo.read(_BATCH_SAMPLES))
            if (collected + int(fifo.samples)) > MAX_DECODED_AUDIO_SAMPLES:
                raise MediaError(
                    f"decoded audio exceeds safety budget ({MAX_DECODED_AUDIO_SAMPLES} samples)"
                )
            if max_samples is not None and collected >= max_samples:
                break
        while fifo.samples > 0:
            drain(fifo.read(fifo.samples))
        # Flush the resampler tail, as the old pipeline flushed its buffers.
        drain(None)
    except MediaError:
        raise
    except Exception as exc:
        raise MediaError(f"{prefix}: {redact_reason(exc, media_path)}") from exc
    failure = decode_error or demux_error
    if decoded_frames == 0 and failure is not None:
        raise MediaError(f"{prefix}: {redact_reason(failure, media_path)}") from failure
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32, copy=False)


class _StreamEncoder:
    """One output stream: resample decoded frames to s16 mono and encode them."""

    def __init__(
        self,
        destination: Path,
        *,
        codec_name: str,
        format_name: str | None,
        sample_rate: int,
    ) -> None:
        import av

        # PyAV's typed ``add_stream`` returns a stream union; these are audio
        # streams by construction, so the encoder state is held untyped.
        if format_name is None:
            self.container: Any = av.open(str(destination), mode="w")
        else:
            self.container = av.open(str(destination), mode="w", format=format_name)
        self.stream: Any = self.container.add_stream(
            codec_name=codec_name, rate=sample_rate, layout="mono"
        )
        self.stream.time_base = Fraction(1, sample_rate)
        self.sample_rate = sample_rate
        self.resampler: Any = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
        self.fifo: Any = av.AudioFifo()
        self.samples = 0

    def feed(self, frame: Any) -> None:
        if frame.samples <= 0:
            return
        self.fifo.write(frame)
        while self.fifo.samples >= _BATCH_SAMPLES:
            self._encode_resampled(self.fifo.read(_BATCH_SAMPLES))

    def _encode_resampled(self, frame: Any) -> None:
        for converted in self.resampler.resample(frame):
            if converted.samples <= 0:
                continue
            converted.pts = self.samples
            converted.time_base = Fraction(1, self.sample_rate)
            self.samples += converted.samples
            for packet in self.stream.encode(converted):
                self.container.mux(packet)

    def flush(self) -> None:
        while self.fifo.samples > 0:
            self._encode_resampled(self.fifo.read(self.fifo.samples))
        self._encode_resampled(None)
        for packet in self.stream.encode(None):
            self.container.mux(packet)

    def close(self) -> None:
        with suppress(Exception):
            self.container.close()


def _extract_selected(
    media_path: Path,
    selections: dict[int | None, Path],
    *,
    codec_name: str,
    format_name: str | None,
    sample_rate: int,
    timeout_s: float,
    action: str,
    prefix: str,
) -> None:
    """Write the selected streams in a single demux pass.

    ``selections`` maps a stream index (``None`` for the first audio stream)
    to its output path. Packets are routed by ``packet.stream`` — the dummy
    flush packets at end of file carry ``stream_index`` 0 regardless of the
    stream they flush, so the packet's stream is the only reliable key.
    """

    deadline = _make_deadline(timeout_s)
    _check_deadline(deadline, action)
    container = _open_input(media_path, timeout_s, prefix)
    encoders: dict[int, _StreamEncoder] = {}
    try:
        streams: dict[int, Any] = {}
        for stream_index, destination in selections.items():
            stream, reason = _select_audio_stream(container, stream_index)
            if stream is None:
                raise MediaError(f"{prefix}: {reason}")
            streams[stream.index] = stream
            encoders[stream.index] = _StreamEncoder(
                destination,
                codec_name=codec_name,
                format_name=format_name,
                sample_rate=sample_rate,
            )
        try:
            # As in decode: a corrupt packet is skipped and the rest of the
            # stream still lands; a stream that yields no frames at all
            # because its packets failed is reported as an error below.
            decoded_frames: dict[int, int] = {index: 0 for index in streams}
            decoded_samples: dict[int, int] = {index: 0 for index in streams}
            stream_errors: dict[int, BaseException] = {}
            demux_error: BaseException | None = None
            packet_iter = iter(container.demux(list(streams.values())))
            while True:
                try:
                    packet = next(packet_iter)
                except StopIteration:
                    break
                except Exception as exc:  # noqa: BLE001 - partial/failed handling below
                    demux_error = exc
                    break
                _check_deadline(deadline, action)
                packet_stream = packet.stream
                index = packet_stream.index if packet_stream is not None else packet.stream_index
                encoder = encoders.get(index) if index is not None else None
                if encoder is None or index is None:
                    continue
                try:
                    decoded = packet.decode()
                except Exception as exc:  # noqa: BLE001 - skip this packet
                    stream_errors.setdefault(index, exc)
                    continue
                for frame in decoded:
                    decoded_frames[index] += 1
                    decoded_samples[index] += int(frame.samples)
                    if decoded_samples[index] > MAX_DECODED_AUDIO_SAMPLES:
                        raise MediaError(
                            "decoded audio exceeds safety budget "
                            f"({MAX_DECODED_AUDIO_SAMPLES} samples)"
                        )
                    encoder.feed(frame)
            for index in streams:
                failure = stream_errors.get(index, demux_error)
                if decoded_frames[index] == 0 and failure is not None:
                    raise MediaError(f"{prefix}: {redact_reason(failure, media_path)}") from failure
            for encoder in encoders.values():
                encoder.flush()
        except MediaError:
            raise
        except Exception as exc:
            raise MediaError(f"{prefix}: {redact_reason(exc, media_path)}") from exc
    except MediaError:
        raise
    except Exception as exc:
        raise MediaError(f"{prefix}: {redact_reason(exc, media_path)}") from exc
    finally:
        for encoder in encoders.values():
            encoder.close()
        with suppress(Exception):
            container.close()


def decode_audio(
    path: Path | str,
    *,
    stream_index: int | None = None,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
    max_samples: int | None = None,
) -> np.ndarray:
    """Decode any audio or video file to mono float32 at ``sample_rate``.

    ``stream_index`` selects an absolute container stream (the per-speaker
    tracks in a multi-track recording); without it the first audio stream is
    used. A stream that decodes to no samples returns an empty array, which
    keeps "probe and find out" callers simple. Every failure is a
    :class:`~app.media.probe.MediaError` with the decoder's reason as detail.
    """

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if stream_index is not None and stream_index < 0:
        raise ValueError("stream_index must be non-negative")
    if max_samples is not None and max_samples > MAX_DECODED_AUDIO_SAMPLES:
        raise MediaError(
            f"requested audio decode exceeds safety budget ({MAX_DECODED_AUDIO_SAMPLES} samples)"
        )
    media_path = Path(path).expanduser()
    if not media_path.is_file():
        raise MediaError(f"media file is missing: {media_path}")

    action = f"decoding {media_path.name}"
    prefix = f"could not decode audio from {media_path.name}"
    deadline = _make_deadline(timeout_s)
    _check_deadline(deadline, action)
    container = _open_input(media_path, timeout_s, prefix)
    try:
        stream, reason = _select_audio_stream(container, stream_index)
        if stream is None:
            raise MediaError(f"{prefix}: {reason}")
        return _decode_stream(
            container,
            stream,
            sample_rate=sample_rate,
            deadline=deadline,
            action=action,
            media_path=media_path,
            prefix=prefix,
            max_samples=max_samples,
        )
    finally:
        with suppress(Exception):
            container.close()


def decode_audio_head(
    path: Path | str,
    *,
    stream_index: int | None = None,
    window_s: float = 300.0,
    skip_s: float = 3.0,
    sample_rate: int = 16_000,
    timeout_s: float = 300.0,
) -> np.ndarray:
    """Decode one fixed window from the start of a stream, for content analysis.

    Always starting at sample zero keeps every stream of one container
    sample-aligned, which is what lets a mix be recognised as a sum of the
    isolated tracks. ``skip_s`` drops a leader/slate, identically for every
    stream.
    """

    if window_s <= 0:
        raise ValueError("window_s must be positive")
    if skip_s < 0:
        raise ValueError("skip_s must be non-negative")
    if skip_s >= window_s:
        raise ValueError("skip_s must be smaller than window_s")
    start = int(round(skip_s * sample_rate))
    take = int(round(window_s * sample_rate))
    samples = decode_audio(
        path,
        stream_index=stream_index,
        sample_rate=sample_rate,
        timeout_s=timeout_s,
        max_samples=start + take,
    )
    return samples[start : start + take]


async def decode_audio_head_async(
    path: Path | str,
    *,
    stream_index: int | None = None,
    window_s: float = 300.0,
    skip_s: float = 3.0,
    sample_rate: int = 16_000,
    timeout_s: float = 300.0,
) -> np.ndarray:
    """Run :func:`decode_audio_head` on a worker thread."""

    return await anyio.to_thread.run_sync(
        partial(
            decode_audio_head,
            path,
            stream_index=stream_index,
            window_s=window_s,
            skip_s=skip_s,
            sample_rate=sample_rate,
            timeout_s=timeout_s,
        )
    )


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
    # Keep the real suffix: the muxer is chosen from the output extension.
    temporary = target.with_name(f".{target.stem}.tmp{target.suffix}")
    if temporary.exists():
        temporary.unlink()

    try:
        _extract_selected(
            media_path,
            {stream_index: temporary},
            codec_name="flac",
            format_name=None,
            sample_rate=sample_rate,
            timeout_s=timeout_s,
            action=f"extracting {media_path.name}",
            prefix=f"could not extract stream {stream_index} from {media_path.name}",
        )
    except MediaError:
        temporary.unlink(missing_ok=True)
        raise
    temporary.replace(target)
    return target


def extract_audio_streams(
    path: Path | str,
    destinations: dict[int, Path],
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    timeout_s: float = 3600.0,
) -> dict[int, Path]:
    """Extract several streams from one container in a single demux pass.

    A multi-track master is usually on a slow mount. Reading it once and writing
    one small FLAC per speaker beats demuxing the container once per track.
    """

    if not destinations:
        return {}
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    for stream_index in destinations:
        if stream_index < 0:
            raise ValueError("stream_index must be non-negative")
    media_path = Path(path).expanduser()
    if not media_path.is_file():
        raise MediaError(f"media file is missing: {media_path}")

    temporary: dict[int | None, Path] = {}
    for stream_index, destination in destinations.items():
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(f".{target.stem}.tmp{target.suffix}")
        temp.unlink(missing_ok=True)
        temporary[stream_index] = temp

    try:
        _extract_selected(
            media_path,
            temporary,
            codec_name="flac",
            format_name=None,
            sample_rate=sample_rate,
            timeout_s=timeout_s,
            action=f"extracting {media_path.name}",
            prefix=f"could not extract streams from {media_path.name}",
        )
    except MediaError:
        for temp in temporary.values():
            temp.unlink(missing_ok=True)
        raise

    result: dict[int, Path] = {}
    for key, temp in temporary.items():
        assert key is not None  # keys are the caller's int stream indexes
        temp.replace(Path(destinations[key]))
        result[key] = Path(destinations[key])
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
    that may sit on a slow mount. ``stream_index`` selects an absolute container
    stream of a multi-track container; without it the first audio stream is
    used. ``destination`` is a scratch file the caller owns and removes; a
    failed run leaves nothing behind.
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

    try:
        _extract_selected(
            media_path,
            {stream_index: target},
            codec_name="pcm_s16le",
            format_name="wav",
            sample_rate=sample_rate,
            timeout_s=timeout_s,
            action=f"extracting {media_path.name}",
            prefix=f"could not extract audio from {media_path.name}",
        )
    except MediaError:
        # A timeout or decode failure can leave a partial WAV behind.
        target.unlink(missing_ok=True)
        raise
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
    """Container duration in seconds, through the shared probe helper."""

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
