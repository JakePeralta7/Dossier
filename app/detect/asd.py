"""Light-ASD active-speaker scoring.

The M3c pipeline owns face clustering and crops; this backend owns the model.
It accepts either an ONNX artifact (ONNX Runtime) or a TorchScript artifact
(``torch.jit.load``), and computes the front end documented by Light-ASD:

* video: 112x112 grayscale crops at 25 fps,
* audio: 13 MFCC coefficients at 100 fps from 16 kHz mono.

ONNX Runtime and torch are imported lazily. Dossier does not ship the original
Light-ASD training code; the ONNX artifact is exported from the vendored MIT
checkpoint (see ``docs/models.md``).
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import anyio
import numpy as np

from app.core.protocols import FaceTrackData
from app.core.registry import register
from app.detect.registry import ASD_BACKENDS
from app.media.audio import DEFAULT_SAMPLE_RATE, decode_audio_async

VIDEO_FPS = 25.0
MFCC_RATE = 100
FACE_SIZE = 112
N_MFCC = 13
_AUDIO_PER_VIDEO = int(MFCC_RATE / VIDEO_FPS)  # 4 MFCC frames per video frame

CropProvider = Callable[[FaceTrackData], Sequence[np.ndarray]]


def mfcc(
    waveform: np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
    frame_length_s: float = 0.025,
    hop_s: float = 0.01,
    n_fft: int = 512,
    n_mels: int = 40,
    fmin: float = 20.0,
    fmax: float | None = None,
) -> np.ndarray:
    """Return ``(frames, n_mfcc)`` MFCCs without a torch/torchaudio dependency.

    This is the small numpy front end Light-ASD documents (25 ms frames, 10 ms
    hop). It is intentionally not a full feature extractor: no energy/liftering
    normalisation, because the exported network consumes the raw coefficients.
    """

    if sample_rate != DEFAULT_SAMPLE_RATE:
        raise ValueError("Light-ASD expects 16 kHz audio")
    if n_mfcc < 1 or n_mels < n_mfcc:
        raise ValueError("n_mfcc must be positive and at most n_mels")
    if frame_length_s <= 0 or hop_s <= 0:
        raise ValueError("frame_length_s and hop_s must be positive")

    wave = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if wave.size == 0:
        return np.zeros((0, n_mfcc), dtype=np.float32)

    frame_length = max(1, int(round(sample_rate * frame_length_s)))
    hop_length = max(1, int(round(sample_rate * hop_s)))
    if wave.size < frame_length:
        wave = np.pad(wave, (0, frame_length - wave.size))

    frame_count = 1 + (wave.size - frame_length) // hop_length
    frames = np.lib.stride_tricks.sliding_window_view(wave, frame_length)[::hop_length]
    frames = frames[:frame_count] * np.hamming(frame_length).astype(np.float32)

    spectrum = np.fft.rfft(frames.astype(np.float64), n=n_fft, axis=1)
    power = spectrum.real**2 + spectrum.imag**2
    filterbank = _mel_filterbank(
        sample_rate, n_fft, n_mels, fmin, sample_rate / 2.0 if fmax is None else fmax
    )
    energies = power @ filterbank.T
    log_energies = np.log(np.maximum(energies, 1e-10))

    mel_points = np.arange(n_mels, dtype=np.float64)
    coeffs = np.arange(n_mfcc, dtype=np.float64)[:, None]
    dct = np.cos(np.pi * coeffs * (2.0 * mel_points + 1.0) / (2.0 * n_mels))
    dct *= np.sqrt(2.0 / n_mels)
    dct[0] *= np.sqrt(0.5)
    return (log_energies @ dct.T).astype(np.float32)


def _mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    fmin: float,
    fmax: float,
) -> np.ndarray:
    def hz_to_mel(hz: float) -> float:
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_points = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)
    bins = np.clip(bins, 0, n_fft // 2)

    bank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for index in range(n_mels):
        left, center, right = int(bins[index]), int(bins[index + 1]), int(bins[index + 2])
        center = max(center, left + 1)
        right = max(right, center + 1)
        for bin_index in range(left, min(center, bank.shape[1])):
            bank[index, bin_index] = (bin_index - left) / (center - left)
        for bin_index in range(center, min(right, bank.shape[1])):
            bank[index, bin_index] = (right - bin_index) / (right - center)
    return bank


def _prepare_crop(crop: np.ndarray) -> np.ndarray:
    image = np.asarray(crop, dtype=np.float32)
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3:
        if image.shape[2] >= 3:
            # OpenCV crops are BGR.
            gray = 0.114 * image[..., 0] + 0.587 * image[..., 1] + 0.299 * image[..., 2]
        else:
            gray = image[..., 0]
    else:
        raise ValueError("face crops must be HxW or HxWx3 arrays")

    if gray.shape != (FACE_SIZE, FACE_SIZE):
        gray = _resize_nearest(gray, FACE_SIZE, FACE_SIZE)
    return ((gray / 255.0) - 0.4161) / 0.1688


def _resize_nearest(image: np.ndarray, height: int, width: int) -> np.ndarray:
    rows = np.linspace(0, image.shape[0] - 1, height).round().astype(int)
    columns = np.linspace(0, image.shape[1] - 1, width).round().astype(int)
    return image[rows][:, columns]


@register(ASD_BACKENDS, "light-asd")
class LightAsdScorer:
    """``ActiveSpeakerDetector`` backed by a Light-ASD ONNX/TorchScript export."""

    name = "light-asd"

    def __init__(
        self,
        model_path: Path | str,
        *,
        name: str = "light-asd",
        device: str | None = None,
        crop_provider: CropProvider | None = None,
    ) -> None:
        self.name = name
        self.model_path = Path(model_path)
        self.crop_provider = crop_provider
        self._lock = threading.Lock()
        self._session: Any = None
        self._module: Any = None

        if not self.model_path.is_file():
            raise RuntimeError(
                f"Light-ASD artifact is missing: {self.model_path}; export it "
                "with `python -m dossier_training.run export-asd` (see "
                "docs/models.md) or set DOSSIER_ASD_MODEL_PATH"
            )

        suffix = self.model_path.suffix.lower()
        if suffix == ".onnx":
            try:
                import onnxruntime
            except ImportError as exc:
                raise RuntimeError(
                    "onnxruntime is not installed; install the Dossier worker "
                    "extra (`uv sync --extra worker`)"
                ) from exc
            providers = ["CPUExecutionProvider"]
            if device and device != "cpu":
                providers.insert(0, "CUDAExecutionProvider")
            self._session = onnxruntime.InferenceSession(
                str(self.model_path), providers=providers
            )
        elif suffix in {".pt", ".pth", ".torchscript"}:
            try:
                import torch
            except ImportError as exc:
                raise RuntimeError(
                    "torch is not installed; install the training extra or "
                    "export the ASD artifact to ONNX"
                ) from exc
            self._module = torch.jit.load(
                str(self.model_path), map_location=device or "cpu"
            )
            self._module.eval()
        else:
            raise RuntimeError(
                f"unsupported ASD artifact {self.model_path.suffix!r}; use .onnx "
                "or a TorchScript .pt/.pth"
            )

    async def scores(
        self,
        face_tracks: Sequence[FaceTrackData],
        audio: Path,
        *,
        crops: Sequence[Sequence[np.ndarray]] | None = None,
        samples: np.ndarray | None = None,
        fps: float = VIDEO_FPS,
    ) -> list[float]:
        """Return one mean score per face track.

        ``crops`` carries the per-track 25 fps face crops that M3c already has;
        it is keyword-only because the protocol itself only passes track
        metadata and the audio path. When omitted, the constructor's
        ``crop_provider`` is used. ``samples`` is the already-decoded 16 kHz
        mono audio; when omitted the path is decoded here.
        """

        tracks = list(face_tracks)
        if not tracks:
            return []

        track_crops: Sequence[Sequence[np.ndarray]]
        if crops is not None:
            track_crops = crops
        elif self.crop_provider is not None:
            track_crops = [self.crop_provider(track) for track in tracks]
        else:
            raise RuntimeError(
                "Light-ASD needs per-track face crops; pass crops=... or build "
                "the scorer with crop_provider=..."
            )
        if len(track_crops) != len(tracks):
            raise ValueError("crops must have one sequence per face track")

        if samples is None:
            samples = await decode_audio_async(audio, sample_rate=DEFAULT_SAMPLE_RATE)
        return await anyio.to_thread.run_sync(
            self.scores_blocking, tracks, samples, track_crops, fps
        )

    async def frame_scores(
        self,
        face_track: FaceTrackData,
        audio: Path,
        *,
        crops: Sequence[np.ndarray] | None = None,
        samples: np.ndarray | None = None,
    ) -> list[float]:
        """Per-frame scores for one track at the native 25 fps.

        Frame ``i`` belongs to ``face_track.start_s + i / VIDEO_FPS``; the
        track service fuses these into speaker turns. ``crops`` overrides the
        constructor's ``crop_provider`` and ``samples`` overrides decoding the
        audio path, so a caller scoring several tracks of one angle decodes
        its audio once.
        """

        if crops is not None:
            track_crops = list(crops)
        elif self.crop_provider is not None:
            track_crops = list(self.crop_provider(face_track))
        else:
            raise RuntimeError(
                "Light-ASD needs per-track face crops; pass crops=... or build "
                "the scorer with crop_provider=..."
            )
        if samples is None:
            samples = await decode_audio_async(audio, sample_rate=DEFAULT_SAMPLE_RATE)
        segment = _slice_audio(samples, face_track.start_s, face_track.end_s)
        scores = await anyio.to_thread.run_sync(
            self.frame_scores_blocking, track_crops, segment
        )
        return [float(score) for score in scores]

    def scores_blocking(
        self,
        face_tracks: Sequence[FaceTrackData],
        samples: np.ndarray,
        crops: Sequence[Sequence[np.ndarray]],
        fps: float = VIDEO_FPS,
    ) -> list[float]:
        results: list[float] = []
        for track, track_crops in zip(face_tracks, crops, strict=True):
            segment = _slice_audio(samples, track.start_s, track.end_s)
            results.append(self.score_track_blocking(track_crops, segment, fps=fps))
        return results

    def score_track_blocking(
        self,
        crops: Sequence[np.ndarray],
        audio: np.ndarray,
        *,
        fps: float = VIDEO_FPS,
    ) -> float:
        """Mean score for one track's crops and audio segment."""

        frame_scores = self.frame_scores_blocking(crops, audio, fps=fps)
        if frame_scores.size == 0:
            raise RuntimeError("Light-ASD returned no frame scores")
        return float(frame_scores.mean())

    def frame_scores_blocking(
        self,
        crops: Sequence[np.ndarray],
        audio: np.ndarray,
        *,
        fps: float = VIDEO_FPS,
    ) -> np.ndarray:
        """Per-frame scores; M3c writes these to ``analysis/asd.json``."""

        if abs(fps - VIDEO_FPS) > 1e-6:
            raise ValueError(f"Light-ASD expects {VIDEO_FPS:g} fps crops, got {fps:g}")
        crop_list = list(crops)
        if not crop_list:
            raise ValueError("a face track needs at least one crop")

        video = np.stack([_prepare_crop(crop) for crop in crop_list], axis=0)
        features = _fit_length(
            mfcc(np.asarray(audio, dtype=np.float32).reshape(-1)),
            len(crop_list) * _AUDIO_PER_VIDEO,
        )
        with self._lock:
            if self._session is not None:
                scores = self._run_onnx(video, features)
            else:
                scores = self._run_torch(video, features)
        return np.clip(np.asarray(scores, dtype=np.float32).reshape(-1), 0.0, 1.0)

    def _run_onnx(self, video: np.ndarray, audio: np.ndarray) -> np.ndarray:
        inputs = list(self._session.get_inputs())
        if not inputs:
            raise RuntimeError("Light-ASD ONNX model has no inputs")

        video_input = _pick_input(inputs, ("video", "image", "frame"))
        audio_input = _pick_input(inputs, ("audio", "mfcc", "speech"))
        remaining = [item for item in inputs if item is not video_input and item is not audio_input]
        if video_input is None:
            video_input = remaining.pop(0) if remaining else inputs[0]
        if audio_input is None:
            audio_input = remaining.pop(0) if remaining else inputs[-1]

        feeds = {
            str(video_input.name): _fit_video(video, list(video_input.shape)),
            str(audio_input.name): _fit_audio(audio, list(audio_input.shape)),
        }
        outputs = self._session.run(None, feeds)
        if not outputs:
            raise RuntimeError("Light-ASD ONNX model returned no output")
        return _normalise_scores(outputs[0])

    def _run_torch(self, video: np.ndarray, audio: np.ndarray) -> np.ndarray:
        import torch

        audio_tensor = torch.from_numpy(np.ascontiguousarray(audio))[None]
        video_tensor = torch.from_numpy(np.ascontiguousarray(video))[None, :, None]
        with torch.no_grad():
            try:
                output = self._module(audio_tensor, video_tensor)
            except (TypeError, RuntimeError):
                output = self._module(video_tensor, audio_tensor)
        return _normalise_scores(output.detach().cpu().numpy())


def _pick_input(inputs: Sequence[Any], needles: Sequence[str]) -> Any | None:
    for needle in needles:
        for item in inputs:
            if needle in str(item.name).lower():
                return item
    return None


def _dim(shape: Sequence[Any], index: int) -> int | None:
    if index >= len(shape):
        return None
    value = shape[index]
    return value if isinstance(value, int) else None


def _fit_video(video: np.ndarray, shape: list[Any]) -> np.ndarray:
    rank = len(shape)
    if rank <= 3:
        return video
    if rank == 4:
        if _dim(shape, 1) == 1:
            return video[:, None, :, :]
        return video[None, :, :, :]
    if _dim(shape, 1) == 1:
        return video[None, None, :, :, :]
    if _dim(shape, 2) == 1:
        return video[None, :, None, :, :]
    return video[None, :, :, :, None]


def _fit_audio(audio: np.ndarray, shape: list[Any]) -> np.ndarray:
    rank = len(shape)
    if rank <= 2:
        return audio
    if rank == 3:
        return audio[None, :, :]
    if rank == 4:
        if _dim(shape, 1) == 1:
            return audio[None, None, :, :]
        return audio[None, :, :, None]
    return audio[None, :, :, None, None]


def _fit_length(features: np.ndarray, length: int) -> np.ndarray:
    if length <= 0:
        return features[:0]
    if features.shape[0] >= length:
        return features[:length]
    padding = np.zeros((length - features.shape[0], features.shape[1]), dtype=features.dtype)
    return np.concatenate([features, padding], axis=0)


def _slice_audio(samples: np.ndarray, start_s: float, end_s: float) -> np.ndarray:
    wave = np.asarray(samples, dtype=np.float32).reshape(-1)
    start = max(0, int(round(start_s * DEFAULT_SAMPLE_RATE)))
    end = min(wave.size, int(round(end_s * DEFAULT_SAMPLE_RATE)))
    if end <= start:
        return np.zeros(0, dtype=np.float32)
    return wave[start:end]


def _normalise_scores(output: Any) -> np.ndarray:
    scores = np.asarray(output, dtype=np.float32).reshape(-1)
    if scores.size and (scores.min() < 0.0 or scores.max() > 1.0):
        scores = 1.0 / (1.0 + np.exp(-scores))
    return np.clip(scores, 0.0, 1.0)


__all__ = ["LightAsdScorer", "mfcc", "VIDEO_FPS"]
