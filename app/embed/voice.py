"""Speaker embeddings: ERes2Net and ECAPA-TDNN backends.

Three registered backends share the 192-d speaker contract:

``eres2net``
    sherpa-onnx's speaker-embedding extractor, the same upstream 3D-Speaker
    model (``3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx``).
    sherpa owns the waveform front end.

``eres2net-onnx``
    Dossier's own fine-tuned ``voice.onnx`` export from M7. The 3D-Speaker
    exporter writes a feature-input graph ``(batch, frames, 80) -> 192``, which
    sherpa-onnx does not read; this backend computes the Kaldi-compatible fbank
    front end locally, honours the graph's metadata (``sample_rate``,
    ``fbank_dim``, ``mean_norm``, ``input_frames``, ``output_dim``) and
    unit-normalises the output. The published upstream model keeps using
    ``eres2net``.

``ecapa-onnx``
    Pinned local export (``ecapa.onnx``) of SpeechBrain's
    ``spkrec-ecapa-voxceleb`` ECAPA-TDNN checkpoint (Apache-2.0 code and
    weights), converted by ``dossier_training.voice.ecapa``. Same
    feature-input graph shape as ``eres2net-onnx`` but a *different* front
    end: the graph metadata declares ``frontend=speechbrain-fbank`` and the
    backend computes SpeechBrain's own fbank (``app/embed/sb_fbank.py``) —
    the front end the checkpoint was trained with — instead of the Kaldi
    fbank. Unlike ``eres2net-onnx`` it also hard-requires a 192-wide
    output, because ``voiceprint.embedding`` is ``vector(192)`` and the
    startup dimension check enforces it.

Heavy libraries are imported lazily. Blocking inference runs in a worker
thread; importing this module in the API image needs only numpy/anyio.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import anyio
import numpy as np

from app.core.registry import register
from app.embed.fbank import fit_frames, log_mel_fbank, mean_normalise
from app.embed.registry import VOICE_EMBEDDERS
from app.embed.sb_fbank import speechbrain_fbank
from app.media.audio import DEFAULT_SAMPLE_RATE, decode_audio_async


@register(VOICE_EMBEDDERS, "eres2net")
class Eres2NetEmbedder:
    """``Embedder`` backed by sherpa-onnx's speaker-embedding extractor."""

    name = "eres2net"

    def __init__(
        self,
        model_path: Path | str,
        *,
        name: str = "eres2net",
        num_threads: int = 1,
    ) -> None:
        self.name = name
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise RuntimeError(
                f"ERes2Net model file is missing: {self.model_path}; run "
                "`uv run python tools/fetch_models.py`"
            )

        try:
            import sherpa_onnx
        except ImportError as exc:
            raise RuntimeError(
                "sherpa-onnx is not installed; install the Dossier worker extra "
                "(`uv sync --extra worker`)"
            ) from exc

        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(self.model_path),
            num_threads=int(num_threads),
        )
        self._extractor: Any = sherpa_onnx.SpeakerEmbeddingExtractor(config)
        # sherpa-onnx 1.x exposes ``is_ready()`` but 2.x requires a stream
        # argument, so readiness is proven by the extractor's dimension instead.
        self.dimension = int(self._extractor.dim)
        if self.dimension <= 0:
            raise RuntimeError(f"ERes2Net model is not ready: {self.model_path}")
        self._lock = threading.Lock()

    async def embed(self, samples: Sequence[np.ndarray]) -> list[list[float]]:
        batch = list(samples)
        if not batch:
            return []
        return await anyio.to_thread.run_sync(self.embed_blocking, batch)

    def embed_blocking(self, samples: Sequence[np.ndarray]) -> list[list[float]]:
        """Embed on the calling thread; one unit-norm vector per sample."""

        return [self._embed_one(sample) for sample in samples]

    def _embed_one(self, sample: np.ndarray) -> list[float]:
        waveform = np.asarray(sample, dtype=np.float32).reshape(-1)
        if waveform.size == 0:
            raise ValueError("cannot embed an empty audio segment")

        with self._lock:
            stream = self._extractor.create_stream()
            stream.accept_waveform(DEFAULT_SAMPLE_RATE, waveform)
            stream.input_finished()
            vector = np.asarray(self._extractor.compute(stream), dtype=np.float32).reshape(-1)

        if vector.size != self.dimension:
            raise RuntimeError(
                f"ERes2Net returned {vector.size} dimensions, expected {self.dimension}"
            )
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            raise RuntimeError("ERes2Net returned a zero vector")
        return (vector / norm).tolist()

    async def embed_file(self, path: Path | str) -> list[float]:
        """Decode a media file to 16 kHz mono and embed it."""

        samples = await decode_audio_async(path, sample_rate=DEFAULT_SAMPLE_RATE)
        vectors = await self.embed([samples])
        return vectors[0]


class _FeatureOnnxEmbedder:
    """Shared feature-input ONNX speaker embedder.

    Both ONNX voice graphs consume ``(batch, frames, fbank_dim)`` features
    and emit one embedding per row, but each graph declares its own front
    end in metadata (``frontend``): ``kaldi-fbank`` (the ERes2Net export,
    computed by :mod:`app.embed.fbank`) or ``speechbrain-fbank`` (the
    ECAPA export, computed by :mod:`app.embed.sb_fbank`). The remaining
    graph metadata decides the front-end parameters; the output is
    unit-normalised here (the exports also normalise inside the graph,
    which is idempotent). Subclasses differ only in identity, error wording
    and — for ECAPA — the hard 192-d output contract.
    """

    _default_name: str = ""
    _label: str = "speaker ONNX"
    _missing_hint: str = "provide the model file locally"
    expected_dimension: int | None = None
    expected_frontend: str | None = None

    def __init__(
        self,
        model_path: Path | str,
        *,
        name: str | None = None,
        num_threads: int = 1,
    ) -> None:
        self.name = name or self._default_name
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise RuntimeError(
                f"{self._label} model file is missing: {self.model_path}; {self._missing_hint}"
            )

        try:
            import onnxruntime
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime is not installed; install the Dossier worker extra "
                "(`uv sync --extra worker`) or use the `eres2net` sherpa backend"
            ) from exc

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = max(1, int(num_threads))
        options.inter_op_num_threads = 1
        try:
            self._session: Any = onnxruntime.InferenceSession(
                str(self.model_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:  # noqa: BLE001 - onnxruntime raises many types
            raise RuntimeError(f"onnxruntime could not load {self.model_path}: {exc}") from exc

        metadata = dict(self._session.get_modelmeta().custom_metadata_map or {})
        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if not inputs or not outputs:
            raise RuntimeError(f"{self.model_path} is not a speaker embedding graph")
        self._input_name = str(inputs[0].name)
        input_shape = list(inputs[0].shape or [])
        output_shape = list(outputs[0].shape or [])

        self.frontend = str(metadata.get("frontend", "kaldi-fbank")).lower()
        if self.frontend not in ("kaldi-fbank", "speechbrain-fbank"):
            raise RuntimeError(
                f"{self._label} graph declares unknown frontend "
                f"{self.frontend!r}; expected 'kaldi-fbank' or 'speechbrain-fbank'"
            )
        if self.expected_frontend is not None and self.frontend != self.expected_frontend:
            raise RuntimeError(
                f"{self._label} graph declares frontend {self.frontend!r}, "
                f"expected {self.expected_frontend!r}"
            )
        self.sample_rate = int(metadata.get("sample_rate", DEFAULT_SAMPLE_RATE))
        self.fbank_dim = int(metadata.get("fbank_dim") or _static_dim(input_shape, 2) or 80)
        self.dimension = int(metadata.get("output_dim") or _static_dim(output_shape, -1) or 192)
        if self.expected_dimension is not None and self.dimension != self.expected_dimension:
            raise RuntimeError(
                f"{self._label} graph emits {self.dimension} dimensions, expected "
                f"{self.expected_dimension} (voiceprint.embedding is "
                f"vector({self.expected_dimension}))"
            )
        self.mean_norm = str(metadata.get("mean_norm", "true")).lower() != "false"
        frames = metadata.get("input_frames")
        if frames is None:
            frames = _static_dim(input_shape, 1)
        self.input_frames = int(frames) if frames not in (None, 0, "") else None
        self._lock = threading.Lock()

    async def embed(self, samples: Sequence[np.ndarray]) -> list[list[float]]:
        batch = list(samples)
        if not batch:
            return []
        return await anyio.to_thread.run_sync(self.embed_blocking, batch)

    def embed_blocking(self, samples: Sequence[np.ndarray]) -> list[list[float]]:
        """Embed on the calling thread; one unit-norm vector per sample.

        Samples are grouped by identical feature length and each group runs
        as one batched ``session.run`` (the graph contract is
        ``(batch, frames, fbank_dim)``); lengths are never padded across
        groups. One lock acquisition covers the whole call and the output
        order matches the input order.
        """

        feature_sets = [self._features(sample) for sample in samples]
        results: list[list[float] | None] = [None] * len(feature_sets)
        groups: dict[int, list[int]] = {}
        for index, features in enumerate(feature_sets):
            groups.setdefault(int(features.shape[0]), []).append(index)
        with self._lock:
            for indices in groups.values():
                vectors = self._run_batch([feature_sets[i] for i in indices])
                for index, group_vector in zip(indices, vectors, strict=True):
                    results[index] = group_vector
        ordered: list[list[float]] = []
        for vector in results:
            if vector is None:  # pragma: no cover - every index is filled above
                raise RuntimeError(f"{self._label} batch run dropped a sample")
            ordered.append(vector)
        return ordered

    def _features(self, sample: np.ndarray) -> np.ndarray:
        waveform = np.asarray(sample, dtype=np.float32).reshape(-1)
        if waveform.size == 0:
            raise ValueError("cannot embed an empty audio segment")
        if self.frontend == "speechbrain-fbank":
            features = speechbrain_fbank(
                waveform, sample_rate=self.sample_rate, n_mels=self.fbank_dim
            )
        else:
            features = log_mel_fbank(waveform, sample_rate=self.sample_rate, n_mels=self.fbank_dim)
        if features.shape[0] == 0:
            raise ValueError("audio segment is shorter than one fbank frame")
        if self.mean_norm:
            features = mean_normalise(features)
        if self.input_frames is not None:
            features = fit_frames(features, self.input_frames)
        return features

    def _run_batch(self, feature_sets: list[np.ndarray]) -> list[list[float]]:
        """Run one same-length group; the caller holds ``self._lock``.

        Returns one unit-norm vector per input row, in input order.
        """

        tensor = np.stack(feature_sets).astype(np.float32)
        outputs = self._session.run(None, {self._input_name: tensor})
        if not outputs:
            raise RuntimeError(f"{self._label} graph returned no outputs")
        matrix = np.asarray(outputs[0], dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(feature_sets):
            raise RuntimeError(
                f"{self._label} returned shape {matrix.shape} for "
                f"{len(feature_sets)} samples, expected a "
                f"({len(feature_sets)}, {self.dimension}) embedding matrix"
            )
        if matrix.shape[1] != self.dimension:
            raise RuntimeError(
                f"{self._label} returned {matrix.shape[1]} dimensions, expected {self.dimension}"
            )
        vectors: list[list[float]] = []
        for row in matrix:
            norm = float(np.linalg.norm(row))
            if norm == 0.0:
                raise RuntimeError(f"{self._label} returned a zero vector")
            vectors.append((row / norm).tolist())
        return vectors

    async def embed_file(self, path: Path | str) -> list[float]:
        """Decode a media file to 16 kHz mono and embed it."""

        samples = await decode_audio_async(path, sample_rate=self.sample_rate)
        vectors = await self.embed([samples])
        return vectors[0]


@register(VOICE_EMBEDDERS, "eres2net-onnx")
class Eres2NetOnnxEmbedder(_FeatureOnnxEmbedder):
    """``Embedder`` for Dossier's fine-tuned 3D-Speaker ONNX export.

    The graph is the vendor ``speakerlab/bin/export_speaker_embedding_onnx.py``
    contract: input ``feature`` of shape ``(batch, frames, fbank_dim)`` and
    output ``embedding`` of shape ``(batch, 192)``. Because the app's front end
    must match the training one, the model metadata written by
    :mod:`dossier_training.voice.export` describes the expected features.
    """

    _default_name = "eres2net-onnx"
    _label = "ERes2Net ONNX"
    _missing_hint = "export the fine-tuned voice model with `dossier_training.run export-voice`"
    expected_dimension = 192
    expected_frontend = "kaldi-fbank"

    def __init__(
        self,
        model_path: Path | str,
        *,
        name: str = "eres2net-onnx",
        num_threads: int = 1,
    ) -> None:
        super().__init__(model_path, name=name, num_threads=num_threads)


@register(VOICE_EMBEDDERS, "ecapa-onnx")
class EcapaOnnxEmbedder(_FeatureOnnxEmbedder):
    """``Embedder`` for the pinned SpeechBrain ECAPA-TDNN ONNX export.

    The export (``dossier_training.voice.ecapa``) writes a feature-input
    graph — input ``feature`` of shape ``(batch, frames, 80)``, output
    ``embedding`` of shape ``(batch, 192)`` — holding **SpeechBrain** fbank
    features (metadata ``frontend=speechbrain-fbank``), because that is the
    front end the checkpoint was trained on; the Kaldi front end used by
    ``eres2net-onnx`` is a different feature definition and cannot be
    reconciled with it by any constant scale. The graph carries the ECAPA
    weights, the upstream global-mean embedding normalisation and an
    in-graph L2 normalisation. ``voiceprint.embedding`` is ``vector(192)``
    and ``app.checks`` enforces it at startup, so a graph that emits any
    other width is rejected here at construction instead of failing later
    or being silently padded/truncated.
    """

    _default_name = "ecapa-onnx"
    _label = "ECAPA-TDNN ONNX"
    _missing_hint = (
        "export the SpeechBrain ECAPA checkpoint with "
        "`dossier_training.run export-ecapa` (see docs/models.md)"
    )
    expected_dimension = 192
    expected_frontend = "speechbrain-fbank"

    def __init__(
        self,
        model_path: Path | str,
        *,
        name: str = "ecapa-onnx",
        num_threads: int = 1,
    ) -> None:
        super().__init__(model_path, name=name, num_threads=num_threads)


def _static_dim(shape: Sequence[Any], index: int) -> int | None:
    """Return an int dimension when the graph shape is static, else ``None``."""

    try:
        value = shape[index]
    except IndexError:
        return None
    if isinstance(value, int) and value > 0:
        return value
    return None


__all__ = ["EcapaOnnxEmbedder", "Eres2NetEmbedder", "Eres2NetOnnxEmbedder"]
