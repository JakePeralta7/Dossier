"""Export SpeechBrain's ECAPA-TDNN checkpoint to the app's ``ecapa.onnx``.

Licence basis (verified upstream): SpeechBrain code is Apache-2.0 and the
``speechbrain/spkrec-ecapa-voxceleb`` weights are Apache-2.0 per the model
card's ``cardData.license``. Only the upstream ``speechbrain`` org artifact is
fetched — pinned by commit and SHA-256 below — never a third-party re-upload.

The graph contract is the app's ``EcapaOnnxEmbedder``: input ``feature`` of
shape ``(batch, input_frames, 80)`` holding **SpeechBrain** fbank features
(per-utterance mean-normalised by the backend) and output ``embedding`` of
shape ``(batch, 192)``, L2-normalised inside the graph. The input frame axis
is fixed (default 300 frames, 3.0 s) so the exported shape is reproducible;
the backend pads or truncates features to the metadata's ``input_frames``.
A graph this size (the upstream "big" ECAPA, ~83 MB of weights) stays well
under ONNX's 2 GB inline limit, so no ``.onnx.data`` external-data sidecar
is produced; the model catalog/upload path carries a sidecar when one is
present regardless.

Front end (measured, not assumed): the artifact's ``hyperparams.yaml``
sets only ``n_mels: 80`` on ``speechbrain.lobes.features.Fbank``, so the
training front end is that class's defaults — STFT with a 25 ms periodic
Hamming window, 10 ms hop, ``n_fft=400``, centred frames; power spectrum;
triangular mel ``Filterbank``; ``10*log10`` dB conversion with a ``1e-10``
floor and a per-utterance ``max-80`` clamp; then ``mean_var_norm``
sentence mean subtraction. The app therefore computes this front end
numpy-side (``app/embed/sb_fbank.py``, selected by the graph's
``frontend=speechbrain-fbank`` metadata) rather than feeding the Kaldi
fbank used by ``eres2net-onnx``: the two feature definitions (windows,
pre-emphasis, filterbanks, floors, log base) differ in ways no constant
scale can reconcile. Feature-level parity of the numpy replica against
genuine SpeechBrain extraction (max abs diff ~1e-3 dB) and embedding-level
parity against the genuine SpeechBrain pipeline are measured in the Task 6
fix report and encoded as the SpeechBrain-gated test in
``tests/test_ecapa.py``. One deliberate backend difference remains: the
fixed 300-frame graph pads shorter inputs with (mean-normalised) zero
frames, so attentive pooling sees those frames, whereas upstream pools
over the natural frame count. On inputs of exactly 300 frames the app and
upstream embeddings agree to cosine ~1; the padded-short difference is
quantified in the fix report, not hidden.

The eager module exported here is the upstream pipeline minus its front end:
the vendored 3D-Speaker ``ECAPA_TDNN`` (itself adapted from SpeechBrain,
Apache-2.0) loaded with the SpeechBrain checkpoint, the upstream
``mean_var_norm_emb`` global-mean subtraction (``std_norm=False``, so only
``glob_mean`` is subtracted), and L2 normalisation. No input scaling is
folded into the graph.

Dimension contract: ``voiceprint.embedding`` is ``vector(192)``. The
exporter measures the checkpoint's output width on a probe forward pass and
refuses to export (``EcapaExportError`` naming the measured width) when it
is not 192 — the column is never widened, and embeddings are never
padded/truncated to fit. The genuine upstream checkpoint emits 192
(``lin_neurons: 192`` in its ``hyperparams.yaml``, confirmed on the exported
graph).

Torch/onnx are imported inside the functions, so ``export-ecapa --help``
works in the base environment. After writing the graph the exporter runs an
eager-vs-ONNX parity check on a fixed, deterministic input: the embeddings
must agree within ``PARITY_TOLERANCE`` (max absolute difference), the same
discipline as the ASD export.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

from ..lineage import artifact_lineage, register_model_row
from .config import DEFAULT_MODELS_DIR, VENDOR_DIR

#: Upstream artifact this export converts (speechbrain org only).
SB_REPO = "speechbrain/spkrec-ecapa-voxceleb"
#: Pinned upstream commit the checkpoint bytes below were verified against.
SB_COMMIT = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
EMBEDDING_CHECKPOINT_FILENAME = "embedding_model.ckpt"
EMBEDDING_CHECKPOINT_SHA256 = (
    "0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2"
)
EMBEDDING_CHECKPOINT_SIZE = 83_316_686
MEAN_VAR_NORM_EMB_FILENAME = "mean_var_norm_emb.ckpt"
MEAN_VAR_NORM_EMB_SHA256 = "cd70225b05b37be64fc5a95e24395d804231d43f74b2e1e5a513db7b69b34c33"
MEAN_VAR_NORM_EMB_SIZE = 1_921

#: Hard output width: `voiceprint.embedding` is vector(192).
EXPECTED_DIMENSION = 192
DEFAULT_FILENAME = "ecapa.onnx"
DEFAULT_INPUT_FRAMES = 300  # fixed exported frames (3.0 s at 10 ms hop)
DEFAULT_FBANK_DIM = 80
DEFAULT_SAMPLE_RATE = 16_000
#: Max absolute difference between eager and ONNX embeddings on the fixed
#: parity input.
PARITY_TOLERANCE = 1e-4
ONNX_OPSET = 17
#: Graph-metadata front-end identifier the app backend dispatches on. The
#: app computes SpeechBrain's own fbank (``app/embed/sb_fbank.py``); the
#: Kaldi front end is never fed to this graph.
FRONTEND_NAME = "speechbrain-fbank"

#: Upstream "big" ECAPA dimensions from the artifact's hyperparams.yaml.
SB_CHANNELS = (1024, 1024, 1024, 1024, 3072)
SB_KERNEL_SIZES = (5, 3, 3, 3, 1)
SB_DILATIONS = (1, 2, 3, 4, 1)
SB_ATTENTION_CHANNELS = 128


class EcapaExportError(RuntimeError):
    """The SpeechBrain checkpoint cannot be exported."""


@dataclass(frozen=True, slots=True)
class EcapaExportConfig:
    checkpoint: Path
    models_dir: Path = DEFAULT_MODELS_DIR
    mean_var_norm_emb: Path | None = None
    filename: str = DEFAULT_FILENAME
    input_frames: int = DEFAULT_INPUT_FRAMES
    fbank_dim: int = DEFAULT_FBANK_DIM
    embedding_size: int = EXPECTED_DIMENSION
    channels: tuple[int, ...] = SB_CHANNELS
    kernel_sizes: tuple[int, ...] = SB_KERNEL_SIZES
    dilations: tuple[int, ...] = SB_DILATIONS
    attention_channels: int = SB_ATTENTION_CHANNELS


@dataclass(frozen=True, slots=True)
class EcapaExportResult:
    checkpoint: Path
    onnx: Path
    metadata: dict[str, str]
    parity_max_abs_diff: float | None
    warnings: tuple[str, ...] = ()


def upstream_url(filename: str) -> str:
    """The pinned-commit download URL for one upstream checkpoint file."""

    return f"https://huggingface.co/{SB_REPO}/resolve/{SB_COMMIT}/{filename}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch_one(url: str, destination: Path, sha256: str, size_bytes: int) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and _sha256(destination) == sha256:
        return destination
    partial = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(
        url, headers={"User-Agent": "dossier-export-ecapa/0.1"}
    )
    try:
        with (
            urllib.request.urlopen(request, timeout=600) as response,
            partial.open("wb") as handle,
        ):
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
    except OSError as exc:
        raise EcapaExportError(
            f"could not download {destination.name} from {SB_REPO}: {exc}"
        ) from exc
    if partial.stat().st_size != size_bytes or _sha256(partial) != sha256:
        partial.unlink(missing_ok=True)
        raise EcapaExportError(
            f"{destination.name} does not match its pinned size/sha256; refusing it"
        )
    partial.replace(destination)
    return destination


def fetch_upstream_checkpoints(
    directory: Path | str,
) -> tuple[Path, Path]:
    """Download the pinned upstream checkpoints into ``directory``.

    Returns ``(embedding_model.ckpt, mean_var_norm_emb.ckpt)``. Bytes are
    verified against the pinned size/SHA-256 before use; an already-present
    verified file is kept.
    """

    target_dir = Path(directory)
    embedding = _fetch_one(
        upstream_url(EMBEDDING_CHECKPOINT_FILENAME),
        target_dir / EMBEDDING_CHECKPOINT_FILENAME,
        EMBEDDING_CHECKPOINT_SHA256,
        EMBEDDING_CHECKPOINT_SIZE,
    )
    mean_var_norm_emb = _fetch_one(
        upstream_url(MEAN_VAR_NORM_EMB_FILENAME),
        target_dir / MEAN_VAR_NORM_EMB_FILENAME,
        MEAN_VAR_NORM_EMB_SHA256,
        MEAN_VAR_NORM_EMB_SIZE,
    )
    return embedding, mean_var_norm_emb


def _import_vendor() -> None:
    path = str(VENDOR_DIR)
    import sys

    if path not in sys.path:
        sys.path.insert(0, path)


def _build_embedding_model(config: EcapaExportConfig) -> Any:
    """Instantiate the vendored ECAPA-TDNN with the upstream dimensions."""

    _import_vendor()
    from speakerlab.models.ecapa_tdnn.ECAPA_TDNN import ECAPA_TDNN

    return ECAPA_TDNN(
        input_size=int(config.fbank_dim),
        channels=list(config.channels),
        kernel_sizes=list(config.kernel_sizes),
        dilations=list(config.dilations),
        attention_channels=int(config.attention_channels),
        lin_neurons=int(config.embedding_size),
    )


def _load_glob_mean(torch: Any, path: Path) -> Any:
    """Read the upstream embedding global mean (192,) from its checkpoint."""

    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001 - torch raises many load errors
        raise EcapaExportError(f"cannot load {path}: {exc}") from exc
    candidate: Any = None
    if isinstance(payload, dict) and "glob_mean" in payload:
        candidate = payload["glob_mean"]
    elif isinstance(payload, dict) and "state_dict" in payload:
        candidate = payload["state_dict"].get("glob_mean")
    if candidate is None or not hasattr(candidate, "shape"):
        raise EcapaExportError(f"{path} carries no glob_mean embedding mean")
    shape = tuple(int(value) for value in candidate.shape)
    if shape != (EXPECTED_DIMENSION,):
        raise EcapaExportError(
            f"{path} glob_mean has shape {shape}, expected ({EXPECTED_DIMENSION},)"
        )
    return candidate.detach().to(dtype=torch.float32)


def _export_module(model: Any, glob_mean: Any, torch: Any) -> Any:
    class EcapaExportModule(torch.nn.Module):
        def __init__(self, inner: Any, mean: Any) -> None:
            super().__init__()
            self.inner = inner
            self.register_buffer("glob_mean", mean)

        def forward(self, feature: Any) -> Any:
            embedding = self.inner(feature)
            embedding = embedding - self.glob_mean
            return torch.nn.functional.normalize(embedding, p=2, dim=1)

    return EcapaExportModule(model, glob_mean)


def export_ecapa(config: EcapaExportConfig) -> EcapaExportResult:
    """Export the SpeechBrain checkpoint to a fixed-shape ONNX graph."""

    try:
        import torch
    except ImportError as exc:
        raise EcapaExportError(
            "export-ecapa needs torch; run it in the train image or install it"
        ) from exc

    if int(config.embedding_size) != EXPECTED_DIMENSION:
        raise EcapaExportError(
            f"configured embedding_size is {int(config.embedding_size)}, expected "
            f"{EXPECTED_DIMENSION} (voiceprint.embedding is "
            f"vector({EXPECTED_DIMENSION})); refusing to export a graph the "
            "app cannot store"
        )
    source = Path(config.checkpoint)
    if not source.is_file():
        raise EcapaExportError(f"checkpoint is missing: {source}")
    mean_var_norm_path = (
        Path(config.mean_var_norm_emb)
        if config.mean_var_norm_emb is not None
        else source.parent / MEAN_VAR_NORM_EMB_FILENAME
    )
    if not mean_var_norm_path.is_file():
        raise EcapaExportError(
            f"mean_var_norm_emb checkpoint is missing: {mean_var_norm_path}; "
            "pass --ecapa-mean-var-norm-emb or fetch both checkpoints with "
            "--ecapa-fetch"
        )
    if not config.filename.endswith(".onnx"):
        raise EcapaExportError("the ECAPA filename must end in .onnx")
    if config.input_frames <= 0 or config.fbank_dim <= 0:
        raise EcapaExportError("input_frames and fbank_dim must be positive")
    target_dir = Path(config.models_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    model = _build_embedding_model(config)
    try:
        state = torch.load(source, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001 - torch raises many load errors
        raise EcapaExportError(f"cannot load {source}: {exc}") from exc
    if not isinstance(state, dict):
        raise EcapaExportError(f"{source} is not a state dict")
    cleaned = {str(key).removeprefix("module."): value for key, value in state.items()}
    try:
        model.load_state_dict(cleaned)
    except RuntimeError as exc:
        raise EcapaExportError(f"{source} does not match ECAPA-TDNN: {exc}") from exc
    model.eval()

    glob_mean = _load_glob_mean(torch, mean_var_norm_path)
    module = _export_module(model, glob_mean, torch).eval()
    example = torch.zeros(1, int(config.input_frames), int(config.fbank_dim))
    with torch.no_grad():
        probe = module(example)
    measured = tuple(int(value) for value in probe.shape)
    if measured != (1, EXPECTED_DIMENSION):
        raise EcapaExportError(
            f"the checkpoint graph emits {measured}, expected "
            f"(1, {EXPECTED_DIMENSION}); refusing to export a width "
            "voiceprint.embedding cannot store"
        )

    target = target_dir / config.filename
    try:
        torch.onnx.export(
            module,
            (example,),
            str(target),
            export_params=True,
            opset_version=ONNX_OPSET,
            do_constant_folding=True,
            dynamo=False,
            input_names=["feature"],
            output_names=["embedding"],
            dynamic_axes={
                "feature": {0: "batch_size"},
                "embedding": {0: "batch_size"},
            },
        )
    except Exception as exc:  # noqa: BLE001 - torch raises many export errors
        raise EcapaExportError(f"torch.onnx.export failed: {exc}") from exc

    metadata = {
        "model_type": "ecapa-tdnn",
        "sample_rate": str(DEFAULT_SAMPLE_RATE),
        "normalize": "true",
        "output_dim": str(EXPECTED_DIMENSION),
        "fbank_dim": str(int(config.fbank_dim)),
        "mean_norm": "true",
        "input_frames": str(int(config.input_frames)),
        "frontend": FRONTEND_NAME,
        "source": SB_REPO,
        "source_commit": SB_COMMIT,
        "version": "speechbrain-ecapa-voxceleb-export",
    }
    warnings: list[str] = []
    if not _write_metadata(target, metadata, warnings):
        warnings.append(
            "onnx is not installed; the graph still has fixed metadata defaults "
            "but the metadata_props were not written"
        )
    parity = _verify_parity(
        module, target, int(config.input_frames), int(config.fbank_dim), warnings
    )
    _write_export_metadata(target, metadata, parity, source, mean_var_norm_path)

    return EcapaExportResult(
        checkpoint=source,
        onnx=target,
        metadata=metadata,
        parity_max_abs_diff=parity,
        warnings=tuple(warnings),
    )


def _write_metadata(target: Path, metadata: dict[str, str], warnings: list[str]) -> bool:
    try:
        import onnx
    except ImportError:
        return False
    try:
        model = onnx.load(str(target))
        onnx.helper.set_model_props(model, metadata)
        onnx.save(model, str(target))
    except Exception as exc:  # noqa: BLE001 - metadata is best-effort
        warnings.append(f"could not write ONNX metadata ({type(exc).__name__}: {exc})")
        return False
    return True


def _verify_parity(
    module: Any,
    target: Path,
    input_frames: int,
    fbank_dim: int,
    warnings: list[str],
) -> float | None:
    """Eager vs ONNX embeddings on a fixed input, within the tolerance."""

    import numpy as np
    import torch

    torch.manual_seed(0)
    feature = torch.randn(1, input_frames, fbank_dim)
    with torch.no_grad():
        expected = module(feature).cpu().numpy()
    actual = _onnx_embedding(target, feature, warnings)
    if actual is None:
        return None
    if expected.shape != actual.shape:
        raise EcapaExportError(
            f"ONNX parity failed: eager {expected.shape} vs ONNX {actual.shape}"
        )
    if tuple(int(value) for value in actual.shape) != (1, EXPECTED_DIMENSION):
        raise EcapaExportError(
            f"the exported graph returned {actual.shape}, expected "
            f"(1, {EXPECTED_DIMENSION})"
        )
    difference = float(np.abs(expected - actual).max())
    if difference > PARITY_TOLERANCE:
        raise EcapaExportError(
            f"ONNX parity failed: max abs difference {difference:.3g} exceeds "
            f"the {PARITY_TOLERANCE:g} tolerance"
        )
    return difference


def _onnx_embedding(target: Path, feature: Any, warnings: list[str]) -> Any:
    try:
        import onnxruntime
    except ImportError:
        try:
            from onnx.reference import ReferenceEvaluator
        except ImportError:
            warnings.append(
                "neither onnxruntime nor onnx.reference is installed; skipped "
                "the ONNX parity check"
            )
            return None
        evaluator = ReferenceEvaluator(str(target))
        outputs: Any = evaluator.run(None, {"feature": feature.numpy()})
        return outputs[0]
    session = onnxruntime.InferenceSession(
        str(target), providers=["CPUExecutionProvider"]
    )
    names = [item.name for item in session.get_inputs()]
    return session.run(None, {names[0]: feature.numpy()})[0]


def _write_export_metadata(
    target: Path,
    metadata: dict[str, str],
    parity: float | None,
    checkpoint: Path,
    mean_var_norm_emb: Path,
) -> Path:
    payload = {
        "artifact": target.name,
        "metadata": dict(sorted(metadata.items())),
        "parity_max_abs_diff": parity,
        "parity_tolerance": PARITY_TOLERANCE,
        "source": {
            "embedding_checkpoint": {
                "filename": checkpoint.name,
                "sha256": _sha256(checkpoint),
                "size_bytes": checkpoint.stat().st_size,
            },
            "mean_var_norm_emb": {
                "filename": mean_var_norm_emb.name,
                "sha256": _sha256(mean_var_norm_emb),
                "size_bytes": mean_var_norm_emb.stat().st_size,
            },
        },
    }
    path = target.with_name(f"{target.stem}.meta.json")
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def register_artifact(
    path: Path | str,
    *,
    name: str,
    version: str,
    metrics: dict[str, Any] | None = None,
    database_url: str | None = None,
    config: dict[str, Any] | None = None,
    seed: int | None = None,
    dataset_manifest: tuple[Path | str, ...] = (),
) -> UUID:
    """Insert the ``model`` row once and never overwrite its stored metrics."""

    artifact = Path(path)
    if not artifact.is_file():
        raise EcapaExportError(f"cannot register a missing artifact: {artifact}")
    lineage = artifact_lineage(
        artifact,
        config=config,
        seed=seed,
        dataset_manifest=dataset_manifest,
        opset=ONNX_OPSET,
    )
    return register_model_row(
        path,
        kind="voice",
        name=name,
        version=version,
        metrics=metrics,
        lineage=lineage,
        database_url=database_url,
        default_database_url=(
            "postgresql+psycopg://dossier:dossier@localhost:5432/dossier"
        ),
    )


def add_export_ecapa_arguments(
    parser: argparse.ArgumentParser, *, group_name: str = "export-ecapa"
) -> None:
    group = parser.add_argument_group(group_name)
    group.add_argument(
        "--ecapa-checkpoint",
        dest="ecapa_checkpoint",
        metavar="PATH",
        help="upstream embedding_model.ckpt (or use --ecapa-fetch)",
    )
    group.add_argument(
        "--ecapa-fetch",
        dest="ecapa_fetch",
        action="store_true",
        help="download the pinned upstream checkpoints (sha256-verified)",
    )
    group.add_argument(
        "--ecapa-checkpoint-dir",
        dest="ecapa_checkpoint_dir",
        metavar="DIR",
        help="where --ecapa-fetch puts the checkpoints (default: <models-dir>/ecapa-upstream)",
    )
    group.add_argument(
        "--ecapa-mean-var-norm-emb",
        dest="ecapa_mean_var_norm_emb",
        metavar="PATH",
        help="upstream mean_var_norm_emb.ckpt (default: next to the checkpoint)",
    )
    group.add_argument(
        "--ecapa-models-dir",
        dest="ecapa_models_dir",
        default=None,
        metavar="DIR",
        help="destination directory (default: DOSSIER_MODELS_DIR or /data/models)",
    )
    group.add_argument(
        "--ecapa-filename", dest="ecapa_filename", default=DEFAULT_FILENAME, metavar="NAME"
    )
    group.add_argument(
        "--ecapa-input-frames",
        dest="ecapa_input_frames",
        type=int,
        default=DEFAULT_INPUT_FRAMES,
    )
    group.add_argument(
        "--ecapa-fbank-dim", dest="ecapa_fbank_dim", type=int, default=DEFAULT_FBANK_DIM
    )
    group.add_argument("--ecapa-name", dest="ecapa_name", help="model row name")
    group.add_argument("--ecapa-version", dest="ecapa_version", help="model row version")
    group.add_argument(
        "--ecapa-register",
        dest="ecapa_register",
        action="store_true",
        help="insert/update the voice model row",
    )
    group.add_argument(
        "--ecapa-database-url",
        dest="ecapa_database_url",
        help="psycopg URL for --ecapa-register",
    )


def _models_dir_from_args(args: argparse.Namespace) -> Path:
    import os

    if getattr(args, "ecapa_models_dir", None):
        return Path(args.ecapa_models_dir)
    return Path(os.environ.get("DOSSIER_MODELS_DIR", str(DEFAULT_MODELS_DIR)))


def ecapa_config_from_args(args: argparse.Namespace) -> EcapaExportConfig:
    models_dir = _models_dir_from_args(args)
    mean_var_norm_emb: Path | None = None
    if args.ecapa_fetch:
        fetch_dir = (
            Path(args.ecapa_checkpoint_dir)
            if args.ecapa_checkpoint_dir
            else models_dir / "ecapa-upstream"
        )
        checkpoint, mean_var_norm_emb = fetch_upstream_checkpoints(fetch_dir)
    else:
        if not args.ecapa_checkpoint:
            raise EcapaExportError(
                "export-ecapa: --ecapa-checkpoint is required (or pass --ecapa-fetch)"
            )
        checkpoint = Path(args.ecapa_checkpoint)
        mean_var_norm_emb = (
            Path(args.ecapa_mean_var_norm_emb)
            if args.ecapa_mean_var_norm_emb
            else None
        )
    return EcapaExportConfig(
        checkpoint=checkpoint,
        models_dir=models_dir,
        mean_var_norm_emb=mean_var_norm_emb,
        filename=args.ecapa_filename,
        input_frames=int(args.ecapa_input_frames),
        fbank_dim=int(args.ecapa_fbank_dim),
    )


__all__ = [
    "DEFAULT_FILENAME",
    "DEFAULT_INPUT_FRAMES",
    "EMBEDDING_CHECKPOINT_FILENAME",
    "EMBEDDING_CHECKPOINT_SHA256",
    "EMBEDDING_CHECKPOINT_SIZE",
    "EXPECTED_DIMENSION",
    "FRONTEND_NAME",
    "MEAN_VAR_NORM_EMB_FILENAME",
    "MEAN_VAR_NORM_EMB_SHA256",
    "MEAN_VAR_NORM_EMB_SIZE",
    "ONNX_OPSET",
    "PARITY_TOLERANCE",
    "SB_COMMIT",
    "SB_REPO",
    "EcapaExportConfig",
    "EcapaExportError",
    "EcapaExportResult",
    "add_export_ecapa_arguments",
    "ecapa_config_from_args",
    "export_ecapa",
    "fetch_upstream_checkpoints",
    "register_artifact",
    "upstream_url",
]
