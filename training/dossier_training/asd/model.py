"""The fine-tuned Light-ASD network and its export wrapper.

Importing this module requires torch. The pure dataset helpers never import it;
:mod:`dossier_training.asd.train` and :mod:`dossier_training.asd.export` import
it lazily from their CLI/worker entry points.

Shapes and normalisation
------------------------
The app's ``LightAsdScorer._run_torch`` passes
``audio [B, 4T, 13]`` and ``video [B, T, 1, 112, 112]`` in that order.
``app.detect.asd._prepare_crop`` already maps pixels to
``(gray/255 - 0.4161)/0.1688``, so the wrapper must **not** apply the vendored
``ASD_Model.forward_visual_frontend`` normalisation a second time. It calls the
visual encoder directly, mirroring the original model minus that one line.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .vendor.light_asd.model.Model import ASD_Model

HIDDEN = 128
N_AUDIO_FRAMES_PER_VIDEO = 4
VIDEO_SIZE = 112
N_MFCC = 13


@dataclass(frozen=True, slots=True)
class LoadReport:
    """How a pretrained state dict mapped onto the fine-tune model."""

    loaded: int
    missing: tuple[str, ...]
    unexpected: tuple[str, ...]

    @property
    def summary(self) -> str:
        return (
            f"loaded {self.loaded} tensors; "
            f"{len(self.missing)} missing, {len(self.unexpected)} unexpected"
        )


class LightAsdModel(nn.Module):
    """Vendored Light-ASD encoder plus a one-logit speaking head."""

    def __init__(self) -> None:
        super().__init__()
        self.model = ASD_Model()
        # The vendored 2-class lossAV.FC head is folded into one logit:
        # w = w[1] - w[0], b = b[1] - b[0]. Training uses BCEWithLogitsLoss and
        # the export applies sigmoid, so the checkpoint keeps a single score.
        self.head = nn.Linear(HIDDEN, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward_logits(self, audio: torch.Tensor, video: torch.Tensor) -> torch.Tensor:
        if video.dim() == 5:
            video = video.permute(0, 2, 1, 3, 4)
        elif video.dim() == 4:
            video = video.unsqueeze(1)
        else:
            raise ValueError("video must be [B,T,1,H,W] or [B,T,H,W]")
        visual = self.model.visualEncoder(video)
        audio_in = audio.unsqueeze(1).transpose(2, 3)
        audio_embed = self.model.audioEncoder(audio_in)
        fused = self.model.GRU(audio_embed + visual)
        return self.head(fused).squeeze(-1)

    def forward(self, audio: torch.Tensor, video: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(audio, video))


class AsdExportModule(nn.Module):
    """TorchScript/ONNX surface: probabilities instead of logits."""

    def __init__(self, model: LightAsdModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, audio: torch.Tensor, video: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model.forward_logits(audio, video))


def load_pretrained(model: LightAsdModel, checkpoint: Path | str) -> LoadReport:
    """Load the MIT AVA weights into ``model`` with ``strict=False``.

    Accepts the upstream checkpoint (``model.*`` + ``lossAV.FC.*``), a Dossier
    fine-tune checkpoint (``{"model": state_dict, ...}``), or a raw state dict.
    The 2-class ``lossAV.FC`` head is folded into the single-logit head.
    """

    raw = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    state, _meta = _checkpoint_state(raw)
    own = model.state_dict()

    loaded = 0
    missing: list[str] = []
    unexpected: list[str] = []
    to_copy: dict[str, torch.Tensor] = {}
    for name, value in state.items():
        clean = name.removeprefix("module.")
        if clean in own and own[clean].shape == value.shape:
            to_copy[clean] = value
        elif clean.startswith(("lossAV.FC.", "lossV.FC.")):
            continue  # folded below / visual-only auxiliary head, not exported
        else:
            unexpected.append(name)

    weight = state.get("lossAV.FC.weight")
    bias = state.get("lossAV.FC.bias")
    if weight is not None and weight.shape[0] == 2:
        to_copy["head.weight"] = (weight[1] - weight[0]).reshape(1, -1)
    if bias is not None and bias.shape[0] == 2:
        to_copy["head.bias"] = (bias[1] - bias[0]).reshape(1)
    if "head.weight" not in to_copy and "head.weight" not in state:
        missing.append("head.weight")
    if "head.bias" not in to_copy and "head.bias" not in state:
        missing.append("head.bias")

    loaded = len(to_copy)
    model.load_state_dict(to_copy, strict=False)
    for name in own:
        if name not in to_copy and name not in missing:
            missing.append(name)
    return LoadReport(
        loaded=loaded,
        missing=tuple(sorted(missing)),
        unexpected=tuple(sorted(unexpected)),
    )


def save_checkpoint(
    path: Path | str,
    model: LightAsdModel,
    *,
    metrics: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "metrics": dict(metrics or {}),
            "config": dict(config or {}),
        },
        target,
    )
    return target


def load_checkpoint(
    path: Path | str, *, device: str = "cpu"
) -> tuple[LightAsdModel, dict[str, Any], dict[str, Any]]:
    """Load a Dossier fine-tune checkpoint (or a pretrained state dict)."""

    raw = torch.load(str(path), map_location="cpu", weights_only=True)
    _state, meta = _checkpoint_state(raw)
    model = LightAsdModel()
    report = load_pretrained(model, path)
    if report.loaded == 0:
        raise RuntimeError(f"no usable tensors in checkpoint {path}: {report.unexpected}")
    model.to(device)
    model.eval()
    return model, dict(meta.get("metrics", {})), dict(meta.get("config", {}))


def _checkpoint_state(raw: Any) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    if not isinstance(raw, dict):
        raise RuntimeError("checkpoint must contain a state dict")
    nested = raw.get("model")
    if isinstance(nested, dict) and all(isinstance(value, torch.Tensor) for value in nested.values()):
        return dict(nested), dict(raw)
    if all(isinstance(value, torch.Tensor) for value in raw.values()):
        return dict(raw), {}
    raise RuntimeError("checkpoint does not contain a tensor state dict")


__all__ = [
    "AsdExportModule",
    "LightAsdModel",
    "LoadReport",
    "load_checkpoint",
    "load_pretrained",
    "save_checkpoint",
]
