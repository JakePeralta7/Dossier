"""SpecAugment feature front end for the voice recipe.

The vendored 3D-Speaker preprocessor has no spectrogram augmentation. Instead
of editing the vendored tree, the generated config points its
``feature_extractor`` at :class:`SpecAugmentFBank` when
``VoiceTrainConfig.spec_augment`` is on: it is the vendor ``FBank`` plus
frequency/time masking. Masking is applied only while training features are
built (the vendor dataset); Dossier's own embedding path uses
``embed_utterance`` and is never masked.

This module imports torch and the vendor package, so it is only imported inside
the train image, never from ``voice/config.py``.
"""

from __future__ import annotations

import random

import torch
from speakerlab.process.processor import FBank


class SpecAugmentFBank(FBank):
    """Vendored log-mel fbank followed by SpecAugment masks."""

    def __init__(
        self,
        n_mels: int,
        sample_rate: int,
        mean_nor: bool = False,
        freq_masks: int = 2,
        freq_width: int = 8,
        time_masks: int = 2,
        time_width: int = 10,
    ) -> None:
        super().__init__(n_mels, sample_rate, mean_nor)
        self.freq_masks = int(freq_masks)
        self.freq_width = int(freq_width)
        self.time_masks = int(time_masks)
        self.time_width = int(time_width)

    def __call__(self, wav: torch.Tensor, dither: int = 0) -> torch.Tensor:
        feature = super().__call__(wav, dither)
        return self._mask(feature)

    def _mask(self, feature: torch.Tensor) -> torch.Tensor:
        frames, bins = feature.shape
        for _ in range(self.freq_masks):
            width = min(self.freq_width, bins)
            if width > 0:
                start = random.randint(0, bins - width)
                feature[:, start : start + width] = 0.0
        for _ in range(self.time_masks):
            width = min(self.time_width, frames)
            if width > 0:
                start = random.randint(0, frames - width)
                feature[start : start + width, :] = 0.0
        return feature


__all__ = ["SpecAugmentFBank"]
