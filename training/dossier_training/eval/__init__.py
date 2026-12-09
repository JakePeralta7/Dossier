"""Dossier evaluation core: DER, speaker identification, and ASD metrics.

This package has no dependency on the web application, torch, a database, a
model file, or the network. ``numpy`` is the only third-party requirement.
"""

from __future__ import annotations

from .asd import AsdFrame, AsdResult, ThresholdScore, compute_asd, per_video_metrics, roc_auc
from .der import ConfusionPair, DerResult, compute_der
from .identification import (
    IdentificationConfusion,
    IdentificationResult,
    MissedSpeaker,
    ScoreSummary,
    SpeakerScore,
    compute_identification,
)
from .io import (
    load_asd,
    load_mapping,
    load_rttm,
    parse_asd,
    parse_mapping,
    parse_rttm,
)
from .report import build_report, dumps_report, render_text
from .types import EvalInputError, Segment, SpeakerPrediction

__all__ = [
    "AsdFrame",
    "AsdResult",
    "ConfusionPair",
    "DerResult",
    "EvalInputError",
    "IdentificationConfusion",
    "IdentificationResult",
    "MissedSpeaker",
    "ScoreSummary",
    "Segment",
    "SpeakerPrediction",
    "SpeakerScore",
    "ThresholdScore",
    "build_report",
    "compute_asd",
    "compute_der",
    "compute_identification",
    "dumps_report",
    "load_asd",
    "load_mapping",
    "load_rttm",
    "parse_asd",
    "parse_mapping",
    "parse_rttm",
    "per_video_metrics",
    "render_text",
    "roc_auc",
]
