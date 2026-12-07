"""Dossier ASD fine-tuning: labels, dataset, train, export (M6).

Importing this package is torch-free and cv2-free; the heavy imports live
inside :mod:`dossier_training.asd.dataset`, :mod:`dossier_training.asd.model`,
and :mod:`dossier_training.asd.export` entry points.
"""

from __future__ import annotations

from .dataset import (
    AsdDataError,
    ClipWindow,
    EpisodeSpec,
    FaceClip,
    discover_episodes,
    frame_labels,
    load_episode,
    load_face_clips,
    load_turns,
    split_episodes,
    windows_for_clip,
)

__all__ = [
    "AsdDataError",
    "ClipWindow",
    "EpisodeSpec",
    "FaceClip",
    "discover_episodes",
    "frame_labels",
    "load_episode",
    "load_face_clips",
    "load_turns",
    "split_episodes",
    "windows_for_clip",
]
