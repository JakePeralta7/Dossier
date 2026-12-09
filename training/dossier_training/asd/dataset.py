"""Dossier ASD dataset: episode discovery, labels, and lazy clip extraction.

The pure half (episode parsing, label derivation, episode-held-out splitting,
window planning) needs only numpy and the standard library, so it is tested
without OpenCV or torch. The clip half imports ``cv2`` inside the loader and
shells out to ``ffmpeg`` for audio; nothing heavy happens at import time.

Label rule
----------
A frame at time ``t`` is positive for person P when a **confirmed** turn of P
satisfies ``start_s <= t < end_s``. Frames are 25 fps and their times are
``track.start_s + k / 25``; the half-open interval keeps adjacent turns from
double-labelling the boundary frame. ``labels/turns.rttm`` is the M4 export, so
its field 8 is a confirmed person id; unconfirmed diarization never reaches it.

Clip rule
---------
For every confirmed face track in ``labels/faces.json`` (source key -> angle in
``episode.toml``) the video is sampled at 25 fps, cropped with a 1.5x margin
around the track's normalised box, and resized to 112x112 grayscale. Audio is
decoded from the same angle to 16 kHz mono, converted to 13 MFCCs at 100 fps,
then trimmed/zero-padded to four MFCC frames per video frame. Both steps match
``app/detect/asd.py`` exactly (see :mod:`dossier_training.asd.mfcc`).
"""

from __future__ import annotations

import json
import math
import subprocess
import tomllib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..eval.io import parse_rttm
from ..eval.types import EvalInputError, Segment
from .mfcc import (
    AUDIO_PER_VIDEO,
    FACE_SIZE,
    VIDEO_FPS,
    fit_audio,
    mfcc,
    prepare_crop,
)

SPEC_NAME = "episode.toml"
FACES_NAME = "faces.json"
TURNS_NAME = "turns.rttm"
PEOPLE_NAME = "people.json"
CROP_SCALE = 1.5


class AsdDataError(ValueError):
    """An episode bundle cannot be read as ASD training data."""


@dataclass(frozen=True, slots=True)
class AngleSpec:
    """One video angle from ``episode.toml``."""

    key: str
    path: Path
    role: str = ""


@dataclass(frozen=True, slots=True)
class EpisodeSpec:
    """An episode bundle and the media its labels refer to."""

    directory: Path
    key: str
    angles: tuple[AngleSpec, ...]
    audio: tuple[Path, ...]

    def angle(self, key: str) -> AngleSpec | None:
        for angle in self.angles:
            if angle.key == key:
                return angle
        return None


@dataclass(frozen=True, slots=True)
class FaceClip:
    """One confirmed face track and the media it should be cut from."""

    episode: str
    track_id: str
    person_id: str
    source_key: str
    media: Path
    audio: Path
    start_s: float
    end_s: float
    cx: float
    cy: float
    w: float
    h: float

    @property
    def frame_count(self) -> int:
        return max(0, int(round((self.end_s - self.start_s) * VIDEO_FPS)))


@dataclass(frozen=True, slots=True)
class ClipWindow:
    """A fixed-length slice of a :class:`FaceClip` in frames."""

    clip: FaceClip
    start_frame: int
    end_frame: int

    @property
    def frame_count(self) -> int:
        return self.end_frame - self.start_frame

    @property
    def start_s(self) -> float:
        return self.clip.start_s + self.start_frame / VIDEO_FPS


@dataclass(frozen=True, slots=True)
class ClipData:
    """Decoded arrays for one window: video ``[T,H,W]`` and audio ``[4T,13]``."""

    video: np.ndarray
    audio: np.ndarray
    labels: np.ndarray


@dataclass(frozen=True, slots=True)
class PaddedWindowBatch:
    """A batch of variable-length windows padded to the longest one.

    ``lengths[i]`` is the number of real video frames in item ``i``; every
    array beyond that is zero and must be ignored by the loss and the metrics.
    """

    audio: np.ndarray
    video: np.ndarray
    labels: np.ndarray
    lengths: np.ndarray


def pad_window_batch(
    items: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> PaddedWindowBatch:
    """Pad ``(audio, video, labels)`` windows to the batch maximum.

    A 30-frame track sharing a batch with a 100-frame track is padded to 100
    frames instead of crashing ``torch.stack``; the returned lengths tell the
    trainer which frames are real. Audio must carry four MFCC frames per video
    frame and labels one per video frame.
    """

    if not items:
        raise AsdDataError("cannot pad an empty batch")
    lengths = np.asarray([int(item[1].shape[0]) for item in items], dtype=np.int64)
    if (lengths <= 0).any():
        raise AsdDataError("every window in a batch needs at least one frame")
    video_shape = items[0][1].shape[1:]
    audio_width = items[0][0].shape[1]
    for audio, video, labels in items:
        if video.ndim != 3 or video.shape[1:] != video_shape:
            raise AsdDataError("windows in a batch must share the crop shape")
        if audio.ndim != 2 or audio.shape[1] != audio_width:
            raise AsdDataError("windows in a batch must share the MFCC width")
        if audio.shape[0] != video.shape[0] * 4:
            raise AsdDataError("audio must have four MFCC frames per video frame")
        if labels.shape[0] != video.shape[0]:
            raise AsdDataError("labels must have one value per video frame")
    max_frames = int(lengths.max())
    audio = np.zeros((len(items), max_frames * 4, audio_width), dtype=np.float32)
    video = np.zeros((len(items), max_frames, *video_shape), dtype=np.float32)
    labels = np.zeros((len(items), max_frames), dtype=np.int64)
    for index, (item_audio, item_video, item_labels) in enumerate(items):
        count = int(lengths[index])
        audio[index, : count * 4] = item_audio
        video[index, :count] = item_video
        labels[index, :count] = item_labels
    return PaddedWindowBatch(audio=audio, video=video, labels=labels, lengths=lengths)


# --------------------------------------------------------------- episode spec


def load_episode(directory: Path | str, *, root: Path | str | None = None) -> EpisodeSpec:
    """Read ``episode.toml`` and resolve every declared path under the bundle."""

    base = Path(directory).resolve()
    spec_path = base / SPEC_NAME
    if not spec_path.is_file():
        raise AsdDataError(f"missing {SPEC_NAME} in {base}")
    try:
        data = tomllib.loads(spec_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise AsdDataError(f"{spec_path}: {exc}") from exc

    angles = tuple(
        AngleSpec(
            key=_required_str(item, "key", f"{SPEC_NAME} angles[{index}]"),
            path=_inside(base, item.get("path"), f"{SPEC_NAME} angles[{index}]"),
            role=str(item.get("role", "") or ""),
        )
        for index, item in enumerate(_record_list(data.get("angles"), f"{SPEC_NAME} angles"))
    )
    audio = tuple(
        _inside(base, item.get("path"), f"{SPEC_NAME} audio[{index}]")
        for index, item in enumerate(_record_list(data.get("audio"), f"{SPEC_NAME} audio"))
    )

    keys = [angle.key for angle in angles]
    if len(set(keys)) != len(keys):
        raise AsdDataError(f"{SPEC_NAME}: duplicate angle key")

    key = (
        base.name
        if root is None
        else base.relative_to(Path(root).resolve()).as_posix()
    )
    return EpisodeSpec(directory=base, key=key, angles=angles, audio=audio)


def discover_episodes(root: Path | str) -> list[EpisodeSpec]:
    """Every episode bundle below ``root``, ordered by relative path."""

    base = Path(root).resolve()
    if not base.is_dir():
        raise AsdDataError(f"dataset root does not exist: {base}")
    specs: list[EpisodeSpec] = []
    for spec_path in sorted(base.glob(f"**/{SPEC_NAME}")):
        specs.append(load_episode(spec_path.parent, root=base))
    specs.sort(key=lambda spec: spec.key)
    return specs


# ------------------------------------------------------------------ label IO


def load_turns(spec: EpisodeSpec) -> tuple[Segment, ...]:
    """Read confirmed person turns from ``labels/turns.rttm``."""

    path = spec.directory / "labels" / TURNS_NAME
    if not path.is_file():
        raise AsdDataError(f"missing labels at {path}; export labels first")
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise AsdDataError(f"cannot read {path}: {exc}") from exc
    try:
        turns = parse_rttm(text)
    except EvalInputError as exc:
        raise AsdDataError(f"{path}: {exc}") from exc
    return tuple(sorted(turns, key=lambda turn: (turn.start_s, turn.end_s, turn.speaker)))


def load_people(spec: EpisodeSpec) -> tuple[str, ...]:
    """Validate ``labels/people.json`` and return its person ids."""

    records = _load_json_list(spec.directory / "labels" / PEOPLE_NAME, PEOPLE_NAME)
    ids: list[str] = []
    for index, record in enumerate(records):
        ids.append(_required_str(record, "id", f"{PEOPLE_NAME}[{index}]"))
        _required_str(record, "name", f"{PEOPLE_NAME}[{index}]")
    return tuple(ids)


def load_face_clips(spec: EpisodeSpec) -> list[FaceClip]:
    """One clip per confirmed face track in ``labels/faces.json``."""

    records = _load_json_list(spec.directory / "labels" / FACES_NAME, FACES_NAME)
    clips: list[FaceClip] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        label = f"{FACES_NAME}[{index}]"
        box = record.get("box")
        if not isinstance(box, dict):
            raise AsdDataError(f"{label}.box must be an object")
        source_key = _optional_str(record, "source_key", label)
        angle = spec.angle(source_key) if source_key else None
        if angle is None and source_key:
            raise AsdDataError(f"{label}.source_key {source_key!r} is not in {SPEC_NAME}")
        if angle is None:
            angle = spec.angles[0] if spec.angles else None
        if angle is None:
            raise AsdDataError(f"{label} has no angle media in {SPEC_NAME}")

        track_id = _required_str(record, "track_id", label)
        if track_id in seen:
            raise AsdDataError(f"{label}.track_id {track_id!r} is duplicated")
        seen.add(track_id)

        start_s = _required_float(record, "start_s", label)
        end_s = _required_float(record, "end_s", label)
        if start_s < 0.0 or end_s <= start_s:
            raise AsdDataError(f"{label} has an empty or negative interval")
        cx = _required_float(box, "cx", f"{label}.box")
        cy = _required_float(box, "cy", f"{label}.box")
        w = _required_float(box, "w", f"{label}.box")
        h = _required_float(box, "h", f"{label}.box")
        if w <= 0.0 or h <= 0.0:
            raise AsdDataError(f"{label}.box.w and .h must be positive")

        clips.append(
            FaceClip(
                episode=spec.key,
                track_id=track_id,
                person_id=_required_str(record, "person_id", label),
                source_key=angle.key,
                media=angle.path,
                audio=spec.audio[0] if spec.audio else angle.path,
                start_s=start_s,
                end_s=end_s,
                cx=cx,
                cy=cy,
                w=w,
                h=h,
            )
        )
    clips.sort(key=lambda clip: (clip.start_s, clip.track_id))
    return clips


# ------------------------------------------------------------- label helpers


def frame_times(start_s: float, frame_count: int) -> np.ndarray:
    """Frame start times for a 25 fps clip."""

    if frame_count < 0:
        raise AsdDataError("frame_count must not be negative")
    return np.asarray(
        [start_s + index / VIDEO_FPS for index in range(frame_count)], dtype=np.float64
    )


def frame_labels(
    times: np.ndarray | Sequence[float],
    person_id: str,
    turns: Sequence[Segment],
) -> np.ndarray:
    """Binary labels for ``times`` using the half-open overlap rule."""

    if not person_id:
        raise AsdDataError("person_id must be non-empty")
    values = np.asarray(times, dtype=np.float64).reshape(-1)
    labels = np.zeros(values.shape[0], dtype=np.int64)
    for turn in turns:
        if turn.speaker != person_id:
            continue
        labels[(values >= turn.start_s) & (values < turn.end_s)] = 1
    return labels


def label_clip(clip: FaceClip, turns: Sequence[Segment], window: ClipWindow | None = None) -> np.ndarray:
    """Frame labels for a clip or one of its windows."""

    if window is None:
        start_s = clip.start_s
        count = clip.frame_count
    else:
        start_s = window.start_s
        count = window.frame_count
    return frame_labels(frame_times(start_s, count), clip.person_id, turns)


def split_episodes(
    keys: Iterable[str],
    *,
    holdout_episodes: Iterable[str] = (),
    holdout_fraction: float = 0.0,
) -> tuple[list[str], list[str]]:
    """Split episode keys into ``(train, validation)`` before clip extraction.

    Explicit holdouts are matched by full key or by final path component. The
    fraction selects a deterministic number of the remaining episodes from the
    end of the sorted list, so an episode can never appear on both sides.
    """

    ordered = sorted({key for key in keys if key})
    if not ordered:
        raise AsdDataError("no episodes to split")
    if not 0.0 <= holdout_fraction <= 1.0:
        raise AsdDataError("holdout_fraction must be between 0 and 1")

    explicit: set[str] = set()
    for requested in holdout_episodes:
        matches = [
            key
            for key in ordered
            if key == requested
            or key.rsplit("/", 1)[-1] == requested
            or requested.rsplit("/", 1)[-1] == key.rsplit("/", 1)[-1]
        ]
        if not matches:
            raise AsdDataError(f"holdout episode {requested!r} was not found")
        explicit.update(matches)

    remaining = [key for key in ordered if key not in explicit]
    if holdout_fraction > 0.0 and remaining:
        count = max(1, int(round(len(remaining) * holdout_fraction)))
        count = min(count, max(0, len(remaining) - 1))
        explicit.update(remaining[-count:] if count else [])

    validation = [key for key in ordered if key in explicit]
    train = [key for key in ordered if key not in explicit]
    if not validation:
        raise AsdDataError("the split holds out no episodes; name one or use a fraction")
    if not train:
        raise AsdDataError("the split holds out every episode; keep at least one for training")
    return train, validation


def windows_for_clip(
    clip: FaceClip,
    *,
    window_frames: int = 100,
    stride: int | None = None,
    min_frames: int = 1,
) -> list[ClipWindow]:
    """Plan fixed-length training windows over one clip."""

    if window_frames <= 0:
        raise AsdDataError("window_frames must be positive")
    if stride is None:
        stride = window_frames
    if stride <= 0:
        raise AsdDataError("stride must be positive")
    if min_frames <= 0:
        raise AsdDataError("min_frames must be positive")

    total = clip.frame_count
    if total < min_frames:
        return []
    if total <= window_frames:
        return [ClipWindow(clip=clip, start_frame=0, end_frame=total)]

    starts = list(range(0, total - window_frames + 1, stride))
    if starts[-1] + window_frames < total:
        starts.append(total - window_frames)
    return [
        ClipWindow(clip=clip, start_frame=start, end_frame=min(total, start + window_frames))
        for start in starts
    ]


# ------------------------------------------------------------ clip extraction


def load_clip(
    clip: FaceClip,
    turns: Sequence[Segment],
    window: ClipWindow | None = None,
) -> ClipData:
    """Decode one clip/window lazily; requires OpenCV and ffmpeg."""

    count = clip.frame_count if window is None else window.frame_count
    start_s = clip.start_s if window is None else window.start_s
    if count <= 0:
        raise AsdDataError(f"track {clip.track_id} has no frames to read")

    crops = _extract_crops(
        clip.media,
        start_s=start_s,
        frame_count=count,
        box=(clip.cx, clip.cy, clip.w, clip.h),
    )
    samples = _decode_audio(clip.audio, start_s=start_s, duration_s=count / VIDEO_FPS + 0.05)
    features = fit_audio(mfcc(samples), count * AUDIO_PER_VIDEO)
    video = np.stack(crops, axis=0).astype(np.float32)
    labels = label_clip(clip, turns, window)
    return ClipData(video=video, audio=features, labels=labels)


def _extract_crops(
    path: Path,
    *,
    start_s: float,
    frame_count: int,
    box: tuple[float, float, float, float],
) -> list[np.ndarray]:
    cv2 = _cv2()
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise AsdDataError(f"could not open video {path}")
    crops: list[np.ndarray] = []
    target_times = [start_s + index / VIDEO_FPS for index in range(frame_count)]
    target = 0
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    try:
        # Seek a second early so a keyframe seek cannot skip the first target.
        capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, start_s - 1.0) * 1000.0)
        while target < frame_count:
            ok, image = capture.read()
            if not ok or image is None:
                break
            position_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            if position_ms > 0.0:
                position_s = position_ms / 1000.0
            elif fps > 0.0:
                # Some backends do not report POS_MSEC; fall back to the frame index.
                position_s = float(capture.get(cv2.CAP_PROP_POS_FRAMES) or 0.0) / fps
            else:
                position_s = start_s + (target + 1) / VIDEO_FPS
            while target < frame_count and position_s + 1e-6 >= target_times[target]:
                crops.append(prepare_crop(_crop(image, box)))
                target += 1
    finally:
        capture.release()
    if len(crops) < frame_count:
        raise AsdDataError(
            f"{path.name} yielded {len(crops)} of {frame_count} frames at {start_s:.3f}s"
        )
    return crops[:frame_count]


def _crop(image: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    cx, cy, w, h = box
    height, width = image.shape[:2]
    crop_w = max(2, min(width, int(round(w * CROP_SCALE * width))))
    crop_h = max(2, min(height, int(round(h * CROP_SCALE * height))))
    x = max(0, min(int(round(cx * width - crop_w / 2)), width - crop_w))
    y = max(0, min(int(round(cy * height - crop_h / 2)), height - crop_h))
    patch = image[y : y + crop_h, x : x + crop_w]
    cv2 = _cv2()
    return cv2.resize(patch, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_LINEAR)


def _decode_audio(path: Path, *, start_s: float, duration_s: float) -> np.ndarray:
    if duration_s <= 0.0:
        raise AsdDataError("audio duration must be positive")
    argv = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-ss",
        f"{max(0.0, start_s):.6f}",
        "-t",
        f"{duration_s:.6f}",
        "-i",
        str(path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "f32le",
        "pipe:1",
    ]
    try:
        completed = subprocess.run(argv, capture_output=True, check=False, timeout=300)
    except FileNotFoundError as exc:
        raise AsdDataError("ffmpeg was not found on PATH") from exc
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AsdDataError(f"could not run ffmpeg: {exc}") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or b"").decode("utf-8", "replace").strip().splitlines()
        reason = detail[-1] if detail else "ffmpeg failed"
        raise AsdDataError(f"could not decode audio from {path}: {reason}")
    raw = completed.stdout or b""
    if not raw:
        raise AsdDataError(f"no audio decoded from {path}")
    samples = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
    return samples


def _cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise AsdDataError(
            "OpenCV is not installed; the training package needs "
            "opencv-python-headless (or use the train image)"
        ) from exc
    return cv2


# --------------------------------------------------------------------- helpers


def _inside(root: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise AsdDataError(f"{label}.path must be a non-empty string")
    candidate = (root / value).resolve()
    if not candidate.is_relative_to(root):
        raise AsdDataError(f"{label}.path escapes the episode: {value!r}")
    return candidate


def _record_list(value: Any, label: str) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise AsdDataError(f"{label} must be a list of objects")
    return value


def _load_json_list(path: Path, name: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise AsdDataError(f"missing {name} at {path}; export labels first")
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AsdDataError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise AsdDataError(f"{name} must contain a list of objects")
    return payload


def _required_str(record: dict[str, Any], key: str, label: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value:
        raise AsdDataError(f"{label}.{key} must be a non-empty string")
    return value


def _optional_str(record: dict[str, Any], key: str, label: str) -> str:
    value = record.get(key, "")
    if not isinstance(value, str):
        raise AsdDataError(f"{label}.{key} must be a string")
    return value


def _required_float(record: dict[str, Any], key: str, label: str) -> float:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AsdDataError(f"{label}.{key} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise AsdDataError(f"{label}.{key} must be finite")
    return number


__all__ = [
    "AngleSpec",
    "AsdDataError",
    "ClipData",
    "ClipWindow",
    "EpisodeSpec",
    "FaceClip",
    "PaddedWindowBatch",
    "discover_episodes",
    "frame_labels",
    "frame_times",
    "label_clip",
    "load_clip",
    "load_episode",
    "load_face_clips",
    "load_people",
    "load_turns",
    "pad_window_batch",
    "split_episodes",
    "windows_for_clip",
]
