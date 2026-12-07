"""Dossier voice dataset: episode discovery, utterances, splits and manifests.

The pure half discovers episode bundles, reads confirmed person turns from
``labels/turns.rttm``, merges adjacent turns from the same person into 1-8 s
utterances, splits **by episode** and writes the run manifest (``wav,spk_id``)
plus ``spk2utt``. It needs only numpy and the standard library, so tests run in
the base environment. The audio half shells out to ``ffmpeg`` and is only
touched when ``cut=True``.

Media selection
---------------
``episode.toml`` lists ``[[audio]]`` entries (one per microphone) and video
``[[angles]]``. A turn is cut from the audio entry whose ``speaker`` matches the
person's ``labels/people.json`` name; otherwise the first audio entry is used.
When the bundle has no separate audio, the program angle's soundtrack is the
fallback, exactly as the plan describes.

Splitting
---------
An episode is the atomic unit. Every utterance of a held-out episode is
validation; no episode can appear on both sides. Calibration later uses
leave-one-episode-out again, so the split never leaks a speaker either.
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import tomllib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..eval.io import parse_rttm
from ..eval.types import EvalInputError, Segment

SPEC_NAME = "episode.toml"
TURNS_NAME = "turns.rttm"
PEOPLE_NAME = "people.json"
MANIFEST_NAME = "manifest.csv"
TRAIN_CSV_NAME = "train.csv"
VAL_CSV_NAME = "val.csv"
SPK2UTT_NAME = "spk2utt"
WAV_DIR = "episodes"
SAMPLE_RATE = 16_000
MIN_UTTERANCE_S = 1.0
MAX_UTTERANCE_S = 8.0
MAX_GAP_S = 0.25


class VoiceDataError(ValueError):
    """An episode bundle cannot be read as voice training data."""


@dataclass(frozen=True, slots=True)
class PersonRef:
    id: str
    name: str


@dataclass(frozen=True, slots=True)
class AudioSource:
    key: str
    path: Path
    speaker: str = ""
    role: str = ""


@dataclass(frozen=True, slots=True)
class VoiceEpisode:
    directory: Path
    key: str
    audio: tuple[AudioSource, ...]
    angles: tuple[AudioSource, ...]
    people: tuple[PersonRef, ...]

    def audio_for(self, person_id: str) -> Path:
        """The microphone that belongs to ``person_id`` or the bundle default."""

        person = next((item for item in self.people if item.id == person_id), None)
        if person is not None:
            folded = person.name.strip().casefold()
            for source in self.audio:
                if source.speaker.strip().casefold() == folded:
                    return source.path
        if self.audio:
            return self.audio[0].path
        if self.angles:
            program = sorted(
                self.angles, key=lambda source: (source.role != "program", source.key)
            )
            return program[0].path
        raise VoiceDataError(f"{self.directory} has no audio or angle media")


@dataclass(frozen=True, slots=True)
class Utterance:
    """One 1-8 s confirmed utterance before it is cut to a wav file."""

    episode: str
    person_id: str
    start_s: float
    end_s: float
    media: Path

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass(frozen=True, slots=True)
class UtteranceRow:
    """A manifest row: relative wav path plus its episode and speaker."""

    episode: str
    person_id: str
    wav: str
    media: Path
    start_s: float
    end_s: float
    index: int


@dataclass(frozen=True, slots=True)
class DatasetResult:
    root: Path
    manifest: Path
    train_csv: Path
    val_csv: Path
    spk2utt: Path
    train_episodes: tuple[str, ...]
    val_episodes: tuple[str, ...]
    rows: tuple[UtteranceRow, ...]

    @property
    def speakers(self) -> tuple[str, ...]:
        return tuple(sorted({row.person_id for row in self.rows}))

    @property
    def train_rows(self) -> tuple[UtteranceRow, ...]:
        episodes = set(self.train_episodes)
        return tuple(row for row in self.rows if row.episode in episodes)


# --------------------------------------------------------------- episode spec


def load_episode(
    directory: Path | str, *, root: Path | str | None = None, require_labels: bool = True
) -> VoiceEpisode:
    """Read ``episode.toml`` and ``labels/people.json`` under one bundle."""

    base = Path(directory).resolve()
    spec_path = base / SPEC_NAME
    if not spec_path.is_file():
        raise VoiceDataError(f"missing {SPEC_NAME} in {base}")
    try:
        data = tomllib.loads(spec_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise VoiceDataError(f"{spec_path}: {exc}") from exc

    audio = tuple(
        AudioSource(
            key=_optional_str(item, "key", f"{SPEC_NAME} audio[{index}]")
            or _optional_str(item, "speaker", f"{SPEC_NAME} audio[{index}]")
            or f"a{index}",
            path=_inside(base, item.get("path"), f"{SPEC_NAME} audio[{index}]"),
            speaker=_optional_str(item, "speaker", f"{SPEC_NAME} audio[{index}]"),
            role=_optional_str(item, "role", f"{SPEC_NAME} audio[{index}]"),
        )
        for index, item in enumerate(
            _record_list(data.get("audio"), f"{SPEC_NAME} audio")
        )
    )
    angles = tuple(
        AudioSource(
            key=_optional_str(item, "key", f"{SPEC_NAME} angles[{index}]")
            or f"v{index}",
            path=_inside(base, item.get("path"), f"{SPEC_NAME} angles[{index}]"),
            role=_optional_str(item, "role", f"{SPEC_NAME} angles[{index}]"),
        )
        for index, item in enumerate(
            _record_list(data.get("angles"), f"{SPEC_NAME} angles")
        )
    )
    _reject_duplicate_keys(audio, "audio")
    _reject_duplicate_keys(angles, "angle")
    if not audio and not angles:
        raise VoiceDataError(f"{SPEC_NAME} lists no audio[] or angles[] media")

    people = (
        _load_people(base) if require_labels else ()
    )
    if require_labels and not people:
        raise VoiceDataError(f"{base / 'labels' / PEOPLE_NAME} lists no people")

    key = (
        base.name
        if root is None
        else base.relative_to(Path(root).resolve()).as_posix()
    )
    return VoiceEpisode(
        directory=base, key=key, audio=audio, angles=angles, people=people
    )


def discover_episodes(
    root: Path | str, *, require_labels: bool = True
) -> list[VoiceEpisode]:
    """Every episode bundle below ``root``, ordered by relative path."""

    base = Path(root).resolve()
    if not base.is_dir():
        raise VoiceDataError(f"dataset root does not exist: {base}")
    episodes: list[VoiceEpisode] = []
    for spec_path in sorted(base.glob(f"**/{SPEC_NAME}")):
        directory = spec_path.parent
        if require_labels and not (
            (directory / "labels" / TURNS_NAME).is_file()
            and (directory / "labels" / PEOPLE_NAME).is_file()
        ):
            continue
        episodes.append(
            load_episode(directory, root=base, require_labels=require_labels)
        )
    episodes.sort(key=lambda episode: episode.key)
    return episodes


def load_turns(episode: VoiceEpisode) -> tuple[Segment, ...]:
    """Read confirmed person turns from ``labels/turns.rttm``."""

    path = episode.directory / "labels" / TURNS_NAME
    if not path.is_file():
        raise VoiceDataError(f"missing labels at {path}; export labels first")
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise VoiceDataError(f"cannot read {path}: {exc}") from exc
    try:
        turns = parse_rttm(text)
    except EvalInputError as exc:
        raise VoiceDataError(f"{path}: {exc}") from exc
    return tuple(
        sorted(turns, key=lambda turn: (turn.start_s, turn.end_s, turn.speaker))
    )


# ------------------------------------------------------------------ planning


def plan_utterances(
    episode: VoiceEpisode,
    turns: Sequence[Segment],
    *,
    min_s: float = MIN_UTTERANCE_S,
    max_s: float = MAX_UTTERANCE_S,
    max_gap_s: float = MAX_GAP_S,
) -> list[Utterance]:
    """Merge same-person turns and split runs into 1-8 s utterances.

    Unknown speakers (not in ``people.json``), non-positive intervals and
    utterances shorter than ``min_s`` are skipped. The result is ordered by
    ``(start_s, person_id, end_s)`` so manifests are byte-stable.
    """

    if min_s <= 0.0:
        raise VoiceDataError("min_s must be positive")
    if max_s < min_s:
        raise VoiceDataError("max_s must be at least min_s")
    if max_gap_s < 0.0:
        raise VoiceDataError("max_gap_s must not be negative")

    known = {person.id for person in episode.people}
    by_person: dict[str, list[Segment]] = {}
    for turn in turns:
        if turn.speaker not in known:
            continue
        if not (math.isfinite(turn.start_s) and math.isfinite(turn.end_s)):
            continue
        if turn.start_s < 0.0 or turn.end_s <= turn.start_s:
            continue
        by_person.setdefault(turn.speaker, []).append(turn)

    utterances: list[Utterance] = []
    media: dict[str, Path] = {}
    for person_id in sorted(by_person):
        ordered = sorted(by_person[person_id], key=lambda turn: (turn.start_s, turn.end_s))
        runs: list[tuple[float, float]] = []
        start: float | None = None
        end = 0.0
        for turn in ordered:
            if start is None:
                start, end = turn.start_s, turn.end_s
            elif (
                turn.start_s - end <= max_gap_s
                and max(end, turn.end_s) - start <= max_s + 1e-9
            ):
                end = max(end, turn.end_s)
            else:
                runs.append((start, end))
                start, end = turn.start_s, turn.end_s
        if start is not None:
            runs.append((start, end))

        path = media.get(person_id)
        if path is None:
            path = episode.audio_for(person_id)
            media[person_id] = path
        for run_start, run_end in runs:
            cursor = run_start
            while run_end - cursor > max_s + 1e-9:
                utterances.append(
                    Utterance(
                        episode=episode.key,
                        person_id=person_id,
                        start_s=round(cursor, 6),
                        end_s=round(cursor + max_s, 6),
                        media=path,
                    )
                )
                cursor += max_s
            if run_end - cursor >= min_s - 1e-9:
                utterances.append(
                    Utterance(
                        episode=episode.key,
                        person_id=person_id,
                        start_s=round(cursor, 6),
                        end_s=round(run_end, 6),
                        media=path,
                    )
                )

    utterances.sort(
        key=lambda item: (item.start_s, item.person_id, item.end_s, item.episode)
    )
    return utterances


def split_episodes(
    keys: Iterable[str],
    *,
    holdout_episodes: Iterable[str] = (),
    holdout_fraction: float = 0.0,
) -> tuple[list[str], list[str]]:
    """Split episode keys into disjoint ``(train, validation)`` lists.

    The fraction takes a deterministic number of the remaining episodes from the
    end of the sorted list, so it is reproducible and never shares an episode.
    """

    ordered = sorted({key for key in keys if key})
    if not ordered:
        raise VoiceDataError("no labelled episodes to split")
    if not 0.0 <= holdout_fraction <= 1.0:
        raise VoiceDataError("holdout_fraction must be between 0 and 1")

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
            raise VoiceDataError(f"holdout episode {requested!r} was not found")
        explicit.update(matches)

    remaining = [key for key in ordered if key not in explicit]
    if holdout_fraction > 0.0 and remaining:
        count = max(1, int(round(len(remaining) * holdout_fraction)))
        count = min(count, max(0, len(remaining) - 1))
        if count:
            explicit.update(remaining[-count:])

    validation = [key for key in ordered if key in explicit]
    train = [key for key in ordered if key not in explicit]
    if not train:
        raise VoiceDataError("the split holds out every episode")
    if set(train) & set(validation):
        raise VoiceDataError("an episode appears in both train and validation")
    return train, validation


# ------------------------------------------------------------------ manifests


def _rows_for(
    utterances: Sequence[Utterance], *, limit: int = 0
) -> list[UtteranceRow]:
    ordered = sorted(
        utterances,
        key=lambda item: (
            item.episode,
            item.start_s,
            item.person_id,
            item.end_s,
        ),
    )
    rows: list[UtteranceRow] = []
    counters: dict[str, int] = {}
    for utterance in ordered:
        if limit and len(rows) >= limit:
            break
        index = counters.get(utterance.episode, 0) + 1
        counters[utterance.episode] = index
        rows.append(
            UtteranceRow(
                episode=utterance.episode,
                person_id=utterance.person_id,
                wav=f"{WAV_DIR}/{utterance.episode}/{index:04d}.wav",
                media=utterance.media,
                start_s=utterance.start_s,
                end_s=utterance.end_s,
                index=index,
            )
        )
    return rows


def write_manifest(root: Path | str, rows: Sequence[UtteranceRow]) -> Path:
    """Write ``manifest.csv`` with exactly the ``wav,spk_id`` columns."""

    target = Path(root) / MANIFEST_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["wav", "spk_id"])
        for row in rows:
            writer.writerow([row.wav, row.person_id])
    return target


def write_spk2utt(root: Path | str, rows: Sequence[UtteranceRow]) -> Path:
    """Write Kaldi-style ``spk2utt`` with sorted speakers and stable wav order."""

    target = Path(root) / SPK2UTT_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[str]] = {}
    for row in rows:
        grouped.setdefault(row.person_id, []).append(row.wav)
    lines = [
        " ".join([speaker, *grouped[speaker]])
        for speaker in sorted(grouped)
    ]
    target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return target


def write_vendor_csv(path: Path | str, root: Path | str, rows: Sequence[UtteranceRow]) -> Path:
    """Write the ``ID,path,spk`` CSV that 3D-Speaker's WavSVDataset reads."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    base = Path(root)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["ID", "path", "spk"])
        for number, row in enumerate(rows, start=1):
            writer.writerow(
                [f"utt{number:06d}", str((base / row.wav).resolve()), row.person_id]
            )
    return target


def prepare_dataset(
    datasets_root: Path | str,
    output_dir: Path | str,
    *,
    holdout_episodes: Iterable[str] = (),
    holdout_fraction: float = 0.0,
    limit: int = 0,
    cut: bool = True,
) -> DatasetResult:
    """Plan, optionally cut and write a complete voice training run."""

    episodes = discover_episodes(datasets_root)
    if not episodes:
        raise VoiceDataError(
            f"no labelled episodes below {Path(datasets_root).resolve()}; export "
            "labels for at least one episode first"
        )
    train_keys, val_keys = split_episodes(
        [episode.key for episode in episodes],
        holdout_episodes=holdout_episodes,
        holdout_fraction=holdout_fraction,
    )
    utterances: list[Utterance] = []
    for episode in episodes:
        utterances.extend(plan_utterances(episode, load_turns(episode)))
    rows = _rows_for(utterances, limit=limit)
    if not rows:
        raise VoiceDataError(
            "no 1-8 s confirmed utterances were planned; check the labels and "
            "the people.json ids"
        )

    root = Path(output_dir).resolve()
    manifest = write_manifest(root, rows)
    spk2utt = write_spk2utt(root, rows)
    train_episodes = tuple(train_keys)
    val_episodes = tuple(val_keys)
    train_rows = [row for row in rows if row.episode in set(train_episodes)]
    val_rows = [row for row in rows if row.episode in set(val_episodes)]
    train_csv = write_vendor_csv(root / TRAIN_CSV_NAME, root, train_rows)
    val_csv = write_vendor_csv(root / VAL_CSV_NAME, root, val_rows)
    if cut:
        extract_rows(root, rows)
    return DatasetResult(
        root=root,
        manifest=manifest,
        train_csv=train_csv,
        val_csv=val_csv,
        spk2utt=spk2utt,
        train_episodes=train_episodes,
        val_episodes=val_episodes,
        rows=tuple(rows),
    )


# ------------------------------------------------------------ audio extraction


def extract_rows(root: Path | str, rows: Sequence[UtteranceRow]) -> list[Path]:
    """Cut every planned utterance to 16 kHz mono WAV with ffmpeg."""

    base = Path(root)
    written: list[Path] = []
    for row in rows:
        target = base / row.wav
        extract_utterance(row, target)
        written.append(target)
    return written


def extract_utterance(row: UtteranceRow, target: Path) -> Path:
    """Decode one segment to a PCM-16 WAV; requires ffmpeg on PATH."""

    if row.end_s <= row.start_s:
        raise VoiceDataError(f"utterance {row.wav} has an empty interval")
    target.parent.mkdir(parents=True, exist_ok=True)
    argv = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-ss",
        f"{max(0.0, row.start_s):.6f}",
        "-t",
        f"{row.end_s - row.start_s:.6f}",
        "-i",
        str(row.media),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        "-y",
        str(target),
    ]
    try:
        completed = subprocess.run(argv, capture_output=True, check=False, timeout=300)
    except FileNotFoundError as exc:
        raise VoiceDataError("ffmpeg was not found on PATH") from exc
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise VoiceDataError(f"could not run ffmpeg: {exc}") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or b"").decode("utf-8", "replace").strip().splitlines()
        reason = detail[-1] if detail else "ffmpeg failed"
        raise VoiceDataError(f"could not cut {row.wav} from {row.media}: {reason}")
    if not target.is_file() or target.stat().st_size <= 44:
        raise VoiceDataError(f"ffmpeg wrote no audio for {row.wav}")
    return target


# --------------------------------------------------------------------- helpers


def _load_people(base: Path) -> tuple[PersonRef, ...]:
    path = base / "labels" / PEOPLE_NAME
    records = _load_json_list(path, PEOPLE_NAME)
    people: list[PersonRef] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        label = f"{PEOPLE_NAME}[{index}]"
        person_id = _required_str(record, "id", label)
        if person_id in seen:
            raise VoiceDataError(f"{label}.id {person_id!r} is duplicated")
        seen.add(person_id)
        people.append(
            PersonRef(id=person_id, name=_required_str(record, "name", label))
        )
    return tuple(people)


def _reject_duplicate_keys(sources: Sequence[AudioSource], label: str) -> None:
    keys = [source.key for source in sources]
    if len(set(keys)) != len(keys):
        raise VoiceDataError(f"{SPEC_NAME}: duplicate {label} key")


def _inside(root: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise VoiceDataError(f"{label}.path must be a non-empty string")
    candidate = (root / value).resolve()
    if not candidate.is_relative_to(root):
        raise VoiceDataError(f"{label}.path escapes the episode: {value!r}")
    return candidate


def _record_list(value: Any, label: str) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise VoiceDataError(f"{label} must be a list of objects")
    return value


def _load_json_list(path: Path, name: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise VoiceDataError(f"missing {name} at {path}; export labels first")
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise VoiceDataError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise VoiceDataError(f"{name} must contain a list of objects")
    return payload


def _required_str(record: dict[str, Any], key: str, label: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value:
        raise VoiceDataError(f"{label}.{key} must be a non-empty string")
    return value


def _optional_str(record: dict[str, Any], key: str, label: str) -> str:
    value = record.get(key, "")
    if value is None:
        return ""
    if not isinstance(value, str):
        raise VoiceDataError(f"{label}.{key} must be a string")
    return value


__all__ = [
    "DatasetResult",
    "MAX_GAP_S",
    "MAX_UTTERANCE_S",
    "MIN_UTTERANCE_S",
    "MANIFEST_NAME",
    "AudioSource",
    "PersonRef",
    "Utterance",
    "UtteranceRow",
    "VoiceDataError",
    "VoiceEpisode",
    "discover_episodes",
    "extract_rows",
    "extract_utterance",
    "load_episode",
    "load_turns",
    "plan_utterances",
    "prepare_dataset",
    "split_episodes",
    "write_manifest",
    "write_spk2utt",
    "write_vendor_csv",
]
