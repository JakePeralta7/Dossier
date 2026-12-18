"""What a dropped folder or file actually contains.

An episode arrives as one of four shapes:

* a **cut episode** — one finished video with the camera cuts burned in and the
  audio already mixed;
* a **cut episode with separated audio** — one program video plus one file per
  microphone;
* **original footage** — one file per camera angle plus separated microphones;
* an **audio-only** episode — a mixed file or one file per speaker.

``discover`` answers which without side effects. It probes the files, reads the
optional ``episode.toml`` beside them, and returns a :class:`Bundle`. Nothing is
copied or moved; ingest does that.

The discovery semantics follow Pensieve's ``media/bundle.py`` closely, but the
value objects are Dossier's own so this package stays free of ORM models.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import cast

import anyio

from app.core.enums import SourceKind
from app.media.mix_detect import detect_mix_streams
from app.media.probe import AudioInfo, MediaError, ProbeResult, probe
from app.media.storage import sha256_file, slugify

VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mts", ".mxf"})
AUDIO_SUFFIXES = frozenset({".wav", ".flac", ".aif", ".aiff", ".m4a", ".mp3", ".opus", ".ogg"})

SPEC_NAME = "episode.toml"
# Where a drop may keep its pieces. Flat files at the root work for a
# single-file ingest; a bundle separates the two streams it is made of.
ANGLE_DIRS = ("angles", "cameras", "video")
AUDIO_DIRS = ("audio", "mics", "audio/speakers")

# Compatibility aliases: SourceKind is the one vocabulary, but existing
# importers (and tests) still import these names. They are the enum members,
# never a third set of strings.
KIND_ANGLE = SourceKind.ANGLE
KIND_MIC = SourceKind.MIC
KIND_MIXED = SourceKind.MIXED

ROLE_PROGRAM = "program"
ROLE_ANGLE = "angle"

_MULTICAM = "multicam"
_PROGRAM = "program"
_BUNDLE = "bundle"

_SPEC_KEYS = frozenset({"kind", "language", "title", "angles", "audio"})
_ANGLE_KEYS = frozenset({"key", "path", "role"})
_AUDIO_SPEC_KEYS = frozenset({"speaker", "path", "gain_db", "stream"})
_ANGLE_ROLES = frozenset({ROLE_PROGRAM, ROLE_ANGLE, "wide", "tight"})
_KINDS = frozenset({"", "auto", _BUNDLE, _PROGRAM, _MULTICAM})
# A generic stream title ("track 1", "track-2") carries no speaker identity.
_TRACK_TITLE = re.compile(r"^track[-_ ]?\d+$", re.IGNORECASE)
# Container defaults: ffmpeg writes "SoundHandler"/"VideoHandler", QuickTime
# writes "Core Media Audio". None of these names a person, so they never
# become a source key.
_GENERIC_TITLE = re.compile(
    r"^(sound ?handler|audio ?handler|video ?handler|"
    r"core media (audio|video)|media handler|lavf[0-9.]*|ffmpeg|untitled|"
    r"audio|sound|video)$",
    re.IGNORECASE,
)


class BundleError(ValueError):
    """The folder cannot be read as an episode: a missing file or a bad spec."""


class BundlePathError(BundleError):
    """A path in ``episode.toml`` (or a symlink during a scan) escapes the root."""


@dataclass(frozen=True, slots=True)
class BundleSource:
    """One file the episode is made of, described without touching the database."""

    kind: SourceKind
    key: str
    path: Path
    relative_path: str
    role: str = ""
    width: int = 0
    height: int = 0
    fps: float = 0.0
    sample_rate: int = 0
    channels: int = 0
    duration_s: float = 0.0
    stream_index: int | None = None


@dataclass(frozen=True, slots=True)
class Bundle:
    """A probed episode bundle, ready for the ingest service."""

    root: Path
    sources: tuple[BundleSource, ...]
    kind: str = _PROGRAM
    language: str = ""
    title: str = ""
    warnings: tuple[str, ...] = ()
    single_file: bool = False

    @property
    def angles(self) -> tuple[BundleSource, ...]:
        return tuple(source for source in self.sources if source.kind == SourceKind.ANGLE)

    @property
    def mics(self) -> tuple[BundleSource, ...]:
        return tuple(source for source in self.sources if source.kind == SourceKind.MIC)

    @property
    def mixed(self) -> tuple[BundleSource, ...]:
        return tuple(source for source in self.sources if source.kind == SourceKind.MIXED)

    @property
    def program(self) -> BundleSource | None:
        for source in self.angles:
            if source.role == ROLE_PROGRAM:
                return source
        return self.angles[0] if self.angles else None

    @property
    def hash_source(self) -> BundleSource | None:
        """The file whose hash identifies the episode: program, else first track."""

        return self.program or (self.sources[0] if self.sources else None)

    @property
    def suggested_title(self) -> str:
        if self.title.strip():
            return self.title.strip()
        if not self.single_file and (len(self.sources) > 1 or (self.root / SPEC_NAME).is_file()):
            name = self.root.name.strip()
            if name and name not in {".", ".."}:
                return name
        if self.program is not None:
            return self.program.path.stem
        if self.sources:
            return self.sources[0].path.stem
        return ""

    @property
    def duration_s(self) -> float:
        program = self.program
        if program is not None and program.duration_s > 0:
            return program.duration_s
        return max((source.duration_s for source in self.sources), default=0.0)


def discover(source: Path | str, *, known_sha256: Mapping[Path, str] | None = None) -> Bundle:
    """Probe a file or a bundle directory and describe how it should be ingested.

    ``known_sha256`` optionally carries digests the caller computed while
    writing these exact files (upload staging hashes during its copy pass);
    content dedupe reuses them instead of re-reading every file.
    """

    path = Path(source).expanduser()
    if path.is_file():
        return _from_file(path.resolve(), known_sha256)
    if path.is_dir():
        root = path.resolve()
        spec = root / SPEC_NAME
        if spec.is_file():
            return _from_spec(root, spec, known_sha256)
        return _from_scan(root, known_sha256)
    raise BundleError(f"no such file or folder: {path}")


async def discover_async(
    source: Path | str, *, known_sha256: Mapping[Path, str] | None = None
) -> Bundle:
    """Run :func:`discover` on a worker thread; it probes each file in-process."""

    return await anyio.to_thread.run_sync(
        partial(discover, Path(source), known_sha256=known_sha256)
    )


# --------------------------------------------------------------------------- inference


def _from_file(path: Path, known_sha256: Mapping[Path, str] | None = None) -> Bundle:
    result = probe(path)
    root = path.parent
    key = _key(path.stem)
    video_index = result.video.index if result.video is not None else None
    sources: list[BundleSource] = []
    warnings = list(result.warnings)
    if result.video is not None:
        sources.append(_source(SourceKind.ANGLE, key, path, root, result, role=ROLE_PROGRAM))
    if result.audio is None:
        warnings.append("no audio; supply the mix or the microphone files")
    elif len(result.audio_streams) > 1:
        embedded = _embedded_audio_sources(
            path, root, result, video_index=video_index, warnings=warnings
        )
        if embedded:
            sources.extend(embedded)
        else:
            stream = _program_audio_stream(result, video_index)
            sources.append(
                _source(
                    SourceKind.MIXED,
                    _unique_key(f"{key}-mix", {key}),
                    path,
                    root,
                    result,
                    stream_index=stream.index if stream is not None else None,
                )
            )
    else:
        sources.append(
            _source(
                SourceKind.MIXED,
                _unique_key(f"{key}-mix", {key}),
                path,
                root,
                result,
            )
        )

    sources = _dedupe_sources(sources, root=root, warnings=warnings, known_sha256=known_sha256)
    if result.video is None:
        warnings.append("audio-only ingest; there is no picture to frame")
    return Bundle(
        root=root,
        sources=tuple(sources),
        kind=_PROGRAM,
        warnings=tuple(warnings),
        single_file=True,
    )


def _from_scan(root: Path, known_sha256: Mapping[Path, str] | None = None) -> Bundle:
    videos = _files_in(root, ANGLE_DIRS, VIDEO_SUFFIXES) or _files(root, VIDEO_SUFFIXES)
    audio_files = _audio_files(root)
    if not videos and not audio_files:
        raise BundleError(f"no video or audio files in {root}")

    warnings: list[str] = []
    probed = [(path, probe(path)) for path in videos]
    for path, result in probed:
        if result.video is None:
            raise BundleError(f"{path.name} is in an angle folder but has no video stream")
    # Identical files are one source; the warning keeps both names visible.
    angle_probes = _dedupe_probes(probed, root=root, warnings=warnings, known_sha256=known_sha256)

    program_position = _program_position(angle_probes)
    angle_keys: set[str] = set()
    sources: list[BundleSource] = []
    for index, (path, result) in enumerate(angle_probes):
        key = _unique_key(_key(path.stem), angle_keys)
        role = ROLE_PROGRAM if index == program_position else ROLE_ANGLE
        sources.append(_source(SourceKind.ANGLE, key, path, root, result, role=role))

    if not videos:
        warnings.append("audio-only ingest; there is no picture to frame")
        if len(audio_files) == 1:
            path = audio_files[0]
            result = probe(path)
            embedded = _embedded_audio_sources(
                path, root, result, video_index=None, warnings=warnings
            )
            if embedded:
                sources.extend(embedded)
            elif result.audio is not None:
                stream = _program_audio_stream(result, None)
                sources.append(
                    _source(
                        SourceKind.MIXED,
                        "mix",
                        path,
                        root,
                        result,
                        stream_index=stream.index if stream is not None else None,
                    )
                )
        else:
            sources.extend(
                _mic_sources(root, audio_files, warnings=warnings, known_sha256=known_sha256)
            )
        return Bundle(
            root=root,
            sources=tuple(sources),
            kind=_PROGRAM,
            warnings=tuple(warnings),
        )

    if audio_files:
        sources.extend(
            _mic_sources(root, audio_files, warnings=warnings, known_sha256=known_sha256)
        )
    else:
        program_path, program_result = angle_probes[program_position]
        video_index = program_result.video.index if program_result.video is not None else None
        embedded = _embedded_audio_sources(
            program_path,
            root,
            program_result,
            video_index=video_index,
            warnings=warnings,
        )
        if embedded:
            sources.extend(embedded)
        elif program_result.audio is not None:
            stream = _program_audio_stream(program_result, video_index)
            sources.append(
                _source(
                    SourceKind.MIXED,
                    "mix",
                    program_path,
                    root,
                    program_result,
                    stream_index=stream.index if stream is not None else None,
                )
            )

    kind = _MULTICAM if len(angle_probes) > 1 else _PROGRAM
    return Bundle(root=root, sources=tuple(sources), kind=kind, warnings=tuple(warnings))


def _mic_sources(
    root: Path,
    files: list[Path],
    *,
    warnings: list[str],
    known_sha256: Mapping[Path, str] | None = None,
) -> list[BundleSource]:
    entries = [(path, probe(path)) for path in files]
    for path, result in entries:
        if result.audio is None:
            raise BundleError(f"{path.name} is in an audio folder but has no audio stream")
    entries = _dedupe_probes(entries, root=root, warnings=warnings, known_sha256=known_sha256)
    keys: set[str] = set()
    sources: list[BundleSource] = []
    for path, result in entries:
        key = _unique_key(_key(path.stem), keys)
        sources.append(_source(SourceKind.MIC, key, path, root, result))
    return sources


def _embedded_audio_sources(
    path: Path,
    root: Path,
    result: ProbeResult,
    *,
    video_index: int | None,
    warnings: list[str],
) -> list[BundleSource]:
    """Split a container's audio streams into the program mix and microphones.

    The split is decided by content, not by stream titles: one stream that
    reconstructs the others is the mix, every remaining stream is a
    microphone keyed by its title (or ``audio<index>``). When no stream
    reconstructs the others, all of them are microphones and the program mix
    is synthesized later. Returning [] means the file has no usable audio.
    """

    if result.audio is None:
        warnings.append(f"{path.name} has no audio; supply the mix or the microphone files")
        return []

    streams = result.audio_streams
    if len(streams) < 2:
        return []
    display = _display(root, path)
    try:
        verdict = detect_mix_streams(path, [stream.index for stream in streams])
    except (MediaError, OSError, ValueError) as exc:
        mix_index: int | None = None
        warnings.append(
            f"{display}: could not compare the audio tracks "
            f"({_short_reason(exc)}); every track is a microphone"
        )
    else:
        mix_index = verdict.mix_index
        warnings.append(f"{display}: {len(streams)} audio tracks; {verdict.reason}")

    keys: set[str] = set()
    sources: list[BundleSource] = []
    if mix_index is not None:
        stream = next(item for item in streams if item.index == mix_index)
        sources.append(
            _source(
                SourceKind.MIXED,
                _unique_key(_mix_key(stream), keys),
                path,
                root,
                result,
                stream_index=mix_index,
            )
        )
    for stream in streams:
        if stream.index == mix_index:
            continue
        sources.append(
            _source(
                SourceKind.MIC,
                _unique_key(_mic_key(stream), keys),
                path,
                root,
                result,
                stream_index=stream.index,
            )
        )
    mics = ", ".join(source.key for source in sources if source.kind == SourceKind.MIC)
    if mics:
        warnings.append(
            f"{len(sources) - (1 if mix_index is not None else 0)} microphone streams in {path.name}: {mics}"
        )
    return sources


def _short_reason(exc: BaseException) -> str:
    message = " ".join(str(exc).split())
    return message[:160] or type(exc).__name__


# --------------------------------------------------------------------------- episode.toml


def _from_spec(
    root: Path, spec_path: Path, known_sha256: Mapping[Path, str] | None = None
) -> Bundle:
    try:
        data = tomllib.loads(spec_path.read_text("utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise BundleError(f"{spec_path.name}: {exc}") from exc

    unknown = sorted(set(data) - _SPEC_KEYS)
    if unknown:
        raise BundleError(f"{SPEC_NAME}: unknown key(s) {unknown}; known: {sorted(_SPEC_KEYS)}")

    angle_specs = _list(data, "angles")
    audio_specs = _list(data, "audio")
    if not angle_specs and not audio_specs:
        return _from_scan(root, known_sha256)

    angles = _angle_specs(root, angle_specs)
    if not any(angle.role == ROLE_PROGRAM for angle in angles) and angles:
        angles[0] = replace(angles[0], role=ROLE_PROGRAM)
    if sum(1 for angle in angles if angle.role == ROLE_PROGRAM) > 1:
        raise BundleError(f"{SPEC_NAME}: at most one angle may have role = 'program'")

    tracks = _audio_specs(root, audio_specs)
    kind = _kind(data, angles)

    warnings: list[str] = []
    if not angles:
        warnings.append("no angles in the spec; the episode is audio-only")

    return Bundle(
        root=root,
        sources=tuple(angles) + tuple(tracks),
        kind=kind,
        language=str(data.get("language", "") or ""),
        title=str(data.get("title", "") or ""),
        warnings=tuple(warnings),
    )


def _angle_specs(root: Path, items: list[dict[str, object]]) -> list[BundleSource]:
    keys: set[str] = set()
    sources: list[BundleSource] = []
    for item in items:
        unknown = sorted(set(item) - _ANGLE_KEYS)
        if unknown:
            raise BundleError(f"{SPEC_NAME}: angle has unknown key(s) {unknown}")
        key = str(item.get("key", "") or "").strip()
        if not key:
            raise BundleError(f"{SPEC_NAME}: every angle needs a key")
        if key in keys:
            raise BundleError(f"{SPEC_NAME}: duplicate angle key {key!r}")
        keys.add(key)

        raw_role = str(item.get("role", "") or "").strip().lower()
        if raw_role and raw_role not in _ANGLE_ROLES:
            raise BundleError(
                f"{SPEC_NAME}: angle {key!r} has role {raw_role!r}; "
                "expected program, angle, wide or tight"
            )
        role = ROLE_PROGRAM if raw_role == ROLE_PROGRAM else ROLE_ANGLE

        path = _inside(root, item.get("path"), f"angle {key!r}")
        result = probe(path)
        if result.video is None:
            raise BundleError(f"{SPEC_NAME}: angle {key!r} has no video stream: {path.name}")
        sources.append(_source(SourceKind.ANGLE, key, path, root, result, role=role))
    return sources


def _audio_specs(root: Path, items: list[dict[str, object]]) -> list[BundleSource]:
    speakers: set[str] = set()
    sources: list[BundleSource] = []
    for item in items:
        unknown = sorted(set(item) - _AUDIO_SPEC_KEYS)
        if unknown:
            raise BundleError(f"{SPEC_NAME}: audio track has unknown key(s) {unknown}")
        speaker = str(item.get("speaker", "") or "").strip()
        if not speaker:
            raise BundleError(f"{SPEC_NAME}: every audio track needs a speaker")
        if speaker in speakers:
            raise BundleError(f"{SPEC_NAME}: duplicate audio speaker {speaker!r}")
        speakers.add(speaker)

        path = _inside(root, item.get("path"), f"audio track {speaker!r}")
        result = probe(path)
        if result.audio is None:
            raise BundleError(
                f"{SPEC_NAME}: audio track {speaker!r} has no audio stream: {path.name}"
            )
        raw_stream = item.get("stream")
        stream_index: int | None
        if raw_stream is None:
            stream_index = None
        elif isinstance(raw_stream, bool) or not isinstance(raw_stream, int):
            raise BundleError(f"{SPEC_NAME}: audio track {speaker!r} stream must be an integer")
        else:
            stream_index = raw_stream
            indexes = {stream.index for stream in result.audio_streams}
            if stream_index not in indexes:
                raise BundleError(
                    f"{SPEC_NAME}: audio track {speaker!r} stream {stream_index} "
                    f"is not one of {sorted(indexes)} in {path.name}"
                )
        sources.append(
            _source(
                SourceKind.MIC,
                _key(speaker),
                path,
                root,
                result,
                stream_index=stream_index,
            )
        )
    return sources


def _kind(data: dict[str, object], angles: list[BundleSource]) -> str:
    raw = str(data.get("kind", "") or "").strip().lower()
    if raw not in _KINDS:
        raise BundleError(
            f"{SPEC_NAME}: kind must be program, multicam, bundle or auto, got {raw!r}"
        )
    if raw in ("", "auto", _BUNDLE):
        return _MULTICAM if len(angles) > 1 else _PROGRAM
    if raw == _MULTICAM and len(angles) < 2:
        raise BundleError(f"{SPEC_NAME}: kind = 'multicam' needs at least two angles")
    return raw


# --------------------------------------------------------------------------- helpers


def _program_position(probes: list[tuple[Path, ProbeResult]]) -> int:
    """Which probed video is the program angle.

    A stream flagged ``default`` wins; otherwise the lowest selected video
    stream index does. Filename order is deliberately irrelevant.
    """

    for position, (_path, result) in enumerate(probes):
        video = result.video
        if video is not None and "default" in video.disposition:
            return position
    chosen = 0
    lowest: int | None = None
    for position, (_path, result) in enumerate(probes):
        video = result.video
        if video is None:
            continue
        if lowest is None or video.index < lowest:
            lowest = video.index
            chosen = position
    return chosen


def _program_audio_indices(result: ProbeResult, video_index: int | None) -> set[int]:
    """Audio streams that belong to the program, never to a microphone."""

    if result.programs:
        program = next(
            (
                item
                for item in result.programs
                if video_index is not None and video_index in item.video_stream_indices
            ),
            result.programs[0],
        )
        return set(program.audio_stream_indices)
    for stream in result.audio_streams:
        if "default" in stream.disposition:
            return {stream.index}
    if result.audio is not None:
        return {result.audio.index}
    return set()


def _program_audio_stream(result: ProbeResult, video_index: int | None) -> AudioInfo | None:
    indices = _program_audio_indices(result, video_index)
    for stream in result.audio_streams:
        if stream.index in indices:
            return stream
    return result.audio


def _mic_key(stream: AudioInfo) -> str:
    """A speaker key from a meaningful title, else the stream index."""

    title = _stream_title(stream)
    if title and not _is_generic_title(title):
        return slugify(title, fallback=f"audio{stream.index}")
    return f"audio{stream.index}"


def _mix_key(stream: AudioInfo) -> str:
    """A key for the detected mix: its title, or ``mix<index>``."""

    title = _stream_title(stream)
    if title and not _is_generic_title(title):
        return slugify(title, fallback=f"mix{stream.index}")
    return f"mix{stream.index}"


def _stream_title(stream: AudioInfo) -> str:
    return " ".join((stream.title or "").split())


def _is_generic_title(title: str) -> bool:
    return bool(_TRACK_TITLE.match(title) or _GENERIC_TITLE.match(title))


def _file_sha256(path: Path, known_sha256: Mapping[Path, str] | None) -> str:
    """SHA-256 of ``path``, reusing a digest computed while writing it.

    Upload staging hashes each file during its copy pass; discovery reuses
    those digests for content dedupe instead of re-reading every file.
    Callers only supply digests for bytes they just wrote themselves.
    """

    if known_sha256:
        digest = known_sha256.get(path) or known_sha256.get(path.resolve())
        if digest is not None:
            return digest
    return sha256_file(path)


def _dedupe_probes(
    entries: list[tuple[Path, ProbeResult]],
    *,
    root: Path,
    warnings: list[str],
    known_sha256: Mapping[Path, str] | None = None,
) -> list[tuple[Path, ProbeResult]]:
    """Keep one probe per file content, across files only.

    Two byte-identical angle or microphone files are the same source; the
    warning names both so the drop is visible. Different streams of one
    container are never compared here.
    """

    seen: dict[tuple[int, str], Path] = {}
    kept: list[tuple[Path, ProbeResult]] = []
    for path, result in entries:
        fingerprint = (result.size_bytes, _file_sha256(path, known_sha256))
        first = seen.get(fingerprint)
        if first is not None:
            warnings.append(
                f"duplicate content ignored: {_display(root, path)} matches {_display(root, first)}"
            )
            continue
        seen[fingerprint] = path
        kept.append((path, result))
    return kept


def _dedupe_sources(
    sources: list[BundleSource],
    *,
    root: Path,
    warnings: list[str],
    known_sha256: Mapping[Path, str] | None = None,
) -> list[BundleSource]:
    """Defensive file dedupe for a single-file bundle.

    Embedded streams are distinct sources of one container and are skipped.
    Equal content under two *different* paths collapses; the angle and the mix
    of one file stay because they differ by kind.
    """

    digests: dict[Path, str] = {}
    seen: dict[tuple[str, int, str], BundleSource] = {}
    kept: list[BundleSource] = []
    file_paths = {source.path for source in sources if source.stream_index is None}
    if len(file_paths) <= 1:
        # One file cannot duplicate itself; skip hashing the whole container.
        return list(sources)
    for source in sources:
        if source.stream_index is not None:
            kept.append(source)
            continue
        digest = digests.get(source.path)
        if digest is None:
            digest = _file_sha256(source.path, known_sha256)
            digests[source.path] = digest
        fingerprint = (source.kind, source.path.stat().st_size, digest)
        first = seen.get(fingerprint)
        if first is not None and first.path != source.path:
            warnings.append(
                f"duplicate content ignored: {_display(root, source.path)} "
                f"matches {_display(root, first.path)}"
            )
            continue
        seen.setdefault(fingerprint, source)
        kept.append(source)
    return kept


def _display(root: Path, path: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.name


def _source(
    kind: SourceKind,
    key: str,
    path: Path,
    root: Path,
    result: ProbeResult,
    *,
    role: str = "",
    stream_index: int | None = None,
) -> BundleSource:
    # Only an angle carries picture metadata. A microphone source may point at
    # the same container as an angle, but it is an audio stream.
    video = result.video if kind == SourceKind.ANGLE else None
    audio = result.audio
    try:
        relative = path.relative_to(root).as_posix()
    except ValueError:
        relative = path.name
    return BundleSource(
        kind=kind,
        key=key,
        path=path,
        relative_path=relative,
        role=role,
        width=video.width if video else 0,
        height=video.height if video else 0,
        fps=video.fps if video else 0.0,
        sample_rate=audio.sample_rate if audio else 0,
        channels=audio.channels if audio else 0,
        duration_s=result.duration_s,
        stream_index=stream_index,
    )


def _inside(root: Path, value: object, label: str) -> Path:
    if not value or not isinstance(value, str):
        raise BundleError(f"{SPEC_NAME}: {label} needs a path")
    candidate = Path(value)
    if candidate.is_absolute():
        raise BundlePathError(f"{SPEC_NAME}: {label} points outside the bundle: {value}")
    path = (root / candidate).resolve()
    if not path.is_relative_to(root.resolve()):
        raise BundlePathError(f"{SPEC_NAME}: {label} points outside the bundle: {value}")
    if not path.is_file():
        raise BundleError(f"{SPEC_NAME}: {label} file is missing: {value}")
    return path


def _list(data: dict[str, object], name: str) -> list[dict[str, object]]:
    value = data.get(name, [])
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise BundleError(f"{SPEC_NAME}: [[{name}]] must be a list of tables")
    return cast(list[dict[str, object]], value)


def _files(directory: Path, suffixes: frozenset[str]) -> list[Path]:
    root = directory.resolve()
    entries: list[Path] = []
    for item in directory.iterdir():
        if not item.is_file() or item.suffix.lower() not in suffixes:
            continue
        if item.name.startswith("."):
            continue
        resolved = item.resolve()
        if not resolved.is_relative_to(root):
            raise BundlePathError(f"{item} points outside the bundle")
        entries.append(resolved)
    return sorted(entries, key=lambda entry: entry.name.lower())


def _files_in(root: Path, names: tuple[str, ...], suffixes: frozenset[str]) -> list[Path]:
    found: list[Path] = []
    for name in names:
        directory = root / name
        if directory.is_dir():
            found.extend(_files(directory, suffixes))
    return found


def _audio_files(root: Path) -> list[Path]:
    """Separated microphones, whether beside the angles or in their own folder."""

    nested = _files_in(root, AUDIO_DIRS, AUDIO_SUFFIXES)
    if nested:
        return nested
    return _files(root, AUDIO_SUFFIXES)


def _key(stem: str) -> str:
    """A stable, path-safe name for an angle or microphone from its filename."""

    text = re.sub(r"[^\w.-]+", "-", stem.strip().lower(), flags=re.UNICODE).strip("-._")
    return text or "source"


def _unique_key(base: str, used: set[str]) -> str:
    key = base
    index = 2
    while key in used:
        key = f"{base}-{index}"
        index += 1
    used.add(key)
    return key


__all__ = [
    "AUDIO_SUFFIXES",
    "Bundle",
    "BundleError",
    "BundlePathError",
    "BundleSource",
    "KIND_ANGLE",
    "KIND_MIC",
    "KIND_MIXED",
    "ROLE_ANGLE",
    "ROLE_PROGRAM",
    "SPEC_NAME",
    "VIDEO_SUFFIXES",
    "discover",
    "discover_async",
]
