"""Which source is the program angle and which one supplies the audio.

The rough-cut build and the ``transcribe`` job must make the same choice, or
the captions would describe a different mix from the one the cut plays. Both
call these helpers rather than keeping a private copy of the rule.

The helpers only read ``id``, ``kind``, ``key`` and ``role``, so they accept an
ORM row or a plain copy of one made before a read transaction ends. Kind
comparisons are by value against :class:`SourceKind` (a ``StrEnum``), so a
plain string row still matches the enum member.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol
from uuid import UUID

from app.core.enums import SourceKind
from app.core.exceptions import InvalidOperationError


class ProgramSource(Protocol):
    """The source fields the selection reads."""

    @property
    def id(self) -> UUID: ...

    # Deliberately str: ORM rows and pre-transaction copies can still be
    # plain strings. Comparisons are by value against SourceKind (a StrEnum
    # equals its string), never by identity.
    @property
    def kind(self) -> str: ...

    @property
    def key(self) -> str: ...

    @property
    def role(self) -> str: ...


def select_angles[T: ProgramSource](sources: Sequence[T]) -> list[T]:
    """Every angle by ``key`` then ``id``: an order that does not depend on the rows."""

    return sorted(
        (source for source in sources if source.kind == SourceKind.ANGLE),
        key=lambda source: (source.key, str(source.id)),
    )


def select_program[T: ProgramSource](sources: Sequence[T]) -> T:
    """The angle tagged ``program``, else the first angle by ``key``."""

    angles = select_angles(sources)
    if not angles:
        raise InvalidOperationError("the episode has no angle source to cut")
    return next((source for source in angles if source.role == "program"), angles[0])


def select_microphones[T: ProgramSource](sources: Sequence[T]) -> list[T]:
    """Every microphone file by ``key`` then ``id``."""

    return sorted(
        (source for source in sources if source.kind == SourceKind.MIC),
        key=lambda source: (source.key, str(source.id)),
    )


def select_mixes[T: ProgramSource](sources: Sequence[T]) -> list[T]:
    """Every program-mix source by ``key`` then ``id``."""

    return sorted(
        (source for source in sources if source.kind == SourceKind.MIXED),
        key=lambda source: (source.key, str(source.id)),
    )


def select_audio_source[T: ProgramSource](
    *,
    program: T,
    microphones: Sequence[T],
    mixes: Sequence[T] = (),
    probe_audio: bool,
) -> T | None:
    """The source whose audio a cut or a transcription uses.

    An explicit program-mix source wins (a detected or synthesized mix); next
    the program angle when that file has an audio stream (``probe_audio``);
    otherwise the first microphone. ``None`` means the episode has no audio.
    """

    if mixes:
        return mixes[0]
    return program if probe_audio else (microphones[0] if microphones else None)


__all__ = [
    "ProgramSource",
    "select_angles",
    "select_audio_source",
    "select_microphones",
    "select_mixes",
    "select_program",
]
