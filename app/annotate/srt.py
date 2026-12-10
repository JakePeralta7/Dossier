"""SRT caption writer, cue builder and parser.

:func:`build_cues` turns timestamped transcript segments into display cues:

* text is cleaned: whitespace is collapsed and control, formatting and SRT
  markup characters are removed. Hebrew, its punctuation and niqqud are kept.
* a segment longer than the character cap is split at sentence punctuation,
  then clause punctuation, then a space, so no cue is longer than the cap.
* each piece gets a share of its segment's time proportional to its length.
* a cue stays on screen for at least ``characters / cps`` seconds. It may run
  past its own speech into the following silence, but never delays the next
  cue by more than :data:`MAX_LAG_S`, so a fast passage cannot drift away.

The cues are therefore in order, never overlap and never share a timestamp.
:func:`parse_srt` reads a file back without loss, which the tests use to prove
the writer's contract.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

MAX_LAG_S = 2.0
"""How far a cue may push the next one past its own speech time."""

_MIN_CUE_S = 0.001
_WHITESPACE = re.compile(r"\s+")
# Control characters (whitespace is already a space), format characters such
# as zero-width marks, bidi controls and the soft hyphen.
_INVISIBLE = re.compile(
    r"[\x00-\x1f\x7f-\x9f\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2064"
    r"\u2066-\u2069\ufeff]"
)
# ``<i>``, ``{\\an8}`` and friends are markup to an SRT renderer, never speech.
_MARKUP = re.compile(r"<[^<>]*>|\{[^{}]*\}")
# Angle and brace characters left without a matching tag.
_STRAY = re.compile(r"[<>{}]")
# Sentence enders (Western, Hebrew sof pasuq U+05C3, Armenian U+0589, Arabic,
# CJK) and clause enders. The Hebrew maqaf (U+05BE) joins words and is
# deliberately not a break.
_SENTENCE_END = ".!?…։۔。\u05c3"
_CLAUSE_END = ",;:،؛"
_CLOSERS = "\"'”’»״׳)〕』"
_TIMING = re.compile(
    r"(?P<start>\d{1,3}:\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*"
    r"(?P<end>\d{1,3}:\d{2}:\d{2}[,.]\d{1,3})"
)


class TimedText(Protocol):
    """A time range and its text: a transcript segment or a cue."""

    @property
    def start_s(self) -> float: ...

    @property
    def end_s(self) -> float: ...

    @property
    def text(self) -> str: ...


@dataclass(frozen=True, slots=True)
class Cue:
    """One caption: a time range on the millisecond grid and a single line."""

    start_s: float
    end_s: float
    text: str


class SrtParseError(ValueError):
    """A block is not a valid SRT cue."""


def clean_text(text: str) -> str:
    """Collapse whitespace and drop characters an SRT file must not carry."""

    # Whitespace first, so a newline becomes a space before invisible-character
    # removal would delete it and join two words.
    plain = _WHITESPACE.sub(" ", _MARKUP.sub("", str(text)))
    plain = _STRAY.sub("", _INVISIBLE.sub("", plain))
    return _WHITESPACE.sub(" ", plain).strip()


def split_text(text: str, *, max_chars: int) -> list[str]:
    """Split ``text`` into pieces of at most ``max_chars`` characters.

    The cut prefers the end of a sentence, then a clause, then a space, and
    takes the rightmost such boundary so the first piece is as full as
    possible. A boundary in the left half of the cap is only used when nothing
    further right exists, so a two-word sentence does not become its own cue.
    A single word longer than the cap is cut hard.
    """

    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    candidates = [
        (index, level)
        for index, level in _boundaries(text[: max_chars + 1])
        if index > 0
    ]
    roomy = [item for item in candidates if item[0] >= max_chars // 2]
    chosen = min(roomy or candidates, key=lambda item: (item[1], -item[0]), default=None)
    if chosen is None:
        return [text[:max_chars], *split_text(text[max_chars:], max_chars=max_chars)]
    cut = chosen[0]
    return [text[:cut].rstrip(), *split_text(text[cut:], max_chars=max_chars)]


def _boundaries(window: str) -> list[tuple[int, int]]:
    """Where a chunk may end: ``(index, level)`` per run of whitespace.

    ``index`` is the position of the whitespace and ``level`` is 0 after a
    sentence ender, 1 after a clause ender and 2 after any other word.
    """

    found: list[tuple[int, int]] = []
    for match in _WHITESPACE.finditer(window):
        before = window[: match.start()].rstrip(_CLOSERS)
        level = 2
        if before and before[-1] in _SENTENCE_END:
            level = 0
        elif before and before[-1] in _CLAUSE_END:
            level = 1
        found.append((match.start(), level))
    return found


def build_cues(
    segments: Iterable[TimedText],
    *,
    max_chars: int,
    cps: float,
    duration_s: float | None = None,
) -> list[Cue]:
    """Turn transcript segments into cues for one file.

    Segments are used in time order whatever order the backend produced them
    in; an empty or blank segment yields no cue. ``duration_s`` bounds the last
    cue when the audio length is known.
    """

    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    if cps <= 0:
        raise ValueError("cps must be positive")
    ordered = sorted(
        ((max(0.0, item.start_s), item.end_s, clean_text(item.text)) for item in segments),
        key=lambda item: (item[0], item[1]),
    )
    cues: list[Cue] = []
    for start_s, end_s, text in ordered:
        if not text:
            continue
        chunks = _balance(split_text(text, max_chars=max_chars), max_chars=max_chars)
        total = sum(len(chunk) for chunk in chunks)
        span = max(0.0, end_s - start_s)
        cursor = start_s
        for chunk in chunks:
            share = span * len(chunk) / total
            cues.append(Cue(start_s=cursor, end_s=cursor + share, text=chunk))
            cursor += share
    return _retime(cues, cps=cps, duration_s=duration_s)


def _balance(chunks: list[str], *, max_chars: int) -> list[str]:
    """Move trailing words to a stub after them so no cue is a lone word."""

    for index in range(len(chunks) - 2, -1, -1):
        while " " in chunks[index] and len(chunks[index + 1]) < max_chars // 3:
            head, _, word = chunks[index].rpartition(" ")
            if len(word) + 1 + len(chunks[index + 1]) > max_chars // 2:
                break
            chunks[index] = head
            chunks[index + 1] = f"{word} {chunks[index + 1]}"
    return chunks


def _retime(cues: Sequence[Cue], *, cps: float, duration_s: float | None) -> list[Cue]:
    """Apply the reading-speed rule and put every cue on the millisecond grid."""

    retimed: list[Cue] = []
    for index, cue in enumerate(cues):
        start = max(cue.start_s, retimed[-1].end_s if retimed else 0.0)
        end = max(cue.end_s, start + len(cue.text) / cps)
        if index + 1 < len(cues):
            end = min(end, cues[index + 1].start_s + MAX_LAG_S)
        elif duration_s is not None and duration_s > 0:
            # Clamp whenever the audio length is known, but never below the
            # minimum cue length (a segment timestamp may overshoot it).
            end = max(start + _MIN_CUE_S, min(end, duration_s))
        start = _on_grid(start, up=False)
        end = max(_on_grid(end, up=True), start + _MIN_CUE_S)
        retimed.append(Cue(start_s=start, end_s=end, text=cue.text))
    return retimed


def _on_grid(seconds: float, *, up: bool) -> float:
    """Round to whole milliseconds; ``up`` never rounds a duration away."""

    scaled = round(seconds * 1000, 6)
    millis = math.ceil(scaled) if up else round(scaled)
    return max(0, millis) / 1000


def format_timestamp(seconds: float) -> str:
    """``HH:MM:SS,mmm``, the SRT timing form."""

    millis = max(0, round(seconds * 1000))
    whole, millis = divmod(millis, 1000)
    minutes, seconds_part = divmod(whole, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds_part:02d},{millis:03d}"


def format_srt(cues: Iterable[Cue]) -> str:
    """Render cues as an SRT file; no cue gives an empty string."""

    blocks = [
        f"{number}\n{format_timestamp(cue.start_s)} --> {format_timestamp(cue.end_s)}\n"
        f"{cue.text}\n"
        for number, cue in enumerate(cues, start=1)
    ]
    return "\n".join(blocks)


def parse_timestamp(value: str) -> float:
    """Read ``HH:MM:SS,mmm`` (a dot is accepted for the decimal separator)."""

    hours, minutes, seconds = value.replace(",", ".").split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def parse_srt(text: str) -> list[Cue]:
    """Read an SRT file back into cues.

    Blocks are separated by a blank line. A numeric first line is the cue
    number and is ignored; the line holding ``-->`` is the timing line and
    everything after it is the cue text. A block without a timing line is an
    error unless it is only a stray number.
    """

    cues: list[Cue] = []
    for block in re.split(r"\r?\n\s*\r?\n", text.lstrip("\ufeff")):
        lines = [line for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        timing_index = next(
            (index for index, line in enumerate(lines) if "-->" in line), None
        )
        if timing_index is None:
            if len(lines) == 1 and lines[0].strip().isdigit():
                continue
            raise SrtParseError("a caption block has no timing line")
        match = _TIMING.search(lines[timing_index])
        if match is None:
            raise SrtParseError(f"invalid timing line: {lines[timing_index].strip()}")
        cues.append(
            Cue(
                start_s=parse_timestamp(match.group("start")),
                end_s=parse_timestamp(match.group("end")),
                text="\n".join(lines[timing_index + 1 :]),
            )
        )
    return cues


__all__ = [
    "MAX_LAG_S",
    "Cue",
    "SrtParseError",
    "TimedText",
    "build_cues",
    "clean_text",
    "format_srt",
    "format_timestamp",
    "parse_srt",
    "parse_timestamp",
    "split_text",
]
