"""The deterministic v1 multicam rough-cut plan: speaker turns -> angle cuts.

The plan is pure data: it knows nothing about the database, the filesystem or
FilmCraft. A turn is cut to the angle of its matched person's seat, or to the
program angle when the turn is unassigned or the person has no seat on an
angle. Consecutive turns on the same angle merge into one cut (zero or negative
gaps merge too), the output timeline is contiguous from zero, and turns outside
the source or shorter than one frame are counted as skipped instead of being
invented.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from uuid import UUID

from app.edit import inputs
from app.edit.ticks import seconds_to_ticks, ticks_per_frame, ticks_to_seconds


@dataclass(frozen=True, slots=True)
class TurnSpan:
    """One diarized speaker interval, as the planner sees it."""

    cluster: str
    start_s: float
    end_s: float


@dataclass(frozen=True, slots=True)
class AngleChoice:
    """The angle a turn is cut to, and the seat that chose it (when there is one)."""

    key: str
    person_id: UUID | None = None
    camera_key: str | None = None

    @property
    def from_seat(self) -> bool:
        return self.camera_key is not None


@dataclass(frozen=True, slots=True)
class Cut:
    """One contiguous piece of the output timeline, cut from one angle.

    ``start_s``/``end_s`` are the source interval (seconds on the original
    recording); ``start``/``duration`` are FilmCraft ticks on the output
    timeline, which is contiguous from zero.
    """

    index: int
    choice: AngleChoice
    start_s: float
    end_s: float
    start: int
    duration: int

    @property
    def angle(self) -> str:
        return self.choice.key

    @property
    def end(self) -> int:
        return self.start + self.duration

    @property
    def start_seconds(self) -> float:
        return ticks_to_seconds(self.start)

    @property
    def duration_seconds(self) -> float:
        return ticks_to_seconds(self.duration)

    def record(self) -> dict[str, object]:
        """A plain, JSON-ready description that feeds the plan hash."""

        return {
            "angle": self.angle,
            "person_id": (None if self.choice.person_id is None else str(self.choice.person_id)),
            "camera_key": self.choice.camera_key,
            "start_s": self.start_s,
            "end_s": self.end_s,
            "start": self.start,
            "duration": self.duration,
        }


@dataclass(frozen=True, slots=True)
class FrameTarget:
    """Where one cut's subject sits in the angle frame (fractions of w/h).

    Produced by :func:`cut_framing` from a seat's centre; the builder turns it
    into a bounded Motion position/scale.
    """

    cx: float
    cy: float


@dataclass(frozen=True, slots=True)
class RoughCutPlan:
    """The angle cuts and the timing of one episode's rough cut."""

    fps: float
    program_angle: str
    cuts: tuple[Cut, ...]
    skipped: int
    turns_hash: str

    @property
    def cut_count(self) -> int:
        return len(self.cuts)

    @property
    def duration(self) -> int:
        """The output length in ticks (zero for an empty plan)."""

        return self.cuts[-1].end if self.cuts else 0

    @property
    def angles(self) -> tuple[str, ...]:
        """Every angle the cuts use, sorted, so the import order is deterministic."""

        return tuple(sorted({cut.angle for cut in self.cuts}))

    def record(self) -> dict[str, object]:
        return {
            "fps": self.fps,
            "program_angle": self.program_angle,
            "turns_hash": self.turns_hash,
            "skipped": self.skipped,
            "cuts": [cut.record() for cut in self.cuts],
        }

    def digest(self) -> str:
        """A stable hash of everything in the plan."""

        return inputs.digest(self.record())


def turns_digest(turns: Iterable[TurnSpan]) -> str:
    """A stable hash of the turns a plan was built from."""

    return inputs.digest(
        [{"cluster": turn.cluster, "start_s": turn.start_s, "end_s": turn.end_s} for turn in turns]
    )


def choose_angle(
    cluster: str,
    *,
    matches: Mapping[str, UUID],
    seats: Mapping[UUID, Iterable[str]],
    angles: Iterable[str],
    program: str,
) -> AngleChoice:
    """The v1 multicam rule: the seat's angle, else the program angle.

    Only a confirmed cluster->person match counts (the caller filters). A
    person may hold several seats; the sorted camera keys make the first
    matching angle deterministic.
    """

    known = set(angles)
    person = matches.get(cluster)
    if person is not None:
        for camera in sorted(set(seats.get(person, ()))):
            if camera in known:
                return AngleChoice(key=camera, person_id=person, camera_key=camera)
    return AngleChoice(key=program)


def cut_framing(
    plan: RoughCutPlan,
    centers: Mapping[tuple[UUID, str], tuple[float, float]],
) -> dict[int, FrameTarget]:
    """Cut index -> reframe target, for cuts whose seat centre is usable.

    ``centers`` maps ``(person_id, camera_key)`` to the seat's ``(cx, cy)`` as
    fractions of the frame. A missing or non-finite centre is not a target: the
    builder fits that clip instead. A finite centre is clamped into the frame,
    so a slightly noisy seat estimate can never push the picture away.
    """

    targets: dict[int, FrameTarget] = {}
    for cut in plan.cuts:
        person = cut.choice.person_id
        camera = cut.choice.camera_key
        if person is None or camera is None:
            continue
        center = centers.get((person, camera))
        if center is None:
            continue
        cx, cy = center
        if not (math.isfinite(cx) and math.isfinite(cy)):
            continue
        targets[cut.index] = FrameTarget(
            cx=min(1.0, max(0.0, cx)),
            cy=min(1.0, max(0.0, cy)),
        )
    return targets


def build_plan(
    *,
    turns: Sequence[TurnSpan],
    matches: Mapping[str, UUID],
    seats: Mapping[UUID, Sequence[str]],
    angles: Sequence[str],
    program: str,
    duration_s: float,
    fps: float,
) -> RoughCutPlan:
    """Turn one episode's speaker turns into a contiguous angle-cut plan.

    Turns are ordered by ``(start_s, end_s, cluster)``. A turn is clamped to
    ``[0, duration_s]``; one that ends up empty or shorter than a frame is
    skipped and counted. Consecutive turns that choose the same angle merge
    when they are contiguous or overlap (gap <= 0); a positive gap starts a new
    cut, so no silence is pulled into a cut by accident.
    """

    frame_ticks = ticks_per_frame(fps)
    ordered = sorted(turns, key=lambda turn: (turn.start_s, turn.end_s, turn.cluster))
    cuts: list[Cut] = []
    skipped = 0
    position = 0
    for turn in ordered:
        start = max(0.0, turn.start_s)
        end = min(turn.end_s, duration_s)
        if end <= start or seconds_to_ticks(end - start) < frame_ticks:
            skipped += 1
            continue
        choice = choose_angle(
            turn.cluster,
            matches=matches,
            seats=seats,
            angles=angles,
            program=program,
        )
        if cuts and cuts[-1].angle == choice.key and start <= cuts[-1].end_s:
            last = cuts[-1]
            merged_end = max(last.end_s, end)
            duration = seconds_to_ticks(merged_end - last.start_s)
            cuts[-1] = replace(last, end_s=merged_end, duration=duration)
            position = cuts[-1].start + duration
            continue
        duration = seconds_to_ticks(end - start)
        cuts.append(
            Cut(
                index=len(cuts),
                choice=choice,
                start_s=start,
                end_s=end,
                start=position,
                duration=duration,
            )
        )
        position += duration
    return RoughCutPlan(
        fps=fps,
        program_angle=program,
        cuts=tuple(cuts),
        skipped=skipped,
        turns_hash=turns_digest(ordered),
    )


__all__ = [
    "AngleChoice",
    "Cut",
    "FrameTarget",
    "RoughCutPlan",
    "TurnSpan",
    "build_plan",
    "choose_angle",
    "cut_framing",
    "turns_digest",
]
