"""Ticks, FilmCraft command lines and the v1 multicam rough-cut plan."""

from __future__ import annotations

import json
from fractions import Fraction
from uuid import UUID

import pytest

from app.edit.commands import Command, Pass, command_hash, script
from app.edit.plan import (
    AngleChoice,
    FrameTarget,
    RoughCutPlan,
    TurnSpan,
    build_plan,
    choose_angle,
    cut_framing,
)
from app.edit.ticks import (
    TICKS_PER_MS,
    TICKS_PER_SECOND,
    FrameRateError,
    ceil_frame,
    floor_frame,
    frame_of,
    ms_to_ticks,
    rate_fraction,
    seconds_to_ticks,
    srt_clock,
    ticks_per_frame,
    ticks_to_ms,
    ticks_to_seconds,
)

PERSON_A = UUID("01a251e0-0000-7000-8000-000000000001")
PERSON_B = UUID("01a251e0-0000-7000-8000-000000000002")


# --------------------------------------------------------------- ticks


def test_tick_constants_are_the_filmcraft_timebase() -> None:
    assert TICKS_PER_SECOND == 254_016_000_000
    assert TICKS_PER_MS == 254_016_000


@pytest.mark.parametrize(
    ("fps", "expected"),
    [
        (24, 10_584_000_000),
        (25, 10_160_640_000),
        (30, 8_467_200_000),
        (50, 5_080_320_000),
        (29.97, 8_475_667_200),
        (23.976, 10_594_584_000),
    ],
)
def test_ticks_per_frame_divides_the_timebase(fps: float, expected: int) -> None:
    assert ticks_per_frame(fps) == expected


def test_ntsc_rates_snap_to_their_rational() -> None:
    assert rate_fraction(29.97) == Fraction(30_000, 1001)
    assert rate_fraction(23.976) == Fraction(24_000, 1001)
    assert rate_fraction(59.94) == Fraction(60_000, 1001)
    assert rate_fraction(25) == Fraction(25)


def test_seconds_ticks_and_ms_round_trip() -> None:
    assert seconds_to_ticks(1.5) == 381_024_000_000
    assert ticks_to_seconds(381_024_000_000) == 1.5
    assert ticks_to_seconds(0) == 0.0
    assert ms_to_ticks(40) == 10_160_640_000
    assert ticks_to_ms(10_160_640_000) == 40


def test_frame_helpers_round_on_the_frame_grid() -> None:
    tpf = ticks_per_frame(25)
    ticks = tpf * 3 + tpf // 2
    assert floor_frame(ticks, tpf) == tpf * 3
    assert ceil_frame(ticks, tpf) == tpf * 4
    assert frame_of(ticks, tpf) == 3
    # A negative time floors away from zero and ceils toward it.
    assert floor_frame(-1, tpf) == -tpf
    assert ceil_frame(-1, tpf) == 0
    assert floor_frame(tpf * 2, tpf) == ceil_frame(tpf * 2, tpf) == tpf * 2


def test_srt_clock_uses_the_tick_grid() -> None:
    assert srt_clock(0) == "00:00:00,000"
    assert srt_clock(seconds_to_ticks(3661.5)) == "01:01:01,500"
    assert srt_clock(-5) == "00:00:00,000"


def test_an_impossible_rate_is_rejected() -> None:
    for fps in (0, -25):
        with pytest.raises(FrameRateError):
            ticks_per_frame(fps)
    # 11 does not divide the tick timebase into whole frames.
    with pytest.raises(FrameRateError):
        ticks_per_frame(11)


# --------------------------------------------------------------- commands


def test_command_serializes_one_utf8_jsonl_line() -> None:
    line = Command(id="file.newProject", params={"name": "פרק 1"}).line()

    assert line.endswith("\n")
    assert line.count("\n") == 1
    assert json.loads(line) == {
        "id": "file.newProject",
        "params": {"name": "פרק 1"},
    }
    # ensure_ascii=False keeps the text readable in the script itself.
    assert "פרק 1" in line


def test_command_escapes_quotes_and_backslashes() -> None:
    command = Command(id="file.saveAs", params={"path": 'C:\\media\\"take 1".fcproj'})

    assert json.loads(command.line())["params"]["path"] == ('C:\\media\\"take 1".fcproj')


def test_command_defaults_to_empty_params() -> None:
    assert Command(id="file.open").body() == {"id": "file.open", "params": {}}


def test_script_concatenates_passes_in_order() -> None:
    first = Pass(
        name="import",
        commands=(Command("one"), Command("two", {"x": 1})),
        input_digest="d1",
    )
    second = Pass(name="assemble", commands=(Command("three"),))

    lines = script((first, second)).splitlines()

    assert [json.loads(line)["id"] for line in lines] == ["one", "two", "three"]


def test_command_hash_is_stable_and_content_sensitive() -> None:
    original = Pass(
        name="import",
        commands=(Command("file.import", {"paths": ["a.mp4"]}),),
        input_digest="abc",
    )
    same = Pass(
        name="import",
        commands=(Command("file.import", {"paths": ["a.mp4"]}),),
        input_digest="abc",
    )

    assert command_hash((original,)) == command_hash((same,))
    assert command_hash((original,)) == command_hash((original,))

    other_input = Pass(name="import", commands=original.commands, input_digest="def")
    other_command = Pass(
        name="import",
        commands=(Command("file.import", {"paths": ["b.mp4"]}),),
        input_digest="abc",
    )
    other_name = Pass(name="assemble", commands=original.commands, input_digest="abc")
    for changed in (other_input, other_command, other_name):
        assert command_hash((original,)) != command_hash((changed,))


def test_command_hash_is_key_order_independent() -> None:
    one = Pass(
        name="import",
        commands=(Command("file.import", {"paths": ["a.mp4"], "bin": 1}),),
    )
    two = Pass(
        name="import",
        commands=(Command("file.import", {"bin": 1, "paths": ["a.mp4"]}),),
    )

    assert command_hash((one,)) == command_hash((two,))


# --------------------------------------------------------------- plan


def test_seat_angle_wins_over_the_program() -> None:
    choice = choose_angle(
        "S0",
        matches={"S0": PERSON_A},
        seats={PERSON_A: ["cam-2"]},
        angles=["cam-1", "cam-2"],
        program="cam-1",
    )

    assert choice == AngleChoice(key="cam-2", person_id=PERSON_A, camera_key="cam-2")
    assert choice.from_seat


def test_unassigned_turn_falls_back_to_the_program() -> None:
    choice = choose_angle("S0", matches={}, seats={}, angles=["cam-1"], program="cam-1")

    assert choice == AngleChoice(key="cam-1")
    assert not choice.from_seat


def test_matched_turn_without_a_seat_falls_back_to_the_program() -> None:
    choice = choose_angle(
        "S0",
        matches={"S0": PERSON_A},
        seats={},
        angles=["cam-1"],
        program="cam-1",
    )

    assert choice == AngleChoice(key="cam-1")
    assert choice.person_id is None


def test_a_seat_camera_that_is_not_an_angle_falls_back_to_the_program() -> None:
    choice = choose_angle(
        "S0",
        matches={"S0": PERSON_A},
        seats={PERSON_A: ["wide"]},
        angles=["cam-1"],
        program="cam-1",
    )

    assert choice.key == "cam-1"
    assert not choice.from_seat


def test_multiple_seats_choose_the_first_angle_by_key() -> None:
    choice = choose_angle(
        "S0",
        matches={"S0": PERSON_A},
        seats={PERSON_A: ["cam-3", "cam-1", "cam-2"]},
        angles=["cam-1", "cam-2", "cam-3"],
        program="cam-1",
    )

    assert choice.key == "cam-1"


def _plan(
    turns: list[TurnSpan],
    *,
    seats: dict[UUID, list[str]] | None = None,
    fps: float = 25.0,
    duration: float = 10.0,
) -> RoughCutPlan:
    return build_plan(
        turns=turns,
        matches={"S0": PERSON_A, "S1": PERSON_B},
        seats=seats or {PERSON_A: ["cam-1"], PERSON_B: ["cam-2"]},
        angles=["cam-1", "cam-2", "program"],
        program="program",
        duration_s=duration,
        fps=fps,
    )


def test_adjacent_turns_on_one_angle_merge_into_one_cut() -> None:
    plan = _plan([TurnSpan("S0", 0.0, 1.0), TurnSpan("S0", 1.0, 2.0)])

    assert plan.cut_count == 1
    cut = plan.cuts[0]
    assert (cut.angle, cut.start_s, cut.end_s) == ("cam-1", 0.0, 2.0)
    assert cut.start == 0
    assert cut.duration == seconds_to_ticks(2.0)


def test_overlapping_turns_merge_without_double_counting() -> None:
    plan = _plan([TurnSpan("S0", 0.0, 1.5), TurnSpan("S0", 1.0, 2.0)])

    assert plan.cut_count == 1
    assert plan.cuts[0].end_s == 2.0
    assert plan.cuts[0].duration == seconds_to_ticks(2.0)


def test_a_positive_gap_starts_a_new_cut() -> None:
    plan = _plan([TurnSpan("S0", 0.0, 1.0), TurnSpan("S0", 2.0, 3.0)])

    assert plan.cut_count == 2
    assert [cut.start_s for cut in plan.cuts] == [0.0, 2.0]
    assert plan.cuts[1].start == seconds_to_ticks(1.0)


def test_an_angle_change_splits_the_cut() -> None:
    plan = _plan([TurnSpan("S0", 0.0, 1.0), TurnSpan("S1", 1.0, 2.0)])

    assert [cut.angle for cut in plan.cuts] == ["cam-1", "cam-2"]


def test_output_times_are_contiguous_from_zero() -> None:
    plan = _plan(
        [
            TurnSpan("S0", 0.0, 1.0),
            TurnSpan("S1", 1.0, 2.5),
            TurnSpan("S0", 4.0, 5.0),
        ]
    )

    assert plan.cuts[0].start == 0
    for previous, current in zip(plan.cuts, plan.cuts[1:], strict=False):
        assert current.start == previous.end
        assert current.index == previous.index + 1
    assert plan.duration == sum(cut.duration for cut in plan.cuts)


def test_source_interval_and_duration_align() -> None:
    plan = _plan([TurnSpan("S0", 0.25, 1.0), TurnSpan("S1", 1.0, 2.0)])

    for cut in plan.cuts:
        assert cut.duration == seconds_to_ticks(cut.end_s - cut.start_s)
        assert cut.start_seconds == ticks_to_seconds(cut.start)
        assert cut.duration_seconds == ticks_to_seconds(cut.duration)


def test_out_of_range_and_short_turns_are_skipped_and_counted() -> None:
    plan = _plan(
        [
            TurnSpan("S0", 0.0, 0.01),  # shorter than one frame at 25 fps
            TurnSpan("S0", 20.0, 21.0),  # entirely past the source duration
            TurnSpan("S0", -5.0, 1.0),  # clamped into range
        ],
        duration=10.0,
    )

    assert plan.skipped == 2
    assert plan.cut_count == 1
    assert (plan.cuts[0].start_s, plan.cuts[0].end_s) == (0.0, 1.0)


def test_a_turn_crossing_the_source_end_is_clamped() -> None:
    plan = _plan([TurnSpan("S0", 9.5, 12.0)], duration=10.0)

    assert plan.cut_count == 1
    assert (plan.cuts[0].start_s, plan.cuts[0].end_s) == (9.5, 10.0)


def test_plan_is_deterministic_for_unordered_turns() -> None:
    turns = [
        TurnSpan("S1", 2.0, 3.0),
        TurnSpan("S0", 0.0, 1.0),
        TurnSpan("S1", 1.0, 2.0),
    ]

    forward = _plan(turns)
    backward = _plan(list(reversed(turns)))

    assert forward.record() == backward.record()
    assert [cut.index for cut in forward.cuts] == [0, 1]


def test_turns_hash_and_plan_digest_follow_their_inputs() -> None:
    turns = [TurnSpan("S0", 0.0, 1.0)]
    base = _plan(turns)

    assert _plan(turns).digest() == base.digest()
    assert _plan([TurnSpan("S0", 0.0, 1.5)]).turns_hash != base.turns_hash
    assert _plan(turns, fps=30.0).digest() != base.digest()
    assert _plan(turns, seats={PERSON_A: ["cam-2"]}).digest() != base.digest()


# --------------------------------------------------------------- framing


def test_cut_framing_maps_seat_centres_to_cuts() -> None:
    plan = _plan([TurnSpan("S0", 0.0, 1.0), TurnSpan("S1", 1.0, 2.0)])

    targets = cut_framing(plan, {(PERSON_A, "cam-1"): (0.25, 0.75)})

    assert targets == {0: FrameTarget(cx=0.25, cy=0.75)}


def test_cut_framing_skips_missing_non_finite_and_clamps() -> None:
    plan = _plan([TurnSpan("S0", 0.0, 1.0)])

    assert cut_framing(plan, {}) == {}
    assert cut_framing(plan, {(PERSON_A, "cam-1"): (float("inf"), 0.5)}) == {}
    assert cut_framing(plan, {(PERSON_A, "cam-1"): (-1.0, 2.0)}) == {
        0: FrameTarget(cx=0.0, cy=1.0)
    }


def test_cut_framing_ignores_program_fallback_cuts() -> None:
    plan = _plan([TurnSpan("S2", 0.0, 1.0)])  # no match -> program angle

    assert cut_framing(plan, {(PERSON_A, "cam-1"): (0.2, 0.2)}) == {}
