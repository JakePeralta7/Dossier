"""Finish passes: resource selection, graphics/SFX/captions, framing and QC.

Everything here is pure data or the shared fake runner: no database, no media
and no FilmCraft binary.
"""

from __future__ import annotations

from pathlib import Path
from uuid import UUID, uuid4

import pytest

from app.annotate.srt import Cue
from app.edit import captions
from app.edit.build import (
    CaptionRequest,
    FinishRequest,
    MediaImport,
    RoughCutBuilder,
    SequenceSettings,
    SfxCue,
    framing_position,
    framing_scale,
)
from app.edit.plan import FrameTarget, RoughCutPlan, TurnSpan, build_plan
from app.edit.qc import QcError, qc_times, read_still, render_stills
from app.edit.resources import ResourceRecord, select_resources
from tests.filmcraft_fakes import FakeRunner, png_bytes

SEQUENCE = SequenceSettings(
    name="Test", width=640, height=360, fps=25.0, sample_rate=48_000
)
PERSON = UUID("01a251e0-0000-7000-8000-000000000001")


# ------------------------------------------------------------- resource rows


def resource(
    kind: str,
    name: str,
    *,
    archived: bool = False,
    storage_path: str | None = None,
    mime: str = "image/png",
    details: dict[str, object] | None = None,
) -> ResourceRecord:
    return ResourceRecord(
        id=uuid4(),
        kind=kind,
        name=name,
        sha256="a" * 64,
        storage_path=storage_path or f"{kind}/{name}.bin",
        mime=mime,
        details=details or {},
        archived=archived,
    )


def write_blob(root: Path, record: ResourceRecord) -> Path:
    path = root / record.storage_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"blob")
    return path


def test_selection_picks_only_active_rows_and_invents_no_defaults(
    tmp_path: Path,
) -> None:
    active = resource("brand", "Active")
    archived = resource("brand", "Old", archived=True)
    write_blob(tmp_path, active)
    write_blob(tmp_path, archived)
    font = resource("font", "Archived Font", archived=True)
    write_blob(tmp_path, font)

    selection = select_resources([archived, font, active], resources_dir=tmp_path)

    assert selection.brand is not None and selection.brand.record.name == "Active"
    assert selection.font is None
    assert selection.end_card is None
    assert selection.sfx == ()
    assert not any("multiple" in warning for warning in selection.warnings)


def test_selection_is_deterministic_when_a_kind_has_several_active_rows(
    tmp_path: Path,
) -> None:
    zeta = resource("brand", "zeta")
    alpha = resource("brand", "Alpha")
    write_blob(tmp_path, zeta)
    write_blob(tmp_path, alpha)

    selection = select_resources([zeta, alpha], resources_dir=tmp_path)

    assert selection.brand is not None and selection.brand.record.name == "Alpha"
    assert any("multiple active brand resources" in warning for warning in selection.warnings)


def test_selection_skips_a_resource_whose_file_is_missing(tmp_path: Path) -> None:
    missing = resource("brand", "Logo")
    present = resource("sfx", "Stinger")
    write_blob(tmp_path, present)

    selection = select_resources([missing, present], resources_dir=tmp_path)

    assert selection.brand is None
    assert [item.record.name for item in selection.sfx] == ["Stinger"]
    assert any("brand resource 'Logo' has no readable file" in warning for warning in selection.warnings)


def test_selection_flags_an_unreadable_end_card(tmp_path: Path) -> None:
    selection = select_resources([resource("end_card", "End")], resources_dir=tmp_path)

    assert selection.end_card is None
    assert selection.missing_end_card is True


def test_selection_rejects_an_escaping_storage_path(tmp_path: Path) -> None:
    escaping = resource("brand", "Evil", storage_path="../evil.png")

    selection = select_resources([escaping], resources_dir=tmp_path)

    assert selection.brand is None
    assert any("stored path" in warning and "invalid" in warning for warning in selection.warnings)


def test_selection_records_only_identity_and_hash(tmp_path: Path) -> None:
    brand = resource("brand", "Logo")
    write_blob(tmp_path, brand)

    selection = select_resources([brand], resources_dir=tmp_path)

    record = selection.manifest_records()[0]
    assert set(record) == {"id", "kind", "name", "sha256"}
    assert record["id"] == str(brand.id)
    assert record["sha256"] == brand.sha256
    assert str(tmp_path) not in str(selection.manifest_records())


def test_selection_without_rows_is_empty_and_warns(tmp_path: Path) -> None:
    selection = select_resources([], resources_dir=tmp_path)

    assert selection.manifest_records() == []
    assert any("no active show resources" in warning for warning in selection.warnings)


# ----------------------------------------------------------------- captions


def test_caption_commands_import_then_style() -> None:
    style = captions.CaptionStyle(font="Test Sans", size=40.0, margin=0.05, color="#ffcc00")

    commands = captions.caption_commands(srt_path=Path("captions.srt"), style=style)

    assert [command.id for command in commands] == ["captions.import", "captions.setStyle"]
    assert commands[0].params == {"path": "captions.srt"}
    assert commands[1].params == {
        "track": "C1",
        "font": "Test Sans",
        "size": 40.0,
        "margin": 0.05,
        "color": "#ffcc00",
    }


def test_remap_leaves_cues_unchanged_for_one_contiguous_cut_from_zero() -> None:
    plan = build_plan(
        turns=[TurnSpan("A", 0.0, 10.0)],
        matches={},
        seats={},
        angles=["program"],
        program="program",
        duration_s=10.0,
        fps=25.0,
    )
    cues = [Cue(0.5, 1.5, "Hi"), Cue(9.0, 9.5, "Bye")]

    assert captions.remap_cues(cues, plan.cuts) == cues


def test_remap_shifts_cues_after_a_removed_gap_and_drops_gap_cues() -> None:
    # Cuts: source [0, 2] -> out [0, 2], then a 1 s removed gap, then source
    # [3, 4] -> out [2, 3].
    plan = two_cut_plan()
    cues = [
        Cue(0.5, 1.5, "first"),
        Cue(2.25, 2.75, "in the gap"),
        Cue(3.5, 4.0, "second"),
    ]

    assert captions.remap_cues(cues, plan.cuts) == [
        Cue(0.5, 1.5, "first"),
        # Shifted left by the removed second of silence.
        Cue(2.5, 3.0, "second"),
    ]


def test_remap_splits_a_cue_at_cut_boundaries() -> None:
    plan = two_cut_plan()

    # The piece in the removed gap (2-3 s of source time) is dropped; the
    # piece after it starts at the second cut's output position.
    assert captions.remap_cues([Cue(1.5, 3.5, "spanning")], plan.cuts) == [
        Cue(1.5, 2.0, "spanning"),
        Cue(2.0, 2.5, "spanning"),
    ]

    # A cue across a back-to-back angle change also splits, with no time lost.
    contiguous = build_plan(
        turns=[TurnSpan("A", 0.0, 2.0), TurnSpan("B", 2.0, 4.0)],
        matches={"A": PERSON},
        seats={PERSON: ["cam-1"]},
        angles=["cam-1", "program"],
        program="program",
        duration_s=10.0,
        fps=25.0,
    )
    assert captions.remap_cues([Cue(1.5, 2.5, "across")], contiguous.cuts) == [
        Cue(1.5, 2.0, "across"),
        Cue(2.0, 2.5, "across"),
    ]


def test_remap_clamps_cue_ends_to_the_cut_end() -> None:
    plan = two_cut_plan()

    assert captions.remap_cues([Cue(3.5, 9.0, "long")], plan.cuts) == [
        Cue(2.5, 3.0, "long")
    ]


def test_remap_output_is_chronological_when_cuts_overlap_in_source() -> None:
    # Crosstalk: a long cam-1 turn (source 0-20 s, out 0-20 s) overlaps a
    # program turn (source 5-6 s, out 20-21 s) on a different angle, so the
    # two are not merged. The first cue's program piece (out 20.5-21) is
    # emitted before the second cue's cam-1 piece (out 7-8); the result must
    # still be chronological.
    plan = build_plan(
        turns=[TurnSpan("A", 0.0, 20.0), TurnSpan("B", 5.0, 6.0)],
        matches={"A": PERSON},
        seats={PERSON: ["cam-1"]},
        angles=["cam-1", "program"],
        program="program",
        duration_s=30.0,
        fps=25.0,
    )
    cues = [Cue(5.5, 6.5, "cross"), Cue(7.0, 8.0, "after")]

    remapped = captions.remap_cues(cues, plan.cuts)

    assert remapped == [
        Cue(5.5, 6.5, "cross"),
        Cue(7.0, 8.0, "after"),
        Cue(20.5, 21.0, "cross"),
    ]
    assert [(cue.start_s, cue.end_s) for cue in remapped] == sorted(
        (cue.start_s, cue.end_s) for cue in remapped
    )


def test_remap_drops_cues_outside_the_cuts_and_clamps_to_the_first_cut() -> None:
    # One cut from source [2, 4] onto output [0, 2].
    plan = build_plan(
        turns=[TurnSpan("A", 2.0, 4.0)],
        matches={},
        seats={},
        angles=["program"],
        program="program",
        duration_s=10.0,
        fps=25.0,
    )
    cues = [
        Cue(0.0, 1.0, "before"),
        Cue(1.5, 2.5, "straddling the start"),
        Cue(3.5, 9.0, "past the end"),
    ]

    assert captions.remap_cues(cues, plan.cuts) == [
        Cue(0.0, 0.5, "straddling the start"),
        Cue(1.5, 2.0, "past the end"),
    ]
    assert captions.remap_srt("1\n00:00:00,000 --> 00:00:01,000\nbefore\n", plan.cuts) == ""


# ----------------------------------------------------------------- graphics


# ------------------------------------------------------------------ framing


def two_cut_plan() -> RoughCutPlan:
    return build_plan(
        turns=[TurnSpan("A", 0.0, 2.0), TurnSpan("B", 3.0, 4.0)],
        matches={"A": PERSON},
        seats={PERSON: ["cam-1"]},
        angles=["cam-1", "program"],
        program="program",
        duration_s=10.0,
        fps=25.0,
    )


def test_framing_is_bounded_and_recentres_the_subject() -> None:
    assert framing_scale(FrameTarget(0.5, 0.5)) == 100.0
    assert framing_scale(FrameTarget(0.0, 0.0)) == 125.0
    assert framing_position(FrameTarget(0.5, 0.5), SEQUENCE, 100.0) == [320.0, 180.0]
    assert framing_position(FrameTarget(0.25, 0.5), SEQUENCE, 110.0) == [496.0, 180.0]
    # Every position stays finite and inside a bounded push-in.
    for cx in (0.0, 0.2, 0.5, 0.9, 1.0):
        scale = framing_scale(FrameTarget(cx, cx))
        assert 100.0 <= scale <= 125.0
        assert all(abs(value) < 10_000 for value in framing_position(FrameTarget(cx, cx), SEQUENCE, scale))


# ------------------------------------------------------------------ builder


def rough_plan_with_cuts() -> RoughCutPlan:
    return build_plan(
        turns=[TurnSpan("A", 0.0, 2.0), TurnSpan("B", 3.0, 4.0)],
        matches={},
        seats={},
        angles=["program"],
        program="program",
        duration_s=10.0,
        fps=25.0,
    )


PROGRAM = MediaImport(
    key="program", path="angles/program.mp4", media_path=Path("program.mp4")
)


async def test_finish_targets_the_right_clip_ids(tmp_path: Path) -> None:
    runner = FakeRunner()
    plan = rough_plan_with_cuts()
    brand = MediaImport(
        key="resource:brand:1", path="resource:brand/Logo", media_path=Path("logo.png")
    )
    end_card = MediaImport(
        key="resource:end_card:2", path="resource:end_card/End", media_path=Path("end.png")
    )
    stinger = MediaImport(
        key="resource:sfx:3", path="resource:sfx/Sting", media_path=Path("sting.wav")
    )
    finish = FinishRequest(
        brand=brand,
        end_card=end_card,
        end_card_audio=True,
        end_card_transition=True,
        sfx=(SfxCue(media=stinger, start_s=0.0, duration_s=1.0),),
        captions=CaptionRequest(
            srt_path=Path("captions.srt"),
            style=captions.CaptionStyle(font="Test Sans"),
            sha256="c" * 64,
        ),
        framing={0: FrameTarget(0.25, 0.5)},
    )

    built = await RoughCutBuilder(
        runner, staging=tmp_path / "stage.fcproj", timeout_s=5
    ).build(
        plan,
        imports=(PROGRAM, brand, end_card, stinger),
        audio_key="",
        sequence=SEQUENCE,
        project_name="Finish",
        finish=finish,
    )

    assert len(runner.scripts) == 3
    assembly = runner.scripts[1]
    finish_script = runner.scripts[2]

    # Assembly: cut clips 1-2, brand 3, end card 4 (+ audio 5), SFX 6.
    places = [command["params"] for command in assembly if command["id"] == "timeline.place"]
    assert [params["track"] for params in places] == ["V1", "V1", "V2", "V1", "A1", "A2"]
    assert [params["item"] for params in places] == [1, 1, 2, 3, 3, 4]
    assert any(command["id"] == "captions.import" for command in assembly)

    # Finish: motion on cut 0, fit on cut 1, brand opacity, end-card
    # transition and SFX gain, each on the clip the assembly allocated.
    motion = [
        command["params"]
        for command in finish_script
        if command["id"] == "effects.setParam" and command["params"]["effect"] == "motion"
    ]
    assert motion == [
        {"clip": 1, "effect": "motion", "param": "position", "value": [500.0, 180.0]},
        {"clip": 1, "effect": "motion", "param": "scale", "value": 112.5},
    ]
    fit = [command["params"] for command in finish_script if command["id"] == "clip.fitToFrame"]
    assert fit == [{"clips": [2]}, {"clips": [3]}]
    opacity = next(
        command["params"]
        for command in finish_script
        if command["id"] == "effects.setParam" and command["params"]["effect"] == "opacity"
    )
    assert opacity["clip"] == 3
    transition = next(
        command["params"]
        for command in finish_script
        if command["id"] == "sequence.applyVideoTransition"
    )
    assert transition["clip"] == 4
    gain = next(
        command["params"] for command in finish_script if command["id"] == "clip.audioGain"
    )
    assert gain["clips"] == [6]

    assert built.passes[-1].name == "finish"
    assert built.command_hash


async def test_an_empty_finish_request_adds_no_media_or_captions(tmp_path: Path) -> None:
    runner = FakeRunner()

    await RoughCutBuilder(
        runner, staging=tmp_path / "stage.fcproj", timeout_s=5
    ).build(
        rough_plan_with_cuts(),
        imports=(PROGRAM,),
        audio_key="",
        sequence=SEQUENCE,
        project_name="Rough",
        finish=FinishRequest(),
    )

    assembly_ids = [command["id"] for command in runner.scripts[1]]
    assert "sequence.addTracks" not in assembly_ids
    assert not [command for command in runner.scripts[1] if command["id"].startswith("captions.")]
    # Framing still runs: every cut is fitted or reframed.
    finish_ids = [command["id"] for command in runner.scripts[2]]
    assert finish_ids.count("clip.fitToFrame") == 2


# ----------------------------------------------------------------------- QC


def test_qc_times_are_deterministic_and_deduplicated() -> None:
    assert qc_times(
        program_duration_s=10.0, last_cut_start_s=8.0, end_card_start_s=10.0
    ) == (0.0, 5.0, 8.0, 10.0)
    # A one-cut program renders 0 and its middle once.
    assert qc_times(program_duration_s=0.5, last_cut_start_s=0.0) == (0.0, 0.25)


def test_read_still_accepts_a_png_and_rejects_bad_files(tmp_path: Path) -> None:
    good = tmp_path / "good.png"
    good.write_bytes(png_bytes(width=12, height=7))
    info = read_still(good)
    assert (info.width, info.height, info.name) == (12, 7, "good.png")
    assert info.size_bytes > 0

    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    with pytest.raises(QcError, match="empty"):
        read_still(empty)

    garbage = tmp_path / "garbage.png"
    garbage.write_bytes(b"not a png at all")
    with pytest.raises(QcError, match="not a readable PNG"):
        read_still(garbage)

    with pytest.raises(QcError, match="missing") as excinfo:
        read_still(tmp_path / "gone.png")
    assert str(tmp_path) not in str(excinfo.value)


async def test_render_stills_renders_each_time_and_returns_metadata(
    tmp_path: Path,
) -> None:
    runner = FakeRunner()

    result = await render_stills(
        runner,
        project=tmp_path / "project.fcproj",
        times=(0.0, 1.5),
        directory=tmp_path / "qc",
    )

    assert [still.seconds for still in result.stills] == [0.0, 1.5]
    assert all(still.info.width == 640 for still in result.stills)
    assert len(runner.renders) == 2
    assert runner.renders[0][:4] == [
        "--project",
        str(tmp_path / "project.fcproj"),
        "render",
        "--seconds",
    ]
    assert runner.renders[1][4] == "1.500"
    assert (tmp_path / "qc" / "qc-01-00001.500.png").is_file()


async def test_render_stills_fails_on_a_nonzero_render(tmp_path: Path) -> None:
    runner = FakeRunner(render_exit_code=1)

    with pytest.raises(QcError, match="render at 0.000s failed"):
        await render_stills(
            runner,
            project=tmp_path / "project.fcproj",
            times=(0.0,),
            directory=tmp_path / "qc",
        )


async def test_render_stills_fails_on_an_empty_still(tmp_path: Path) -> None:
    runner = FakeRunner(render_empty_at=1.5)

    with pytest.raises(QcError, match="empty"):
        await render_stills(
            runner,
            project=tmp_path / "project.fcproj",
            times=(0.0, 1.5),
            directory=tmp_path / "qc",
        )

