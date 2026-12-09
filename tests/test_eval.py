"""Evaluation-core tests: DER, identification, ASD, and the eval CLI.

These tests are pure Python/numpy. They never touch Postgres, Valkey, torch, a
model file, or the network; the package is imported from ``training/`` (added
to ``sys.path`` by ``tests/conftest.py``) rather than installed.
"""

from __future__ import annotations

import json

import pytest

from dossier_training.eval import (
    AsdFrame,
    EvalInputError,
    Segment,
    build_report,
    compute_asd,
    compute_der,
    compute_identification,
    dumps_report,
    parse_asd,
    parse_mapping,
    parse_rttm,
)
from dossier_training.run import main

FRAME_S = 0.1


def seg(start_s: float, end_s: float, speaker: str) -> Segment:
    return Segment(start_s, end_s, speaker)


def test_perfect_diarization_has_zero_der() -> None:
    reference = [seg(0.0, 1.0, "A"), seg(1.0, 2.0, "B")]
    result = compute_der(reference, reference, frame_s=FRAME_S, collar_s=0.0)
    assert result.der == pytest.approx(0.0)
    assert result.miss_s == 0.0
    assert result.false_alarm_s == 0.0
    assert result.confusion_s == 0.0
    assert result.correct_s == pytest.approx(2.0)
    assert result.total_reference_s == pytest.approx(2.0)
    assert result.worst_confusion is None


def test_inserted_speaker_is_false_alarm() -> None:
    reference = [seg(0.0, 1.0, "A")]
    hypothesis = [seg(0.0, 1.0, "A"), seg(1.0, 2.0, "B")]
    result = compute_der(reference, hypothesis, frame_s=FRAME_S, collar_s=0.0)
    assert result.false_alarm_s == pytest.approx(1.0)
    assert result.miss_s == 0.0
    assert result.confusion_s == 0.0
    assert result.total_reference_s == pytest.approx(1.0)
    assert result.der == pytest.approx(1.0)


def test_deleted_speaker_is_miss() -> None:
    reference = [seg(0.0, 1.0, "A"), seg(1.0, 2.0, "B")]
    hypothesis = [seg(0.0, 1.0, "A")]
    result = compute_der(reference, hypothesis, frame_s=FRAME_S, collar_s=0.0)
    assert result.miss_s == pytest.approx(1.0)
    assert result.confusion_s == 0.0
    assert result.der == pytest.approx(0.5)


def test_wrong_mapping_is_confusion_and_optimal_mapping_recovers() -> None:
    reference = [seg(0.0, 1.0, "A")]
    hypothesis = [seg(0.0, 1.0, "c1")]

    confused = compute_der(
        reference,
        hypothesis,
        {"c1": "B"},
        frame_s=FRAME_S,
        collar_s=0.0,
    )
    assert confused.confusion_s == pytest.approx(1.0)
    assert confused.der == pytest.approx(1.0)
    assert confused.worst_confusion is not None
    assert confused.worst_confusion.cluster == "c1"
    assert confused.worst_confusion.reference_person == "A"
    assert confused.worst_confusion.seconds == pytest.approx(1.0)

    recovered = compute_der(reference, hypothesis, frame_s=FRAME_S, collar_s=0.0)
    assert recovered.der == pytest.approx(0.0)
    assert recovered.cluster_mapping == {"c1": "A"}


def test_collar_excludes_frames_near_reference_boundaries() -> None:
    reference = [seg(0.0, 0.5, "A"), seg(0.5, 1.0, "B")]
    hypothesis = [seg(0.0, 0.55, "A"), seg(0.55, 1.0, "B")]

    strict = compute_der(reference, hypothesis, frame_s=FRAME_S, collar_s=0.0)
    assert strict.confusion_s == pytest.approx(0.1)
    assert strict.der == pytest.approx(0.1)

    collared = compute_der(reference, hypothesis, frame_s=FRAME_S, collar_s=0.15)
    assert collared.confusion_s == 0.0
    assert collared.total_reference_s == pytest.approx(0.4)
    assert collared.der == pytest.approx(0.0)


def test_ignore_overlap_removes_overlap_from_the_denominator() -> None:
    reference = [seg(0.0, 1.0, "A"), seg(0.4, 0.6, "B")]
    hypothesis = [seg(0.4, 0.6, "B")]

    ignored = compute_der(
        reference, hypothesis, frame_s=FRAME_S, collar_s=0.0, ignore_overlap=True
    )
    assert ignored.total_reference_s == pytest.approx(0.8)
    assert ignored.miss_s == pytest.approx(0.8)
    assert ignored.der == pytest.approx(1.0)

    scored = compute_der(
        reference, hypothesis, frame_s=FRAME_S, collar_s=0.0, ignore_overlap=False
    )
    assert scored.total_reference_s == pytest.approx(1.0)
    assert scored.correct_s == pytest.approx(0.2)
    assert scored.miss_s == pytest.approx(0.8)
    assert scored.der == pytest.approx(0.8)


def test_hungarian_mapping_beats_greedy_on_split_cluster() -> None:
    # A speaks 0-10 s, B speaks 10-19 s. c1 covers everything, c2 only 0-9 s.
    # Greedy takes c1->A (10 s), then c2 cannot take A and has no B overlap:
    # 9 s of B are confused. The optimal assignment c1->B, c2->A keeps 18 s.
    reference = [seg(0.0, 10.0, "A"), seg(10.0, 19.0, "B")]
    hypothesis = [seg(0.0, 19.0, "c1"), seg(0.0, 9.0, "c2")]

    result = compute_der(reference, hypothesis, frame_s=1.0, collar_s=0.0)

    assert result.cluster_mapping == {"c1": "B", "c2": "A"}
    assert result.confusion_s == pytest.approx(1.0)
    assert result.der == pytest.approx(1.0 / 19.0)
    # The greedy mapping would have scored 9/19; optimal is strictly better.
    assert result.der < 9.0 / 19.0


def test_identification_jaccard_error_rate() -> None:
    perfect = compute_identification(
        [seg(0.0, 1.0, "A")], [seg(0.0, 1.0, "c1")], {"c1": "A"}, frame_s=FRAME_S
    )
    assert perfect.jer == pytest.approx(0.0)

    # A is over-predicted by half a second, B is under-predicted by half.
    reference = [seg(0.0, 1.0, "A"), seg(1.0, 2.0, "B")]
    hypothesis = [seg(0.0, 1.5, "c1"), seg(1.5, 2.0, "c2")]
    result = compute_identification(
        reference, hypothesis, {"c1": "A", "c2": "B"}, frame_s=FRAME_S
    )
    # A: 1 / (1 + 1.5 - 1) = 2/3; B: 0.5 / (1 + 0.5 - 0.5) = 0.5.
    assert result.jer == pytest.approx(1.0 - (2.0 / 3.0 + 0.5) / 2.0)
    assert "jer" in result.as_dict()


def test_asd_per_video_ap_and_auc() -> None:
    from dossier_training.eval import per_video_metrics, roc_auc

    mixed = [
        AsdFrame(t=0.0, ref=1, score=0.9),
        AsdFrame(t=0.1, ref=0, score=0.8),
        AsdFrame(t=0.2, ref=1, score=0.2),
        AsdFrame(t=0.3, ref=0, score=0.1),
    ]
    only_positive = [AsdFrame(t=0.0, ref=1, score=0.9)]
    assert roc_auc(mixed) == pytest.approx(0.75)
    assert roc_auc(only_positive) is None

    rows = per_video_metrics({"track-b": only_positive, "track-a": mixed})
    assert [row["video"] for row in rows] == ["track-a", "track-b"]
    assert rows[0]["ap"] == pytest.approx((1.0 + 2.0 / 3.0) / 2.0)
    assert rows[0]["auc"] == pytest.approx(0.75)
    assert rows[1]["auc"] is None

    payload = compute_asd(mixed).as_dict()
    assert payload["ap"] == payload["map"] == pytest.approx((1.0 + 2.0 / 3.0) / 2.0)


def test_identification_perfect_predictions() -> None:
    reference = [seg(0.0, 1.0, "A")]
    hypothesis = [seg(0.0, 1.0, "c1")]
    result = compute_identification(
        reference, hypothesis, {"c1": "A"}, frame_s=FRAME_S
    )
    assert result.micro.precision == pytest.approx(1.0)
    assert result.micro.recall == pytest.approx(1.0)
    assert result.micro.f1 == pytest.approx(1.0)
    assert result.macro.f1 == pytest.approx(1.0)
    assert result.unknown_rate == 0.0
    assert result.missed_s == 0.0
    assert result.wrong_name_s == 0.0
    assert result.worst_confusion is None
    assert result.worst_missed_speaker is None
    assert result.speakers["A"].support_s == pytest.approx(1.0)


def test_unknown_predictions_lower_recall_and_raise_unknown_rate() -> None:
    reference = [seg(0.0, 1.0, "A")]
    hypothesis = [seg(0.0, 1.0, "c1")]
    result = compute_identification(
        reference, hypothesis, {"c1": None}, frame_s=FRAME_S
    )
    assert result.micro.recall == 0.0
    assert result.micro.f1 == 0.0
    assert result.unknown_rate == pytest.approx(1.0)
    assert result.unknown_s == pytest.approx(1.0)
    assert result.missed_s == pytest.approx(1.0)
    assert result.wrong_name_s == 0.0
    assert result.worst_missed_speaker is not None
    assert result.worst_missed_speaker.person == "A"


def test_identification_per_person_micro_and_macro_scores() -> None:
    reference = [seg(0.0, 1.0, "A"), seg(1.0, 2.0, "B")]
    hypothesis = [
        seg(0.0, 1.0, "c1"),
        seg(1.0, 1.5, "c2"),
        seg(1.5, 2.0, "c3"),
    ]
    result = compute_identification(
        reference,
        hypothesis,
        {"c1": "A", "c2": "B", "c3": None},
        frame_s=FRAME_S,
    )
    assert result.speakers["A"].precision == pytest.approx(1.0)
    assert result.speakers["A"].recall == pytest.approx(1.0)
    assert result.speakers["B"].precision == pytest.approx(1.0)
    assert result.speakers["B"].recall == pytest.approx(0.5)
    assert result.speakers["B"].f1 == pytest.approx(2.0 / 3.0)
    assert result.macro.precision == pytest.approx(1.0)
    assert result.macro.recall == pytest.approx(0.75)
    assert result.macro.f1 == pytest.approx((1.0 + 2.0 / 3.0) / 2.0)
    assert result.micro.recall == pytest.approx(0.75)
    assert result.unknown_rate == pytest.approx(0.25)
    assert result.unknown_s == pytest.approx(0.5)


def test_known_confusion_names_cluster_and_person_in_worst_failure() -> None:
    reference = [seg(0.0, 1.0, "A")]
    hypothesis = [seg(0.0, 1.0, "c3")]
    mapping = {"c3": "B"}

    identification = compute_identification(
        reference, hypothesis, mapping, frame_s=FRAME_S
    )
    assert identification.micro.precision == 0.0
    assert identification.micro.recall == 0.0
    assert identification.wrong_name_s == pytest.approx(1.0)
    assert identification.worst_confusion is not None
    assert identification.worst_confusion.cluster == "c3"
    assert identification.worst_confusion.predicted_person == "B"
    assert identification.worst_confusion.reference_person == "A"

    report = build_report(
        reference, hypothesis, mapping, frame_s=FRAME_S, collar_s=0.0
    )
    assert report["worst_failure"] == "cluster c3 confused with person A (1.0 s)"


def test_missed_speaker_sentence_when_nothing_is_wrongly_named() -> None:
    reference = [seg(0.0, 1.0, "A"), seg(1.0, 2.0, "B")]
    hypothesis = [seg(0.0, 1.0, "A"), seg(1.0, 2.0, "c9")]
    report = build_report(
        reference,
        hypothesis,
        {"A": "A", "c9": None},
        frame_s=FRAME_S,
        collar_s=0.0,
    )
    assert report["worst_failure"] == "person B missed (1.0 s)"
    assert report["identification"]["unknown_rate"] == pytest.approx(0.5)


def test_asd_f1_average_precision_and_best_threshold() -> None:
    frames = [
        AsdFrame(t=0.0, ref=1, score=0.9),
        AsdFrame(t=0.1, ref=0, score=0.8),
        AsdFrame(t=0.2, ref=1, score=0.2),
        AsdFrame(t=0.3, ref=0, score=0.1),
    ]
    result = compute_asd(frames)
    assert result.n_frames == 4
    assert result.positives == 2
    assert result.mean_average_precision == pytest.approx((1.0 + 2.0 / 3.0) / 2.0)
    assert result.best_threshold == pytest.approx(0.2)
    assert result.f1 == pytest.approx(0.8)
    assert result.best_precision == pytest.approx(2.0 / 3.0)
    assert result.best_recall == pytest.approx(1.0)
    assert [point.threshold for point in result.sweep] == [0.9, 0.8, 0.2, 0.1]


def test_asd_parallel_arrays_are_accepted() -> None:
    frames = parse_asd(
        json.dumps(
            {"t": [0.0, 0.1], "ref": [1, 0], "score": [0.9, 0.1]}
        )
    )
    assert [(frame.t, frame.ref, frame.score) for frame in frames] == [
        (0.0, 1, 0.9),
        (0.1, 0, 0.1),
    ]


def test_rttm_and_mapping_parsers() -> None:
    text = (
        "# exported turns\n"
        "\n"
        "SPEAKER ep 1 0.000000 1.500000 <NA> <NA> person_1 <NA> <NA>\n"
    )
    segments = parse_rttm(text)
    assert segments == [Segment(0.0, 1.5, "person_1")]
    assert parse_mapping('{"c1": "person_1", "c2": null}') == {
        "c1": "person_1",
        "c2": None,
    }


@pytest.mark.parametrize(
    "payload",
    [
        "not json",
        "[]",
        '{"c1": 3}',
        '{"": "person_1"}',
    ],
)
def test_malformed_mapping_is_rejected(payload: str) -> None:
    with pytest.raises(EvalInputError):
        parse_mapping(payload)


def test_report_is_deterministic_and_has_all_sections() -> None:
    reference = [seg(0.0, 1.0, "A")]
    hypothesis = [seg(0.0, 1.0, "c1")]
    asd = [AsdFrame(t=0.0, ref=1, score=0.9)]
    first = build_report(
        reference,
        hypothesis,
        {"c1": "A"},
        asd,
        frame_s=FRAME_S,
        collar_s=0.0,
    )
    second = build_report(
        [seg(0.0, 1.0, "A")],
        [seg(0.0, 1.0, "c1")],
        {"c1": "A"},
        [AsdFrame(t=0.0, ref=1, score=0.9)],
        frame_s=FRAME_S,
        collar_s=0.0,
    )
    assert dumps_report(first) == dumps_report(second)
    assert set(first) == {"der", "identification", "asd", "worst_failure", "summary"}
    assert first["der"]["der"] == 0.0
    assert first["identification"]["micro"]["f1"] == 1.0
    assert first["asd"]["available"] is True
    assert first["worst_failure"] == "no failures: diarization and identification agree"
    assert "Worst failure" in first["summary"]


def _write_rttm(path, turns: list[tuple[float, float, str]]) -> None:
    lines = [
        f"SPEAKER ep 1 {start:.6f} {duration:.6f} <NA> <NA> {speaker} <NA> <NA>\n"
        for start, duration, speaker in turns
    ]
    path.write_text("".join(lines), encoding="utf-8")


def test_cli_writes_json_report_and_exits_zero(tmp_path) -> None:
    reference = tmp_path / "reference.rttm"
    hypothesis = tmp_path / "hypothesis.rttm"
    mapping = tmp_path / "clusters.json"
    asd = tmp_path / "asd.json"
    out = tmp_path / "report.json"
    _write_rttm(reference, [(0.0, 1.0, "A")])
    _write_rttm(hypothesis, [(0.0, 1.0, "c1")])
    mapping.write_text('{"c1": "A"}', encoding="utf-8")
    asd.write_text(
        json.dumps(
            {
                "frames": [
                    {"t": 0.0, "ref": 1, "score": 0.9},
                    {"t": 0.1, "ref": 0, "score": 0.1},
                ]
            }
        ),
        encoding="utf-8",
    )

    code = main(
        [
            "eval",
            "--reference",
            str(reference),
            "--hypothesis",
            str(hypothesis),
            "--mapping",
            str(mapping),
            "--asd",
            str(asd),
            "--out",
            str(out),
            "--frame-s",
            "0.1",
            "--collar-s",
            "0",
        ]
    )
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert set(report) >= {"der", "identification", "asd"}
    assert report["der"]["der"] == 0.0
    assert report["identification"]["micro"]["f1"] == 1.0
    assert report["asd"]["f1"] == 1.0
    assert isinstance(report["worst_failure"], str)
    assert report["worst_failure"]


def test_cli_defaults_hypothesis_to_reference(tmp_path) -> None:
    reference = tmp_path / "reference.rttm"
    _write_rttm(reference, [(0.0, 1.0, "A")])
    code = main(
        [
            "eval",
            "--reference",
            str(reference),
            "--frame-s",
            "0.1",
            "--collar-s",
            "0",
        ]
    )
    assert code == 0


def test_cli_print_writes_json_to_stdout(tmp_path, capsys) -> None:
    reference = tmp_path / "reference.rttm"
    _write_rttm(reference, [(0.0, 1.0, "A")])
    code = main(
        [
            "eval",
            "--reference",
            str(reference),
            "--frame-s",
            "0.1",
            "--collar-s",
            "0",
            "--print",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["der"]["der"] == 0.0


def test_cli_malformed_input_exits_two(tmp_path, capsys) -> None:
    bad_rttm = tmp_path / "bad.rttm"
    bad_rttm.write_text("SPEAKER ep 1 0.0\n", encoding="utf-8")
    code = main(["eval", "--reference", str(bad_rttm)])
    assert code == 2
    assert "eval:" in capsys.readouterr().err


def test_cli_bad_mapping_json_exits_two(tmp_path) -> None:
    reference = tmp_path / "reference.rttm"
    mapping = tmp_path / "clusters.json"
    _write_rttm(reference, [(0.0, 1.0, "A")])
    mapping.write_text("{not json", encoding="utf-8")
    code = main(
        ["eval", "--reference", str(reference), "--mapping", str(mapping)]
    )
    assert code == 2


def test_cli_invalid_frame_size_exits_two(tmp_path) -> None:
    reference = tmp_path / "reference.rttm"
    _write_rttm(reference, [(0.0, 1.0, "A")])
    code = main(["eval", "--reference", str(reference), "--frame-s", "0"])
    assert code == 2
