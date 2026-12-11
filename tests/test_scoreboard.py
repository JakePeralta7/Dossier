"""Phase 0 scoreboard helpers and the eval_episode report assembly.

Pure-logic tests only: no database rows are needed (the shared conftest
still migrates the disposable test Postgres for the session, but nothing
here touches it).
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

from app.services.scoreboard import (
    LabelMaps,
    asd_turn_link_accuracy,
    asd_turn_link_summary,
    build_verification_trials,
    centroids_from_gallery,
    cluster_purity,
    cluster_purity_details,
    cosine_similarity,
    equal_error_rate,
    min_dcf,
    parse_labels,
    tar_at_far,
    unit_vector,
    verification_summary,
)

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "eval_episode_tool", ROOT / "tools" / "eval_episode.py"
)
assert _spec is not None and _spec.loader is not None
eval_episode: Any = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = eval_episode
_spec.loader.exec_module(eval_episode)


# --------------------------------------------------------------------- metrics


def test_eer_separable_is_zero() -> None:
    assert equal_error_rate([0.9, 0.8], [0.2, 0.1]) == 0.0


def test_eer_crossing_point_is_exact() -> None:
    # At threshold 0.6 both rates are 0.5.
    assert equal_error_rate([0.8, 0.4], [0.6, 0.2]) == pytest.approx(0.5)


def test_eer_interpolates_between_det_points() -> None:
    # Points (0.5, 1.0) -> (0.5, 0.0) bracket the crossing at FAR 0.5.
    assert equal_error_rate([0.7], [0.9, 0.1]) == pytest.approx(0.5)


def test_eer_all_tied_scores_is_half() -> None:
    assert equal_error_rate([0.5, 0.5], [0.5]) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("target", "non_target"),
    [([], []), ([0.9], []), ([], [0.1]), ([math.inf], [0.1])],
)
def test_eer_single_class_or_empty_is_none(target: list[float], non_target: list[float]) -> None:
    assert equal_error_rate(target, non_target) is None


@pytest.mark.parametrize(
    ("target", "non_target", "expected"),
    [
        ([0.9, 0.8], [0.2, 0.1], 0.0),
        ([0.1], [0.9], 1.0),
        ([0.5], [0.5], 0.5),
        ([0.5, 0.5], [0.5, 0.5], 0.5),
        ([0.9, 0.1], [0.8, 0.2], 0.5),
        ([0.3, 0.3, 0.3], [0.3], 0.5),
    ],
)
def test_eer_never_raises_on_any_trial_shape(
    target: list[float], non_target: list[float], expected: float
) -> None:
    # Regression: the DET walk pairs points with points[1:] (unequal lengths);
    # exhausting that iterator must fall through, never raise via strict zip.
    result = equal_error_rate(target, non_target)
    assert result is not None
    assert result == pytest.approx(expected)
    assert 0.0 <= result <= 1.0


def test_min_dcf_separable_is_zero() -> None:
    assert min_dcf([0.9, 0.8], [0.2, 0.1]) == 0.0


def test_min_dcf_hand_computed_at_p_half() -> None:
    # Best operating cost 0.25 (e.g. FAR 0, miss 0.5) over default 0.5.
    assert min_dcf([0.8, 0.4], [0.6, 0.2], p_target=0.5) == pytest.approx(0.5)


def test_min_dcf_reject_all_floor() -> None:
    # Every accept costs more than rejecting all: normalised cost is 1.0.
    assert min_dcf([0.4], [0.6]) == pytest.approx(1.0)


def test_min_dcf_single_class_is_none() -> None:
    assert min_dcf([0.9], []) is None
    assert min_dcf([], [0.1]) is None


def test_min_dcf_rejects_out_of_range_prior() -> None:
    with pytest.raises(ValueError, match="p_target"):
        min_dcf([0.9], [0.1], p_target=0.0)
    with pytest.raises(ValueError, match="p_target"):
        min_dcf([0.9], [0.1], p_target=1.0)


def test_tar_at_far_hand_computed() -> None:
    target = [0.9, 0.8, 0.3]
    non_target = [0.7, 0.2, 0.1]
    assert tar_at_far(target, non_target, 0.0) == pytest.approx(2 / 3)
    assert tar_at_far(target, non_target, 1 / 3) == pytest.approx(1.0)
    assert tar_at_far(target, non_target, 1.0) == 1.0


def test_tar_at_far_respects_trial_granularity() -> None:
    # FAR 1e-3 is finer than 1/3 steps: only the FAR-0 point is feasible.
    target = [0.9, 0.8, 0.3]
    non_target = [0.7, 0.2, 0.1]
    assert tar_at_far(target, non_target, 1e-3) == pytest.approx(2 / 3)
    assert tar_at_far(target, non_target, 1e-4) == pytest.approx(2 / 3)


def test_tar_at_far_ties_stay_together() -> None:
    assert tar_at_far([0.5], [0.5], 0.0) == 0.0


def test_tar_at_far_degenerate_and_invalid() -> None:
    assert tar_at_far([], [0.1], 0.1) is None
    assert tar_at_far([0.9], [], 0.1) is None
    with pytest.raises(ValueError, match="far"):
        tar_at_far([0.9], [0.1], -0.1)


def test_verification_summary_shape_and_values() -> None:
    summary = verification_summary([0.9, 0.8], [0.2, 0.1], p_target=0.5)
    assert summary["eer"] == 0.0
    assert summary["min_dcf"] == 0.0
    assert summary["p_target"] == 0.5
    assert summary["tar_at_far"] == {"0.001": 1.0, "0.0001": 1.0}
    assert summary["n_target"] == 2
    assert summary["n_non_target"] == 2


# ------------------------------------------------------------------ centroids


def test_unit_vector_rejects_unusable() -> None:
    assert unit_vector([3.0, 4.0]) == pytest.approx((0.6, 0.8))
    assert unit_vector([0.0, 0.0]) is None
    assert unit_vector([math.nan, 1.0]) is None
    assert unit_vector([]) is None


def test_cosine_similarity() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 1.0]) == pytest.approx(math.sqrt(0.5))
    assert cosine_similarity([1.0], [1.0, 0.0]) is None


def test_centroids_from_gallery() -> None:
    centroids = centroids_from_gallery(
        {
            "a": [[1.0, 0.0], [0.0, 1.0]],
            "b": [[2.0, 0.0]],
            "bad": [[0.0, 0.0], [math.inf, 1.0]],
            "mixed": [[1.0, 0.0], [1.0, 0.0, 0.0]],
        }
    )
    assert centroids["a"] == pytest.approx((math.sqrt(0.5), math.sqrt(0.5)))
    assert centroids["b"] == pytest.approx((1.0, 0.0))
    assert "bad" not in centroids
    assert centroids["mixed"] == pytest.approx((1.0, 0.0))


def test_build_verification_trials_counts_and_skips() -> None:
    centroids = centroids_from_gallery({"a": [[1.0, 0.0]], "b": [[0.0, 1.0]]})
    trials = build_verification_trials(
        centroids,
        [
            ("a", [1.0, 0.0]),
            ("carol", [0.0, 1.0]),  # unenrolled label: non-targets only
            ("a", [1.0, 0.0, 0.0]),  # dimension mismatch: pairs skipped
        ],
    )
    assert trials.target == pytest.approx((1.0,))
    assert trials.non_target == pytest.approx((0.0, 0.0, 1.0))
    assert trials.skipped_pairs == 2
    assert trials.available


# ------------------------------------------------------- purity / ASD linkage


def test_cluster_purity_hand_computed() -> None:
    assignments = [
        ("c1", "a"),
        ("c1", "a"),
        ("c1", "b"),
        ("c2", "b"),
        ("c2", "b"),
        ("c2", "a"),
    ]
    assert cluster_purity(assignments) == pytest.approx(4 / 6)
    details = cluster_purity_details(assignments)
    assert details["n_items"] == 6
    assert details["clusters"] == {
        "c1": {
            "size": 3,
            "majority_label": "a",
            "majority_count": 2,
            "purity": pytest.approx(2 / 3),
        },
        "c2": {
            "size": 3,
            "majority_label": "b",
            "majority_count": 2,
            "purity": pytest.approx(2 / 3),
        },
    }


def test_cluster_purity_empty_is_none() -> None:
    assert cluster_purity([]) is None
    assert cluster_purity_details([])["purity"] is None


def test_asd_turn_link_accuracy_hand_computed() -> None:
    links = [("moran", "moran"), ("moran", "danny"), ("danny", None), (None, "moran")]
    assert asd_turn_link_accuracy(links) == pytest.approx(1 / 3)
    summary = asd_turn_link_summary(links)
    assert summary["n_evaluated"] == 3
    assert summary["n_correct"] == 1
    assert summary["n_linked"] == 2


def test_asd_turn_link_empty_is_none() -> None:
    assert asd_turn_link_accuracy([]) is None
    assert asd_turn_link_accuracy([(None, "moran")]) is None


# --------------------------------------------------------------------- labels


def test_parse_labels_brief_example() -> None:
    labels = parse_labels({"voice": {"mic:moran": "moran"}, "face": {"angle:c1": "moran"}})
    assert labels == LabelMaps(voice={"mic:moran": "moran"}, face={"angle:c1": "moran"})


def test_parse_labels_missing_sections_default_empty() -> None:
    assert parse_labels({}) == LabelMaps()
    assert parse_labels({"voice": {"mic:a": "a"}}).face == {}


@pytest.mark.parametrize(
    "payload",
    [
        ["not", "an", "object"],
        {"voices": {}},
        {"voice": ["mic:a"]},
        {"voice": {"mic:a": ""}},
        {"voice": {"mic:a": 3}},
        {"face": {"": "moran"}},
    ],
)
def test_parse_labels_rejects_malformed(payload: object) -> None:
    with pytest.raises(ValueError):
        parse_labels(payload)


def test_load_labels_file(tmp_path: Path) -> None:
    path = tmp_path / "labels.json"
    path.write_text(json.dumps({"voice": {"mic:moran": "moran"}}), encoding="utf-8")
    labels = eval_episode.load_labels_file(path)
    assert labels.voice == {"mic:moran": "moran"}

    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        eval_episode.load_labels_file(path)


# ----------------------------------------------------------------- report core


def _report(**overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "turns": [
            eval_episode.TurnRow(cluster="mic:a", face_track_id="track-1", asd_score=0.9),
            eval_episode.TurnRow(cluster="mic:b", face_track_id="track-1"),
        ],
        "face_tracks": [
            eval_episode.FaceTrackRow(id="track-1", cluster="angle:c1", embedding=(1.0, 0.0)),
            eval_episode.FaceTrackRow(id="track-2", cluster="angle:c2", embedding=(0.0, 1.0)),
        ],
        "voice_entries": [
            {"cluster": "mic:a", "model": "test-voice", "dim": 2, "vector": [1.0, 0.0]},
            {"cluster": "mic:b", "model": "test-voice", "dim": 2, "vector": [0.0, 1.0]},
        ],
        "voice_gallery": {"alice": [[1.0, 0.0]], "bob": [[0.0, 1.0]]},
        "face_gallery": {"alice": [[1.0, 0.0]], "bob": [[0.0, 1.0]]},
        "labels": LabelMaps(
            voice={"mic:a": "alice", "mic:b": "bob"},
            face={"angle:c1": "alice", "angle:c2": "bob"},
        ),
        "voice_model": "test-voice",
        "voice_dimension": 2,
        "asd_present": True,
    }
    kwargs.update(overrides)
    return dict(eval_episode.build_report("episode-1", **kwargs))


def test_build_report_populated_sections() -> None:
    report = _report()
    voice = report["voice"]
    assert voice["status"] == "ok"
    assert voice["eer"] == 0.0
    assert voice["min_dcf"] == 0.0
    assert voice["tar_at_far"] == {"0.001": 1.0, "0.0001": 1.0}
    assert voice["n_target"] == 2
    assert voice["n_non_target"] == 2
    assert report["face"]["status"] == "ok"
    # CLI labels are cluster-derived, so the report carries consistency
    # with a caveat, never a tautological cluster_purity field.
    for section in (report["voice"], report["face"]):
        assert "cluster_purity" not in section
        consistency = section["label_map_consistency"]
        assert consistency["value"] == 1.0
        assert "not cluster purity" in consistency["caveat"]
    # Second turn links to alice's track but bob speaks: 1 of 2 correct.
    asd = report["asd"]
    assert asd["status"] == "ok"
    assert asd["accuracy"] == pytest.approx(0.5)
    assert asd["n_evaluated"] == 2
    assert asd["n_linked_turns"] == 2
    assert asd["n_scored_turns"] == 1
    assert report["counts"] == {"turns": 2, "face_tracks": 2, "voiceprint_entries": 2}


def test_build_report_face_skipped_unlabeled() -> None:
    report = _report(labels=LabelMaps(voice={"mic:a": "alice", "mic:b": "bob"}))
    assert report["voice"]["status"] == "ok"
    face = report["face"]
    assert face["status"] == "skipped"
    assert any("unlabeled" in reason for reason in face["skipped"])
    assert "eer" not in face
    asd = report["asd"]
    assert asd["status"] == "skipped"
    # A skipped ASD section emits only raw counts: no label-resolved rates
    # that would read 0.0 purely because face labels are absent.
    for key in ("accuracy", "link_rate", "n_correct", "n_linked"):
        assert key not in asd
    assert asd["n_evaluated"] == 2
    assert asd["n_linked_turns"] == 2
    assert asd["n_scored_turns"] == 1


def test_build_report_asd_skipped_without_artifact_emits_no_rates() -> None:
    report = _report(asd_present=False)
    asd = report["asd"]
    assert asd["status"] == "skipped"
    assert "missing asd.json" in asd["skipped"]
    for key in ("accuracy", "link_rate", "n_correct", "n_linked"):
        assert key not in asd


def test_build_report_face_consistency_detects_conflicting_track_labels() -> None:
    report = _report(
        face_tracks=[
            eval_episode.FaceTrackRow(id="track-1", cluster="angle:c1", embedding=(1.0, 0.0)),
            eval_episode.FaceTrackRow(id="track-2", cluster="angle:c1", embedding=(0.0, 1.0)),
        ],
        labels=LabelMaps(voice={"mic:a": "alice", "mic:b": "bob"}, face={}),
        face_labels_by_track={"track-1": "alice", "track-2": "bob"},
    )
    consistency = report["face"]["label_map_consistency"]
    assert consistency["value"] == pytest.approx(0.5)
    assert consistency["n_labelled_tracks"] == 2
    assert "cluster_purity" not in report["face"]


def test_build_report_no_gallery_is_skipped_not_fabricated() -> None:
    report = _report(voice_gallery={}, face_gallery={})
    assert report["voice"]["status"] == "skipped"
    assert "no show voiceprints" in report["voice"]["skipped"]
    assert "no faceprints" in report["face"]["skipped"]


def test_build_report_missing_voiceprints_artifact() -> None:
    report = _report(voice_entries=None)
    assert report["voice"]["status"] == "skipped"
    assert "missing voiceprints.json" in report["voice"]["skipped"]


def test_build_report_face_skips_mismatched_embedding_model() -> None:
    report = _report(
        face_tracks=[
            eval_episode.FaceTrackRow(
                id="track-1",
                cluster="angle:c1",
                embedding=(1.0, 0.0),
                embedding_model="arcface",
                embedding_dim=512,
            ),
            eval_episode.FaceTrackRow(
                id="track-2",
                cluster="angle:c2",
                embedding=(0.0, 1.0),
                embedding_model="sface",
                embedding_dim=128,
            ),
        ],
        face_model="sface",
    )
    face = report["face"]
    assert face["n_queries"] == 1
    assert "track embedding model mismatch" in face["skipped"]


def test_build_report_face_legacy_none_model_accepted_only_for_sface() -> None:
    tracks = [
        eval_episode.FaceTrackRow(id="track-1", cluster="angle:c1", embedding=(1.0, 0.0)),
        eval_episode.FaceTrackRow(id="track-2", cluster="angle:c2", embedding=(0.0, 1.0)),
    ]
    accepted = _report(face_tracks=tracks, face_model="sface")
    assert accepted["face"]["status"] == "ok"
    assert "track embedding model mismatch" not in accepted["face"]["skipped"]

    rejected = _report(face_tracks=tracks, face_model="arcface")
    assert rejected["face"]["status"] == "skipped"
    assert rejected["face"]["n_queries"] == 0
    assert "track embedding model mismatch" in rejected["face"]["skipped"]


def test_build_report_face_skips_wrong_raw_embedding_dim() -> None:
    report = _report(
        face_tracks=[
            eval_episode.FaceTrackRow(
                id="track-1",
                cluster="angle:c1",
                embedding=(1.0, 0.0),
                embedding_model="sface",
                embedding_dim=512,
            ),
            eval_episode.FaceTrackRow(
                id="track-2",
                cluster="angle:c2",
                embedding=(0.0, 1.0),
                embedding_model="sface",
                embedding_dim=128,
            ),
        ],
        face_model="sface",
    )
    face = report["face"]
    assert face["n_queries"] == 1
    assert "track embedding model mismatch" in face["skipped"]


def test_build_report_never_echoes_vectors() -> None:
    rendered = json.dumps(_report())
    assert "1.0, 0.0" not in rendered
    assert "[1.0, 0.0]" not in rendered
