"""Calibration harness tests on synthetic stored scores (no media)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "tools" / "calibrate_asd.py"
_spec = importlib.util.spec_from_file_location("calibrate_asd", _PATH)
assert _spec is not None and _spec.loader is not None
cal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cal)


def _fixture() -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Two turns; speaker track scores high inside its turn only."""

    asd = {
        "fps": 25,
        "tracks": [
            {
                "track_id": "track-a",
                "start_s": 0.0,
                "end_s": 2.0,
                "fps": 25,
                "frame_scores": [0.05, 0.9, 0.9, 0.9, 0.05] * 5 + [0.05] * 25,
            },
            {
                "track_id": "track-b",
                "start_s": 0.0,
                "end_s": 2.0,
                "fps": 25,
                "frame_scores": [0.05] * 25 + [0.05, 0.85, 0.85, 0.85, 0.05] * 5,
            },
            {
                "track_id": "track-legacy",
                "frame_scores": [0.99] * 50,
            },
        ],
    }
    turns = [
        {"cluster": "mic:alice", "start_s": 0.04, "end_s": 0.16},
        {"cluster": "mic:bob", "start_s": 1.04, "end_s": 1.16},
    ]
    tracks = [
        {
            "track_id": "track-a",
            "person": "Alice",
            "w": 0.02,
            "frame_width": 1920,
            "detections": [0.1, 1.1],
        },
        {
            "track_id": "track-b",
            "person": "Bob",
            "w": 0.1,
            "frame_width": 1920,
            "detections": [5.0],
        },
    ]
    return asd, turns, tracks


def test_calibrate_separable_fixture() -> None:
    asd, turns, tracks = _fixture()
    report = cal.calibrate(
        asd, turns, tracks, {"mic:alice": "Alice", "mic:bob": "Bob"}
    )

    assert report["legacy_entries_excluded"] == 1
    assert report["counts"]["turns_scored"] == 2
    assert report["counts"]["positives"] == 2
    assert report["counts"]["rows"] == 4
    assert report["ap"] == pytest.approx(1.0)
    assert report["linkage"] == {
        "scored_turns": 2,
        "linked_turns": 2,
        "fraction": pytest.approx(1.0),
    }
    assert report["best_f1_floor"] == pytest.approx(0.5)
    assert report["preliminary_floor"] == pytest.approx(0.5)
    assert report["recommended_floor"] == pytest.approx(0.5)
    assert "clamped to the brief band" in report["floor_rationale"]
    assert report["best"]["f1"] == pytest.approx(1.0)

    width = report["strata"]["width"]
    # track-a: 0.02 * 1920 = 38.4 px; track-b: 192 px.
    assert width["<64"]["rows"] == 2
    assert width[">128"]["rows"] == 2
    visibility = report["strata"]["visibility"]
    assert visibility["determinable_rows"] == 4
    assert visibility["visible"]["rows"] == 2


def test_calibrate_rejects_malformed_asd() -> None:
    with pytest.raises(ValueError, match="tracks list"):
        cal.calibrate({"tracks": "nope"}, [], [])
    with pytest.raises(ValueError, match="frame_scores"):
        cal.calibrate(
            {"tracks": [{"track_id": "t", "start_s": 0.0, "frame_scores": "x"}]},
            [],
            [],
        )


def test_build_rows_matches_brute_force_reference() -> None:
    """Bisect row building must equal a naive full-scan reference."""

    rng = np.random.default_rng(7)
    entries = [
        {
            "track_id": f"track-{index}",
            "start_s": 0.0,
            "fps": 25.0,
            "frame_scores": [float(v) for v in rng.random(200)],
        }
        for index in range(3)
    ]
    turns = [
        {"person": person, "start_s": float(start), "end_s": float(start) + 0.7}
        for person, start in (
            ("A", 0.13),
            ("B", 1.71),
            ("A", 3.33),
            ("C", 5.05),
            ("B", 6.62),
        )
    ]
    tracks = [
        {"track_id": "track-0", "person": "A", "w": 0.05, "frame_width": 1920},
        {"track_id": "track-1", "person": "B", "w": 0.05, "frame_width": 1920},
        {"track_id": "track-2", "person": None, "w": 0.05, "frame_width": 1920},
    ]

    rows, counts = cal.build_rows(entries, turns, tracks, {})

    series = {}
    for entry in entries:
        smoothed = cal.smooth(entry["frame_scores"])
        series[entry["track_id"]] = [
            (entry["start_s"] + i / entry["fps"], min(1.0, max(0.0, s)))
            for i, s in enumerate(smoothed)
        ]
    persons = {item["track_id"]: item["person"] for item in tracks}
    expected = {}
    for turn_index, turn in enumerate(turns):
        for track_id, points in series.items():
            in_turn = [
                score
                for ts, score in points
                if turn["start_s"] <= ts <= turn["end_s"]
            ]
            if in_turn:
                expected[(turn_index, track_id)] = (
                    max(in_turn),
                    1 if persons[track_id] == turn["person"] else 0,
                )
    got = {
        (row["turn_index"], row["track_id"]): (row["score"], row["label"])
        for row in rows
    }
    assert counts["rows"] == len(expected) == len(got)
    for key, (score, label) in expected.items():
        got_score, got_label = got[key]
        assert got_score == pytest.approx(score)
        assert got_label == label


def test_smooth_matches_production_median_rule() -> None:
    assert cal.smooth([0.0, 10.0, 0.0, 10.0, 0.0], 3) == [5.0, 0.0, 10.0, 0.0, 5.0]
    assert cal.smooth([0.5], 5) == [0.5]
    with pytest.raises(ValueError, match="at least 1"):
        cal.smooth([0.5], 0)


def test_average_precision_hand_computed() -> None:
    rows = [
        {"score": 0.9, "label": 1, "track_id": "a", "turn_index": 0},
        {"score": 0.8, "label": 0, "track_id": "b", "turn_index": 0},
        {"score": 0.7, "label": 1, "track_id": "a", "turn_index": 1},
    ]
    # Hits at ranks 1 and 3: AP = (1/1 + 2/3) / 2 = 5/6.
    assert cal.average_precision(rows) == pytest.approx(5 / 6)
    assert cal.average_precision([rows[1]]) is None
