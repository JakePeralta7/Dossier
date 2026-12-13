"""Calibrate the ASD decision floor from stored frame scores and mic truth.

Tools-only harness (never imported by the app runtime): given an
analysis/asd.json payload (per-entry start_s/end_s/fps/frame_scores,
legacy timestampless entries excluded and counted), speaker turns whose
speaker is mic-confirmed, and face-track metadata (person, normalised
width, frame width, optional detection timestamps), it scores every
(turn, candidate face track) pair the way production fusion does
(5-frame median smoothing, max in-turn frame), then reports AP and
F1-vs-floor overall and stratified by face width (<64 / 64-128 /
>128 px) and by visible-vs-off-camera where detection timestamps make
that determinable, plus the linkage statistic: the fraction of scored
turns whose top-ASD track belongs to the mic-confirmed speaker.

The recommended floor is written to the JSON report only. There is no
existing ASD calibration path that reads a fitted floor back
(app.services.thresholds resolves voice/face match gates only), so
storing it into a model row would invent a scheme nothing consumes;
wiring a resolver is left to the follow-up fusion task.

Input shapes (JSON):
  asd:     {"tracks": [{"track_id", "start_s", "end_s", "fps",
                        "frame_scores": [...]}, ...]}
           Repeated track_id entries (sampled windows) are allowed.
  turns:   [{"start_s", "end_s", "cluster"|"speaker"|"person"}, ...]
  tracks:  [{"track_id", "person"|null, "w", "frame_width",
             "detections": [ts, ...] (optional)}, ...]
  speaker map (optional): {"mic:illor": "Illor", ...} turn cluster ->
           person, applied before the turn's own speaker/person field.

Usage:
  uv run python tools/calibrate_asd.py --asd asd.json --turns turns.json \
      --tracks tracks.json [--speaker-map map.json] --out report.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
from typing import Any

SMOOTHING_FRAMES = 5  # production decision-time default (centred +-2)
WIDTH_BINS: tuple[tuple[str, float, float], ...] = (
    ("<64", 0.0, 64.0),
    ("64-128", 64.0, 128.0),
    (">128", 128.0, math.inf),
)
# A detection within this many seconds of the turn counts as visible.
VISIBILITY_GAP_S = 2.0


def smooth(scores: list[float], window: int = SMOOTHING_FRAMES) -> list[float]:
    """Centred median smoothing mirroring production turn fusion."""

    if window < 1:
        raise ValueError("smoothing window must be at least 1")
    if window == 1 or len(scores) <= 1:
        return list(scores)
    half = window // 2
    out: list[float] = []
    for index in range(len(scores)):
        start = max(0, index - half)
        end = min(len(scores), index - half + window)
        out.append(float(statistics.median(scores[start:end])))
    return out


def load_asd_entries(payload: Any) -> tuple[list[dict[str, Any]], int]:
    """Validate the payload; return (timestamped entries, legacy count)."""

    if not isinstance(payload, dict) or not isinstance(payload.get("tracks"), list):
        raise ValueError("asd payload must contain a tracks list")
    entries: list[dict[str, Any]] = []
    legacy = 0
    for raw in payload["tracks"]:
        if not isinstance(raw, dict) or "track_id" not in raw:
            raise ValueError("asd track entry without track_id")
        scores = raw.get("frame_scores")
        if not isinstance(scores, list) or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in scores
        ):
            raise ValueError("asd track entry without numeric frame_scores")
        if "start_s" not in raw:
            legacy += 1
            continue
        start_s = raw["start_s"]
        if isinstance(start_s, bool) or not isinstance(start_s, (int, float)):
            raise ValueError("asd track entry with invalid start_s")
        fps = raw.get("fps", 25)
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or fps <= 0:
            raise ValueError("asd track entry with invalid fps")
        entries.append(
            {
                "track_id": str(raw["track_id"]),
                "start_s": float(start_s),
                "fps": float(fps),
                "frame_scores": [float(v) for v in scores],
            }
        )
    return entries, legacy


def _turn_speaker(turn: dict[str, Any], speaker_map: dict[str, str]) -> str | None:
    cluster = turn.get("cluster")
    if isinstance(cluster, str) and cluster in speaker_map:
        return speaker_map[cluster]
    for field in ("person", "speaker"):
        value = turn.get(field)
        if isinstance(value, str) and value:
            return value
    return str(cluster) if cluster is not None else None


def _width_bin(width_px: float | None) -> str | None:
    if width_px is None:
        return None
    if width_px < 64.0:
        return "<64"
    if width_px <= 128.0:
        return "64-128"
    return ">128"


def build_rows(
    entries: list[dict[str, Any]],
    turns: list[dict[str, Any]],
    tracks_meta: list[dict[str, Any]],
    speaker_map: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Score (turn, track) pairs; return rows plus coverage counts."""

    meta: dict[str, dict[str, Any]] = {}
    for item in tracks_meta:
        if isinstance(item, dict) and "track_id" in item:
            meta[str(item["track_id"])] = item

    # Per-track (timestamp, smoothed score) series, smoothed per entry
    # segment so sampled windows never blend across their gaps.
    series: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for entry in entries:
        smoothed = smooth(entry["frame_scores"])
        fps = entry["fps"]
        for index, score in enumerate(smoothed):
            series[entry["track_id"]].append(
                (entry["start_s"] + index / fps, min(1.0, max(0.0, score)))
            )
    for track_series in series.values():
        track_series.sort()
    starts: dict[str, list[float]] = {
        track_id: [ts for ts, _score in track_series]
        for track_id, track_series in series.items()
    }

    rows: list[dict[str, Any]] = []
    scored_turns = 0
    linked_turns = 0
    for turn_index, turn in enumerate(turns):
        start_s = float(turn["start_s"])
        end_s = float(turn["end_s"])
        speaker = _turn_speaker(turn, speaker_map)
        candidates: list[dict[str, Any]] = []
        for track_id, track_series in series.items():
            # Bisect the sorted series instead of scanning every point:
            # per-turn cost is O(log n + in-turn frames), so a full
            # episode of chunked scores stays feasible.
            lo = bisect_left(starts[track_id], start_s)
            hi = bisect_right(starts[track_id], end_s)
            if hi <= lo:
                continue
            in_turn = [score for _ts, score in track_series[lo:hi]]
            info = meta.get(track_id, {})
            person = info.get("person")
            width = info.get("w")
            frame_width = info.get("frame_width")
            width_px = (
                float(width) * float(frame_width)
                if isinstance(width, (int, float))
                and isinstance(frame_width, (int, float))
                else None
            )
            detections = info.get("detections")
            visible: bool | None = None
            if isinstance(detections, list):
                visible = any(
                    isinstance(ts, (int, float))
                    and start_s - VISIBILITY_GAP_S <= float(ts) <= end_s + VISIBILITY_GAP_S
                    for ts in detections
                )
            candidates.append(
                {
                    "turn_index": turn_index,
                    "track_id": track_id,
                    "score": max(in_turn),
                    "label": 1
                    if person is not None and speaker is not None and person == speaker
                    else 0,
                    "person": person,
                    "speaker": speaker,
                    "width_px": width_px,
                    "width_bin": _width_bin(width_px),
                    "visible": visible,
                }
            )
        if not candidates:
            continue
        scored_turns += 1
        top = max(candidates, key=lambda c: (c["score"],))
        # Deterministic linkage tie-break: smallest track_id among maxima.
        best_score = top["score"]
        leaders = [c for c in candidates if c["score"] == best_score]
        top = min(leaders, key=lambda c: c["track_id"])
        if top["label"] == 1:
            linked_turns += 1
        rows.extend(candidates)

    counts = {
        "turns_total": len(turns),
        "turns_scored": scored_turns,
        "turns_unscored": len(turns) - scored_turns,
        "rows": len(rows),
        "positives": sum(r["label"] for r in rows),
        "linked_turns": linked_turns,
    }
    return rows, counts


def average_precision(rows: list[dict[str, Any]]) -> float | None:
    """Rank-based AP (deterministic order); None without positives."""

    positives = sum(r["label"] for r in rows)
    if positives == 0:
        return None
    ranked = sorted(rows, key=lambda r: (-r["score"], r["track_id"], r["turn_index"]))
    hits = 0
    total = 0.0
    for rank, row in enumerate(ranked, start=1):
        if row["label"] == 1:
            hits += 1
            total += hits / rank
    return total / positives


def sweep(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Precision/recall/F1 per floor on a bounded 0.01 grid (0.01..0.99).

    Single sorted pass: rows are sorted once by descending score and
    admitted incrementally as the descending floors pass them, so the
    sweep is O(N log N + floors) instead of rescanning per floor.
    """

    ranked = sorted(rows, key=lambda r: -float(r["score"]))
    total_positives = sum(1 for r in rows if r["label"] == 1)
    tp = 0
    fp = 0
    index = 0
    out: list[dict[str, Any]] = []
    for step in range(99, 0, -1):
        floor = round(0.01 * step, 10)
        while index < len(ranked) and float(ranked[index]["score"]) >= floor:
            if ranked[index]["label"] == 1:
                tp += 1
            else:
                fp += 1
            index += 1
        fn = total_positives - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        out.append(
            {
                "floor": floor,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    out.reverse()
    return out


# Brief band for a preliminary per-show ASD floor.
PRELIMINARY_BAND: tuple[float, float] = (0.35, 0.55)


def preliminary_floor(best_f1_floor: float | None) -> float | None:
    """Clamp the unconstrained best-F1 floor into the brief band."""

    if best_f1_floor is None:
        return None
    low, high = PRELIMINARY_BAND
    return min(high, max(low, best_f1_floor))


def recommend_floor(sweep_rows: list[dict[str, Any]]) -> float | None:
    """Best-F1 floor; ties break by precision, then closeness to 0.5."""

    if not sweep_rows:
        return None
    best = max(
        sweep_rows,
        key=lambda r: (r["f1"], r["precision"], -abs(r["floor"] - 0.5)),
    )
    return float(best["floor"])


def _stratum(rows: list[dict[str, Any]]) -> dict[str, Any]:
    sw = sweep(rows)
    best = recommend_floor(sw)
    preliminary = preliminary_floor(best)
    best_row = next((r for r in sw if r["floor"] == best), None)
    return {
        "rows": len(rows),
        "positives": sum(r["label"] for r in rows),
        "ap": average_precision(rows),
        "best_f1_floor": best,
        "preliminary_floor": preliminary,
        "recommended_floor": preliminary,
        "best": best_row,
    }


def calibrate(
    asd_payload: Any,
    turns: list[dict[str, Any]],
    tracks_meta: list[dict[str, Any]],
    speaker_map: dict[str, str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Full report dict for one episode's stored scores and mic truth."""

    entries, legacy = load_asd_entries(asd_payload)
    rows, counts = build_rows(entries, turns, tracks_meta, speaker_map or {})
    overall_sweep = sweep(rows)
    best_f1 = recommend_floor(overall_sweep)
    preliminary = preliminary_floor(best_f1)
    best_row = next((r for r in overall_sweep if r["floor"] == best_f1), None)
    rationale = (
        f"preliminary floor {preliminary} is the unconstrained best-F1 "
        f"floor {best_f1} clamped to the brief band "
        f"{PRELIMINARY_BAND[0]}-{PRELIMINARY_BAND[1]}; fit on "
        f"{counts['turns_scored']} scored turns ({counts['rows']} "
        f"turn-track rows, {counts['positives']} positives) from a "
        "sampled replay, so treat as preliminary and refit on "
        "full-episode chunked scores (Task 3)."
    )

    width_strata: dict[str, Any] = {}
    for name, _low, _high in WIDTH_BINS:
        width_strata[name] = _stratum([r for r in rows if r["width_bin"] == name])
    width_strata["unknown"] = _stratum([r for r in rows if r["width_bin"] is None])

    visible_rows = [r for r in rows if r["visible"] is not None]
    visibility: dict[str, Any] = {
        "determinable_rows": len(visible_rows),
        "undeterminable_rows": len(rows) - len(visible_rows),
        "visible": _stratum([r for r in visible_rows if r["visible"]]),
        "off_camera": _stratum([r for r in visible_rows if not r["visible"]]),
    }

    scored = counts["turns_scored"]
    return {
        "counts": counts,
        "legacy_entries_excluded": legacy,
        "ap": average_precision(rows),
        "best_f1_floor": best_f1,
        "preliminary_floor": preliminary,
        "recommended_floor": preliminary,
        "floor_rationale": rationale,
        "best": best_row,
        "sweep": overall_sweep,
        "linkage": {
            "scored_turns": scored,
            "linked_turns": counts["linked_turns"],
            "fraction": (counts["linked_turns"] / scored) if scored else None,
        },
        "strata": {"width": width_strata, "visibility": visibility},
        "metadata": metadata or {},
        "threshold_storage": (
            "recommendation_only_no_asd_calibration_path"
        ),
    }


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asd", required=True, type=Path)
    parser.add_argument("--turns", required=True, type=Path)
    parser.add_argument("--tracks", required=True, type=Path)
    parser.add_argument("--speaker-map", type=Path, default=None)
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    turns_raw = _load_json(args.turns)
    tracks_raw = _load_json(args.tracks)
    if not isinstance(turns_raw, list) or not isinstance(tracks_raw, list):
        parser.error("--turns and --tracks must contain JSON lists")
    speaker_map: dict[str, str] = {}
    if args.speaker_map is not None:
        loaded = _load_json(args.speaker_map)
        if not isinstance(loaded, dict):
            parser.error("--speaker-map must contain a JSON object")
        speaker_map = {str(k): str(v) for k, v in loaded.items()}

    metadata: dict[str, Any] = {}
    if args.metadata is not None:
        loaded_meta = _load_json(args.metadata)
        if not isinstance(loaded_meta, dict):
            parser.error("--metadata must contain a JSON object")
        metadata = loaded_meta
    report = calibrate(
        _load_json(args.asd), turns_raw, tracks_raw, speaker_map, metadata
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    counts = report["counts"]
    linkage = report["linkage"]
    print(
        "ASD calibration: "
        f"turns scored {counts['turns_scored']}/{counts['turns_total']}, "
        f"rows {counts['rows']} (positives {counts['positives']}), "
        f"AP {report['ap']}, best-F1 floor {report['best_f1_floor']}, "
        f"preliminary floor {report['preliminary_floor']}, "
        f"linkage {linkage['linked_turns']}/{linkage['scored_turns']} "
        f"({linkage['fraction']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
