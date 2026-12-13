"""The worker-consolidation harness must time arms from its own requests.

A rerun resets the job row in place, so ``created_at`` keeps the original
creation time: timing a queue wait from it made a repeat arm look instant or
hours long. The harness stamps each request and measures from that.
"""

from __future__ import annotations

from datetime import UTC, datetime

from tools.worker_experiment import _summarise


def _row(
    kind: str,
    *,
    requested_at: str,
    started_at: str | None,
    finished_at: str | None,
    created_at: str = "2026-12-12T17:00:00+00:00",
) -> dict[str, object]:
    return {
        "id": f"job-{kind}",
        "requested_kind": kind,
        "status": "succeeded" if finished_at else "queued",
        "message": "",
        "requested_at": requested_at,
        "started_at": started_at,
        "finished_at": finished_at,
        "created_at": created_at,
    }


def _summary(rows: list[dict[str, object]]) -> dict:
    return _summarise(
        arm="A",
        rep=1,
        rows={str(row["id"]): row for row in rows},
        peaks={},
        logs={},
        started_at=datetime.now(UTC),
        timed_out=False,
    )


def test_queue_wait_starts_at_the_request_not_the_row_creation() -> None:
    rows = [
        _row(
            "detect_faces",
            requested_at="2026-12-12T18:00:00+00:00",
            started_at="2026-12-12T18:00:30+00:00",
            finished_at="2026-12-12T18:00:40+00:00",
        ),
        _row(
            "gc_exports",
            requested_at="2026-12-12T18:00:00+00:00",
            started_at="2026-12-12T18:01:00+00:00",
            finished_at="2026-12-12T18:01:05+00:00",
        ),
    ]

    summary = _summary(rows)

    assert summary["short_queue_wait_s"]["samples"] == [30.0, 60.0]
    # makespan runs from the first request to the last finish, so the old row
    # creation time (17:00) cannot inflate it to an hour.
    assert summary["makespan_s"] == 65.0


def test_a_clock_skewed_start_never_reports_a_negative_wait() -> None:
    rows = [
        _row(
            "detect_faces",
            requested_at="2026-12-12T18:00:02+00:00",
            started_at="2026-12-12T18:00:00+00:00",
            finished_at="2026-12-12T18:00:09+00:00",
        )
    ]

    summary = _summary(rows)

    assert summary["short_queue_wait_s"]["samples"] == [0.0]
