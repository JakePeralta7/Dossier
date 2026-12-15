"""Measured worker-consolidation experiment harness (dev only).

Runs one arm/repetition of the experiment described in
``C:/Users/eladl/.opencode/plan/worker-consolidation-experiment.md`` against a
live stack, using the same HTTP API the UI uses. It does not create shows or
seasons: pass an existing disposable show and season, and a short media file.

What it does per invocation:

1. uploads a fresh disposable episode from ``--media`` (or reuses
   ``--episode-id``);
2. optionally waits until the episode has no queued/running job, so the
   upload's automatic analysis does not overlap the measured workload;
3. enqueues a fixed mixed workload in a fixed order (occupier kinds first,
   then short CPU kinds, then ASR);
4. polls the job rows and samples ``docker stats`` for the worker containers;
5. writes one JSON record (per-job timings, peaks, lock-loss counts) under
   ``--out`` and prints a summary;
6. optionally deletes the disposable episode.

Example::

    uv run --extra dev python tools/worker_experiment.py --arm A --rep 1 \
        --show-id <show> --season-id <season> --media tiny.mp4 \
        --containers dossier-worker-1,dossier-worker-gpu-1 --delete-episode
"""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

TERMINAL = frozenset({"succeeded", "failed", "cancelled"})
ACTIVE = frozenset({"queued", "running"})

# Short CPU kinds: every one of these competes with the occupier for a worker
# slot. Episode-scoped ones need the episode id; maintenance sweeps do not.
SHORT_KINDS: dict[str, bool] = {
    "detect_faces": True,
    "export_labels": True,
    "gc_exports": False,
    "reconcile_jobs": False,
}

ASR_KIND = "transcribe"
DEFAULT_OCCUPIERS = "analyze_episode"


# ---------------------------------------------------------------- helpers


def _duration(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    try:
        return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
    except ValueError:
        return None


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = round((pct / 100.0) * (len(ordered) - 1))
    return ordered[max(0, min(len(ordered) - 1, index))]


def _mem_mib(text: str) -> float:
    """Parse docker's ``"123.4MiB / 6GiB"`` memory usage into MiB."""

    used = text.split("/")[0].strip()
    units = {"B": 1 / 1024**2, "KiB": 1 / 1024, "MiB": 1.0, "GiB": 1024.0, "TiB": 1024.0**2}
    for unit in ("TiB", "GiB", "MiB", "KiB", "B"):
        if used.endswith(unit):
            return float(used[: -len(unit)]) * units[unit]
    return 0.0


def _docker(*args: str) -> str:
    try:
        proc = subprocess.run(
            ["docker", *args],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=60,
            check=False,
        )
    except OSError, subprocess.TimeoutExpired:
        return ""
    return proc.stdout or ""


# ---------------------------------------------------------------- sampling


@dataclass
class StatsSampler:
    """Sample RSS/CPU of the worker containers while the workload runs."""

    containers: list[str]
    interval_s: float = 5.0
    samples: list[dict[str, Any]] = field(default_factory=list)
    _stop: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None

    def start(self) -> None:
        if not self.containers:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=30)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.samples.extend(self._sample_once())

    def _sample_once(self) -> list[dict[str, Any]]:
        existing = set(_docker("ps", "--format", "{{.Names}}").split())
        wanted = [name for name in self.containers if name in existing]
        if not wanted:
            return []
        rows: list[dict[str, Any]] = []
        for name in wanted:
            output = _docker(
                "stats",
                "--no-stream",
                "--format",
                "{{.MemUsage}}|{{.CPUPerc}}",
                name,
            ).strip()
            if not output:
                continue
            mem, _, cpu = output.partition("|")
            rows.append({"container": name, "mem_mib": _mem_mib(mem), "cpu_pct": cpu.strip()})
        return rows

    def peaks(self) -> dict[str, dict[str, float]]:
        peaks: dict[str, dict[str, float]] = {}
        for row in self.samples:
            entry = peaks.setdefault(row["container"], {"peak_mem_mib": 0.0, "peak_cpu_pct": 0.0})
            entry["peak_mem_mib"] = max(entry["peak_mem_mib"], float(row["mem_mib"]))
            cpu = row["cpu_pct"].rstrip("%")
            try:
                entry["peak_cpu_pct"] = max(entry["peak_cpu_pct"], float(cpu))
            except ValueError:
                continue
        return peaks


def _log_counts(container: str, since: str) -> dict[str, int]:
    """Count GPU-lease incidents in one container's logs since ``since``."""

    output = _docker("logs", "--since", since, container)
    return {
        "lost_lock": output.count("lost GPU lock"),
        "gpu_busy": output.count("GpuBusyError") + output.count("GPU 0 is busy"),
    }


# ---------------------------------------------------------------- API calls


def _list_episode_jobs(client: httpx.Client, episode_id: str) -> list[dict[str, Any]]:
    response = client.get("/api/jobs", params={"episode_id": episode_id, "limit": 500})
    response.raise_for_status()
    return list(response.json()["items"])


def _wait_idle(client: httpx.Client, episode_id: str, deadline: float, poll_s: float) -> bool:
    while time.monotonic() < deadline:
        active = [job for job in _list_episode_jobs(client, episode_id) if job["status"] in ACTIVE]
        if not active:
            return True
        time.sleep(poll_s)
    return False


def _upload_episode(
    client: httpx.Client, show_id: str, season_id: str, media: Path, title: str
) -> str:
    with media.open("rb") as handle:
        response = client.post(
            f"/api/shows/{show_id}/episodes/upload",
            files=[("files", (media.name, handle, "video/mp4"))],
            data={"season_id": season_id, "title": title},
        )
    response.raise_for_status()
    body = response.json()
    if body.get("already_existed"):
        raise SystemExit(
            f"the media already exists as episode {body['id']}; delete it before the next rep"
        )
    return str(body["id"])


def _enqueue(
    client: httpx.Client, episode_id: str, kind: str, *, episode_scoped: bool = True
) -> dict[str, Any]:
    if kind == "analyze_episode":
        response = client.post(f"/api/episodes/{episode_id}/analyze")
    else:
        payload: dict[str, Any] = {"kind": kind}
        if episode_scoped:
            payload["episode_id"] = episode_id
        response = client.post("/api/jobs", json=payload)
    response.raise_for_status()
    row = dict(response.json())
    # The row's own ``created_at`` cannot time a measurement: a rerun resets
    # the row in place, so it keeps the original creation time and makes the
    # wait look negative (or hours long). The harness stamps the request.
    row["requested_at"] = datetime.now(UTC).isoformat()
    if row.get("status") != "queued":
        raise SystemExit(
            f"the {kind} job came back {row.get('status')!r} instead of queued; "
            "its row was reused, so this arm would measure stale timings"
        )
    return row


def _enqueue_workload(
    client: httpx.Client,
    episode_id: str,
    occupiers: list[str],
    gap_s: float,
    *,
    short_kinds: list[str] | None = None,
    asr: bool = True,
) -> list[dict[str, Any]]:
    created: list[dict[str, Any]] = []
    for kind in occupiers:
        created.append({**_enqueue(client, episode_id, kind), "requested_kind": kind})
        time.sleep(gap_s)
    for kind in short_kinds if short_kinds is not None else list(SHORT_KINDS):
        created.append(
            {
                **_enqueue(client, episode_id, kind, episode_scoped=SHORT_KINDS[kind]),
                "requested_kind": kind,
            }
        )
        time.sleep(gap_s)
    if asr:
        created.append({**_enqueue(client, episode_id, ASR_KIND), "requested_kind": ASR_KIND})
    return created


def _wait_jobs(
    client: httpx.Client, created: list[dict[str, Any]], deadline: float, poll_s: float
) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    requested = {job["id"]: job["requested_kind"] for job in created}
    while time.monotonic() < deadline:
        pending = False
        for job_id, kind in requested.items():
            row = rows.get(job_id)
            if row is None or row.get("status") not in TERMINAL:
                response = client.get(f"/api/jobs/{job_id}")
                if response.status_code == 200:
                    rows[job_id] = {**response.json(), "requested_kind": kind}
                pending = True
        if not pending:
            break
        time.sleep(poll_s)
    for job_id, kind in requested.items():
        rows.setdefault(job_id, {"id": job_id, "requested_kind": kind, "status": "unknown"})
    return rows


# ---------------------------------------------------------------- summary


def _summarise(
    *,
    arm: str,
    rep: int,
    rows: dict[str, dict[str, Any]],
    peaks: dict[str, dict[str, float]],
    logs: dict[str, dict[str, int]],
    started_at: datetime,
    timed_out: bool,
) -> dict[str, Any]:
    jobs = sorted(rows.values(), key=lambda job: job.get("requested_at") or "")

    def wait_from_request(job: dict[str, Any]) -> float | None:
        """Queue wait measured from the harness request, never the row clock."""

        waited = _duration(job.get("requested_at"), job.get("started_at"))
        return None if waited is None else max(0.0, waited)

    short_waits = [
        wait
        for job in jobs
        if job["requested_kind"] in SHORT_KINDS and (wait := wait_from_request(job)) is not None
    ]
    heavy_runs = [
        run
        for job in jobs
        if job["requested_kind"] in {*SHORT_KINDS, ASR_KIND, "analyze_episode"}
        and (run := _duration(job.get("started_at"), job.get("finished_at"))) is not None
    ]
    finished = [job["finished_at"] for job in jobs if job.get("finished_at")]
    requested = [job["requested_at"] for job in jobs if job.get("requested_at")]
    makespan = _duration(min(requested), max(finished)) if requested and finished else None
    return {
        "arm": arm,
        "rep": rep,
        "started_at": started_at.isoformat(),
        "timed_out": timed_out,
        "makespan_s": makespan,
        "short_queue_wait_s": {
            "p50": _percentile(short_waits, 50),
            "p95": _percentile(short_waits, 95),
            "samples": short_waits,
        },
        "run_s": {
            "p50": _percentile(heavy_runs, 50),
            "p95": _percentile(heavy_runs, 95),
        },
        "failures": [
            {"kind": job["requested_kind"], "message": job.get("message", "")}
            for job in jobs
            if job.get("status") == "failed"
        ],
        "stranded": [
            {"kind": job["requested_kind"], "status": job.get("status")}
            for job in jobs
            if job.get("status") not in TERMINAL
        ],
        "peaks": peaks,
        "lock_incidents": logs,
        "jobs": [
            {
                "id": job["id"],
                "kind": job["requested_kind"],
                "status": job.get("status"),
                "queue_wait_s": wait_from_request(job),
                "run_s": _duration(job.get("started_at"), job.get("finished_at")),
                "requested_at": job.get("requested_at"),
                "created_at": job.get("created_at"),
                "started_at": job.get("started_at"),
                "finished_at": job.get("finished_at"),
            }
            for job in jobs
        ],
    }


def _print_summary(summary: dict[str, Any]) -> None:
    waits = summary["short_queue_wait_s"]
    print(
        f"arm={summary['arm']} rep={summary['rep']} "
        f"makespan={summary['makespan_s']}s "
        f"short-wait p50={waits['p50']}s p95={waits['p95']}s "
        f"failures={len(summary['failures'])} stranded={len(summary['stranded'])} "
        f"timed_out={summary['timed_out']}"
    )
    for container, peak in summary["peaks"].items():
        print(
            f"  {container}: peak {peak['peak_mem_mib']:.0f} MiB / {peak['peak_cpu_pct']:.0f}% cpu"
        )
    for container, counts in summary["lock_incidents"].items():
        print(f"  {container}: lost_lock={counts['lost_lock']} gpu_busy={counts['gpu_busy']}")


# ---------------------------------------------------------------- CLI


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--arm", required=True, help="experiment arm label, e.g. A or E")
    parser.add_argument("--rep", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("worker-experiment-results"))
    parser.add_argument("--episode-id", help="reuse an existing disposable episode")
    parser.add_argument("--show-id")
    parser.add_argument("--season-id")
    parser.add_argument("--media", type=Path)
    parser.add_argument("--title", default="Worker experiment")
    parser.add_argument(
        "--occupiers",
        default=DEFAULT_OCCUPIERS,
        help="comma-separated lane-occupier kinds enqueued first",
    )
    parser.add_argument("--containers", default="", help="comma-separated container names")
    parser.add_argument(
        "--short-kinds",
        default=",".join(SHORT_KINDS),
        help="comma-separated short CPU kinds to enqueue",
    )
    parser.add_argument(
        "--no-asr",
        action="store_false",
        dest="asr",
        help="skip the transcribe job (it is the slowest part of an arm)",
    )
    parser.add_argument("--gap-s", type=float, default=0.5)
    parser.add_argument("--poll-s", type=float, default=2.0)
    parser.add_argument("--stats-interval-s", type=float, default=5.0)
    parser.add_argument("--timeout-s", type=float, default=4 * 3600)
    parser.add_argument(
        "--no-wait-idle",
        action="store_false",
        dest="wait_idle",
        help="start the workload without waiting for setup jobs to finish",
    )
    parser.add_argument("--delete-episode", action="store_true")
    args = parser.parse_args(argv)
    if args.episode_id is None and not (args.show_id and args.season_id and args.media):
        parser.error("pass --episode-id, or --show-id/--season-id/--media")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    started_at = datetime.now(UTC)
    deadline = time.monotonic() + args.timeout_s
    containers = [name for name in args.containers.split(",") if name.strip()]

    with httpx.Client(base_url=args.base_url, timeout=120) as client:
        episode_id = args.episode_id
        if episode_id is None:
            episode_id = _upload_episode(
                client, args.show_id, args.season_id, args.media, args.title
            )
            print(f"uploaded disposable episode {episode_id}")

        if args.wait_idle and not _wait_idle(client, episode_id, deadline, args.poll_s):
            raise SystemExit("the episode never went idle (setup jobs still active)")

        sampler = StatsSampler(containers=containers, interval_s=args.stats_interval_s)
        sampler.start()
        created = _enqueue_workload(
            client,
            episode_id,
            [kind for kind in args.occupiers.split(",") if kind.strip()],
            args.gap_s,
            short_kinds=[kind for kind in args.short_kinds.split(",") if kind.strip()],
            asr=args.asr,
        )
        rows = _wait_jobs(client, created, deadline, args.poll_s)
        sampler.stop()

        logs = {name: _log_counts(name, started_at.isoformat()) for name in containers}
        summary = _summarise(
            arm=args.arm,
            rep=args.rep,
            rows=rows,
            peaks=sampler.peaks(),
            logs=logs,
            started_at=started_at,
            timed_out=any(row.get("status") not in TERMINAL for row in rows.values()),
        )

        args.out.mkdir(parents=True, exist_ok=True)
        stamp = started_at.strftime("%Y%m%dT%H%M%SZ")
        record = args.out / f"{args.arm}-rep{args.rep}-{stamp}.json"
        record.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _print_summary(summary)
        print(f"wrote {record}")

        if args.delete_episode:
            response = client.delete(f"/api/episodes/{episode_id}")
            response.raise_for_status()
            print(f"deleted disposable episode {episode_id}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
