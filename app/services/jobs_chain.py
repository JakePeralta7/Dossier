"""Analysis-chain lifecycle for JobService: create/resume/advance/fail/pump.

Stage collaborator of the JobService facade (app.services.jobs). Chain
CAS transitions and resume-row-id semantics are unchanged; every
cross-call to a JobService method routes through the facade host so
class-attribute patches on JobService (e.g. _stage_row_for) still land.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

from app.config import settings
from app.core.exceptions import ConflictError, InvalidOperationError
from app.models.job import Job
from app.repositories.episode import EpisodeRepository, SourceRepository
from app.repositories.job import JobRepository
from app.repositories.unit_of_work import UnitOfWork

if TYPE_CHECKING:
    from app.queue.client import JobQueue

from typing import TYPE_CHECKING

from app.services.jobs_routing import JobsRouting
from app.services.jobs_validation import (
    _ANALYSIS_STAGE_MAP,
    _MAX_MESSAGE,
    ACTIVE_STATUSES,
    TERMINAL_STATUSES,
    _best_effort_suffixes,
    _chain_message,
    _chain_stages,
    _now,
    _stage_label,
    _validate_task_params,
    _with_repair_hint,
    is_chain_root,
)
from app.services.task_catalog import TaskCatalog

logger = logging.getLogger("dossier.jobs")


class JobsChain:
    """Stage collaborator of JobService."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        catalog: TaskCatalog,
        routing: JobsRouting,
        create: Callable[..., Awaitable[Job]],
        mark_running: Callable[[UUID], Awaitable[bool]],
    ) -> None:
        self._uow = uow
        self._catalog = catalog
        self._routing = routing
        self._create = create
        self._mark_running = mark_running

    async def _face_identity_available(self) -> bool:
        """Whether a face-identity backend and its artifact are configured.

        Mirrors TrackService._face_identity_available (the same settings
        probe the old analyze() gate used). Kept local so the jobs service
        does not import the tracks service, which would drag the media
        stack into every jobs import.
        """

        if not settings.face_embed_backend or settings.face_embed_model_path is None:
            return False
        return Path(settings.face_embed_model_path).is_file()

    @staticmethod
    def _resolve_chain_stages(
        *, has_angles: bool, face_identity: bool, asd_enabled: bool
    ) -> list[str]:
        """Ordered stage kinds for one chain, mirroring the old analyze() gate.

        Face stages need angles; embed_faces additionally needs a configured
        face-identity backend + artifact (the old gate also required detected
        tracks, unknowable at creation; embed_faces over zero tracks is a
        no-op). ASD stages need the resolved include_asd and angles; the old
        gate also required turns, which a fresh episode does not have until
        diarize runs, so gating on existing turns would drop ASD forever -
        the program pass over zero turns publishes and fuses harmlessly.
        """

        stages: list[str] = []
        if has_angles:
            stages.append("detect_faces")
            if face_identity:
                stages.append("embed_faces")
        stages.extend(("diarize_episode", "embed_voices"))
        if asd_enabled and has_angles:
            stages.extend(("detect_asd_program", "detect_asd_others"))
        return stages

    async def create_analysis_chain(
        self,
        queue: JobQueue,
        episode_id: UUID,
        *,
        include_asd: bool | None = None,
    ) -> Job:
        """Create (or reuse) the durable root row and enqueue stage one.

        The root (kind ``analyze_episode``) is never enqueued to arq; it is
        held ``running`` for the whole chain and its params are the chain
        contract: resolved ``include_asd`` plus the ordered ``chain_stages``.
        A second call while a root is queued/running returns that root (no
        duplicate chain); after a succeeded/cancelled root a new root is
        created; a FAILED latest root is resumed in place (R4: same root id,
        only its failed fatal stage row re-enqueued - see
        resume_analysis_chain). This keeps re-POSTing analyze the single
        public entry point for both starting and resuming a chain. The
        root's ``input_hash`` is empty (exempt from the dedupe index): a root
        is a chain instance, not an idempotent task input, so dedupe is
        serialized here instead: the episode row is locked ``FOR UPDATE``
        across the active-root check, the root insert and the stage-one row
        creation, so concurrent creators (double-click, retry, shim + POST)
        converge on a single root - the loser re-reads after the winner
        commits and returns the winner's root. Stage-one enqueue happens
        after commit (arq is not transactional) and is dedupe-safe via
        _ensure_chain_started. Reuse also pumps a stalled chain (see
        _ensure_chain_started), which is what makes re-POSTing analyze a
        working repair action.
        """

        jobs = self._uow.repo(JobRepository)
        async with self._uow.transaction():
            episode = await self._uow.repo(EpisodeRepository).lock(episode_id)
            sources = await self._uow.repo(SourceRepository).list_for_episode(episode.id)
            has_angles = any(source.kind == "angle" for source in sources)
            resolved_asd = settings.include_asd if include_asd is None else include_asd
            face_identity = has_angles and await self._face_identity_available()
            stages = self._resolve_chain_stages(
                has_angles=has_angles,
                face_identity=face_identity,
                asd_enabled=resolved_asd,
            )
            root = next(
                (
                    candidate
                    for candidate in await jobs.active_for_episode(episode.id)
                    if is_chain_root(candidate)
                ),
                None,
            )
            if root is None:
                # R4 resume rule (under the episode lock, so racing creators
                # converge): only the LATEST chain root decides - failed
                # resumes in place, succeeded/cancelled starts a new chain.
                latest = await jobs.latest_chain_root(episode.id)
                if latest is not None and latest.status == "failed":
                    rows = await jobs.by_chain(latest.id)
                    resumed = await self._resume_failed_stage(latest, rows)
                    if resumed is not None:
                        root = resumed[0]
            if root is None:
                root = await jobs.add(
                    Job(
                        episode_id=episode.id,
                        kind="analyze_episode",
                        status="queued",
                        progress=0.0,
                        message="",
                        input_hash="",
                        params={
                            "include_asd": resolved_asd,
                            "chain_stages": stages,
                        },
                    )
                )
                await self._mark_running(root.id)
                async with self._uow.transaction():
                    await jobs.transition(
                        root.id,
                        from_statuses=("running",),
                        message=(
                            _chain_message(stages, stages[0], hint=True)
                            if stages
                            else _with_repair_hint("")
                        ),
                    )
                if stages:
                    await self._stage_row_for(root, stages[0])
        fresh = await jobs.require(root.id)
        await self._uow.session.refresh(fresh)
        await self._ensure_chain_started(fresh, queue)
        pumped = await jobs.require(root.id)
        await self._uow.session.refresh(pumped)
        return pumped

    async def enqueue_analysis_chain(
        self,
        queue: JobQueue,
        *,
        episode_id: UUID | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> Job:
        """Service-level special case for ``POST /api/jobs`` analyze_episode.

        Validates params against the registered analyze_episode signature
        (unknown keys and bad types are 422) and resolves the episode id from
        the typed field or params, then routes to create_analysis_chain so
        the generic route returns the chain root and never enqueues it.
        """

        spec = self._catalog.get("analyze_episode")
        clean = _validate_task_params("analyze_episode", spec, params or {}, episode_id=episode_id)
        resolved = episode_id
        raw_episode = clean.get("episode_id")
        if isinstance(raw_episode, str):
            try:
                parsed = UUID(raw_episode)
            except ValueError:
                raise InvalidOperationError(
                    "invalid params for analyze_episode: episode_id must be a UUID"
                ) from None
            if resolved is not None and parsed != resolved:
                raise InvalidOperationError(
                    "invalid params for analyze_episode: episode_id in params "
                    "does not match the job episode_id"
                )
            resolved = parsed
        if resolved is None:  # pragma: no cover - the validator requires it
            raise InvalidOperationError(
                "invalid params for analyze_episode: missing required parameter 'episode_id'"
            )
        return await self.create_analysis_chain(
            queue, resolved, include_asd=clean.get("include_asd")
        )

    async def resume_analysis_chain(self, queue: JobQueue, root_id: UUID) -> Job:
        """Resume a failed chain root in place from its failed fatal stage.

        Valid ONLY when the root is a chain root in ``failed`` status (it
        failed at a fatal stage); a succeeded, cancelled or active root is
        refused with :class:`ConflictError` and left untouched - a cancelled
        root stays terminal. The public entry point remains re-POSTing
        analyze_episode (``create_analysis_chain`` applies the same rule
        under the episode lock); this method is the explicit service-level
        resume for callers that already hold a root id. On success the SAME
        root row returns to ``running`` (progress preserved, never zeroed)
        and ONLY the failed stage row is reset to ``queued`` under its
        existing id and re-enqueued; earlier stage rows are untouched.
        """

        jobs = self._uow.repo(JobRepository)
        root = await jobs.require(root_id)
        await self._uow.session.refresh(root)
        if not is_chain_root(root):
            raise ConflictError(f"job {root_id} is not an analysis chain root")
        episode_id = root.episode_id
        if episode_id is None:  # pragma: no cover - chain roots carry an episode
            raise ConflictError(f"chain root {root_id} has no episode to lock")
        async with self._uow.transaction():
            await self._uow.repo(EpisodeRepository).lock(episode_id)
            current = await jobs.require(root_id)
            await self._uow.session.refresh(current)
            if current.status != "failed":
                raise ConflictError(
                    f"chain root {root_id} is {current.status}; only a failed "
                    "chain root can be resumed"
                )
            rows = await jobs.by_chain(current.id)
            resumed = await self._resume_failed_stage(current, rows)
            if resumed is None:
                raise ConflictError(f"chain root {root_id} has no failed stage to resume from")
            root, stage_row = resumed
        await self._enqueue_stage_row(queue, stage_row)
        fresh = await jobs.require(root.id)
        await self._uow.session.refresh(fresh)
        return fresh

    @staticmethod
    def _resume_target(root: Job, rows: Sequence[Job]) -> tuple[int, str] | None:
        """First failed/cancelled fatal stage of a failed root, or None.

        Walks the root's stored stage list: succeeded rows and failed
        best-effort rows (recorded, chain continued past them) are skipped;
        the first failed fatal - or cancelled - stage is the resume point.
        A missing row or a still-live row means the root's failure shape is
        inconsistent with a resumable fatal stage, so resume is refused.
        """

        stages = _chain_stages(root)
        by_kind: dict[str, Job] = {}
        for existing in rows:
            by_kind.setdefault(existing.kind, existing)
        for index, kind in enumerate(stages):
            row = by_kind.get(kind)
            if row is None:
                return None
            if row.status == "succeeded":
                continue
            best_effort, _segment_end = _ANALYSIS_STAGE_MAP[kind]
            if row.status == "failed" and best_effort:
                continue
            if row.status in ("failed", "cancelled"):
                return index, kind
            return None
        return None

    async def _resume_failed_stage(self, root: Job, rows: Sequence[Job]) -> tuple[Job, Job] | None:
        """Reset root + failed stage for resume; caller holds the episode lock.

        Returns ``(root, stage_row)`` or None when the root has no resumable
        failed stage / a CAS lost. The stage reset goes through the normal
        ``create`` reuse path: the failed (or cancelled) stage row matches
        its input_hash (same episode/kind/chain_job_id params), so ``_reuse``
        CAS-resets THAT row to ``queued`` in place - same id, error message,
        progress and started/enqueued/finished stamps cleared - while every
        earlier stage row keeps its id and status. The root CAS then moves
        failed -> running WITHOUT touching progress, so aggregate progress
        never regresses across a resume (the failed stage's segment start
        is the floor). The arq enqueue stays with the caller, after commit.
        """

        target = self._resume_target(root, rows)
        if target is None:
            return None
        _index, kind = target
        jobs = self._uow.repo(JobRepository)
        stage_row = await self._stage_row_for(root, kind)
        if stage_row.status != "queued":
            return None
        stages = _chain_stages(root)
        message = _chain_message(
            stages,
            kind,
            suffixes=_best_effort_suffixes(root.message),
            hint=True,
            tail="resumed",
        )[:_MAX_MESSAGE]
        async with self._uow.transaction():
            changed = await jobs.transition(
                root.id,
                from_statuses=("failed",),
                status="running",
                finished_at=None,
                message=message,
            )
        if not changed:
            return None
        fresh = await jobs.require(root.id)
        await self._uow.session.refresh(fresh)
        await self._uow.session.refresh(stage_row)
        return fresh, stage_row

    async def _ensure_chain_started(self, root: Job, queue: JobQueue) -> None:
        """Start or pump a chain so a create/re-POST always makes progress.

        No stage rows yet (creation interrupted) -> create and enqueue stage
        one. A live stage exists -> enqueue only an unstamped queued row
        (worker died mid-advance). No live stage row but the root is still
        active (a missed epilogue stall) -> run the repair pump for this
        root: it advances from the last finished stage, completes the root,
        or fails it on a fatal stage failure. The arq enqueue itself is
        outside any transaction and idempotent by row id.
        """

        jobs = self._uow.repo(JobRepository)
        rows = await jobs.by_chain(root.id)
        if not rows:
            stages = _chain_stages(root)
            if stages:
                first = await self._stage_row_for(root, stages[0])
                await self._enqueue_stage_row(queue, first)
            return
        if any(row.status in ACTIVE_STATUSES for row in rows):
            pending = next(
                (row for row in rows if row.status == "queued" and row.enqueued_at is None),
                None,
            )
            if pending is not None:
                await self._enqueue_stage_row(queue, pending)
            return
        counts = {"chain_pumped": 0, "chain_failed": 0, "chain_cancelled": 0}
        await self._pump_chain_root(root, queue, counts)

    async def _stage_row_for(self, root: Job, kind: str) -> Job:
        """Create (idempotently, by input_hash) one stage row for a chain."""

        return await self._create(
            kind,
            episode_id=root.episode_id,
            params={"chain_job_id": str(root.id)},
        )

    async def _enqueue_stage_row(self, queue: JobQueue, stage: Job) -> Job:
        """Enqueue a stage row once; a stamped or moved row is left alone."""

        jobs = self._uow.repo(JobRepository)
        fresh = await jobs.require(stage.id)
        await self._uow.session.refresh(fresh)
        if fresh.status != "queued" or fresh.enqueued_at is not None:
            return fresh
        return await self._routing.enqueue(fresh, queue)

    async def advance_chain(
        self,
        queue: JobQueue,
        *,
        root: Job,
        finished: Job,
        failed: bool = False,
        error: str | None = None,
    ) -> Job:
        """Advance a chain after one stage finished (R1 checks).

        Idempotence (duplicate stage-success delivery, pump racing the
        stage hook): the root is re-read and CAS-transitioned from
        queued/running before any next stage is created, progress never
        regresses (max of current and the finished stage's segment end),
        and an existing next-stage row that already left ``queued`` means a
        later hook already moved the chain on. A cancelled/failed/succeeded
        root is terminal and never resurrected. Best-effort failures append
        an error suffix to the root message and continue; a fatal failure
        delegates to fail_chain. Failures here propagate to the caller;
        task epilogues log them (the pump repairs) instead of raising.
        """

        jobs = self._uow.repo(JobRepository)
        current = await jobs.require(root.id)
        await self._uow.session.refresh(current)
        if current.status in TERMINAL_STATUSES:
            return current
        stages = _chain_stages(current)
        if finished.kind not in stages:
            return current
        index = stages.index(finished.kind)
        best_effort, segment_end = _ANALYSIS_STAGE_MAP[finished.kind]
        detail = error or finished.message or "stage failed"
        if failed and not best_effort:
            return await self.fail_chain(current, finished.kind, detail)
        rows = await jobs.by_chain(current.id)
        by_kind: dict[str, Job] = {}
        for row in rows:
            by_kind.setdefault(row.kind, row)
        suffixes = _best_effort_suffixes(current.message)
        if failed:
            suffix = f"{finished.kind} failed: {detail} (continuing)"
            if suffix not in suffixes:
                suffixes.append(suffix)
        if index + 1 >= len(stages):
            message = _chain_message(
                stages,
                finished.kind,
                suffixes=suffixes,
                tail="complete; analysis complete",
            )[:_MAX_MESSAGE]
            async with self._uow.transaction():
                await jobs.transition(
                    current.id,
                    from_statuses=ACTIVE_STATUSES,
                    status="succeeded",
                    progress=1.0,
                    message=message[:_MAX_MESSAGE],
                    finished_at=_now(),
                )
            fresh = await jobs.require(current.id)
            await self._uow.session.refresh(fresh)
            return fresh
        next_kind = stages[index + 1]
        existing_next = by_kind.get(next_kind)
        if existing_next is not None and existing_next.status != "queued":
            return current
        message = _chain_message(stages, next_kind, suffixes=suffixes, hint=True)
        progress = max(float(current.progress or 0.0), segment_end)
        async with self._uow.transaction():
            changed = await jobs.transition(
                current.id,
                from_statuses=ACTIVE_STATUSES,
                status="running",
                progress=progress,
                message=message[:_MAX_MESSAGE],
                started_at=current.started_at or _now(),
            )
        if not changed:
            fresh = await jobs.require(current.id)
            await self._uow.session.refresh(fresh)
            return fresh
        next_row = (
            existing_next
            if existing_next is not None
            else await self._stage_row_for(current, next_kind)
        )
        await self._enqueue_stage_row(queue, next_row)
        fresh = await jobs.require(current.id)
        await self._uow.session.refresh(fresh)
        return fresh

    async def fail_chain(self, root: Job, stage: str, error: str) -> Job:
        """Mark the root failed at a fatal stage; completed stages stay done."""

        jobs = self._uow.repo(JobRepository)
        current = await jobs.require(root.id)
        await self._uow.session.refresh(current)
        if current.status in TERMINAL_STATUSES:
            return current
        stages = _chain_stages(current)
        parts = [
            f"{_stage_label(stages, stage)} failed: {error}",
            *_best_effort_suffixes(current.message),
            "resume by re-POSTing analyze_episode",
        ]
        message = "; ".join(parts)[:_MAX_MESSAGE]
        async with self._uow.transaction():
            await jobs.transition(
                current.id,
                from_statuses=ACTIVE_STATUSES,
                status="failed",
                message=message,
                finished_at=_now(),
            )
        fresh = await jobs.require(current.id)
        await self._uow.session.refresh(fresh)
        return fresh

    async def _cancel_chain_children(self, root_id: UUID, queue: JobQueue | None) -> int:
        """CAS-cancel active stage rows of a root and abort them best-effort."""

        jobs = self._uow.repo(JobRepository)
        cancelled = 0
        for child in await jobs.by_chain(root_id):
            if child.status not in ACTIVE_STATUSES:
                continue
            async with self._uow.transaction():
                changed = await jobs.transition(
                    child.id,
                    from_statuses=ACTIVE_STATUSES,
                    status="cancelled",
                    message="cancelled",
                    finished_at=_now(),
                )
            if not changed:
                continue
            cancelled += 1
            if queue is not None:
                try:
                    await queue.abort(
                        job_id=child.id, queue=self._routing.queue_for_kind(child.kind)
                    )
                except Exception:  # noqa: BLE001 - the DB cancel is durable
                    logger.warning("could not abort chain child %s", child.id, exc_info=True)
        return cancelled

    async def _pump_chain_root(self, root: Job, queue: JobQueue, counts: dict[str, int]) -> None:
        """Repair-only pump for one chain root (R1 safety net).

        Acts only when no stage row is live (queued/running), or when a
        queued stage row was created but never stamped enqueued (worker died
        mid-advance). It completes the single missed enqueue-next step from
        the root's stored stage list and row states; it never invents stages
        and never runs for non-chain jobs. A live queued stage with an
        enqueue stamp is the generic reconciler's stale-path business.
        """

        jobs = self._uow.repo(JobRepository)
        current = await jobs.require(root.id)
        await self._uow.session.refresh(current)
        if current.status in TERMINAL_STATUSES:
            return
        stages = _chain_stages(current)
        if not stages:
            return
        rows = await jobs.by_chain(current.id)
        by_kind: dict[str, Job] = {}
        for row in rows:
            by_kind.setdefault(row.kind, row)
        live = [row for row in rows if row.status in ACTIVE_STATUSES]
        if live:
            for row in live:
                if row.status == "queued" and row.enqueued_at is None:
                    await self._enqueue_stage_row(queue, row)
                    counts["chain_pumped"] += 1
            return
        for index, kind in enumerate(stages):
            stage_row = by_kind.get(kind)
            if stage_row is None:
                if index == 0:
                    first = await self._stage_row_for(current, kind)
                    await self._enqueue_stage_row(queue, first)
                else:
                    previous = by_kind[stages[index - 1]]
                    await self.advance_chain(
                        queue,
                        root=current,
                        finished=previous,
                        failed=previous.status == "failed",
                        error=previous.message or None,
                    )
                counts["chain_pumped"] += 1
                return
            if stage_row.status == "failed":
                best_effort, _segment_end = _ANALYSIS_STAGE_MAP[kind]
                if best_effort:
                    await self.advance_chain(
                        queue,
                        root=current,
                        finished=stage_row,
                        failed=True,
                        error=stage_row.message or "stage failed",
                    )
                    counts["chain_pumped"] += 1
                else:
                    await self.fail_chain(current, kind, stage_row.message or "stage failed")
                    counts["chain_failed"] += 1
                return
            if stage_row.status == "cancelled":
                await self.fail_chain(current, kind, "stage cancelled")
                counts["chain_failed"] += 1
                return
        async with self._uow.transaction():
            changed = await jobs.transition(
                current.id,
                from_statuses=ACTIVE_STATUSES,
                status="succeeded",
                progress=1.0,
                message=_chain_message(
                    stages,
                    stages[-1],
                    suffixes=_best_effort_suffixes(current.message),
                    tail="complete; analysis complete",
                )[:_MAX_MESSAGE],
                finished_at=_now(),
            )
        if changed:
            counts["chain_pumped"] += 1
