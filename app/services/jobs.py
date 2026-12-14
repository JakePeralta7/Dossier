"""Job use cases: idempotent creation, listing, cancellation and transitions.

The Postgres ``job`` row is the durable source of truth. arq's job id is the
row's UUID, so enqueue, cancel and status all address the same key. The worker
wrapper in :mod:`app.queue.settings` calls the ``mark_*`` methods from its
``finally`` path; tasks only report progress through :meth:`JobService.progress`.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import re
import types
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Union, get_args, get_origin, get_type_hints
from uuid import UUID

from sqlalchemy.exc import IntegrityError

from app.asr.base import cuda_requested
from app.config import settings
from app.core.exceptions import ConflictError, InvalidOperationError
from app.models.job import Job
from app.queue.registry import TASK_REGISTRY, TaskSpec
from app.repositories.episode import EpisodeRepository, SourceRepository
from app.repositories.job import JobRepository
from app.services.base import BaseService, PageResult

if TYPE_CHECKING:
    from app.queue.client import JobQueue

logger = logging.getLogger("dossier.jobs")

ACTIVE_STATUSES = ("queued", "running")
TERMINAL_STATUSES = ("succeeded", "failed", "cancelled")
RETRYABLE_STATUSES = ("failed", "cancelled")
# arq states that mean the job id is still held by a queue (or a worker).
LIVE_ARQ_STATUSES = ("deferred", "queued", "in_progress")
# Explicit actions, not cached results: repeating the request must reset a
# succeeded row and run again. Maintenance sweeps belong here because their
# input is the whole store, and the per-episode analysis steps because their
# input is the episode's current sources and turns - a rebuild, a re-diarize or
# a newly synthesized program mix changes what "done" means, so pressing the
# step again has to run it. Everything else keeps the idempotent "succeeded is
# final" behavior; the FilmCraft and training kinds are keyed on an immutable
# revision or dataset, so their result cannot go stale.
RERUN_SUCCEEDED_KINDS = frozenset(
    {
        "reconcile_jobs",
        "gc_resources",
        "gc_exports",
        "analyze_episode",
        "detect_faces",
        "embed_faces",
        "diarize_episode",
        "embed_voices",
        "transcribe",
        "detect_asd",
        "backfill_asd_tracks",
    }
)
# Kinds whose compute device is operator-configurable, mapped to the
# settings field that selects it. Device-aware routing reads these; every
# other kind follows its registered queue. ``detect_asd`` is routed
# device-aware unconditionally (see ``_UNCONDITIONAL_DEVICE_KINDS``); the
# rest only when the ``Settings.route_by_device`` experiment is on, except
# ``transcribe``, which has its own always-on check in ``queue_for``.
_DEVICE_KINDS: dict[str, str] = {
    "analyze_episode": "asd_device",
    "detect_asd": "asd_device",
    "detect_asd_program": "asd_device",
    "detect_asd_others": "asd_device",
    "transcribe": "asr_device",
}
# Kinds routed device-aware regardless of ``Settings.route_by_device``:
# a cpu ASD run must not serialize behind the gpu:0 worker (max_jobs=1).
_UNCONDITIONAL_DEVICE_KINDS = frozenset(
    {"detect_asd", "detect_asd_program", "detect_asd_others"}
)
# ---------------------------------------------------------------------------
# Analysis chain spec (R1/R4): ordered stages, best-effort flags, segment ends.
#
# The root analyze_episode row is a durable Postgres row only: it is NEVER
# enqueued to arq. Each stage row carries params.chain_job_id = root id, and
# stage-success hooks (JobService.advance_chain) create + enqueue the next
# stage. Segment ends rebase the old analyze() widths (detect 0.00-0.25,
# face embed 0.25-0.40, diarize 0.40-0.62, voices 0.62-0.95, ASD 0.95-0.99);
# root progress only moves at stage boundaries and never regresses. The ASD
# segment is split program/others 1/3 : 2/3 (program ends 0.9633): the
# program pass scores one angle while the others tail scores the remaining
# angles, matching the R2 timeout hypothesis (2 h vs 4 h). The 4% ASD
# total is retained from today's widths as a placeholder - it understates
# the ASD share of wall time and Task 5 recalibrates from measurements.
#
# Best-effort is frozen to {embed_faces, detect_asd_program}: in-chain, their
# failure is recorded as a suffix on the root message and the chain continues
# (today's analyze() semantics). detect_asd_others is FATAL in-chain: it is
# the tail merge, and a chain that cannot merge has not finished. Every other
# stage is fatal in-chain too. Standalone stage jobs (no chain_job_id) stay
# fail-fast exactly as before.
ANALYSIS_STAGES: tuple[tuple[str, bool, float], ...] = (
    ("detect_faces", False, 0.25),
    ("embed_faces", True, 0.40),
    ("diarize_episode", False, 0.62),
    ("embed_voices", False, 0.95),
    ("detect_asd_program", True, 0.9633),
    ("detect_asd_others", False, 0.99),
)
_ANALYSIS_STAGE_MAP: dict[str, tuple[bool, float]] = {
    kind: (best_effort, segment_end)
    for kind, best_effort, segment_end in ANALYSIS_STAGES
}
_MAX_MESSAGE = 4000

def _ensure_tasks() -> None:
    """Import the task modules for their registration side effects."""

    import app.queue.tasks  # noqa: F401  (populate TASK_REGISTRY)


def _registered_task(kind: str) -> TaskSpec:
    """Resolve a task kind, importing the task modules on first use.

    The API imports ``app.queue.tasks`` at startup; a service-only caller (a CLI
    or the smoke script) must not see an empty registry just because nothing
    imported the handlers yet. The import is local to avoid an import cycle
    (tasks import this module).
    """

    _ensure_tasks()
    return TASK_REGISTRY.get(kind)


def input_hash(episode_id: UUID | None, kind: str, config: Mapping[str, Any]) -> str:
    """Stable digest for idempotent enqueue.

    ``sort_keys`` and a fixed separator make the hash independent of mapping
    insertion order; ``default=str`` keeps values that are not JSON-native (for
    example a Path) deterministic enough for a retry.
    """

    payload = json.dumps(
        {
            "episode_id": str(episode_id) if episode_id is not None else None,
            "kind": kind,
            "config": dict(config),
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _resolved_hints(func: Callable[..., Any]) -> dict[str, Any]:
    """Parameter annotations with postponed strings resolved when possible."""

    try:
        return get_type_hints(func)
    except Exception:  # noqa: BLE001 - an unresolvable forward ref skips the check
        return {}


def _matches_annotation(value: Any, annotation: Any) -> bool | None:
    """Whether ``value`` fits ``annotation``; ``None`` means "not understood".

    Only the scalar shapes tasks actually declare are checked (plus ``None``
    unions and containers). An annotation this validator does not know is
    skipped rather than rejected, so a richer task type is not a breaking
    change for existing callers.
    """

    if annotation is inspect.Parameter.empty or annotation is Any:
        return True
    if isinstance(annotation, str):
        # An unresolved forward reference: never guess.
        return None
    origin = get_origin(annotation)
    if origin is Union or origin is types.UnionType:
        results = [
            _matches_annotation(value, option) for option in get_args(annotation)
        ]
        if any(result is True for result in results):
            return True
        if all(result is None for result in results):
            return None
        return False
    if annotation is type(None):
        return value is None
    if annotation is bool:
        return isinstance(value, bool)
    if annotation is int:
        # JSON has one number type: Python's True is an int, so reject it.
        return isinstance(value, int) and not isinstance(value, bool)
    if annotation is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if annotation is str:
        return isinstance(value, str)
    if annotation is UUID:
        if isinstance(value, UUID):
            return True
        if isinstance(value, str):
            try:
                UUID(value)
            except ValueError:
                return False
            return True
        return False
    if annotation is dict or origin in (dict, Mapping):
        return isinstance(value, Mapping)
    if annotation is list or origin is list:
        return isinstance(value, list)
    if annotation is tuple or origin is tuple:
        return isinstance(value, tuple)
    return None


def _describe_annotation(annotation: Any) -> str:
    origin = get_origin(annotation)
    if origin is Union or origin is types.UnionType:
        return " | ".join(
            _describe_annotation(option) for option in get_args(annotation)
        )
    if isinstance(annotation, type):
        return annotation.__name__
    return str(annotation).replace("typing.", "")


def _validate_task_params(
    kind: str,
    spec: TaskSpec,
    params: Mapping[str, Any],
    *,
    episode_id: UUID | None,
) -> dict[str, Any]:
    """Validate one task's keyword arguments before a row is written.

    Rejects reserved or unknown keys, missing required parameters (except
    ``episode_id``, which the row supplies when the task declares it), values
    that do not fit the declared scalar annotation and values JSONB cannot
    store. Raises :class:`InvalidOperationError`, which the API answers 422.
    """

    clean = dict(params)
    errors: list[str] = []
    # Checked before introspection: a non-JSON value can never be persisted,
    # even for a task whose signature cannot be inspected.
    try:
        json.dumps(clean, allow_nan=False)
    except (TypeError, ValueError):
        errors.append("params must contain only JSON values")
    try:
        parameters = inspect.signature(spec.func).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins have no signature
        if errors:
            raise InvalidOperationError(
                f"invalid params for {kind}: " + "; ".join(errors)
            ) from None
        return clean
    hints = _resolved_hints(spec.func)
    accepts_kwargs = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    for key, value in clean.items():
        if not isinstance(key, str):
            errors.append(f"key {key!r} is not a string")
            continue
        if key == "ctx":
            # The worker calls spec.func(ctx, **kwargs); a persisted ctx would
            # make every attempt fail with "multiple values for argument".
            errors.append(
                f"key {key!r} is reserved by the worker; do not pass it"
            )
            continue
        if key.startswith("_"):
            errors.append(f"key {key!r} is reserved; do not start with '_'")
            continue
        parameter = parameters.get(key)
        if parameter is None:
            if not accepts_kwargs:
                errors.append(f"unknown parameter {key!r}")
            continue
        annotation = hints.get(key, parameter.annotation)
        matches = _matches_annotation(value, annotation)
        if matches is False:
            errors.append(
                f"{key} must be {_describe_annotation(annotation)}, "
                f"got {type(value).__name__}"
            )
    for name, parameter in parameters.items():
        if name == "ctx" or parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if parameter.default is not inspect.Parameter.empty:
            continue
        if name in clean:
            continue
        if name == "episode_id" and episode_id is not None:
            continue
        errors.append(f"missing required parameter {name!r}")
    if errors:
        raise InvalidOperationError(f"invalid params for {kind}: " + "; ".join(errors))
    return clean


_CHAIN_REPAIR_HINT = (
    "if this chain stalls, re-POST /analyze or run reconcile_jobs "
    "(manual repair)"
)


def _with_repair_hint(message: str) -> str:
    """Append the manual-repair hint to a live root message, once.

    Repair latency is operator-bound: there is no periodic reconcile
    schedule, so a stalled chain is repaired by the next manual
    reconcile_jobs sweep or immediately by re-POSTing analyze (which
    pumps the chain). Live root messages carry that hint so the stall is
    distinguishable from a long-running stage.
    """

    if _CHAIN_REPAIR_HINT in message:
        return message
    return f"{message}; {_CHAIN_REPAIR_HINT}" if message else _CHAIN_REPAIR_HINT


_BEST_EFFORT_SUFFIX_RE = re.compile(
    r"\b(?:"
    + "|".join(
        re.escape(kind) for kind, best_effort, _end in ANALYSIS_STAGES if best_effort
    )
    + r") failed: .*? \(continuing\)",
    re.DOTALL,
)


def _stage_label(stages: Sequence[str], kind: str) -> str:
    """Operator-visible stage name: ``stage <n>/<total> <kind>``."""

    if kind in stages:
        return f"stage {stages.index(kind) + 1}/{len(stages)} {kind}"
    return f"stage {kind}"


def _best_effort_suffixes(message: str) -> list[str]:
    """Best-effort failure suffixes already recorded on a root message.

    Extracted so every later root message (advance, fatal failure, resume,
    completion) keeps them: the suffix is the operator's record that a
    stage failed but the chain continued past it.
    """

    seen: list[str] = []
    for match in _BEST_EFFORT_SUFFIX_RE.finditer(message or ""):
        suffix = match.group(0)
        if suffix not in seen:
            seen.append(suffix)
    return seen


def _chain_message(
    stages: Sequence[str],
    kind: str,
    *,
    suffixes: Sequence[str] = (),
    hint: bool = False,
    tail: str | None = None,
) -> str:
    """Compose a live root message naming the current stage.

    ``stage <n>/<total> <kind>[ <tail>][; <suffix>...][; <repair hint>]`` -
    the stage naming is the resume hint (an operator re-POSTing analyze
    resumes at the named failed stage), the suffixes preserve best-effort
    failures, and the hint marks live messages as manual-repair-bound.
    Terminal succeeded messages pass ``hint=False`` so a completed root
    never keeps stale stall wording.
    """

    label = _stage_label(stages, kind)
    parts = [f"{label} {tail}" if tail else label, *suffixes]
    if hint:
        parts.append(_CHAIN_REPAIR_HINT)
    return "; ".join(parts)


def is_chain_root(job: Job) -> bool:
    """Whether a row is a durable analysis-chain root (never arq-enqueued).

    Detected by the chain contract in params, so a legacy pre-chain
    analyze_episode row (params without chain_stages) keeps the generic
    reconciler path and is picked up by the compat shim task.
    """

    params = job.params or {}
    return job.kind == "analyze_episode" and isinstance(
        params.get("chain_stages"), list
    )


def _chain_stages(job: Job) -> list[str]:
    params = job.params or {}
    stages = params.get("chain_stages")
    return [str(s) for s in stages] if isinstance(stages, list) else []


def _chain_job_id(job: Job) -> UUID | None:
    raw = (job.params or {}).get("chain_job_id")
    if not isinstance(raw, str):
        return None
    try:
        return UUID(raw)
    except ValueError:
        return None


class JobService(BaseService):
    """Create, list, cancel and transition job rows."""

    # ------------------------------------------------------------------ create

    async def create(
        self,
        kind: str,
        *,
        episode_id: UUID | None = None,
        params: Mapping[str, Any] | None = None,
        rerun_succeeded: bool = False,
    ) -> Job:
        """Create or reuse the row for one input.

        An unknown ``kind`` raises :class:`UnknownRegistration`, which the API
        maps to 422. A queued/running/succeeded row is returned unchanged; a
        failed/cancelled row is reset to ``queued`` under the same id so the
        caller can enqueue it again without creating a duplicate.

        ``rerun_succeeded`` is for snapshot jobs such as label and Pensieve
        exports: asking again after the roster changed must produce a fresh run,
        not the stale ``succeeded`` row.
        """

        spec = _registered_task(kind)  # validate before touching the database
        config = _validate_task_params(
            kind,
            spec,
            params if params is not None else {},
            episode_id=episode_id,
        )
        if episode_id is None:
            # Normalize params-style enqueues: callers that put the episode id
            # inside params (instead of the typed field) get the canonical
            # column attribution too, so episode-scoped queries find the job
            # and both styles dedupe to the same input hash. The stored
            # params drop the duplicate when the task declares the parameter;
            # enqueue re-injects it from the column.
            raw_episode_id = config.get("episode_id")
            if isinstance(raw_episode_id, str):
                try:
                    candidate = UUID(raw_episode_id)
                except ValueError:
                    candidate = None
                # The column is a foreign key: only adopt ids of episodes
                # that exist. Phantom ids keep the legacy params-only shape
                # instead of failing creation with an FK violation.
                if candidate is not None and (
                    await self._uow.repo(EpisodeRepository).get(candidate) is not None
                ):
                    episode_id = candidate
                    try:
                        declared = "episode_id" in inspect.signature(spec.func).parameters
                    except (TypeError, ValueError):  # pragma: no cover
                        declared = False
                    if declared:
                        config.pop("episode_id", None)
        digest = input_hash(episode_id, kind, config)
        jobs = self._uow.repo(JobRepository)

        existing = await jobs.by_input(episode_id, kind, digest)
        if existing is not None:
            return await self._reuse(
                jobs,
                existing,
                digest,
                config,
                rerun_succeeded=rerun_succeeded,
            )

        try:
            async with self._uow.transaction():
                job = await jobs.add(
                    Job(
                        episode_id=episode_id,
                        kind=kind,
                        status="queued",
                        progress=0.0,
                        message="",
                        input_hash=digest,
                        params=config,
                    )
                )
        except IntegrityError:
            # UnitOfWork.transaction() has already rolled back; the partial
            # unique index won the race, so return the winner.
            found = await jobs.by_input(episode_id, kind, digest)
            if found is None:
                raise
            return found
        return job

    async def _reuse(
        self,
        jobs: JobRepository,
        existing: Job,
        digest: str,
        config: dict[str, Any],
        *,
        rerun_succeeded: bool = False,
    ) -> Job:
        rerun = existing.status in RETRYABLE_STATUSES or (
            rerun_succeeded and existing.status == "succeeded"
        )
        if not rerun:
            # A legacy row may predate the params column (stored '{}' while its
            # digest already covers real params). The digest matched this
            # request, so healing the stored params is always consistent.
            if existing.params == config:
                return existing
            async with self._uow.transaction():
                healed = await jobs.transition(
                    existing.id,
                    from_statuses=(existing.status,),
                    params=config,
                )
            if not healed:
                return existing
            fresh = await jobs.require(existing.id)
            await self._uow.session.refresh(fresh)
            return fresh

        async with self._uow.transaction():
            reset = await jobs.transition(
                existing.id,
                from_statuses=(existing.status,),
                status="queued",
                progress=0.0,
                message="",
                input_hash=digest,
                params=config,
                enqueued_at=None,
                started_at=None,
                finished_at=None,
            )
        if not reset:
            return existing
        fresh = await jobs.require(existing.id)
        await self._uow.session.refresh(fresh)
        return fresh

    # ------------------------------------------------------------------ read

    async def list_jobs(
        self,
        *,
        status: str | None = None,
        kind: str | None = None,
        episode_id: UUID | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> PageResult[Job]:
        jobs = self._uow.repo(JobRepository)
        return PageResult(
            items=await jobs.filtered(
                status=status,
                kind=kind,
                episode_id=episode_id,
                limit=limit,
                offset=offset,
            ),
            total=await jobs.count_filtered(
                status=status, kind=kind, episode_id=episode_id
            ),
        )

    async def detail(self, job_id: UUID) -> Job:
        return await self._uow.repo(JobRepository).require(job_id)

    async def recent(self, *, limit: int = 50) -> list[Job]:
        """Newest jobs of any status; the WebSocket's read-only feed."""

        return await self._uow.repo(JobRepository).list_recent(limit=limit)

    async def active(self) -> list[Job]:
        return await self._uow.repo(JobRepository).active()

    # ---------------------------------------------------------- analysis chain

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
            sources = await self._uow.repo(SourceRepository).list_for_episode(
                episode.id
            )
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
                await self.mark_running(root.id)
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

        spec = _registered_task("analyze_episode")
        clean = _validate_task_params(
            "analyze_episode", spec, params or {}, episode_id=episode_id
        )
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
                "invalid params for analyze_episode: "
                "missing required parameter 'episode_id'"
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
                raise ConflictError(
                    f"chain root {root_id} has no failed stage to resume from"
                )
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

    async def _resume_failed_stage(
        self, root: Job, rows: Sequence[Job]
    ) -> tuple[Job, Job] | None:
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
                (
                    row
                    for row in rows
                    if row.status == "queued" and row.enqueued_at is None
                ),
                None,
            )
            if pending is not None:
                await self._enqueue_stage_row(queue, pending)
            return
        counts = {"chain_pumped": 0, "chain_failed": 0, "chain_cancelled": 0}
        await self._pump_chain_root(root, queue, counts)
    async def _stage_row_for(self, root: Job, kind: str) -> Job:
        """Create (idempotently, by input_hash) one stage row for a chain."""

        return await self.create(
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
        return await self.enqueue(fresh, queue)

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
        message = _chain_message(
            stages, next_kind, suffixes=suffixes, hint=True
        )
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

    async def _cancel_chain_children(
        self, root_id: UUID, queue: JobQueue | None
    ) -> int:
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
                        job_id=child.id, queue=self.queue_for(child.kind)
                    )
                except Exception:  # noqa: BLE001 - the DB cancel is durable
                    logger.warning(
                        "could not abort chain child %s", child.id, exc_info=True
                    )
        return cancelled

    async def _pump_chain_root(
        self, root: Job, queue: JobQueue, counts: dict[str, int]
    ) -> None:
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
                    await self.fail_chain(
                        current, kind, stage_row.message or "stage failed"
                    )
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

    # ------------------------------------------------------------------ cancel

    async def cancel(
        self, job_id: UUID, queue: JobQueue | None = None
    ) -> Job:
        """Cancel one active row; for a chain root, cancel + abort its child.

        The root CAS is authoritative (the child stage's start-of-stage and
        advance checks refuse to resurrect a cancelled root). The child
        stage row is CAS-cancelled too and, when a queue is supplied,
        aborted via queue_for(child.kind); the root itself is never aborted
        because it holds no arq job. Without a queue the child row still
        cancels; abort stays the caller's job (episode deletion).
        """

        jobs = self._uow.repo(JobRepository)
        job = await jobs.require(job_id)
        if job.status not in ACTIVE_STATUSES:
            raise ConflictError(
                f"job {job_id} is {job.status}; only queued or running jobs can "
                "be cancelled"
            )

        async with self._uow.transaction():
            changed = await jobs.transition(
                job_id,
                from_statuses=ACTIVE_STATUSES,
                status="cancelled",
                message="cancelled",
                finished_at=_now(),
            )
        if not changed:
            raise ConflictError(f"job {job_id} changed state and cannot be cancelled")
        if is_chain_root(job):
            await self._cancel_chain_children(job_id, queue)
        fresh = await jobs.require(job_id)
        await self._uow.session.refresh(fresh)
        return fresh

    # ------------------------------------------------------------------ transitions

    async def mark_running(self, job_id: UUID) -> bool:
        """queued -> running, or running -> running for an arq retry.

        A first attempt records ``started_at``. A retry keeps the original
        start time (it is the same run from the user's point of view) and only
        clears the transient fields. A job cancelled before pickup stays
        cancelled because neither source status matches.
        """

        jobs = self._uow.repo(JobRepository)
        async with self._uow.transaction():
            started = await jobs.transition(
                job_id,
                from_statuses=("queued",),
                status="running",
                progress=0.0,
                message="",
                started_at=_now(),
                finished_at=None,
            )
            if started:
                return True
            return await jobs.transition(
                job_id,
                from_statuses=("running",),
                status="running",
                progress=0.0,
                message="",
                finished_at=None,
            )

    async def mark_succeeded(self, job_id: UUID) -> bool:
        jobs = self._uow.repo(JobRepository)
        async with self._uow.transaction():
            return await jobs.transition(
                job_id,
                from_statuses=("running",),
                status="succeeded",
                progress=1.0,
                message="",
                finished_at=_now(),
            )

    async def mark_failed(self, job_id: UUID, message: str) -> bool:
        jobs = self._uow.repo(JobRepository)
        async with self._uow.transaction():
            return await jobs.transition(
                job_id,
                from_statuses=ACTIVE_STATUSES,
                status="failed",
                message=message[:_MAX_MESSAGE],
                finished_at=_now(),
            )

    async def mark_cancelled(self, job_id: UUID) -> bool:
        jobs = self._uow.repo(JobRepository)
        async with self._uow.transaction():
            return await jobs.transition(
                job_id,
                from_statuses=ACTIVE_STATUSES,
                status="cancelled",
                message="cancelled",
                finished_at=_now(),
            )

    async def progress(self, job_id: UUID, progress: float, message: str = "") -> bool:
        """running-only progress update; a finished job is never resurrected."""

        jobs = self._uow.repo(JobRepository)
        async with self._uow.transaction():
            return await jobs.transition(
                job_id,
                from_statuses=("running",),
                progress=max(0.0, min(1.0, float(progress))),
                message=message[:_MAX_MESSAGE],
            )

    # ------------------------------------------------------------------ reconcile

    async def reconcile_jobs(
        self,
        queue: JobQueue,
        *,
        stale_after_s: float = 300.0,
        now: datetime | None = None,
    ) -> dict[str, int]:
        """Repair active rows that no arq job backs.

        A row is only touched by a compare-and-set transition, so running the
        reconciler twice (or two at once) is safe: the second pass finds either
        nothing stale, a live arq job, or a row that already left the active
        set. A stale ``queued`` row with a live arq job is left alone; one with
        no arq job is re-enqueued through :meth:`enqueue`, or marked ``failed``
        with a ``reconciler:`` message when that cannot succeed. A stale
        ``queued`` row whose only arq trace is a stranded in-progress key
        is discarded and re-enqueued; a stale ``running`` row in the same
        state on an idle queue is CAS-reset to ``queued``, discarded and
        re-enqueued. A ``running`` row whose arq job is gone
        (``not_found``/``complete``) is marked failed.
        """

        clock = now or _now()
        jobs = self._uow.repo(JobRepository)
        counts = {
            "queued_seen": 0,
            "reenqueued": 0,
            "queued_failed": 0,
            "running_failed": 0,
            "skipped": 0,
            "chain_pumped": 0,
            "chain_failed": 0,
            "chain_cancelled": 0,
        }

        for job in await jobs.active():
            if is_chain_root(job):
                # Roots are durable rows only: the generic queued/running
                # repair below would resurrect a phantom arq job (or fail a
                # healthy running root). The pump owns roots instead.
                try:
                    await self._pump_chain_root(job, queue, counts)
                except Exception:  # noqa: BLE001 - one bad chain must not stop the sweep
                    logger.warning(
                        "chain pump failed for root %s; next sweep retries",
                        job.id,
                        exc_info=True,
                    )
                continue
            root_id = _chain_job_id(job)
            if root_id is not None:
                root = await jobs.get(root_id)
                if (
                    root is not None
                    and is_chain_root(root)
                    and root.status in TERMINAL_STATUSES
                ):
                    # Stage of a terminal root (cancel raced child creation):
                    # cancel the child row instead of running proscribed work.
                    counts["chain_cancelled"] += await self._cancel_chain_children(
                        root_id, queue
                    )
                    continue
            queue_name = self.queue_for(job.kind)
            if job.status == "queued":
                anchor = job.enqueued_at or job.created_at
                if (clock - anchor).total_seconds() < stale_after_s:
                    continue
                counts["queued_seen"] += 1
                state = await queue.status(job_id=job.id, queue=queue_name)
                if state in LIVE_ARQ_STATUSES and state != "in_progress":
                    counts["skipped"] += 1
                    continue
                missing = self._missing_required_params(job)
                if missing:
                    # The row does not store task params, so re-enqueueing
                    # would only make the worker fail on a TypeError.
                    counts["queued_failed"] += 1
                    await self.mark_failed(
                        job.id,
                        "reconciler: cannot reconstruct parameters for "
                        f"{job.kind}: {', '.join(missing)}",
                    )
                    continue
                if state == "in_progress":
                    # Row is queued in Postgres, so no live incarnation
                    # holds this id: the in-progress key is stranded.
                    await queue.discard(job_id=job.id, queue=queue_name)
                try:
                    updated = await self.enqueue(job, queue)
                except Exception as exc:  # noqa: BLE001 - a bad row must not stop the sweep
                    counts["queued_failed"] += 1
                    await self.mark_failed(
                        job.id, f"reconciler: could not re-enqueue: {exc}"
                    )
                    continue
                if updated.status == "queued":
                    counts["reenqueued"] += 1
                else:
                    # Cancelled or otherwise moved while we were enqueueing.
                    counts["skipped"] += 1
            elif job.status == "running":
                state = await queue.status(job_id=job.id, queue=queue_name)
                if state in ("not_found", "complete"):
                    if await self.mark_failed(job.id, "reconciler: no live arq job"):
                        counts["running_failed"] += 1
                    else:
                        counts["skipped"] += 1
                elif state == "in_progress":
                    # Stranded key repair: arq reports in_progress from the
                    # mere existence of the in-progress key, even when the
                    # worker that set it is long gone. A stale running row
                    # on an idle (or silent) queue has no live incarnation:
                    # CAS it back to queued, discard the stale keys, and
                    # enqueue fresh under the same id.
                    anchor = job.started_at or job.enqueued_at or job.created_at
                    if (clock - anchor).total_seconds() < stale_after_s:
                        continue
                    ongoing = await queue.queue_ongoing(queue_name)
                    if ongoing is not None and ongoing != 0:
                        continue
                    missing = self._missing_required_params(job)
                    if missing:
                        if await self.mark_failed(
                            job.id,
                            "reconciler: cannot reconstruct parameters for "
                            f"{job.kind}: {', '.join(missing)}",
                        ):
                            counts["running_failed"] += 1
                        else:
                            counts["skipped"] += 1
                        continue
                    async with self._uow.transaction():
                        reset = await jobs.transition(
                            job.id,
                            from_statuses=("running",),
                            status="queued",
                            started_at=None,
                            enqueued_at=None,
                            progress=0.0,
                            message="reconciler: worker lost; requeued",
                        )
                    if not reset:
                        counts["skipped"] += 1
                        continue
                    await queue.discard(job_id=job.id, queue=queue_name)
                    fresh = await jobs.require(job.id)
                    await self._uow.session.refresh(fresh)
                    try:
                        updated = await self.enqueue(fresh, queue)
                    except Exception as exc:  # noqa: BLE001 - a bad row must not stop the sweep
                        counts["queued_failed"] += 1
                        await self.mark_failed(
                            job.id, f"reconciler: could not re-enqueue: {exc}"
                        )
                        continue
                    if updated.status == "queued":
                        counts["reenqueued"] += 1
                    else:
                        counts["skipped"] += 1
        return counts

    # ------------------------------------------------------------------ helpers

    def _missing_required_params(self, job: Job) -> list[str]:
        """Required task parameters this row cannot reconstruct.

        New rows store their params, so this is the backstop for a legacy row
        (``params = {}``) or a task that gained a required parameter after the
        row was written. The reconciler reports these instead of enqueuing a
        job the worker would reject with a ``TypeError`` on every attempt.
        """

        _ensure_tasks()
        spec = TASK_REGISTRY.try_get(job.kind)
        if spec is None:
            return []
        try:
            parameters = inspect.signature(spec.func).parameters
        except (TypeError, ValueError):  # pragma: no cover - builtins have no signature
            return []
        supplied = self.enqueue_kwargs(job)
        missing: list[str] = []
        for name, parameter in parameters.items():
            if name == "ctx":
                continue
            if parameter.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                continue
            if parameter.default is not inspect.Parameter.empty:
                continue
            if name not in supplied:
                missing.append(name)
        return missing

    async def enqueue(
        self,
        job: Job,
        queue: JobQueue,
        params: Mapping[str, Any] | None = None,
    ) -> Job:
        """Enqueue a queued row and return the row the caller should report.

        ``enqueue_job`` returning ``None`` is ambiguous: an identical job may
        already be held by arq, or a previous finished job may have left the
        row behind. The arq status probe resolves it. The method never returns
        a ``queued`` row that no queue holds: that case is a
        :class:`ConflictError` (HTTP 409).
        """

        if job.status != "queued":
            return job
        if is_chain_root(job):
            # Defense in depth: a chain root must never reach arq, whichever
            # caller hands it over. The pump owns roots; stages enqueue.
            logger.warning("refusing to enqueue chain root %s to arq", job.id)
            return job
        queue_name = self.queue_for(job.kind)
        enqueued = await queue.enqueue(
            kind=job.kind,
            queue=queue_name,
            job_id=job.id,
            params=self.enqueue_kwargs(job, params),
        )
        if enqueued:
            return await self._stamp_enqueued(job.id)
        state = await queue.status(job_id=job.id, queue=queue_name)
        if state in LIVE_ARQ_STATUSES:
            if job.enqueued_at is not None:
                # A live arq job already holds this id; record that fact once.
                return job
            # Fresh/reset row: a LIVE probe here is a stranded stale key
            # (an arq:in-progress:<id> key alone reports in_progress), not
            # a running incarnation - this row was never stamped enqueued.
            # Discard the stale traces and retry once.
            await queue.discard(job_id=job.id, queue=queue_name)
            retried = await queue.enqueue(
                kind=job.kind,
                queue=queue_name,
                job_id=job.id,
                params=self.enqueue_kwargs(job, params),
            )
            if retried:
                return await self._stamp_enqueued(job.id)
            state = await queue.status(job_id=job.id, queue=queue_name)
            if state in LIVE_ARQ_STATUSES:
                # A concurrent caller won the repopulated id; treat as held.
                return await self._stamp_enqueued(job.id)
        raise ConflictError(
            f"job {job.id} could not be enqueued; the queue no longer holds it"
        )

    async def _stamp_enqueued(self, job_id: UUID) -> Job:
        """Record that a queue holds the row, then return the refreshed row."""

        jobs = self._uow.repo(JobRepository)
        async with self._uow.transaction():
            await jobs.transition(
                job_id, from_statuses=("queued",), enqueued_at=_now()
            )
        fresh = await jobs.require(job_id)
        await self._uow.session.refresh(fresh)
        return fresh

    def enqueue_kwargs(
        self, job: Job, params: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Build the arq keyword arguments for one job.

        ``params`` defaults to the row's stored ``job.params``, which is what
        lets the reconciler re-enqueue without the route's transient data.
        Episode-scoped tasks declare ``episode_id`` in their signature, but some
        callers only know the id on the job row. Injecting it here, generically,
        keeps every router free of per-kind argument tables and never overrides
        an explicit value.

        A task without an ``episode_id`` parameter is untouched, so kinds such
        as ``export_pensieve`` keep exactly the params their router built.
        """

        # A transient None (an unrefreshed row) means "no stored params", while
        # an explicit {} is the caller asking for none; both become {}.
        source = job.params if params is None else params
        kwargs = dict(source or {})
        if job.episode_id is None or "episode_id" in kwargs:
            return kwargs

        _ensure_tasks()
        spec = TASK_REGISTRY.try_get(job.kind)
        if spec is None:
            return kwargs
        try:
            parameters = inspect.signature(spec.func).parameters
        except (TypeError, ValueError):  # pragma: no cover - builtins have no signature
            return kwargs
        if "episode_id" in parameters:
            kwargs["episode_id"] = str(job.episode_id)
        return kwargs

    @staticmethod
    def queue_for(kind: str) -> str:
        """The arq queue a kind is enqueued to (cancellation needs it too).

        With ``route_by_device`` enabled (experiment), the device setting
        decides: a kind with a device knob goes to ``gpu:0`` only when the
        knob selects a non-CPU device; otherwise it stays on ``cpu``. A
        GPU-queue kind without a device knob (its backends are CPU ONNX)
        falls back to ``cpu`` as well. On a CPU-only deployment every device
        is ``cpu``, so everything routes to ``cpu``. ``transcribe`` and
        the ``detect_asd*`` kinds are the exceptions: they are always device-routed
        (below), independent of the experiment flag.
        """

        _ensure_tasks()
        spec = TASK_REGISTRY.try_get(kind)
        if spec is None:
            return settings.queue_name
        if kind == "transcribe":
            # An explicit CUDA device on the faster-whisper backend goes to
            # the GPU worker; everything else stays on the cpu queue. A
            # CPU-only deployment keeps asr_device=cpu (the default), so its
            # transcribe jobs never wait on a gpu:0 consumer that does not
            # exist. Sherpa stays on cpu: its CUDA provider is unverified
            # and it already batch-decodes there.
            if str(settings.asr_backend) == "faster-whisper" and cuda_requested(
                str(settings.asr_device)
            ):
                return "gpu:0"
            return "cpu"
        if kind in _UNCONDITIONAL_DEVICE_KINDS:
            # ASD scoring is the one stage with a real CUDA path, driven by
            # asd_device: non-cpu goes to the gpu:0 worker, cpu stays on the
            # cpu queue instead of serializing behind max_jobs=1 for nothing.
            unconditional_field = _DEVICE_KINDS[kind]
            device = str(
                getattr(settings, unconditional_field, "cpu")
            ).strip().lower()
            return "gpu:0" if device != "cpu" else "cpu"
        if not settings.route_by_device:
            return spec.queue
        device_field = _DEVICE_KINDS.get(kind)
        if device_field is not None:
            device = str(getattr(settings, device_field, "cpu")).strip().lower()
            return "gpu:0" if device != "cpu" else "cpu"
        if spec.queue.startswith("gpu"):
            return "cpu"
        return spec.queue


def _now() -> datetime:
    return datetime.now(UTC)


__all__ = [
    "ACTIVE_STATUSES",
    "ANALYSIS_STAGES",
    "JobService",
    "LIVE_ARQ_STATUSES",
    "RERUN_SUCCEEDED_KINDS",
    "RETRYABLE_STATUSES",
    "TERMINAL_STATUSES",
    "input_hash",
    "is_chain_root",
]
