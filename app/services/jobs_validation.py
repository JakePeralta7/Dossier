"""Task param validation, annotation matching and chain-message helpers.

Extracted from app.services.jobs; the JobService facade re-exports the
public names (input_hash, is_chain_root, status tuples, ANALYSIS_STAGES)
so existing imports keep landing here unchanged.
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
from typing import TYPE_CHECKING, Any, Union, get_args, get_origin, get_type_hints
from uuid import UUID

from app.core.exceptions import InvalidOperationError
from app.models.job import Job
from app.queue.registry import TASK_REGISTRY, TaskSpec

if TYPE_CHECKING:
    pass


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
_UNCONDITIONAL_DEVICE_KINDS = frozenset({"detect_asd", "detect_asd_program", "detect_asd_others"})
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
    kind: (best_effort, segment_end) for kind, best_effort, segment_end in ANALYSIS_STAGES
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
        results = [_matches_annotation(value, option) for option in get_args(annotation)]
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
        return " | ".join(_describe_annotation(option) for option in get_args(annotation))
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
    except TypeError, ValueError:
        errors.append("params must contain only JSON values")
    try:
        parameters = inspect.signature(spec.func).parameters
    except TypeError, ValueError:  # pragma: no cover - builtins have no signature
        if errors:
            raise InvalidOperationError(
                f"invalid params for {kind}: " + "; ".join(errors)
            ) from None
        return clean
    hints = _resolved_hints(spec.func)
    accepts_kwargs = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )
    for key, value in clean.items():
        if not isinstance(key, str):
            errors.append(f"key {key!r} is not a string")
            continue
        if key == "ctx":
            # The worker calls spec.func(ctx, **kwargs); a persisted ctx would
            # make every attempt fail with "multiple values for argument".
            errors.append(f"key {key!r} is reserved by the worker; do not pass it")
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
                f"{key} must be {_describe_annotation(annotation)}, got {type(value).__name__}"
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


_CHAIN_REPAIR_HINT = "if this chain stalls, re-POST /analyze or run reconcile_jobs (manual repair)"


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
    + "|".join(re.escape(kind) for kind, best_effort, _end in ANALYSIS_STAGES if best_effort)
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
    return job.kind == "analyze_episode" and isinstance(params.get("chain_stages"), list)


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


def _now() -> datetime:
    return datetime.now(UTC)
