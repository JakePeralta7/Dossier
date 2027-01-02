"""Shared loading and validation helpers for the ADR 0023 suite-health gates.

The committed manifests live under ``tests/``:

- ``tests/suite_health.json`` -- measured baseline, numeric ratchets, slow
  lane, critical-module mutation floors and invariants register;
- ``tests/quarantine.json`` -- owner-and-expiry flake/quarantine register;
- ``tests/contract_surface.json`` -- public-surface-to-test map.

This module owns the manifest paths, fail-closed diff-base resolution, changed
line extraction and the quarantine register validation shared by the CI gates
and ``tests/test_suite_health.py``.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "tests" / "suite_health.json"
QUARANTINE_PATH = ROOT / "tests" / "quarantine.json"
CONTRACT_MAP_PATH = ROOT / "tests" / "contract_surface.json"

_ZERO_SHA = "0" * 40


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    data = load_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def load_quarantine(path: Path = QUARANTINE_PATH) -> Any:
    return load_json(path)


def quarantine_errors(
    entries: Any,
    today: dt.date,
    *,
    resolve_test: Callable[[str], bool] | None = None,
) -> list[str]:
    """Validate every quarantine entry: owner, reason, future expiry, real test."""
    errors: list[str] = []
    if not isinstance(entries, list):
        return ["quarantine register must be a JSON list"]
    seen: set[str] = set()
    for position, entry in enumerate(entries):
        label = f"quarantine entry #{position}"
        if not isinstance(entry, dict):
            errors.append(f"{label} must be an object")
            continue
        test = entry.get("test")
        owner = entry.get("owner")
        reason = entry.get("reason")
        expires = entry.get("expires")
        if not isinstance(test, str) or not test.strip():
            errors.append(f"{label} is missing a test node id")
            continue
        if test in seen:
            errors.append(f"{label} duplicates {test}")
        seen.add(test)
        if resolve_test is not None and not resolve_test(test):
            errors.append(f"{label} references missing test {test}")
        if not isinstance(owner, str) or not owner.strip():
            errors.append(f"{label} ({test}) has no owner")
        if not isinstance(reason, str) or not reason.strip():
            errors.append(f"{label} ({test}) has no reason")
        if not isinstance(expires, str):
            errors.append(f"{label} ({test}) has no ISO expiry date")
        else:
            try:
                expiry = dt.date.fromisoformat(expires)
            except ValueError:
                errors.append(f"{label} ({test}) has invalid expiry {expires!r}")
            else:
                if expiry < today:
                    errors.append(f"{label} ({test}) expired on {expires}")
    return errors


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        text=True,
    )


def resolve_base(
    explicit: str | None = None,
    *,
    root: Path = ROOT,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Resolve the merge-base of the branch diff against ``HEAD`` (fail closed).

    Candidate order: explicit argument, ``DOSSIER_DIFF_BASE``, CI
    ``PR_BASE_SHA``, CI ``PUSH_BEFORE``, then ``origin/main``. Empty values and
    the all-zero git SHA (used by GitHub for a deleted/initial ref) are treated
    as unusable rather than silently accepted; if no candidate resolves to a
    real commit with a merge-base, raise so the gate fails closed.
    """
    env = os.environ if environ is None else environ
    candidates: list[tuple[str, str]] = []
    if explicit:
        candidates.append(("explicit base", explicit))
    for key in ("DOSSIER_DIFF_BASE", "PR_BASE_SHA", "PUSH_BEFORE"):
        value = env.get(key, "").strip()
        if value:
            candidates.append((key, value))
    candidates.append(("origin/main", "origin/main"))

    problems: list[str] = []
    for label, candidate in candidates:
        if not candidate or candidate == _ZERO_SHA:
            problems.append(f"{label} is empty or the zero SHA")
            continue
        resolved = _git(root, "rev-parse", "--verify", f"{candidate}^{{commit}}")
        if resolved.returncode != 0:
            problems.append(f"{label} {candidate!r} is not an available commit")
            if label != "origin/main":
                # An explicitly requested/CI-provided base must exist; do not
                # silently fall back to a different revision.
                raise RuntimeError(f"diff base unavailable: {problems[-1]}")
            continue
        merged = _git(root, "merge-base", resolved.stdout.strip(), "HEAD")
        if merged.returncode != 0 or not merged.stdout.strip():
            raise RuntimeError(f"could not find a merge-base between {candidate!r} and HEAD")
        return merged.stdout.strip()
    raise RuntimeError("no usable diff base: " + "; ".join(problems))


def changed_lines(
    base_commit: str,
    *,
    root: Path = ROOT,
    paths: tuple[str, ...] = ("app",),
    suffixes: tuple[str, ...] = (".py",),
    diff_filter: str = "AMCR",
) -> dict[str, set[int]]:
    """Return added/modified line numbers per repo-relative file under *paths*."""
    result = _git(
        root,
        "diff",
        "--unified=0",
        "--no-color",
        f"--diff-filter={diff_filter}",
        base_commit,
        "HEAD",
        "--",
        *paths,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git diff failed: {result.stderr.strip()}")
    changed: dict[str, set[int]] = {}
    current: str | None = None
    for raw in result.stdout.splitlines():
        if raw.startswith("+++ b/"):
            candidate = raw[len("+++ b/") :]
            current = candidate if candidate.endswith(suffixes) else None
            if current is not None:
                changed.setdefault(current, set())
            continue
        if raw.startswith("+++ /dev/null"):
            current = None
            continue
        if current is None or not raw.startswith("@@"):
            continue
        header = raw.split("@@", 2)[1].strip()
        plus = next((part for part in header.split() if part.startswith("+")), "")
        if not plus:
            continue
        start_raw, _, count_raw = plus[1:].partition(",")
        start = int(start_raw)
        count = int(count_raw) if count_raw else 1
        if count > 0:
            changed[current].update(range(start, start + count))
    return {path: lines for path, lines in changed.items() if lines}
