"""Enforce the ADR 0023 changed-line diff-coverage ratchet for ``app/``.

Only executable lines touched by the branch diff (merge-base to ``HEAD``) are
measured; global coverage is never used as a gate. A changed ``app/`` file
absent from coverage data is treated as fully uncovered (fail closed), as are
a missing ``.coverage`` file or an unusable diff base.

Usage::

    uv run coverage run --branch --source=app -m pytest -q -m "not slow"
    uv run python tools/check_diff_coverage.py
    uv run python tools/check_diff_coverage.py --base origin/main
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import coverage
from coverage.exceptions import CoverageException

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import suite_health

ROOT = suite_health.ROOT
DEFAULT_DATA_FILE = ROOT / ".coverage"


def load_executed_lines(data_file: Path, root: Path = ROOT) -> dict[str, tuple[set[int], set[int]]]:
    """Return ``(executed, executable)`` line sets keyed by repo-relative path."""
    if not data_file.is_file():
        raise RuntimeError(f"coverage data file {data_file} is missing; run coverage first")
    cov = coverage.Coverage(data_file=str(data_file))
    try:
        cov.load()
        data = cov.get_data()
    except CoverageException as exc:
        raise RuntimeError(f"cannot read coverage data {data_file}: {exc}") from exc
    measured: dict[str, tuple[set[int], set[int]]] = {}
    for filename in data.measured_files():
        try:
            relative = Path(filename).resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            relative = Path(filename).name
        executed = set(data.lines(filename) or ())
        try:
            _filename, statements, _excluded, _missing, _missing_formatted = cov.analysis2(filename)
            executable = set(statements)
        except OSError, ValueError, CoverageException:
            executable = set(executed)
        measured[relative] = (executed, executable)
    return measured


def evaluate_diff_coverage(
    changed: dict[str, set[int]],
    measured: dict[str, tuple[set[int], set[int]]],
) -> tuple[float, int, int, list[str]]:
    """Return ``(percent, covered, total, uncovered_descriptions)``."""
    covered_total = 0
    executable_total = 0
    uncovered: list[str] = []
    for path in sorted(changed):
        if path not in measured:
            # Fail closed: a changed module absent from the coverage report
            # cannot prove its changed lines ran.
            executed: set[int] = set()
            executable = set(changed[path])
        else:
            executed, executable = measured[path]
        target = changed[path] & executable
        if not target:
            continue
        hit = target & executed
        covered_total += len(hit)
        executable_total += len(target)
        uncovered.extend(f"{path}:{line}" for line in sorted(target - hit))
    percent = 100.0 if executable_total == 0 else (covered_total / executable_total) * 100.0
    return percent, covered_total, executable_total, uncovered


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=None, help="base ref (default: env/CI origin/main)")
    parser.add_argument("--data-file", type=Path, default=DEFAULT_DATA_FILE)
    parser.add_argument("--config", type=Path, default=suite_health.CONFIG_PATH)
    args = parser.parse_args(argv)
    try:
        config = suite_health.load_config(args.config)
        ratchets = config["ratchets"]
        threshold = float(ratchets["diff_coverage_min_percent"])
        source_prefix = str(ratchets.get("diff_coverage_source", "app"))
        base_commit = suite_health.resolve_base(args.base, root=ROOT)
        changed = suite_health.changed_lines(base_commit, root=ROOT, paths=(source_prefix,))
        measured = load_executed_lines(args.data_file, root=ROOT)
    except (KeyError, OSError, RuntimeError, SyntaxError, ValueError) as exc:
        print(f"DIFF COVERAGE FAILED: {exc}", file=sys.stderr)
        return 1
    percent, covered, total, uncovered = evaluate_diff_coverage(changed, measured)
    print(
        f"diff coverage: {percent:.1f}% ({covered}/{total} changed executable "
        f"{source_prefix}/ lines, threshold {threshold:.1f}%)"
    )
    if uncovered:
        print("uncovered changed lines: " + ", ".join(uncovered), file=sys.stderr)
    if percent + 1e-9 < threshold:
        print(
            f"DIFF COVERAGE FAILED: {percent:.1f}% is below the {threshold:.1f}% threshold",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
