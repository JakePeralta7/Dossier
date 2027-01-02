"""Enforce the ADR 0023 runtime budget from a pytest JUnit report.

    uv run python tools/check_runtime_budget.py pytest-report.xml

JUnit ``time`` attributes measure testcase wall time (setup, call and
teardown) and testsuite wall time, not just call duration. The gate fails
closed when:

- the JUnit report is missing, malformed or empty;
- the PR-lane suite wall time exceeds the configured budget;
- any non-slow testcase's JUnit wall time exceeds the enforced per-test cap;
- a ``pytest.mark.slow`` test leaked into the PR lane (parametrized and
  class-based node ids normalized);
- the JUnit test count exceeds the documented soft ceiling; or
- the quarantine register has an ownerless, reasonless or expired entry.

Slow tests are marked ``pytest.mark.slow`` and excluded from the PR lane; the
slow-lane command runs them separately.
"""

from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import suite_health

ROOT = suite_health.ROOT
DEFAULT_REPORT = ROOT / "pytest-report.xml"
_PARAM_RE = re.compile(r"\[.*\]$")


def _strip_params(name: str) -> str:
    return _PARAM_RE.sub("", name)


def _normalize_nodeid(nodeid: str) -> str:
    return "::".join(_strip_params(part) for part in nodeid.split("::"))


def _resolve_classname(classname: str, root: Path = ROOT) -> tuple[str, list[str]]:
    """Split a JUnit classname into a repo-relative test file and class parts."""
    parts = [part for part in classname.split(".") if part]
    for index in range(len(parts), 0, -1):
        candidate = "/".join(parts[:index]) + ".py"
        if (root / candidate).is_file():
            return candidate, parts[index:]
    return classname.replace(".", "/") + ".py", []


def case_nodeids(case: ET.Element, root: Path = ROOT) -> tuple[set[str], str]:
    """Return candidate normalized node ids and a display id for one testcase."""
    path, class_parts = _resolve_classname(case.attrib.get("classname", ""), root)
    function = _strip_params(case.attrib.get("name", ""))
    candidates = {f"{path}::{function}"}
    display = f"{path}::{function}"
    if class_parts:
        class_node = "::".join([*class_parts, function])
        candidates.add(f"{path}::{class_node}")
        display = f"{path}::{class_node}"
    return candidates, display


def check_report(
    report_path: Path,
    config: dict,
    *,
    root: Path = ROOT,
    today: date | None = None,
    quarantine: list | None = None,
) -> tuple[list[str], dict[str, object]]:
    """Validate a JUnit report; return ``(errors, summary)``."""
    try:
        tree = ET.parse(report_path)
    except (OSError, ET.ParseError) as exc:
        return [f"cannot read JUnit report {report_path}: {exc}"], {}
    tree_root = tree.getroot()
    if tree_root.tag == "testsuites":
        suites = tree_root.findall("testsuite")
        if not suites:
            return ["JUnit report has no testsuite element"], {}
    else:
        suites = [tree_root]
    ratchets = config["ratchets"]
    budget = float(ratchets["backend_pr_runtime_budget_seconds"])
    per_test_cap = float(ratchets["per_test_wall_cap_seconds"])
    ceiling = int(ratchets["soft_test_count_ceiling"])
    minimum = int(ratchets["min_pr_lane_tests"])
    slow = {_normalize_nodeid(key) for key in config["slow_lane"]["tests"]}
    entries = (
        quarantine
        if quarantine is not None
        else suite_health.load_quarantine(root / "tests" / "quarantine.json")
    )
    errors = suite_health.quarantine_errors(entries, today or date.today())
    total = sum(float(suite.attrib.get("time", "0")) for suite in suites)
    count = sum(int(suite.attrib.get("tests", "0")) for suite in suites)
    if count == 0:
        errors.append("JUnit report lists no tests")
    if count < minimum:
        errors.append(
            f"JUnit PR-lane test count {count} is below minimum expected {minimum}; "
            "the report is truncated or missing tests"
        )
    if total > budget:
        errors.append(
            f"JUnit PR suite wall time {total:.1f}s exceeds budget {budget:.0f}s "
            "(optimize or move the slow test to the slow lane)"
        )
    if count > ceiling:
        errors.append(
            f"JUnit test count {count} exceeds soft ceiling {ceiling}; "
            "consolidate tests or update the documented ceiling rationale"
        )
    for suite in suites:
        for case in suite.iter("testcase"):
            candidates, display = case_nodeids(case, root)
            test_time = float(case.attrib.get("time", "0"))
            if slow & candidates:
                errors.append(f"slow-lane test ran in the PR lane: {display}")
            elif test_time > per_test_cap:
                errors.append(
                    f"{display} JUnit wall time {test_time:.1f}s exceeds per-test cap "
                    f"{per_test_cap:.0f}s (includes setup/call/teardown); optimize it or "
                    "mark it pytest.mark.slow"
                )
    summary = {"tests": count, "wall_seconds": round(total, 2)}
    print(
        f"backend PR lane: {count} tests, JUnit suite wall time {total:.1f}s "
        f"(minimum {minimum}, budget {budget:.0f}s, per-test wall cap "
        f"{per_test_cap:.0f}s, soft ceiling {ceiling})"
    )
    return errors, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", nargs="?", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--config", type=Path, default=suite_health.CONFIG_PATH)
    args = parser.parse_args(argv)
    try:
        config = suite_health.load_config(args.config)
    except (OSError, ValueError) as exc:
        print(f"RUNTIME BUDGET FAILED: {exc}", file=sys.stderr)
        return 1
    errors, _summary = check_report(args.report, config)
    for error in errors:
        print(f"RUNTIME BUDGET FAILED: {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
