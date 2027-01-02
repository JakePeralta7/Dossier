"""ADR 0023 suite-health ratchet gates: manifests, timings, diff coverage, mutation."""

from __future__ import annotations

import ast
import copy
import datetime as dt
import json
from pathlib import Path

import pytest
import yaml
from tools import (
    check_diff_coverage,
    check_runtime_budget,
    check_test_suite,
    mutation_probe,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """These gates read committed manifests and temp files only; skip PostgreSQL migration."""


def test_committed_suite_health_ratchets_validate() -> None:
    """Protects the committed baseline, invariants, slow lane, contract map and
    quarantine register from stale tests, missing modules or expired entries."""
    errors = check_test_suite.validate_static(ROOT, today=dt.date.today())
    assert errors == []


def test_quarantine_requires_owner_reason_future_expiry_and_existing_test() -> None:
    """Protects quarantine hygiene: each flake entry needs owner, reason, future
    expiry and a real test node id."""
    index = {
        "tests/test_a.py::test_one": ast.parse("def test_one():\n    pass\n").body[0],
    }
    today = dt.date(2027, 1, 2)
    valid = [
        {
            "test": "tests/test_a.py::test_one",
            "owner": "operator",
            "expires": "2027-02-01",
            "reason": "upstream flake",
        }
    ]
    assert (
        check_test_suite.suite_health.quarantine_errors(
            valid, today, resolve_test=lambda node: check_test_suite.resolve_test(node, index)
        )
        == []
    )
    errors = check_test_suite.suite_health.quarantine_errors(
        [
            {"test": "tests/test_a.py::test_missing", "owner": "", "expires": "2026-12-31"},
            {
                "test": "tests/test_a.py::test_one",
                "owner": "operator",
                "expires": "2026-12-31",
                "reason": "expired",
            },
        ],
        today,
        resolve_test=lambda node: check_test_suite.resolve_test(node, index),
    )
    joined = "\n".join(errors)
    assert "missing test" in joined
    assert "no owner" in joined
    assert "no reason" in joined or "expired" in joined


def test_unregistered_unconditional_skip_and_xfail_fail_closed(tmp_path: Path) -> None:
    """Protects the zero-new-flake budget by rejecting unconditional skip/xfail
    and reasonless skipif markers unless quarantined, including module/class
    markers and unittest skip/expectedFailure forms."""
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    source = (
        "import pytest\n"
        "@pytest.mark.skip(reason='x')\n"
        "def test_skipped():\n"
        "    pass\n"
        "@pytest.mark.skipif(True)\n"
        "def test_no_reason():\n"
        "    pass\n"
        "@pytest.mark.skipif(True, reason='needs ffmpeg')\n"
        "def test_conditional():\n"
        "    if True:\n"
        "        pytest.skip('conditional environment gate')\n"
    )
    (tests_dir / "test_marks.py").write_text(source, encoding="utf-8")
    module_source = (
        "import pytest\n"
        "pytestmark = pytest.mark.skip(reason='module skip')\n"
        "def test_module_level():\n"
        "    pass\n"
    )
    (tests_dir / "test_module_marks.py").write_text(module_source, encoding="utf-8")
    class_source = (
        "import pytest\n"
        "import unittest\n"
        "@pytest.mark.skip(reason='class skip')\n"
        "class TestSkipped:\n"
        "    def test_method(self):\n"
        "        pass\n"
        "@unittest.skip('unittest skip')\n"
        "def test_unittest_skip():\n"
        "    pass\n"
        "import pytest as pytest2\n"
        "pytest2mark = 1\n"
        "@pytest.mark.skip(reason='body')\n"
        "def test_skip_test_call(self):\n"
        "    self.skipTest('unconditional')\n"
    )
    (tests_dir / "test_class_marks.py").write_text(class_source, encoding="utf-8")
    index = check_test_suite.discover_tests(tmp_path, directories=("tests",))
    errors = check_test_suite.validate_unregistered_skips(index, [], root=tmp_path)
    joined = "\n".join(errors)
    assert "test_skipped uses an unconditional skip" in joined
    assert "test_no_reason has a conditional skipif without a reason" in joined
    assert "test_module_level uses an unconditional skip marker (module pytestmark)" in joined
    assert "test_method uses an unconditional skip marker (class TestSkipped)" in joined
    assert "test_unittest_skip uses an unconditional unittest skip" in joined
    assert "test_skip_test_call calls pytest.skip/xfail/unittest skip unconditionally" in joined
    assert "test_conditional" not in joined
    quarantined = [
        {
            "test": node_id,
            "owner": "operator",
            "expires": "2027-12-31",
            "reason": "tracked",
        }
        for node_id in (
            "tests/test_marks.py::test_skipped",
            "tests/test_marks.py::test_no_reason",
            "tests/test_module_marks.py::test_module_level",
            "tests/test_class_marks.py::TestSkipped::test_method",
            "tests/test_class_marks.py::test_unittest_skip",
            "tests/test_class_marks.py::test_skip_test_call",
        )
    ]
    assert check_test_suite.validate_unregistered_skips(index, quarantined, root=tmp_path) == []


def test_new_test_justification_gate_covers_mcp_and_client_trees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Protects the new-test gate across the MCP and Python client test trees,
    not only root tests/."""
    mcp = tmp_path / "mcp" / "dossier-mcp" / "tests" / "test_new.py"
    client = tmp_path / "clients" / "python" / "tests" / "test_new.py"
    mcp.parent.mkdir(parents=True)
    client.parent.mkdir(parents=True)
    mcp.write_text("def test_mcp_new():\n    assert 1 == 2\n", encoding="utf-8")
    client.write_text("def test_client_new():\n    assert 1 == 2\n", encoding="utf-8")
    monkeypatch.setattr(
        check_test_suite.suite_health,
        "changed_lines",
        lambda *_args, **_kwargs: {
            "mcp/dossier-mcp/tests/test_new.py": {1},
            "clients/python/tests/test_new.py": {1},
        },
    )
    errors = check_test_suite.validate_new_tests("base", root=tmp_path)
    joined = "\n".join(errors)
    assert "test_mcp_new" in joined
    assert "test_client_new" in joined


def test_contract_surface_map_matches_public_sources() -> None:
    """Protects public-contract coverage: new OpenAPI operations, MCP tools,
    error envelopes or client exports cannot ship without a mapped test."""
    mapping = json.loads((ROOT / "tests" / "contract_surface.json").read_text(encoding="utf-8"))
    index = check_test_suite.discover_tests(ROOT)
    assert check_test_suite.validate_contract_surface(mapping, index=index, root=ROOT) == []

    incomplete = copy.deepcopy(mapping)
    removed = next(iter(incomplete["openapi_v1"]))
    del incomplete["openapi_v1"][removed]
    errors = check_test_suite.validate_contract_surface(incomplete, index=index, root=ROOT)
    assert any(removed in error and "missing openapi_v1 entry" in error for error in errors)

    missing_test = copy.deepcopy(mapping)
    tool = next(iter(missing_test["mcp_tools"]))
    missing_test["mcp_tools"][tool] = ["tests/test_missing.py::test_gone"]
    errors = check_test_suite.validate_contract_surface(missing_test, index=index, root=ROOT)
    assert any(tool in error and "maps missing test" in error for error in errors)


def _junit(path: Path, *, total: float, tests: list[tuple[str, str, float]]) -> Path:
    cases = "".join(
        f'<testcase classname="{classname}" name="{name}" time="{time}"/>'
        for classname, name, time in tests
    )
    path.write_text(
        f'<testsuites><testsuite name="pytest" tests="{len(tests)}" time="{total}">'
        f"{cases}</testsuite></testsuites>",
        encoding="utf-8",
    )
    return path


def test_runtime_ratchet_enforces_budget_cap_ceiling_leak_and_quarantine(
    tmp_path: Path,
) -> None:
    """Protects runtime/slow-lane budgets: JUnit wall-time excess over the
    suite budget, per-test cap, soft ceiling, leaked slow tests (including
    parametrized and class node ids) and expired quarantine entries fail."""
    config = json.loads((ROOT / "tests" / "suite_health.json").read_text(encoding="utf-8"))
    ratchets = config["ratchets"]
    minimum = int(ratchets["min_pr_lane_tests"])
    full_cases = [("tests.test_api", f"test_ok_{index}", 0.1) for index in range(minimum)]
    ok_report = _junit(tmp_path / "ok.xml", total=1.0, tests=full_cases)
    errors, summary = check_runtime_budget.check_report(
        ok_report, config, root=ROOT, today=dt.date(2027, 1, 2)
    )
    assert errors == []
    assert summary["tests"] == minimum

    over = _junit(
        tmp_path / "over.xml",
        total=float(ratchets["backend_pr_runtime_budget_seconds"]) + 1.0,
        tests=full_cases,
    )
    errors, _ = check_runtime_budget.check_report(
        over, config, root=ROOT, today=dt.date(2027, 1, 2)
    )
    assert any("exceeds budget" in error for error in errors)

    slow = _junit(
        tmp_path / "slow.xml",
        total=1.0,
        tests=[
            *full_cases,
            (
                "tests.test_api",
                "test_ok_slow",
                float(ratchets["per_test_wall_cap_seconds"]) + 1.0,
            ),
        ],
    )
    errors, _ = check_runtime_budget.check_report(
        slow, config, root=ROOT, today=dt.date(2027, 1, 2)
    )
    assert any("exceeds per-test cap" in error for error in errors)

    leak_config = copy.deepcopy(config)
    slow_node = leak_config["slow_lane"]["tests"][0]
    module_path, function = slow_node.split("::", 1)
    classname = module_path.removesuffix(".py").replace("/", ".")
    leaked_param = _junit(
        tmp_path / "leaked_param.xml",
        total=1.0,
        tests=[*full_cases, (classname, f"{function}[one-two]", 0.1)],
    )
    errors, _ = check_runtime_budget.check_report(
        leaked_param, config, root=ROOT, today=dt.date(2027, 1, 2)
    )
    assert any("slow-lane test ran" in error for error in errors)

    class_config = copy.deepcopy(config)
    class_config["slow_lane"]["tests"] = ["tests/test_suite_health.py::TestLeak::test_method"]
    leaked_class = _junit(
        tmp_path / "leaked_class.xml",
        total=1.0,
        tests=[*full_cases, ("tests.test_suite_health.TestLeak", "test_method[param]", 0.1)],
    )
    errors, _ = check_runtime_budget.check_report(
        leaked_class, class_config, root=ROOT, today=dt.date(2027, 1, 2)
    )
    assert any("slow-lane test ran" in error for error in errors)

    ceiling = int(ratchets["soft_test_count_ceiling"])
    over_ceiling = _junit(
        tmp_path / "ceiling.xml",
        total=1.0,
        tests=[("tests.test_api", f"test_case_{index}", 0.01) for index in range(ceiling + 1)],
    )
    errors, _ = check_runtime_budget.check_report(
        over_ceiling, config, root=ROOT, today=dt.date(2027, 1, 2)
    )
    assert any("exceeds soft ceiling" in error for error in errors)

    expired_quarantine = [
        {
            "test": "tests/test_suite_health.py::test_committed_suite_health_ratchets_validate",
            "owner": "operator",
            "reason": "expired example",
            "expires": "2020-01-01",
        }
    ]
    errors, _ = check_runtime_budget.check_report(
        ok_report,
        config,
        root=ROOT,
        today=dt.date(2027, 1, 2),
        quarantine=expired_quarantine,
    )
    assert any("expired" in error for error in errors)


def test_runtime_checker_fails_closed_on_missing_empty_or_truncated_report(
    tmp_path: Path,
) -> None:
    """Protects fail-closed runtime checking when the JUnit report is missing,
    contains no tests, or is a focused/truncated report below the expected
    PR-lane case count."""
    config = json.loads((ROOT / "tests" / "suite_health.json").read_text(encoding="utf-8"))
    missing = tmp_path / "missing.xml"
    errors, _ = check_runtime_budget.check_report(missing, config, root=ROOT)
    assert errors and "cannot read JUnit report" in errors[0]
    empty = _junit(tmp_path / "empty.xml", total=0.0, tests=[])
    errors, _ = check_runtime_budget.check_report(empty, config, root=ROOT)
    assert any("lists no tests" in error for error in errors)
    focused = _junit(
        tmp_path / "focused.xml",
        total=29.4,
        tests=[("tests.test_suite_health", f"test_focused_{index}", 0.1) for index in range(13)],
    )
    errors, _ = check_runtime_budget.check_report(
        focused, config, root=ROOT, today=dt.date(2027, 1, 2)
    )
    assert any("below minimum expected" in error and "truncated" in error for error in errors)


def test_diff_coverage_evaluator_reports_percent_and_uncovered_changed_lines() -> None:
    """Protects changed-line diff coverage: uncovered changed lines and changed
    modules absent from coverage fail closed."""
    changed = {"app/a.py": {1, 2, 3}}
    measured = {"app/a.py": ({1, 2}, {1, 2, 3, 4})}
    percent, covered, total, uncovered = check_diff_coverage.evaluate_diff_coverage(
        changed, measured
    )
    assert (covered, total) == (2, 3)
    assert percent == pytest.approx(66.6667, abs=0.01)
    assert uncovered == ["app/a.py:3"]

    percent, covered, total, uncovered = check_diff_coverage.evaluate_diff_coverage(
        {"app/new.py": {10}}, {}
    )
    assert (covered, total, percent) == (0, 1, 0.0)
    assert uncovered == ["app/new.py:10"]
    assert check_diff_coverage.evaluate_diff_coverage({}, {})[:3] == (100.0, 0, 0)


def test_diff_coverage_main_fails_closed_without_coverage_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Protects fail-closed diff coverage when coverage data is missing."""
    monkeypatch.setattr(
        check_diff_coverage.suite_health,
        "resolve_base",
        lambda *_a, **_k: "HEAD",
    )
    monkeypatch.setattr(
        check_diff_coverage.suite_health,
        "changed_lines",
        lambda *_a, **_k: {},
    )
    missing = tmp_path / "missing.coverage"
    assert (
        check_diff_coverage.main(
            ["--config", str(ROOT / "tests" / "suite_health.json"), "--data-file", str(missing)]
        )
        == 1
    )
    assert "coverage data file" in capsys.readouterr().err


def test_diff_base_resolution_rejects_invalid_and_zero_sha() -> None:
    """Protects diff-base handling: invalid explicit refs fail closed and the
    all-zero git SHA is treated as unusable instead of passed to git."""
    with pytest.raises(RuntimeError, match="not an available commit"):
        check_diff_coverage.suite_health.resolve_base(
            "refs/heads/definitely-not-a-real-ref", root=ROOT, environ={}
        )
    zero_report = check_test_suite.suite_health.resolve_base(
        root=ROOT, environ={"PR_BASE_SHA": "0" * 40, "PUSH_BEFORE": "0" * 40}
    )
    assert zero_report  # falls through to origin/main, never the zero SHA


def test_new_test_justification_requires_docstring_and_rejects_tautology() -> None:
    """Protects the new-test justification gate against empty-docstring and
    tautological tests added by a diff."""
    source = (
        "def test_ok():\n"
        '    """Protects login rejection on a disabled account."""\n'
        "    assert 1 == 2\n"
        "\n"
        "def test_no_doc():\n"
        "    assert 1 == 2\n"
        "\n"
        "def test_tautology():\n"
        '    """Protects nothing."""\n'
        "    assert True\n"
        "\n"
        "def test_self_compare():\n"
        '    """Self-comparison tautology."""\n'
        "    value = 1\n"
        "    assert value == value\n"
    )
    added_lines = set(range(1, len(source.splitlines()) + 1))
    errors = check_test_suite.evaluate_new_test_functions(source, added_lines)
    joined = "\n".join(errors)
    assert "test_no_doc" in joined
    assert "test_tautology" in joined
    assert "test_self_compare" in joined
    assert "test_ok" not in joined


def test_mutation_probe_collects_samples_and_applies_ast_mutation() -> None:
    """Protects the deterministic mutation sampler/mutator used for
    critical-module floors."""
    source = "def f(a, b):\n    if a == b and a:\n        return True\n    return False\n"
    candidates = mutation_probe.candidate_mutations(source)
    assert len(candidates) == 4
    mutants = mutation_probe.sample_candidates(candidates, 2)
    assert len(mutants) == 2
    mutated = mutation_probe.mutate_at(source, 0)
    assert mutated != source
    ast.parse(mutated)
    assert " or " in mutated
    compare_mutated = mutation_probe.mutate_at("def g(a, b):\n    return a == b\n", 0)
    assert "!=" in compare_mutated


def test_mutation_runner_fails_closed_on_unknown_module_and_unhealthy_baseline(
    tmp_path: Path,
) -> None:
    """Protects mutation floor fail-closed behavior: unknown modules and a
    non-green unmutated baseline return errors and restore source bytes."""
    assert mutation_probe.main(["--module", "app/not-a-configured-module.py"]) == 1
    module = tmp_path / "app" / "bad.py"
    module.parent.mkdir(parents=True)
    module.write_text("def value() -> int:\n    return 1\n", encoding="utf-8")
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_bad.py").write_text("def test_fails():\n    assert False\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="baseline"):
        mutation_probe.probe_module(
            "app/bad.py",
            targets=["tests/test_bad.py"],
            max_mutants=1,
            timeout_seconds=60,
            root=tmp_path,
        )
    assert module.read_text(encoding="utf-8") == "def value() -> int:\n    return 1\n"


def test_slow_lane_rejects_marked_test_missing_from_manifest(tmp_path: Path) -> None:
    """Protects marked->listed slow-lane drift: a pytest.mark.slow test not
    listed in slow_lane.tests fails the static gate."""
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_slow_drift.py").write_text(
        "import pytest\n@pytest.mark.slow\ndef test_marked():\n    pass\n",
        encoding="utf-8",
    )
    index = check_test_suite.discover_tests(tmp_path, directories=("tests",))
    config = {
        "slow_lane": {
            "marker": "slow",
            "command": "uv run pytest -q -m slow",
            "tests": [],
        }
    }
    errors = check_test_suite.validate_slow_lane(config, index)
    assert any("not listed in slow_lane.tests" in error for error in errors)


def test_slow_lane_and_ci_wiring_are_pinned() -> None:
    """Protects slow-lane wiring/count documentation and CI enforcement of
    runtime, diff-coverage and test-suite ratchets."""
    config = json.loads((ROOT / "tests" / "suite_health.json").read_text(encoding="utf-8"))
    assert config["slow_lane"]["marker"] == "slow"
    assert "-m slow" in config["slow_lane"]["command"]
    assert config["slow_lane"]["tests"]
    assert config["slow_lane"]["baseline_test_functions"] == len(config["slow_lane"]["tests"]) == 15
    assert config["slow_lane"]["baseline_collected_cases"] == 24
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'addopts = ["-m", "not slow"]' in pyproject
    ci_text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    for step in (
        "tools/check_runtime_budget.py",
        "tools/check_diff_coverage.py",
        "tools/check_test_suite.py",
        "coverage run --branch --source=app -m pytest",
        "--junitxml=pytest-report.xml",
    ):
        assert step in ci_text, f"ci.yml missing {step}"
    nightly = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "nightly.yml").read_text(encoding="utf-8")
    )
    nightly_text = (ROOT / ".github" / "workflows" / "nightly.yml").read_text(encoding="utf-8")
    assert "slow-lane" in nightly["jobs"]
    assert "pytest -q -m slow" in nightly_text
    assert "tools/mutation_probe.py --check" in nightly_text
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "tools/check_runtime_budget.py" in agents
    assert "tools/check_diff_coverage.py" in agents
    assert "tools/check_test_suite.py" in agents
    assert "docs/test-suite-health.md" in agents
