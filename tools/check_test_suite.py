"""ADR 0023 test-suite ratchet static gate and new-test justification gate.

Reads the committed manifests under ``tests/`` and fails closed when:

- the quarantine register has an ownerless, reasonless, expired, duplicate or
  missing-test entry;
- an unconditional skip/xfail marker is not backed by a quarantine entry (or a
  conditional ``skipif`` lacks a reason);
- an invariant, slow-lane test, mutation floor target or contract-map test
  references a missing test file/function;
- the slow lane list has a test without ``pytest.mark.slow``;
- the mutation floors do not cover 3-5 existing critical modules, or a floor
  exceeds its recorded measured baseline;
- the committed invariants register or contract-surface map is stale against
  the public surface sources; or
- a test function added by the branch diff lacks a justification docstring or
  contains a tautological assertion.

Usage::

    uv run python tools/check_test_suite.py
    uv run python tools/check_test_suite.py --base origin/main
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import json
import re
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import suite_health

ROOT = suite_health.ROOT
_TEST_FUNCTION_PREFIX = "test_"
_ALLOWED_LAYERS = frozenset({"unit", "api", "contract", "integration", "e2e"})
_HTTP_METHODS = frozenset({"get", "post", "put", "patch", "delete", "head", "options"})
_TEST_DIRS = ("tests", "mcp/dossier-mcp/tests", "clients/python/tests")
_NEW_TEST_PATHS = _TEST_DIRS


def discover_tests(
    root: Path = ROOT, directories: tuple[str, ...] = _TEST_DIRS
) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    """Index ``path::test_name`` and ``path::TestClass::test_name`` nodes."""
    index: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for directory in directories:
        base = root / directory
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            if path.name == "__init__.py":
                continue
            relative = path.relative_to(root).as_posix()
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=relative)
            for node in tree.body:
                if isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef)
                ) and node.name.startswith(_TEST_FUNCTION_PREFIX):
                    index[f"{relative}::{node.name}"] = node
                elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                    for child in node.body:
                        if isinstance(
                            child, (ast.FunctionDef, ast.AsyncFunctionDef)
                        ) and child.name.startswith(_TEST_FUNCTION_PREFIX):
                            index[f"{relative}::{node.name}::{child.name}"] = child
    return index


def _strip_params(node_id: str) -> str:
    return "::".join(part.split("[", 1)[0] for part in node_id.split("::"))


def resolve_test(node_id: str, index: dict[str, Any]) -> bool:
    """Resolve parametrized or plain pytest node ids against discovered tests."""
    return isinstance(node_id, str) and _strip_params(node_id) in index


def _is_slow_marked(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for decorator in node.decorator_list:
        text = ast.unparse(decorator)
        if re.search(r"mark\.slow\b", text) or text in {"mark.slow", "slow"}:
            return True
    return False


def _decorator_texts(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    return [ast.unparse(decorator) for decorator in node.decorator_list]


def _mark_text_errors(text: str, node_id: str, *, scope: str = "") -> list[str]:
    suffix = f" ({scope})" if scope else ""
    errors: list[str] = []
    if re.search(r"mark\.skip\b", text):
        errors.append(
            f"{node_id} uses an unconditional skip marker{suffix}; fix the test or add a "
            "quarantine entry with owner and expiry"
        )
    elif "mark.xfail" in text:
        errors.append(
            f"{node_id} uses xfail{suffix}; fix the test or add a quarantine entry with "
            "owner and expiry"
        )
    elif "mark.skipif" in text and "reason" not in text:
        errors.append(f"{node_id} has a conditional skipif without a reason string{suffix}")
    if re.search(r"\bunittest\.skip\b", text) or re.search(r"\bunittest\.expectedFailure\b", text):
        errors.append(
            f"{node_id} uses an unconditional unittest skip/expectedFailure marker{suffix}; "
            "fix the test or add a quarantine entry with owner and expiry"
        )
    stripped = text.strip().lstrip("@")
    if re.match(r"^(?:unittest\.)?(?:skip|expectedFailure)\(", stripped):
        errors.append(
            f"{node_id} uses an unconditional unittest skip/expectedFailure marker{suffix}; "
            "fix the test or add a quarantine entry with owner and expiry"
        )
    return errors


class _UnconditionalSkipFinder(ast.NodeVisitor):
    """Find top-level skip/xfail calls not guarded by a branch."""

    _CONDITIONAL = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Match)

    def __init__(self) -> None:
        self.found = False
        self.conditional_depth = 0

    def visit(self, node: ast.AST) -> None:
        if isinstance(node, self._CONDITIONAL):
            self.conditional_depth += 1
            self.generic_visit(node)
            self.conditional_depth -= 1
            return
        if isinstance(node, ast.Try):
            # Body/else/finally are top-level; exception handlers are conditional.
            for statement in node.body:
                self.visit(statement)
            for handler in node.handlers:
                self.conditional_depth += 1
                for statement in handler.body:
                    self.visit(statement)
                self.conditional_depth -= 1
            for statement in node.orelse:
                self.visit(statement)
            for statement in node.finalbody:
                self.visit(statement)
            return
        if self.conditional_depth == 0:
            if isinstance(node, ast.Call):
                func = node.func
                if (
                    isinstance(func, ast.Attribute)
                    and func.attr in {"skip", "xfail"}
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "pytest"
                ) or (isinstance(func, ast.Attribute) and func.attr == "skipTest"):
                    self.found = True
            if isinstance(node, ast.Raise) and node.exc is not None:
                exc = node.exc
                if (isinstance(exc, ast.Name) and exc.id == "SkipTest") or (
                    isinstance(exc, ast.Call)
                    and isinstance(exc.func, ast.Attribute)
                    and exc.func.attr == "SkipTest"
                ):
                    self.found = True
        self.generic_visit(node)


def _pytestmark_texts(tree: ast.Module) -> list[str]:
    texts: list[str] = []
    for node in tree.body:
        target_names: list[str] = []
        value: ast.expr | None = None
        if isinstance(node, ast.Assign):
            target_names = [target.id for target in node.targets if isinstance(target, ast.Name)]
            value = node.value
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name):
                target_names = [node.target.id]
            value = node.value
        if "pytestmark" not in target_names or value is None:
            continue
        if isinstance(value, (ast.List, ast.Tuple)):
            texts.extend(ast.unparse(element) for element in value.elts)
        else:
            texts.append(ast.unparse(value))
    return texts


def skip_xfail_errors(
    node_id: str,
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> list[str]:
    """Report unconditional skip/xfail markers or a reasonless ``skipif``."""
    errors: list[str] = []
    for text in _decorator_texts(node):
        errors.extend(_mark_text_errors(text, node_id))
    finder = _UnconditionalSkipFinder()
    for statement in node.body:
        finder.visit(statement)
    if finder.found:
        errors.append(
            f"{node_id} calls pytest.skip/xfail/unittest skip unconditionally; fix the "
            "test or add a quarantine entry with owner and expiry"
        )
    return errors


def validate_unregistered_skips(
    index: dict[str, Any],
    quarantine_entries: Any,
    *,
    root: Path = ROOT,
) -> list[str]:
    quarantined = {
        _strip_params(str(entry.get("test", "")))
        for entry in (quarantine_entries if isinstance(quarantine_entries, list) else [])
        if isinstance(entry, dict)
    }
    errors: list[str] = []
    for node_id, node in sorted(index.items()):
        if _strip_params(node_id) in quarantined:
            continue
        errors.extend(skip_xfail_errors(node_id, node))
    by_file: dict[str, list[str]] = {}
    for node_id in index:
        by_file.setdefault(node_id.split("::", 1)[0], []).append(node_id)
    for relative, node_ids in sorted(by_file.items()):
        path = root / relative
        if not path.is_file():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=relative)
        for text in _pytestmark_texts(tree):
            targets = node_ids or [relative]
            for node_id in targets:
                if _strip_params(node_id) in quarantined:
                    continue
                errors.extend(_mark_text_errors(text, node_id, scope="module pytestmark"))
        for class_node in tree.body:
            if not (isinstance(class_node, ast.ClassDef) and class_node.name.startswith("Test")):
                continue
            class_texts = [ast.unparse(decorator) for decorator in class_node.decorator_list]
            if not class_texts:
                continue
            prefix = f"{relative}::{class_node.name}::"
            methods = [node_id for node_id in node_ids if node_id.startswith(prefix)]
            for text in class_texts:
                for node_id in methods:
                    if _strip_params(node_id) in quarantined:
                        continue
                    errors.extend(
                        _mark_text_errors(text, node_id, scope=f"class {class_node.name}")
                    )
    return errors


def validate_invariants(config: dict[str, Any], index: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    invariants = config.get("invariants")
    if not isinstance(invariants, list) or not invariants:
        return ["suite_health.json invariants register is empty"]
    ids: set[str] = set()
    for position, invariant in enumerate(invariants):
        label = f"invariant #{position}"
        if not isinstance(invariant, dict):
            errors.append(f"{label} must be an object")
            continue
        invariant_id = invariant.get("id")
        property_text = invariant.get("property")
        test = invariant.get("test")
        layer = invariant.get("layer")
        if not isinstance(invariant_id, str) or not invariant_id:
            errors.append(f"{label} is missing an id")
        elif invariant_id in ids:
            errors.append(f"{label} duplicates id {invariant_id}")
        else:
            ids.add(invariant_id)
        if not isinstance(property_text, str) or not property_text.strip():
            errors.append(f"{label} is missing a property description")
        if layer not in _ALLOWED_LAYERS:
            errors.append(f"{label} has unsupported layer {layer!r}")
        if not isinstance(test, str) or not resolve_test(test, index):
            errors.append(f"{label} references missing test {test}")
    return errors


def _exists_or_resolves(target: Any, root: Path, index: dict[str, Any]) -> bool:
    if not isinstance(target, str) or not target:
        return False
    if "::" in target:
        return resolve_test(target, index)
    return (root / target).is_file()


def validate_mutation_floors(
    config: dict[str, Any],
    root: Path = ROOT,
    index: dict[str, Any] | None = None,
) -> list[str]:
    errors: list[str] = []
    floors = config.get("mutation_floors")
    if not isinstance(floors, dict) or not floors:
        return ["suite_health.json mutation_floors is empty"]
    if not 3 <= len(floors) <= 5:
        errors.append("mutation_floors must cover 3-5 critical modules")
    if config.get("mutation_policy") != "sampled-ast-operators-v1":
        errors.append("mutation_policy must be 'sampled-ast-operators-v1'")
    test_index = index if index is not None else discover_tests(root)
    for module, entry in sorted(floors.items()):
        label = f"mutation floor for {module}"
        if not (root / module).is_file():
            errors.append(f"{label} names a missing module")
            continue
        if not isinstance(entry, dict):
            errors.append(f"{label} must be an object")
            continue
        floor = entry.get("floor_percent")
        measured = entry.get("measured_percent")
        if not isinstance(floor, (int, float)) or not 0 <= floor <= 100:
            errors.append(f"{label} has invalid floor_percent")
            continue
        if not isinstance(measured, (int, float)) or not 0 <= measured <= 100:
            errors.append(f"{label} has invalid measured_percent")
            continue
        if floor > measured:
            errors.append(f"{label} floor {floor} exceeds measured baseline {measured}")
        sample = entry.get("sample_mutants")
        if not isinstance(sample, int) or not 1 <= sample <= 20:
            errors.append(f"{label} has invalid sample_mutants")
        targets = entry.get("test_targets")
        if not isinstance(targets, list) or not targets:
            errors.append(f"{label} has no test_targets")
        else:
            for target in targets:
                if not _exists_or_resolves(target, root, test_index):
                    errors.append(f"{label} references missing test target {target}")
    return errors


def validate_slow_lane(config: dict[str, Any], index: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    slow_lane = config.get("slow_lane")
    if not isinstance(slow_lane, dict):
        return ["suite_health.json slow_lane is missing"]
    if slow_lane.get("marker") != "slow":
        errors.append("slow_lane.marker must be 'slow'")
    if not isinstance(slow_lane.get("command"), str) or not slow_lane.get("command"):
        errors.append("slow_lane.command is required")
    tests = slow_lane.get("tests")
    if not isinstance(tests, list):
        errors.append("slow_lane.tests must be a list")
        return errors
    listed: set[str] = set()
    for node_id in tests:
        if not isinstance(node_id, str) or not resolve_test(node_id, index):
            errors.append(f"slow_lane references missing test {node_id}")
            continue
        listed.add(_strip_params(node_id))
        node = index[_strip_params(node_id)]
        if not _is_slow_marked(node):
            errors.append(f"slow_lane test {node_id} is not marked pytest.mark.slow")
    for node_id, node in sorted(index.items()):
        if _is_slow_marked(node) and _strip_params(node_id) not in listed:
            errors.append(f"slow-marked test {node_id} is not listed in slow_lane.tests")
    return errors


def validate_runtime_config(config: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    adr = config.get("adr")
    if not isinstance(adr, str) or "0023-test-suite-right-sizing.md" not in adr:
        errors.append("suite_health.json adr must reference ADR 0023")
    if config.get("schema_version") != 1:
        errors.append("suite_health.json schema_version must be 1")
    ratchets = config.get("ratchets")
    if not isinstance(ratchets, dict):
        return errors + ["suite_health.json ratchets is missing"]
    for key in (
        "backend_pr_runtime_budget_seconds",
        "slow_lane_threshold_seconds",
        "per_test_wall_cap_seconds",
        "soft_test_count_ceiling",
        "min_pr_lane_tests",
    ):
        value = ratchets.get(key)
        if not isinstance(value, (int, float)) or value <= 0:
            errors.append(f"ratchets.{key} must be a positive number")
    diff = ratchets.get("diff_coverage_min_percent")
    if not isinstance(diff, (int, float)) or not 0 <= diff <= 100:
        errors.append("ratchets.diff_coverage_min_percent must be between 0 and 100")
    baseline = config.get("baseline")
    if not isinstance(baseline, dict) or not isinstance(baseline.get("commit"), str):
        errors.append("suite_health.json baseline.commit is required")
    else:
        baseline_tests = baseline.get("backend_full_suite_tests")
        ceiling = ratchets.get("soft_test_count_ceiling")
        minimum = ratchets.get("min_pr_lane_tests")
        if (
            isinstance(baseline_tests, int)
            and isinstance(ceiling, (int, float))
            and ceiling < baseline_tests
        ):
            errors.append("ratchets.soft_test_count_ceiling is below the measured baseline count")
        if (
            isinstance(baseline_tests, int)
            and isinstance(minimum, (int, float))
            and minimum > baseline_tests
        ):
            errors.append("ratchets.min_pr_lane_tests exceeds the measured baseline count")
        if (
            isinstance(minimum, (int, float))
            and isinstance(ceiling, (int, float))
            and minimum > ceiling
        ):
            errors.append("ratchets.min_pr_lane_tests exceeds soft_test_count_ceiling")
    if ratchets.get("new_test_justification_required") is not True:
        errors.append("ratchets.new_test_justification_required must be true")
    return errors


def _openapi_operations(root: Path) -> set[str]:
    spec = json.loads((root / "contracts" / "openapi-v1.json").read_text(encoding="utf-8"))
    return {
        f"{method.upper()} {path}"
        for path, methods in spec.get("paths", {}).items()
        for method in methods
        if method.lower() in _HTTP_METHODS
    }


def _mcp_tools(root: Path) -> set[str]:
    golden = json.loads(
        (root / "mcp" / "dossier-mcp" / "tests" / "golden" / "tools.json").read_text(
            encoding="utf-8"
        )
    )
    return set(golden) if isinstance(golden, dict) else set()


def _error_envelopes(root: Path) -> set[str]:
    table = json.loads(
        (root / "web" / "src" / "test" / "error-envelopes.contract.json").read_text(
            encoding="utf-8"
        )
    )
    return {f"{status}:{body['code']}" for status, body in table.items()}


def _client_exports(root: Path) -> set[str]:
    init_path = root / "clients" / "python" / "src" / "dossier_client" / "__init__.py"
    tree = ast.parse(init_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "__all__"
                    and isinstance(node.value, (ast.List, ast.Tuple))
                ):
                    return {
                        element.value
                        for element in node.value.elts
                        if isinstance(element, ast.Constant) and isinstance(element.value, str)
                    }
    raise RuntimeError("__all__ not found in clients/python dossier_client/__init__.py")


def _validate_surface_section(
    name: str,
    section: Any,
    actual: set[str],
    index: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    if not isinstance(section, dict):
        return [f"contract_surface.json missing {name} map"]
    declared = set(section)
    for missing in sorted(actual - declared):
        errors.append(f"contract_surface.json missing {name} entry {missing}")
    for extra in sorted(declared - actual):
        errors.append(f"contract_surface.json has stale {name} entry {extra}")
    for entry, tests in sorted(section.items()):
        if not isinstance(tests, list) or not tests:
            errors.append(f"contract_surface.json {name} entry {entry} has no mapped test")
            continue
        for test in tests:
            if not isinstance(test, str) or not resolve_test(test, index):
                errors.append(
                    f"contract_surface.json {name} entry {entry} maps missing test {test}"
                )
    return errors


def validate_contract_surface(
    mapping: Any,
    *,
    index: dict[str, Any],
    root: Path = ROOT,
) -> list[str]:
    if not isinstance(mapping, dict):
        return ["tests/contract_surface.json must be a JSON object"]
    errors: list[str] = []
    errors.extend(
        _validate_surface_section(
            "openapi_v1", mapping.get("openapi_v1"), _openapi_operations(root), index
        )
    )
    errors.extend(
        _validate_surface_section("mcp_tools", mapping.get("mcp_tools"), _mcp_tools(root), index)
    )
    errors.extend(
        _validate_surface_section(
            "error_envelopes",
            mapping.get("error_envelopes"),
            _error_envelopes(root),
            index,
        )
    )
    errors.extend(
        _validate_surface_section(
            "client_exports",
            mapping.get("client_exports"),
            _client_exports(root),
            index,
        )
    )
    return errors


def _is_tautological_assert(node: ast.Assert) -> bool:
    test = node.test
    if isinstance(test, ast.Constant):
        return True
    return (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and len(test.comparators) == 1
        and ast.dump(test.left) == ast.dump(test.comparators[0])
    )


def evaluate_new_test_functions(source: str, added_lines: set[int]) -> list[str]:
    """Return justification errors for new test functions in *source*."""
    errors: list[str] = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not node.name.startswith(_TEST_FUNCTION_PREFIX):
            continue
        if node.lineno not in added_lines:
            continue
        docstring = ast.get_docstring(node)
        if not docstring or not docstring.strip():
            errors.append(
                f"new test {node.name} (line {node.lineno}) must document the behaviour "
                "and failure mode it protects (ADR 0023 new-test justification)"
            )
        for inner in ast.walk(node):
            if isinstance(inner, ast.Assert) and _is_tautological_assert(inner):
                errors.append(
                    f"new test {node.name} (line {inner.lineno}) has a tautological assertion"
                )
    return errors


def validate_new_tests(
    base_commit: str,
    *,
    root: Path = ROOT,
) -> list[str]:
    errors: list[str] = []
    added = suite_health.changed_lines(
        base_commit,
        root=root,
        paths=_NEW_TEST_PATHS,
        suffixes=(".py",),
        diff_filter="AM",
    )
    for relative, lines in sorted(added.items()):
        path = root / relative
        if not path.is_file():
            continue
        errors.extend(evaluate_new_test_functions(path.read_text(encoding="utf-8"), lines))
    return errors


def validate_static(
    root: Path = ROOT,
    *,
    today: dt.date | None = None,
    config_path: Path | None = None,
    quarantine_path: Path | None = None,
    contract_map_path: Path | None = None,
) -> list[str]:
    config = suite_health.load_config(config_path or (root / "tests" / "suite_health.json"))
    quarantine = suite_health.load_quarantine(
        quarantine_path or (root / "tests" / "quarantine.json")
    )
    contract_map = suite_health.load_json(
        contract_map_path or (root / "tests" / "contract_surface.json")
    )
    index = discover_tests(root)
    day = today or dt.date.today()
    errors: list[str] = []
    errors.extend(validate_runtime_config(config))
    errors.extend(
        suite_health.quarantine_errors(
            quarantine, day, resolve_test=lambda node_id: resolve_test(node_id, index)
        )
    )
    errors.extend(validate_unregistered_skips(index, quarantine, root=root))
    errors.extend(validate_invariants(config, index))
    errors.extend(validate_slow_lane(config, index))
    errors.extend(validate_mutation_floors(config, root, index))
    errors.extend(validate_contract_surface(contract_map, index=index, root=root))
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=None, help="base ref (default: env/CI origin/main)")
    parser.add_argument("--config", type=Path, default=suite_health.CONFIG_PATH)
    parser.add_argument("--quarantine", type=Path, default=suite_health.QUARANTINE_PATH)
    parser.add_argument("--contract-map", type=Path, default=suite_health.CONTRACT_MAP_PATH)
    args = parser.parse_args(argv)
    try:
        errors = validate_static(
            ROOT,
            config_path=args.config,
            quarantine_path=args.quarantine,
            contract_map_path=args.contract_map,
        )
        base_commit = suite_health.resolve_base(args.base, root=ROOT)
        errors.extend(validate_new_tests(base_commit, root=ROOT))
    except (KeyError, OSError, RuntimeError, SyntaxError, ValueError) as exc:
        print(f"TEST SUITE RATCHETS FAILED: {exc}", file=sys.stderr)
        return 1
    if errors:
        for error in errors:
            print(f"TEST SUITE RATCHETS FAILED: {error}", file=sys.stderr)
        return 1
    print("test-suite ratchets: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
