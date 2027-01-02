"""Deterministic sampled mutation probe for ADR 0023 critical modules.

The offline toolchain has no ``mutmut``/``cosmic-ray`` dependency, so this tool
applies a small, documented set of deterministic AST operator mutations
(comparison swaps, boolean-operator swaps and boolean-constant flips) to the
critical modules configured in ``tests/suite_health.json`` and runs each
module's focused test targets against every sampled mutant.

The probe fails closed: an unknown ``--module``, a module missing from the
config, a non-green unmutated baseline, an empty mutation sample or a floor
above the measured baseline all fail. Original source bytes are restored after
every run (including failures). ``mutmut``/``cosmic-ray`` may replace this
probe later; floors must then be re-baselined, not carried over.

Usage::

    uv run python tools/mutation_probe.py --json /tmp/mutation.json
    uv run python tools/mutation_probe.py --check
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import suite_health

ROOT = suite_health.ROOT
CONFIG_PATH = suite_health.CONFIG_PATH
POLICY = "sampled-ast-operators-v1"

_COMPARE_SWAP: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.In: ast.NotIn,
    ast.NotIn: ast.In,
    ast.Is: ast.IsNot,
    ast.IsNot: ast.Is,
}


@dataclass(frozen=True)
class Candidate:
    line: int
    kind: str


def _is_mutable(node: ast.AST, parent: ast.AST | None = None) -> Candidate | None:
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE_SWAP:
        return Candidate(node.lineno, f"compare {type(node.ops[0]).__name__}")
    if isinstance(node, ast.BoolOp):
        return Candidate(node.lineno, f"boolop {type(node.op).__name__}")
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        # Keyword-argument flags (e.g. ``dataclass(frozen=True)`` or
        # ``default=True``) are configuration switches; keep them out of the
        # operator sample so floors measure assertion strength.
        if isinstance(parent, ast.keyword):
            return None
        return Candidate(node.lineno, f"constant {node.value}")
    return None


def _collect(node: ast.AST, out: list[Candidate], parent: ast.AST | None = None) -> None:
    candidate = _is_mutable(node, parent)
    if candidate is not None:
        out.append(candidate)
    for child in ast.iter_child_nodes(node):
        _collect(child, out, node)


def _mutate_tree(
    node: ast.AST,
    parent: ast.AST | None,
    target: int,
    state: list[int],
) -> ast.AST:
    candidate = _is_mutable(node, parent)
    if candidate is not None:
        current = state[0]
        state[0] += 1
        if current == target:
            if isinstance(node, ast.Compare):
                node.ops = [_COMPARE_SWAP[type(node.ops[0])]()]
                return node
            if isinstance(node, ast.BoolOp):
                node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
                return node
            if isinstance(node, ast.Constant) and isinstance(node.value, bool):
                return ast.Constant(value=not node.value)
    for field, value in ast.iter_fields(node):
        if isinstance(value, list):
            updated: list[object] = []
            for item in value:
                if isinstance(item, ast.AST):
                    updated.append(_mutate_tree(item, node, target, state))
                else:
                    updated.append(item)
            setattr(node, field, updated)
        elif isinstance(value, ast.AST):
            setattr(node, field, _mutate_tree(value, node, target, state))
    return node


def candidate_mutations(source: str) -> list[Candidate]:
    tree = ast.parse(source)
    candidates: list[Candidate] = []
    _collect(tree, candidates)
    return candidates


def sample_candidates(candidates: list[Candidate], limit: int) -> list[tuple[int, Candidate]]:
    if limit <= 0 or not candidates:
        return []
    count = min(limit, len(candidates))
    if count == 1:
        selected = [0]
    else:
        selected = sorted({round(i * (len(candidates) - 1) / (count - 1)) for i in range(count)})
    return [(index, candidates[index]) for index in selected]


def mutate_at(source: str, index: int) -> str:
    tree = ast.parse(source)
    mutated = _mutate_tree(tree, None, index, [0])
    ast.fix_missing_locations(mutated)
    return ast.unparse(mutated) + "\n"


def _run_pytest(targets: list[str], timeout: int, *, root: Path = ROOT) -> tuple[str, int]:
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-x",
                "--no-header",
                "-p",
                "no:cacheprovider",
                *targets,
            ],
            cwd=root,
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return "timeout", 124
    if result.returncode == 0:
        return "passed", 0
    return "failed", result.returncode


def probe_module(
    module: str,
    *,
    targets: list[str],
    max_mutants: int,
    timeout_seconds: int,
    root: Path = ROOT,
) -> dict[str, object]:
    path = root / module
    if not path.is_file():
        raise RuntimeError(f"critical module {module!r} does not exist")
    if not targets:
        raise RuntimeError(f"critical module {module!r} has no test targets")
    original = path.read_bytes()
    source = original.decode("utf-8")
    try:
        baseline_status, baseline_code = _run_pytest(targets, timeout_seconds, root=root)
        if baseline_status != "passed":
            raise RuntimeError(
                f"baseline tests for {module} are not green (exit {baseline_code}); "
                "refusing mutation score"
            )
        candidates = candidate_mutations(source)
        sampled = sample_candidates(candidates, max_mutants)
        if not sampled:
            raise RuntimeError(f"critical module {module} has no mutable operator candidates")
        results: list[dict[str, object]] = []
        killed = 0
        for index, candidate in sampled:
            mutated = mutate_at(source, index)
            path.write_text(mutated, encoding="utf-8")
            try:
                status, code = _run_pytest(targets, timeout_seconds, root=root)
            finally:
                path.write_bytes(original)
            outcome = "killed" if status in {"failed", "timeout"} else "survived"
            if outcome == "killed":
                killed += 1
            results.append(
                {
                    "index": index,
                    "line": candidate.line,
                    "kind": candidate.kind,
                    "status": status,
                    "exit_code": code,
                    "outcome": outcome,
                }
            )
        total = len(results)
        score = (killed / total) * 100.0
        return {
            "module": module,
            "candidate_count": len(candidates),
            "sampled": total,
            "killed": killed,
            "survived": total - killed,
            "score_percent": round(score, 1),
            "mutants": results,
        }
    finally:
        path.write_bytes(original)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--module", action="append", default=None)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    try:
        config = suite_health.load_config(args.config)
        floors = config["mutation_floors"]
    except (KeyError, OSError, ValueError) as exc:
        print(f"MUTATION FAILED: cannot load config: {exc}", file=sys.stderr)
        return 1
    if not isinstance(floors, dict) or not floors:
        print("MUTATION FAILED: mutation_floors is empty", file=sys.stderr)
        return 1
    modules = args.module or sorted(floors)
    unknown = [module for module in modules if module not in floors]
    if unknown:
        print(
            "MUTATION FAILED: unknown module(s) not in mutation_floors: " + ", ".join(unknown),
            file=sys.stderr,
        )
        return 1
    report: dict[str, object] = {"policy": POLICY, "modules": {}}
    results: dict[str, dict[str, object]] = {}
    failed = False
    for module in modules:
        entry = floors[module]
        if not isinstance(entry, dict):
            print(f"MUTATION FAILED: {module} config must be an object", file=sys.stderr)
            return 1
        print(f"mutation probe: {module} ...", flush=True)
        try:
            result = probe_module(
                module,
                targets=list(entry.get("test_targets", [])),
                max_mutants=int(entry.get("sample_mutants", 4)),
                timeout_seconds=args.timeout,
            )
        except (OSError, RuntimeError, SyntaxError, ValueError) as exc:
            print(f"MUTATION FAILED: {module}: {exc}", file=sys.stderr)
            failed = True
            continue
        results[module] = result
        print(
            f"  {result['killed']}/{result['sampled']} killed ({result['score_percent']}%)",
            flush=True,
        )
        if args.check:
            floor = float(entry.get("floor_percent", 0))
            score = float(result["score_percent"])  # type: ignore[arg-type]
            if score < floor:
                print(
                    f"MUTATION FAILED: {module} score {score}% < floor {floor}%",
                    file=sys.stderr,
                )
                failed = True
    report["modules"] = results
    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.check and not results:
        print("MUTATION FAILED: no modules were measured", file=sys.stderr)
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
