"""DB-free snapshot tests for the analysis-chain stage descriptors.

The literal oracle below is intentionally duplicated from the production table:
any change to stage keys, order, best-effort flags, segment ends, gates or
selector combinations must be a deliberate edit in both places.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

from app.core.task_descriptors import (
    CHAIN_STAGE_DESCRIPTORS,
    ChainStageDescriptor,
    select_chain_stage_kinds,
)
from app.services.jobs_chain import JobsChain
from app.services.jobs_validation import _ANALYSIS_STAGE_MAP, ANALYSIS_STAGES

MODULE_PATH = Path(__file__).resolve().parents[1] / "app" / "core" / "task_descriptors.py"

EXPECTED_STAGE_TRIPLES = (
    ("detect_faces", False, 0.25),
    ("embed_faces", True, 0.40),
    ("diarize_episode", False, 0.62),
    ("embed_voices", False, 0.95),
    ("detect_asd_program", True, 0.9633),
    ("detect_asd_others", False, 0.99),
)

EXPECTED_GATES = {
    "detect_faces": frozenset({"has_angles"}),
    "embed_faces": frozenset({"has_angles", "face_identity"}),
    "diarize_episode": frozenset(),
    "embed_voices": frozenset(),
    "detect_asd_program": frozenset({"has_angles", "asd_enabled"}),
    "detect_asd_others": frozenset({"has_angles", "asd_enabled"}),
}

GATE_CASES = [
    (False, False, False, ("diarize_episode", "embed_voices")),
    (False, False, True, ("diarize_episode", "embed_voices")),
    (False, True, False, ("diarize_episode", "embed_voices")),
    (False, True, True, ("diarize_episode", "embed_voices")),
    (
        True,
        False,
        False,
        ("detect_faces", "diarize_episode", "embed_voices"),
    ),
    (
        True,
        False,
        True,
        (
            "detect_faces",
            "diarize_episode",
            "embed_voices",
            "detect_asd_program",
            "detect_asd_others",
        ),
    ),
    (
        True,
        True,
        False,
        ("detect_faces", "embed_faces", "diarize_episode", "embed_voices"),
    ),
    (
        True,
        True,
        True,
        (
            "detect_faces",
            "embed_faces",
            "diarize_episode",
            "embed_voices",
            "detect_asd_program",
            "detect_asd_others",
        ),
    ),
]


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """These checks are pure descriptor/selector reads; skip PG migration."""


def test_stage_triples_and_orders_match_literal_snapshot() -> None:
    assert (
        tuple(
            (stage.key, stage.best_effort, stage.segment_end) for stage in CHAIN_STAGE_DESCRIPTORS
        )
        == EXPECTED_STAGE_TRIPLES
    )
    assert tuple(stage.order for stage in CHAIN_STAGE_DESCRIPTORS) == tuple(
        range(len(EXPECTED_STAGE_TRIPLES))
    )
    assert len({stage.key for stage in CHAIN_STAGE_DESCRIPTORS}) == len(CHAIN_STAGE_DESCRIPTORS)


def test_stage_gates_match_literal_snapshot() -> None:
    assert {stage.key: stage.gates for stage in CHAIN_STAGE_DESCRIPTORS} == EXPECTED_GATES


def test_validation_views_are_derived_exactly() -> None:
    assert ANALYSIS_STAGES == EXPECTED_STAGE_TRIPLES
    assert {
        kind: (best_effort, segment_end)
        for kind, best_effort, segment_end in EXPECTED_STAGE_TRIPLES
    } == _ANALYSIS_STAGE_MAP


@pytest.mark.parametrize(
    ("has_angles", "face_identity", "asd_enabled", "expected"),
    GATE_CASES,
)
def test_gate_combinations_select_expected_stages(
    has_angles: bool,
    face_identity: bool,
    asd_enabled: bool,
    expected: tuple[str, ...],
) -> None:
    selected = select_chain_stage_kinds(
        has_angles=has_angles,
        face_identity=face_identity,
        asd_enabled=asd_enabled,
    )
    assert selected == expected
    assert JobsChain._resolve_chain_stages(
        has_angles=has_angles,
        face_identity=face_identity,
        asd_enabled=asd_enabled,
    ) == list(expected)


def test_descriptor_rejects_unknown_gates() -> None:
    with pytest.raises(ValueError, match="unknown gates"):
        ChainStageDescriptor(
            key="mystery",
            order=0,
            best_effort=False,
            segment_end=0.5,
            gates=frozenset({"missing_gate"}),
        )


def test_module_stays_dependency_free() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"), filename=str(MODULE_PATH))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported_roots.add(node.module.split(".")[0])
    assert imported_roots <= sys.stdlib_module_names
    assert "app" not in imported_roots
