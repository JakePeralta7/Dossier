"""Known vectors for the one canonical JSON digest helper.

Every digest in the app is a SHA-256 over the same canonical JSON spelling.
These vectors pin that spelling byte for byte, so a second implementation
cannot quietly diverge, and the source guard keeps one from reappearing.
"""

from __future__ import annotations

import ast
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import pytest

from app.core.canonical import canonical_digest, canonical_json
from app.edit import inputs as edit_inputs
from app.edit.inputs import digest
from app.services import exporting as exporting_module
from app.services.exporting import canonical_digest as exporting_digest

CLEARANCE_ROWS = [
    [
        "mic:mic0",
        "01a251e0-0000-7000-8000-000000000001",
        "01a251e0-0000-7000-8000-000000000002",
        True,
        True,
    ],
    [
        "mic:mic1",
        "01a251e0-0000-7000-8000-000000000003",
        None,
        False,
        True,
    ],
]
ROSTER_IDS = [
    "01a251e0-0000-7000-8000-000000000001",
    "01a251e0-0000-7000-8000-000000000002",
]
EDIT_PLAN = {"fps": 30, "cuts": [{"angle": "cam-a", "frames": [10, 20]}], "skipped": 0}
NON_ASCII = {"name": "Zo\u00eb", "note": "caf\u00e9"}


@pytest.mark.parametrize(
    ("value", "text", "sha256"),
    [
        (
            CLEARANCE_ROWS,
            '[["mic:mic0","01a251e0-0000-7000-8000-000000000001",'
            '"01a251e0-0000-7000-8000-000000000002",true,true],'
            '["mic:mic1","01a251e0-0000-7000-8000-000000000003",null,false,true]]',
            "8e6a792a8955bbf8f1db51cd8d4edf18ee1209e4b8acf8ad95a16bbea059c245",
        ),
        (
            ROSTER_IDS,
            '["01a251e0-0000-7000-8000-000000000001","01a251e0-0000-7000-8000-000000000002"]',
            "e6a2d323134ac291bb453a2b6f98dd05244c630922bc96c849dfa3ac86195ce0",
        ),
        (
            EDIT_PLAN,
            '{"cuts":[{"angle":"cam-a","frames":[10,20]}],"fps":30,"skipped":0}',
            "8e7eaaa6f5029c02bf675e98cdebb394eeb4bb2812b02b3f5d5fd68342d375ff",
        ),
        (
            NON_ASCII,
            '{"name":"Zo\u00eb","note":"caf\u00e9"}',
            "f7d084b6940d90faabd33e5d5b375ff4202c4f174a00cdb1d6d47c6909b53a76",
        ),
    ],
)
def test_known_vector_text_and_digest(value: object, text: str, sha256: str) -> None:
    assert canonical_json(value) == text
    assert canonical_digest(value) == sha256
    assert canonical_digest(value) == hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_canonical_json_sorts_keys_and_uses_compact_separators() -> None:
    assert canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'


@pytest.mark.parametrize("value", [CLEARANCE_ROWS, ROSTER_IDS, EDIT_PLAN, NON_ASCII])
def test_both_callers_agree_with_the_shared_digest(value: object) -> None:
    # The old split agreed only for ASCII input: exporting escaped non-ASCII.
    assert digest(value) == exporting_digest(value) == canonical_digest(value)


@pytest.mark.parametrize(
    "value",
    [
        UUID("01a251e0-0000-7000-8000-000000000001"),
        Path("a/b"),
        datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC),
    ],
)
def test_non_json_leaf_hashes_as_its_str_spelling(value: object) -> None:
    text = json.dumps(str(value), ensure_ascii=False)
    assert canonical_json(value) == text
    assert canonical_digest(value) == hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_non_json_uuid_vector() -> None:
    value = UUID("01a251e0-0000-7000-8000-000000000001")
    assert canonical_json(value) == '"01a251e0-0000-7000-8000-000000000001"'
    assert (
        canonical_digest(value)
        == "515cb3735dac28adcbf60ad9dba6e0fc4dddd8501c259edb00c32f50d713546a"
    )


def _definitions(tree: ast.Module) -> set[str]:
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    }


def _json_dumps_calls(tree: ast.Module) -> list[int]:
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "dumps"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "json"
    ]


@pytest.mark.parametrize("relative", ["app/edit/inputs.py", "app/services/exporting.py"])
def test_callers_do_not_define_or_call_their_own_canonicalizer(relative: str) -> None:
    tree = ast.parse((Path(__file__).resolve().parents[1] / relative).read_text(encoding="utf-8"))
    assert not _definitions(tree) & {"canonical_json", "canonical_digest", "digest"}
    assert _json_dumps_calls(tree) == []


def test_callers_reexport_the_shared_helper() -> None:
    assert edit_inputs.digest is canonical_digest
    assert edit_inputs.canonical_json is canonical_json
    assert exporting_module.canonical_digest is canonical_digest
