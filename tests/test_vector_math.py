"""DB-free golden tests for the shared trimmed weighted centroid.

The helper is the one home for the robust pooling math the face and voice
embedding paths share; the ratchet keeps a second copy from reappearing in
either caller.
"""

from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path

import numpy as np
import pytest

from app.services import track_faces_math, track_voice_math
from app.services.track_faces_math import _pool_face_vectors
from app.services.track_voice_math import _pool_voice_windows, _VoiceWindow
from app.services.vector_math import trimmed_weighted_centroid

EAST = np.array([1.0, 0.0], dtype=np.float32)
NORTH = np.array([0.0, 1.0], dtype=np.float32)
WEST = np.array([-1.0, 0.0], dtype=np.float32)
SOUTH = np.array([0.0, -1.0], dtype=np.float32)


def test_weighted_mean_is_renormalised() -> None:
    pooled = trimmed_weighted_centroid([EAST, NORTH], [1.0, 1.0])
    assert pooled.kept_indices == (0, 1)
    assert pooled.total_weight == 2.0
    assert pooled.vector == pytest.approx([1 / math.sqrt(2), 1 / math.sqrt(2)], abs=1e-6)
    assert float(np.linalg.norm(pooled.vector)) == pytest.approx(1.0, abs=1e-6)


def test_all_zero_weights_fall_back_to_the_plain_mean() -> None:
    pooled = trimmed_weighted_centroid([EAST, NORTH], [0.0, 0.0])
    assert pooled.total_weight == 0.0
    assert pooled.vector == pytest.approx([1 / math.sqrt(2), 1 / math.sqrt(2)], abs=1e-6)


def test_trims_the_lowest_quartile_of_four() -> None:
    pooled = trimmed_weighted_centroid([EAST, EAST, EAST, WEST], [1.0] * 4)
    assert pooled.kept_indices == (0, 1, 2)
    assert pooled.total_weight == 3.0
    assert pooled.vector == pytest.approx([1.0, 0.0], abs=1e-6)


def test_trim_tie_drops_the_earlier_sample() -> None:
    pooled = trimmed_weighted_centroid([EAST] * 5, [1.0] * 5)
    assert pooled.kept_indices == (1, 2, 3, 4)


def test_degenerate_median_skips_trimming() -> None:
    pooled = trimmed_weighted_centroid([EAST, WEST, NORTH, SOUTH], [10.0, 1.0, 1.0, 5.0])
    assert pooled.kept_indices == (0, 1, 2, 3)
    assert pooled.total_weight == 17.0
    assert pooled.vector == pytest.approx([9 / math.sqrt(97), -4 / math.sqrt(97)], abs=1e-6)


def test_rejects_misaligned_inputs() -> None:
    with pytest.raises(ValueError, match="aligned"):
        trimmed_weighted_centroid([EAST], [1.0, 1.0])


def test_face_and_voice_pooling_agree_on_the_same_evidence() -> None:
    vectors = [EAST, EAST, EAST, WEST]
    face = _pool_face_vectors(vectors, [1.0] * 4)
    voice = _pool_voice_windows(vectors, [_VoiceWindow(0.0, 4.0)] * 4, window_s=4.0)
    assert face == pytest.approx([1.0, 0.0], abs=1e-6)
    assert voice.vector == pytest.approx(face, abs=1e-6)
    assert voice.kept_indices == (0, 1, 2)


@pytest.mark.parametrize("module", [track_faces_math, track_voice_math])
def test_trimming_lives_only_in_vector_math(module: object) -> None:
    source = inspect.getsource(module)
    assert "np.median" not in source
    assert "trimmed_weighted_centroid" in source


APP_ROOT = Path(__file__).resolve().parents[1] / "app"

# Public names each consumer must still provide, and the shared names it must
# import to provide them (scoreboard keeps its historical alias).
CONSUMER_IMPORTS: dict[str, frozenset[str]] = {
    "services/scoreboard.py": frozenset({"unit_vector", "cosine_similarity"}),
    "services/face_clusters.py": frozenset({"unit_vector"}),
    "services/speaker_evidence.py": frozenset({"unit_vector", "cosine"}),
    "services/face_scoring.py": frozenset({"unit_vector", "cosine"}),
}

LOCAL_COPY_NAMES = frozenset({"unit_vector", "cosine", "cosine_similarity", "_cosine"})


def _defined_names(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]


# The helper imports stay inside these tests: before the helpers exist they
# fail with ImportError while the structural ratchets below still run and
# report the four local copies.


def test_unit_vector_golden() -> None:
    from app.services.vector_math import unit_vector

    unit = unit_vector((3.0, 4.0))
    assert unit is not None
    assert unit == pytest.approx((0.6, 0.8))
    assert math.sqrt(sum(value * value for value in unit)) == pytest.approx(1.0)


def test_unit_vector_rejects_unusable_input() -> None:
    from app.services.vector_math import unit_vector

    assert unit_vector(None) is None
    assert unit_vector(()) is None
    assert unit_vector((0.0, 0.0)) is None
    assert unit_vector((math.nan, 1.0)) is None
    assert unit_vector((math.inf, 1.0)) is None


def test_unit_vector_is_strict_where_face_clusters_used_to_coerce() -> None:
    """The one intended normalization of this slice.

    ``face_clusters.unit_vector`` accepted booleans and numeric strings by
    coercing with ``float()``; the shared helper keeps ``scoreboard``'s
    stricter rule and rejects both. Every real caller passes numeric
    embedding tuples.
    """
    from app.services.vector_math import unit_vector

    assert unit_vector((True, 0.0)) is None
    assert unit_vector(("1.0", 0.0)) is None


def test_unit_vector_accepts_numpy_scalars() -> None:
    from app.services.vector_math import unit_vector

    unit = unit_vector((np.float32(3.0), np.float32(4.0)))
    assert unit is not None
    assert unit == pytest.approx((0.6, 0.8))


def test_cosine_golden() -> None:
    from app.services.vector_math import cosine

    assert cosine((1.0, 0.0), (2.0, 0.0)) == pytest.approx(1.0)
    assert cosine((1.0, 0.0), (0.0, 1.0)) == pytest.approx(0.0)
    assert cosine((1.0, 0.0), (1.0, 1.0)) == pytest.approx(math.sqrt(0.5))


def test_cosine_rejects_unusable_input() -> None:
    from app.services.vector_math import cosine

    assert cosine(None, (1.0, 0.0)) is None
    assert cosine((1.0, 0.0), None) is None
    assert cosine((1.0, 0.0), (1.0,)) is None
    assert cosine((0.0, 0.0), (1.0, 0.0)) is None


def test_vector_math_owns_one_of_each_helper() -> None:
    names = _defined_names(APP_ROOT / "services" / "vector_math.py")
    assert names.count("unit_vector") == 1
    assert names.count("cosine") == 1


@pytest.mark.parametrize("relative", sorted(CONSUMER_IMPORTS))
def test_consumers_keep_no_local_copy(relative: str) -> None:
    assert not LOCAL_COPY_NAMES & set(_defined_names(APP_ROOT / relative))


@pytest.mark.parametrize(("relative", "symbols"), sorted(CONSUMER_IMPORTS.items()))
def test_consumers_import_the_shared_module(relative: str, symbols: frozenset[str]) -> None:
    tree = ast.parse((APP_ROOT / relative).read_text(encoding="utf-8"))
    imported = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "app.services.vector_math"
        for alias in node.names
    }
    assert symbols <= imported


def test_no_generic_math_behind_a_face_import() -> None:
    offenders = [
        path.relative_to(APP_ROOT).as_posix()
        for path in sorted(APP_ROOT.rglob("*.py"))
        if "from app.services.face_clusters import unit_vector" in path.read_text(encoding="utf-8")
    ]
    assert offenders == []
