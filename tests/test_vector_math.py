"""DB-free golden tests for the shared trimmed weighted centroid.

The helper is the one home for the robust pooling math the face and voice
embedding paths share; the ratchet keeps a second copy from reappearing in
either caller.
"""

from __future__ import annotations

import inspect
import math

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
