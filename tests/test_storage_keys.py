"""Storage key vocabulary: one definition in storage, re-exported by services."""

from __future__ import annotations

import subprocess
import sys

from app.services import paths
from app.storage import keys


def test_key_vocabulary_is_defined_once_in_storage() -> None:
    assert keys.MODELS_KEY_PREFIX == "models"
    assert paths.MODELS_KEY_PREFIX is keys.MODELS_KEY_PREFIX
    assert paths.object_key is keys.object_key
    assert paths.model_key is keys.model_key
    assert keys.MODELS_KEY_PREFIX in paths.NON_RESOURCE_KEY_PREFIXES


def test_key_vocabulary_outputs_are_unchanged() -> None:
    assert keys.object_key("datasets", "ws", "analysis") == "datasets/ws/analysis"
    assert keys.object_key("models", "/a/b.onnx/") == "models/a/b.onnx"
    assert keys.model_key("asr/model.onnx") == "models/asr/model.onnx"
    assert paths.model_key("x/y") == "models/x/y"


def test_storage_models_import_does_not_load_services() -> None:
    snippet = (
        "import sys, app.storage.models; "
        "bad = sorted(m for m in sys.modules "
        "if m == 'app.services' or m.startswith('app.services.')); "
        "print(bad); raise SystemExit(bool(bad))"
    )
    result = subprocess.run(
        [sys.executable, "-c", snippet], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "[]"
