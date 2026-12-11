"""ECAPA-TDNN (``ecapa-onnx``) backend, export and catalog tests.

The backend tests use a tiny synthetic ONNX graph (the repo pattern from
``test_voice_training``) when onnx/onnxruntime are installed and skip
otherwise. The export round-trip builds a tiny vendored ECAPA-TDNN and skips
without torch. The catalog test runs in the base environment: it verifies
the pinned bundled ``ecapa.onnx`` bytes against the catalog entry.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


def _tiny_ecapa_onnx(
    path: Path,
    *,
    output_dim: int = 192,
    metadata_dim: int | None = None,
    frames: int = 300,
) -> dict[str, str]:
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    weight = np.zeros((80, output_dim), dtype=np.float32)
    for index in range(min(80, output_dim)):
        weight[index, index] = 1.0
        if 80 + index < output_dim:
            weight[index, 80 + index] = 0.5
    nodes = [
        helper.make_node("ReduceMean", ["feature"], ["mean"], axes=[1], keepdims=1),
        helper.make_node("Reshape", ["mean", "shape"], ["flat"]),
        helper.make_node("MatMul", ["flat", "weight"], ["embedding"]),
    ]
    graph = helper.make_graph(
        nodes,
        "synthetic-ecapa",
        [helper.make_tensor_value_info("feature", TensorProto.FLOAT, [1, frames, 80])],
        [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [1, output_dim])],
        initializer=[
            numpy_helper.from_array(weight, name="weight"),
            numpy_helper.from_array(np.array([1, 80], dtype=np.int64), name="shape"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    metadata = {
        "model_type": "ecapa-tdnn",
        "sample_rate": "16000",
        "normalize": "true",
        "output_dim": str(metadata_dim if metadata_dim is not None else output_dim),
        "fbank_dim": "80",
        "mean_norm": "true",
        "input_frames": str(frames),
    }
    onnx.helper.set_model_props(model, metadata)
    onnx.save(model, str(path))
    return metadata


def test_ecapa_onnx_registered() -> None:
    from app.embed.registry import VOICE_EMBEDDERS
    from app.embed.voice import EcapaOnnxEmbedder

    assert "ecapa-onnx" in VOICE_EMBEDDERS
    assert VOICE_EMBEDDERS.get("ecapa-onnx") is EcapaOnnxEmbedder
    assert EcapaOnnxEmbedder.expected_dimension == 192


def test_ecapa_onnx_backend_loads_and_normalises(tmp_path: Path) -> None:
    model = tmp_path / "ecapa.onnx"
    _tiny_ecapa_onnx(model)

    from app.embed.voice import EcapaOnnxEmbedder

    embedder = EcapaOnnxEmbedder(model)
    assert embedder.name == "ecapa-onnx"
    assert embedder.dimension == 192
    assert embedder.fbank_dim == 80
    assert embedder.sample_rate == 16_000
    assert embedder.input_frames == 300
    assert embedder.mean_norm is True

    time = np.arange(16_000) / 16_000
    vector = np.asarray(
        embedder.embed_blocking([0.2 * np.sin(2 * np.pi * 220 * time).astype(np.float32)])[0]
    )
    assert vector.shape == (192,)
    assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-5)


def test_ecapa_onnx_rejects_non_192_graph_at_construction(tmp_path: Path) -> None:
    model = tmp_path / "ecapa-128.onnx"
    _tiny_ecapa_onnx(model, output_dim=128)

    from app.embed.voice import EcapaOnnxEmbedder

    with pytest.raises(RuntimeError, match="emits 128 dimensions, expected 192"):
        EcapaOnnxEmbedder(model)


def test_ecapa_onnx_rejects_runtime_width_mismatch(tmp_path: Path) -> None:
    # Metadata claims 192 but the graph really emits 128 rows of width.
    model = tmp_path / "ecapa-lying.onnx"
    _tiny_ecapa_onnx(model, output_dim=128, metadata_dim=192)

    from app.embed.voice import EcapaOnnxEmbedder

    embedder = EcapaOnnxEmbedder(model)
    time = np.arange(16_000) / 16_000
    with pytest.raises(RuntimeError, match="returned 128 dimensions, expected 192"):
        embedder.embed_blocking([np.sin(2 * np.pi * 220 * time).astype(np.float32)])


def _tiny_ecapa_files(
    tmp_path: Path, *, embedding_size: int = 192
) -> tuple[Path, Path]:
    import torch

    from dossier_training.voice.ecapa import EcapaExportConfig, _build_embedding_model

    config = EcapaExportConfig(
        checkpoint=tmp_path / "embedding_model.ckpt",
        models_dir=tmp_path / "models",
        embedding_size=embedding_size,
        channels=(32, 32, 32, 32, 96),
    )
    model = _build_embedding_model(config)
    checkpoint = tmp_path / "embedding_model.ckpt"
    torch.save(model.state_dict(), checkpoint)
    mean_var_norm_emb = tmp_path / "mean_var_norm_emb.ckpt"
    torch.save(
        {
            "glob_mean": torch.full((embedding_size,), 0.1),
            "glob_std": torch.ones(1),
            "count": 7,
        },
        mean_var_norm_emb,
    )
    return checkpoint, mean_var_norm_emb


def test_ecapa_export_round_trips_through_the_app_backend(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    from dossier_training.voice.ecapa import (
        PARITY_TOLERANCE,
        EcapaExportConfig,
        export_ecapa,
    )

    checkpoint, mean_var_norm_emb = _tiny_ecapa_files(tmp_path)
    result = export_ecapa(
        EcapaExportConfig(
            checkpoint=checkpoint,
            mean_var_norm_emb=mean_var_norm_emb,
            models_dir=tmp_path / "models",
            input_frames=50,
            channels=(32, 32, 32, 32, 96),
        )
    )
    assert result.onnx.is_file()
    assert result.metadata["output_dim"] == "192"
    assert result.metadata["input_frames"] == "50"
    assert result.parity_max_abs_diff is not None
    assert result.parity_max_abs_diff <= PARITY_TOLERANCE

    from app.embed.voice import EcapaOnnxEmbedder

    embedder = EcapaOnnxEmbedder(result.onnx)
    vector = np.asarray(
        embedder.embed_blocking([np.zeros(16_000, dtype=np.float32)])[0]
    )
    assert vector.shape == (192,)
    assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-5)


def test_ecapa_export_refuses_non_192_width(tmp_path: Path) -> None:
    pytest.importorskip("torch")

    from dossier_training.voice.ecapa import (
        EcapaExportConfig,
        EcapaExportError,
        export_ecapa,
    )

    checkpoint, mean_var_norm_emb = _tiny_ecapa_files(tmp_path, embedding_size=128)
    with pytest.raises(EcapaExportError, match="embedding_size is 128"):
        export_ecapa(
            EcapaExportConfig(
                checkpoint=checkpoint,
                mean_var_norm_emb=mean_var_norm_emb,
                models_dir=tmp_path / "models",
                embedding_size=128,
                channels=(32, 32, 32, 32, 96),
            )
        )


def test_ecapa_catalog_entry_matches_bundled_bytes() -> None:
    from app.services.model_download import ARTIFACTS, BUNDLED_MODEL_ASSETS_DIR, _verify

    catalog = ARTIFACTS

    matches = [a for a in catalog if a.relative_path.name == "ecapa.onnx"]
    assert len(matches) == 1
    artifact = matches[0]
    assert artifact.url is None  # manual/bundled, like Light-ASD
    assert artifact.sha256 is not None and len(artifact.sha256) == 64
    assert artifact.size_bytes is not None and artifact.size_bytes > 0
    bundled = BUNDLED_MODEL_ASSETS_DIR / artifact.relative_path
    assert bundled.is_file()
    _verify(artifact, bundled)  # raises unless size+sha256 match the pin
