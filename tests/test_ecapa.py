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
    frontend: str = "speechbrain-fbank",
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
        "frontend": frontend,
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


def test_sb_fbank_shapes_and_silence() -> None:
    from app.embed.fbank import mean_normalise
    from app.embed.sb_fbank import frame_count, speechbrain_fbank

    # Centred STFT: 1 + n // hop frames, hop = 10 ms at 16 kHz.
    assert frame_count(16_000, hop_length=160) == 101
    assert frame_count(52_173, hop_length=160) == 327
    assert speechbrain_fbank(np.zeros(0, dtype=np.float32)).shape == (0, 80)

    silence = speechbrain_fbank(np.zeros(16_000, dtype=np.float32))
    assert silence.shape == (101, 80)
    # amin floor only: 10*log10(1e-10) = -100 everywhere; mean-norm -> 0.
    assert np.allclose(silence, -100.0, atol=1e-3)
    assert np.allclose(mean_normalise(silence), 0.0, atol=1e-6)


def test_ecapa_backend_dispatches_on_frontend_metadata(tmp_path: Path) -> None:
    model = tmp_path / "ecapa.onnx"
    _tiny_ecapa_onnx(model, frames=100)

    from app.embed.fbank import fit_frames, log_mel_fbank, mean_normalise
    from app.embed.sb_fbank import speechbrain_fbank
    from app.embed.voice import EcapaOnnxEmbedder, Eres2NetOnnxEmbedder

    embedder = EcapaOnnxEmbedder(model)
    assert embedder.frontend == "speechbrain-fbank"
    sample = np.sin(2 * np.pi * 220 * np.arange(8_000) / 16_000).astype(np.float32)
    expected = fit_frames(
        mean_normalise(speechbrain_fbank(sample, sample_rate=16_000, n_mels=80)), 100
    )
    assert np.array_equal(embedder._features(sample), expected)

    # The eres2net-onnx path is untouched: same graph shape but kaldi
    # metadata keeps the Kaldi front end.
    kaldi_model = tmp_path / "voice.onnx"
    _tiny_ecapa_onnx(kaldi_model, frames=100, frontend="kaldi-fbank")
    kaldi = Eres2NetOnnxEmbedder(kaldi_model)
    assert kaldi.frontend == "kaldi-fbank"
    expected_kaldi = fit_frames(
        mean_normalise(log_mel_fbank(sample, sample_rate=16_000, n_mels=80)), 100
    )
    assert np.array_equal(kaldi._features(sample), expected_kaldi)


def test_ecapa_backend_rejects_unknown_frontend(tmp_path: Path) -> None:
    model = tmp_path / "ecapa-bogus.onnx"
    _tiny_ecapa_onnx(model, frontend="bogus-fbank")

    from app.embed.voice import EcapaOnnxEmbedder

    with pytest.raises(RuntimeError, match="unknown frontend 'bogus-fbank'"):
        EcapaOnnxEmbedder(model)


#: Tolerance (dB) for app-vs-SpeechBrain feature parity. Measured max abs
#: diffs: ~1.0e-3 on the probes below; the Task 6 fix measurement over
#: real+synthetic waveforms peaked at 1.54e-3 (float32 torch vs float64
#: numpy accumulation). 2e-3 covers these probes with headroom.
SB_FEATURE_TOLERANCE = 2e-3


def test_speechbrain_frontend_parity_with_genuine_speechbrain() -> None:
    pytest.importorskip("speechbrain")
    pytest.importorskip("torch")

    import torch
    from speechbrain.lobes.features import Fbank
    from speechbrain.processing.features import InputNormalization

    from app.embed.fbank import mean_normalise
    from app.embed.sb_fbank import speechbrain_fbank

    compute_features = Fbank(n_mels=80).eval()
    mean_var_norm = InputNormalization(norm_type="sentence", std_norm=False).eval()

    rng = np.random.default_rng(0)
    time = np.arange(16_000) / 16_000
    probes = [
        (0.5 * np.sin(2 * np.pi * 220 * time)).astype(np.float32),
        (0.2 * rng.standard_normal(16_000)).astype(np.float32),
        np.sin(2 * np.pi * 440 * np.arange(5_920) / 16_000).astype(np.float32),
    ]
    for sample in probes:
        with torch.no_grad():
            reference = compute_features(torch.from_numpy(sample)[None]).numpy()[0]
            reference_normed = mean_var_norm(
                torch.from_numpy(reference)[None], torch.ones(1)
            ).numpy()[0]
        mine = speechbrain_fbank(sample, sample_rate=16_000, n_mels=80)
        assert mine.shape == reference.shape
        assert float(np.abs(mine - reference).max()) <= SB_FEATURE_TOLERANCE
        assert (
            float(np.abs(mean_normalise(mine) - reference_normed).max())
            <= SB_FEATURE_TOLERANCE
        )


def test_speechbrain_and_vendored_ecapa_agree_on_same_weights() -> None:
    pytest.importorskip("speechbrain")
    pytest.importorskip("torch")

    import torch
    from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN as SpeechBrainEcapa

    from dossier_training.voice.ecapa import EcapaExportConfig, _build_embedding_model

    torch.manual_seed(0)
    channels = [32, 32, 32, 32, 96]
    genuine = SpeechBrainEcapa(
        input_size=80, channels=channels, lin_neurons=192
    ).eval()
    vendored = _build_embedding_model(
        EcapaExportConfig(
            checkpoint=Path("unused.ckpt"), channels=tuple(channels)
        )
    ).eval()
    vendored.load_state_dict(genuine.state_dict())

    features = torch.randn(1, 50, 80)
    with torch.no_grad():
        expected = genuine(features, torch.ones(1)).reshape(-1)
        actual = vendored(features).reshape(-1)
    cosine = float(
        torch.nn.functional.cosine_similarity(expected, actual, dim=0).item()
    )
    assert cosine >= 0.99999


def _protobuf_varint(data: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7


def _skip_protobuf_field(data: bytes, pos: int, wire_type: int) -> int:
    if wire_type == 0:
        _, pos = _protobuf_varint(data, pos)
        return pos
    if wire_type == 1:
        return pos + 8
    if wire_type == 2:
        length, pos = _protobuf_varint(data, pos)
        return pos + length
    if wire_type == 5:
        return pos + 4
    raise AssertionError(f"unexpected protobuf wire type {wire_type}")


def _bundled_ecapa_metadata(path: Path) -> dict[str, str]:
    """``metadata_props`` of an ONNX ModelProto, read without a session.

    A minimal protobuf wire scan (field 14, repeated string-key/value
    entries) over the committed graph bytes: field 7 (the graph, with all
    weights) is skipped by length, so no inference library is needed and
    no tensor data is decoded -- this runs in the base CI environment.
    """

    data = path.read_bytes()
    metadata: dict[str, str] = {}
    pos = 0
    while pos < len(data):
        tag, pos = _protobuf_varint(data, pos)
        field_number, wire_type = tag >> 3, tag & 0x7
        if field_number == 14 and wire_type == 2:
            length, pos = _protobuf_varint(data, pos)
            entry = data[pos : pos + length]
            pos += length
            key = ""
            value = ""
            entry_pos = 0
            while entry_pos < len(entry):
                entry_tag, entry_pos = _protobuf_varint(entry, entry_pos)
                entry_field, entry_wire = entry_tag >> 3, entry_tag & 0x7
                if entry_wire == 2 and entry_field in (1, 2):
                    size, entry_pos = _protobuf_varint(entry, entry_pos)
                    text = entry[entry_pos : entry_pos + size].decode("utf-8")
                    entry_pos += size
                    if entry_field == 1:
                        key = text
                    else:
                        value = text
                else:
                    entry_pos = _skip_protobuf_field(entry, entry_pos, entry_wire)
            if key:
                metadata[key] = value
        else:
            pos = _skip_protobuf_field(data, pos, wire_type)
    return metadata


def test_bundled_ecapa_graph_metadata_declares_speechbrain_frontend_192() -> None:
    from app.services.model_download import BUNDLED_MODEL_ASSETS_DIR

    bundled = BUNDLED_MODEL_ASSETS_DIR / "ecapa.onnx"
    assert bundled.is_file()

    metadata = _bundled_ecapa_metadata(bundled)

    # A re-pin that drops the SpeechBrain front end or changes the output
    # width must fail here, before any backend loads the graph.
    assert metadata["frontend"] == "speechbrain-fbank"
    assert metadata["output_dim"] == "192"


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
