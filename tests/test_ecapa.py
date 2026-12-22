"""ECAPA-TDNN (``ecapa-onnx``) backend, export and catalog tests.

The backend tests use a tiny synthetic ONNX graph (the repo pattern from
``test_voice_training``) when onnx/onnxruntime are installed and skip
otherwise. The dimension/frontend construction gates are additionally
pinned against a fake ``onnxruntime`` module (see
``_install_fake_onnxruntime``) so they run in the base env too, where
the real-graph tests skip (CI syncs ``--extra dev`` only; neither
``onnx`` nor ``onnxruntime`` is in it). The export round-trip builds a tiny vendored ECAPA-TDNN and skips
without torch. The bundled-graph metadata test uses onnx's own reader when
available (skips in the base env); the ECAPA catalog pin lives in the shared
fetch-model pin table in ``test_backends.py``.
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
    dynamic_batch: bool = False,
    mean_norm: bool = True,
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
    batch_dim: int | str = "batch" if dynamic_batch else 1
    graph = helper.make_graph(
        nodes,
        "synthetic-ecapa",
        [helper.make_tensor_value_info("feature", TensorProto.FLOAT, [batch_dim, frames, 80])],
        [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [batch_dim, output_dim])],
        initializer=[
            numpy_helper.from_array(weight, name="weight"),
            numpy_helper.from_array(
                np.array([-1, 80] if dynamic_batch else [1, 80], dtype=np.int64),
                name="shape",
            ),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    metadata = {
        "model_type": "ecapa-tdnn",
        "sample_rate": "16000",
        "normalize": "true",
        "output_dim": str(metadata_dim if metadata_dim is not None else output_dim),
        "fbank_dim": "80",
        "mean_norm": "true" if mean_norm else "false",
        "input_frames": str(frames),
        "frontend": frontend,
    }
    onnx.helper.set_model_props(model, metadata)
    onnx.save(model, str(path))
    return metadata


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


def test_feature_onnx_embedder_batches_grouped_by_feature_length() -> None:
    # Grouping contract, exercised without onnx/onnxruntime: samples whose
    # features share a frame count run as one batched session call, other
    # lengths run separately (never padded across lengths), and the output
    # order matches the input order.
    import threading

    from app.embed.voice import _FeatureOnnxEmbedder

    class FakeSession:
        def __init__(self) -> None:
            self.shapes: list[tuple[int, ...]] = []

        def run(self, _outputs: object, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            tensor = inputs["feature"]
            self.shapes.append(tuple(tensor.shape))
            # Echo each row's first frame (first 4 dims) as its embedding.
            return [tensor[:, 0, :4].copy()]

    embedder = object.__new__(_FeatureOnnxEmbedder)
    embedder._session = FakeSession()  # type: ignore[attr-defined]
    embedder._input_name = "feature"
    embedder.dimension = 4
    embedder._lock = threading.Lock()
    embedder._features = lambda sample: sample  # type: ignore[method-assign]

    def features(tag: int, frames: int) -> np.ndarray:
        rows = np.zeros((frames, 80), dtype=np.float32)
        rows[0, :4] = [tag, 1.0, 1.0, 1.0]
        return rows

    samples = [features(1, 5), features(2, 5), features(3, 7), features(4, 5)]
    vectors = embedder.embed_blocking(samples)

    session = embedder._session  # type: ignore[attr-defined]
    assert session.shapes == [(3, 5, 80), (1, 7, 80)]
    assert len(vectors) == len(samples)
    for vector, tag in zip(vectors, [1, 2, 3, 4], strict=True):
        expected = np.array([tag, 1.0, 1.0, 1.0], dtype=np.float32)
        expected = expected / np.linalg.norm(expected)
        assert np.allclose(vector, expected, rtol=1e-6, atol=1e-7)


# --- ONNX graph-gate coverage without onnx/onnxruntime installed ----------
# The real-graph tests above build a tiny .onnx with the ``onnx`` package and
# skip in the base env (CI syncs --extra dev only; neither ``onnx`` nor
# ``onnxruntime`` is in it, and the worker extra carries onnxruntime but not
# ``onnx``, so those tests stay skipped there too). ``_FeatureOnnxEmbedder``
# only touches a small onnxruntime surface at construction (``SessionOptions``,
# ``InferenceSession`` -> ``get_modelmeta().custom_metadata_map``,
# ``get_inputs``/``get_outputs``), so the dimension/frontend gates can be
# pinned with a fake module instead — the same ``sys.modules`` stubbing
# pattern as ``tests/test_backends.py`` (LightAsdScorer) and
# ``tests/test_training_storage.py`` (fake_boto3). ``monkeypatch.setitem``
# removes/restores the entry at teardown, so the fake never leaks into other
# tests; in an env with the real module installed it replaces it for the
# duration of the test, so these tests exercise the gate instead of skipping.


def _install_fake_onnxruntime(
    monkeypatch: pytest.MonkeyPatch,
    *,
    metadata: dict[str, str],
    output_dim: int = 192,
    run_dim: int | None = None,
) -> None:
    """Stub ``onnxruntime`` in ``sys.modules`` with a scripted fake session.

    ``metadata`` becomes the graph's ``custom_metadata_map``. The fake
    session reports input ``feature`` ``(1, 300, 80)`` and output
    ``embedding`` ``(1, output_dim)``; ``run`` returns ones of width
    ``run_dim`` (defaulting to ``output_dim``) so the runtime-width gate in
    ``_run_batch`` can be exercised independently of the metadata claim.
    """
    import sys
    import types

    class FakeSessionOptions:
        intra_op_num_threads = 0
        inter_op_num_threads = 0

    class FakeModelMeta:
        def __init__(self, custom_metadata_map: dict[str, str]) -> None:
            self.custom_metadata_map = custom_metadata_map

    class FakeNode:
        def __init__(self, name: str, shape: list[int | str]) -> None:
            self.name = name
            self.shape = shape

    class FakeSession:
        def __init__(
            self, _path: str, *, sess_options: object = None, providers: object = None
        ) -> None:
            self.sess_options = sess_options
            self.providers = providers

        def get_modelmeta(self) -> FakeModelMeta:
            return FakeModelMeta(dict(metadata))

        def get_inputs(self) -> list[FakeNode]:
            return [FakeNode("feature", [1, 300, 80])]

        def get_outputs(self) -> list[FakeNode]:
            return [FakeNode("embedding", [1, output_dim])]

        def run(self, _outputs: object, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            batch = int(inputs["feature"].shape[0])
            width = output_dim if run_dim is None else run_dim
            return [np.ones((batch, width), dtype=np.float32)]

    def make_session(
        path: str, *, sess_options: object = None, providers: object = None
    ) -> FakeSession:
        return FakeSession(path, sess_options=sess_options, providers=providers)

    module = types.ModuleType("onnxruntime")
    module.SessionOptions = FakeSessionOptions  # type: ignore[attr-defined]
    module.InferenceSession = make_session  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", module)


def _fake_graph_metadata(**overrides: str) -> dict[str, str]:
    metadata = {
        "model_type": "ecapa-tdnn",
        "sample_rate": "16000",
        "normalize": "true",
        "output_dim": "192",
        "fbank_dim": "80",
        "mean_norm": "true",
        "input_frames": "300",
        "frontend": "speechbrain-fbank",
    }
    metadata.update(overrides)
    return metadata


def _onnx_embedder_class(backend: str) -> type:
    from app.embed.voice import EcapaOnnxEmbedder, Eres2NetOnnxEmbedder

    return {"ecapa-onnx": EcapaOnnxEmbedder, "eres2net-onnx": Eres2NetOnnxEmbedder}[backend]


@pytest.mark.parametrize(
    ("backend", "frontend", "emitted"),
    [
        ("ecapa-onnx", "speechbrain-fbank", 128),
        ("eres2net-onnx", "kaldi-fbank", 512),
    ],
)
def test_onnx_gate_rejects_dimension_mismatch_without_real_onnx(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    frontend: str,
    emitted: int,
) -> None:
    # Pins the expected_dimension gate in _FeatureOnnxEmbedder.__init__
    # (voice.py) plus expected_dimension=192 on both ONNX subclasses.
    _install_fake_onnxruntime(
        monkeypatch,
        metadata=_fake_graph_metadata(frontend=frontend, output_dim=str(emitted)),
        output_dim=emitted,
    )
    model = tmp_path / "graph.onnx"
    model.write_bytes(b"fake graph; the fake session never reads it")

    with pytest.raises(RuntimeError, match=f"emits {emitted} dimensions, expected 192"):
        _onnx_embedder_class(backend)(model)


@pytest.mark.parametrize(
    ("backend", "frontend", "expected"),
    [
        ("ecapa-onnx", "kaldi-fbank", "speechbrain-fbank"),
        ("eres2net-onnx", "speechbrain-fbank", "kaldi-fbank"),
    ],
)
def test_onnx_gate_rejects_frontend_mismatch_without_real_onnx(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    frontend: str,
    expected: str,
) -> None:
    # Pins the expected_frontend gate in _FeatureOnnxEmbedder.__init__
    # (voice.py) plus each subclass's expected_frontend.
    _install_fake_onnxruntime(
        monkeypatch,
        metadata=_fake_graph_metadata(frontend=frontend),
    )
    model = tmp_path / "graph.onnx"
    model.write_bytes(b"fake graph; the fake session never reads it")

    with pytest.raises(RuntimeError, match=f"frontend '{frontend}', expected '{expected}'"):
        _onnx_embedder_class(backend)(model)


def test_onnx_gate_rejects_unknown_frontend_without_real_onnx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An unrecognised frontend is rejected before the per-class
    # expected_frontend comparison is reached.
    _install_fake_onnxruntime(
        monkeypatch,
        metadata=_fake_graph_metadata(frontend="bogus-fbank"),
    )
    model = tmp_path / "graph.onnx"
    model.write_bytes(b"fake graph; the fake session never reads it")

    from app.embed.voice import EcapaOnnxEmbedder

    with pytest.raises(RuntimeError, match="unknown frontend 'bogus-fbank'"):
        EcapaOnnxEmbedder(model)


@pytest.mark.parametrize(
    ("backend", "frontend"),
    [
        ("ecapa-onnx", "speechbrain-fbank"),
        ("eres2net-onnx", "kaldi-fbank"),
    ],
)
def test_onnx_gate_accepts_matching_metadata_without_real_onnx(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    frontend: str,
) -> None:
    # Guard against a vacuous fake: correct metadata constructs and the
    # metadata fields land on the instance unchanged.
    _install_fake_onnxruntime(
        monkeypatch,
        metadata=_fake_graph_metadata(frontend=frontend),
    )
    model = tmp_path / "graph.onnx"
    model.write_bytes(b"fake graph; the fake session never reads it")

    embedder = _onnx_embedder_class(backend)(model)
    assert embedder.dimension == 192
    assert embedder.frontend == frontend
    assert embedder.sample_rate == 16_000
    assert embedder.fbank_dim == 80
    assert embedder.input_frames == 300
    assert embedder.mean_norm is True


def test_ecapa_onnx_gate_rejects_runtime_width_mismatch_without_real_onnx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Metadata and declared output shape claim 192, so construction passes;
    # the fake session then returns 128-wide rows at run time, which
    # _run_batch must reject (voice.py runtime dimension check).
    _install_fake_onnxruntime(
        monkeypatch,
        metadata=_fake_graph_metadata(),
        run_dim=128,
    )
    model = tmp_path / "graph.onnx"
    model.write_bytes(b"fake graph; the fake session never reads it")

    from app.embed.voice import EcapaOnnxEmbedder

    embedder = EcapaOnnxEmbedder(model)
    assert embedder.dimension == 192
    with pytest.raises(RuntimeError, match="returned 128 dimensions, expected 192"):
        embedder.embed_blocking([np.zeros(16_000, dtype=np.float32)])


def test_ecapa_onnx_batched_embedding_matches_per_sample(tmp_path: Path) -> None:
    # Parity: one batched run vs per-sample runs on a dynamic-batch graph.
    # Tolerance is rtol=1e-5, atol=1e-6: CPU ORT may reduce a batch in a
    # different reduction order than single rows, so last-bit equality is
    # not promised, but downstream gates consume unit vectors and must not
    # move at this scale.
    # The fixture graph is a temporal mean, so it must run without mean
    # normalisation: CMN features average to ~0 over time, and
    # unit-normalising that near-zero vector would only amplify rounding
    # noise rather than measure batching parity.
    model = tmp_path / "ecapa-batch.onnx"
    _tiny_ecapa_onnx(model, dynamic_batch=True, mean_norm=False)

    from app.embed.voice import EcapaOnnxEmbedder

    embedder = EcapaOnnxEmbedder(model)
    time = np.arange(16_000) / 16_000
    samples = [
        (amp * np.sin(2 * np.pi * freq * time)).astype(np.float32)
        for amp, freq in [(0.2, 220), (0.1, 330), (0.3, 440)]
    ]
    batched = [np.asarray(vector) for vector in embedder.embed_blocking(samples)]
    singles = [np.asarray(embedder.embed_blocking([sample])[0]) for sample in samples]
    assert len(batched) == len(samples)
    for batched_vector, single_vector in zip(batched, singles, strict=True):
        assert np.allclose(batched_vector, single_vector, rtol=1e-5, atol=1e-6)


def _tiny_ecapa_files(tmp_path: Path, *, embedding_size: int = 192) -> tuple[Path, Path]:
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
    vector = np.asarray(embedder.embed_blocking([np.zeros(16_000, dtype=np.float32)])[0])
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


def test_ecapa_backend_rejects_kaldi_frontend_mismatch(tmp_path: Path) -> None:
    model = tmp_path / "ecapa-kaldi.onnx"
    _tiny_ecapa_onnx(model, frontend="kaldi-fbank")

    from app.embed.voice import EcapaOnnxEmbedder

    with pytest.raises(RuntimeError, match="frontend 'kaldi-fbank', expected 'speechbrain-fbank'"):
        EcapaOnnxEmbedder(model)


def test_eres2net_onnx_rejects_speechbrain_frontend_mismatch(tmp_path: Path) -> None:
    model = tmp_path / "voice-speechbrain.onnx"
    _tiny_ecapa_onnx(model, frontend="speechbrain-fbank")

    from app.embed.voice import Eres2NetOnnxEmbedder

    with pytest.raises(RuntimeError, match="frontend 'speechbrain-fbank', expected 'kaldi-fbank'"):
        Eres2NetOnnxEmbedder(model)


def test_eres2net_onnx_rejects_non_192_graph_at_construction(tmp_path: Path) -> None:
    model = tmp_path / "voice-512.onnx"
    # Match the ERes2Net frontend so the 192-d output contract, not the
    # frontend mismatch checked earlier, is what this test exercises.
    _tiny_ecapa_onnx(model, output_dim=512, frontend="kaldi-fbank")

    from app.embed.voice import Eres2NetOnnxEmbedder

    with pytest.raises(RuntimeError, match="emits 512 dimensions, expected 192"):
        Eres2NetOnnxEmbedder(model)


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
        assert float(np.abs(mean_normalise(mine) - reference_normed).max()) <= SB_FEATURE_TOLERANCE


def test_speechbrain_and_vendored_ecapa_agree_on_same_weights() -> None:
    pytest.importorskip("speechbrain")
    pytest.importorskip("torch")

    import torch
    from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN as SpeechBrainEcapa

    from dossier_training.voice.ecapa import EcapaExportConfig, _build_embedding_model

    torch.manual_seed(0)
    channels = [32, 32, 32, 32, 96]
    genuine = SpeechBrainEcapa(input_size=80, channels=channels, lin_neurons=192).eval()
    vendored = _build_embedding_model(
        EcapaExportConfig(checkpoint=Path("unused.ckpt"), channels=tuple(channels))
    ).eval()
    vendored.load_state_dict(genuine.state_dict())

    features = torch.randn(1, 50, 80)
    with torch.no_grad():
        expected = genuine(features, torch.ones(1)).reshape(-1)
        actual = vendored(features).reshape(-1)
    cosine = float(torch.nn.functional.cosine_similarity(expected, actual, dim=0).item())
    assert cosine >= 0.99999


def test_bundled_ecapa_graph_metadata_declares_speechbrain_frontend_192() -> None:
    onnx = pytest.importorskip("onnx", reason="onnx metadata reader is not in the base env")
    from app.services.model_download import BUNDLED_MODEL_ASSETS_DIR

    bundled = BUNDLED_MODEL_ASSETS_DIR / "ecapa.onnx"
    assert bundled.is_file()

    model = onnx.load(str(bundled), load_external_data=False)
    metadata = {prop.key: prop.value for prop in model.metadata_props}

    # A re-pin that drops the SpeechBrain front end or changes the output
    # width must fail here, before any backend loads the graph.
    assert metadata["frontend"] == "speechbrain-fbank"
    assert metadata["output_dim"] == "192"
