"""M7 voice dataset, calibration and ONNX-backend tests.

The dataset/split/manifest and the full threshold sweep are pure numpy and run
in the base environment. Torch-only training/export tests skip cleanly; the
``eres2net-onnx`` load test uses a tiny synthetic graph when onnx/onnxruntime are
installed, and skips otherwise with the missing package named.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("dossier_training")  # training/ is put on sys.path by conftest

from dossier_training import run as train_run  # noqa: E402
from dossier_training import worker as train_worker  # noqa: E402
from dossier_training.voice.calibrate import (  # noqa: E402
    AsdConfig,
    CalibrationError,
    ClusterSample,
    FramingConfig,
    calibrate,
    load_samples,
    loo_scores,
    predict,
    render_calibration_json,
    render_thresholds_toml,
    write_outputs,
)
from dossier_training.voice.config import (  # noqa: E402
    BASELINE_CONFIG,
    VoiceConfigError,
    VoiceTrainConfig,
    build_vendor_config,
)
from dossier_training.voice.dataset import (  # noqa: E402
    DatasetResult,
    UtteranceRow,
    VoiceDataError,
    load_episode,
    load_turns,
    plan_utterances,
    prepare_dataset,
    split_episodes,
)

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training"
EPISODES_TOML = """\
kind = "bundle"
language = "en"
title = "Synthetic"

[[angles]]
key = "wide"
path = "angles/wide.mp4"
role = "program"

[[audio]]
key = "dana"
speaker = "Dana"
path = "audio/dana.wav"

[[audio]]
key = "eli"
speaker = "Eli"
path = "audio/eli.wav"
"""


def _bundle(
    root: Path,
    name: str = "ep1",
    *,
    people: tuple[tuple[str, str], ...] = (
        ("person-a", "Dana"),
        ("person-b", "Eli"),
    ),
    turns: str = (
        "SPEAKER ep 1 0.000 1.500 <NA> <NA> person-a <NA> <NA>\n"
        "SPEAKER ep 1 1.500 3.000 <NA> <NA> person-b <NA> <NA>\n"
    ),
    audio: bool = True,
) -> Path:
    episode = root / "shows" / "show" / name
    (episode / "labels").mkdir(parents=True)
    (episode / "angles").mkdir()
    (episode / "audio").mkdir()
    (episode / "angles" / "wide.mp4").write_bytes(b"")
    (episode / "audio" / "dana.wav").write_bytes(b"")
    (episode / "audio" / "eli.wav").write_bytes(b"")
    spec = EPISODES_TOML
    if not audio:
        spec = spec.split("[[audio]]")[0]
    (episode / "episode.toml").write_text(spec, encoding="utf-8")
    (episode / "labels" / "people.json").write_text(
        json.dumps([{"id": pid, "name": name} for pid, name in people]) + "\n",
        encoding="utf-8",
    )
    (episode / "labels" / "turns.rttm").write_text(turns, encoding="utf-8")
    return episode


def test_episode_media_selection_and_people(tmp_path: Path) -> None:
    episode = _bundle(tmp_path)
    spec = load_episode(episode, root=tmp_path)

    assert spec.key == "shows/show/ep1"
    assert [person.id for person in spec.people] == ["person-a", "person-b"]
    assert spec.audio_for("person-a") == (episode / "audio" / "dana.wav").resolve()
    assert spec.audio_for("person-b") == (episode / "audio" / "eli.wav").resolve()

    video_only = _bundle(tmp_path, "ep2", audio=False)
    spec = load_episode(video_only, root=tmp_path)
    assert spec.audio_for("person-a") == (video_only / "angles" / "wide.mp4").resolve()


def test_plan_merges_splits_and_skips(tmp_path: Path) -> None:
    turns = (
        "SPEAKER ep 1 0.0 0.6 <NA> <NA> person-a <NA> <NA>\n"
        "SPEAKER ep 1 0.7 0.8 <NA> <NA> person-a <NA> <NA>\n"
        "SPEAKER ep 1 5.0 1.0 <NA> <NA> person-a <NA> <NA>\n"
        "SPEAKER ep 1 7.0 13.0 <NA> <NA> person-a <NA> <NA>\n"
        "SPEAKER ep 1 1.0 1.5 <NA> <NA> person-b <NA> <NA>\n"
        "SPEAKER ep 1 2.0 2.0 <NA> <NA> person-unknown <NA> <NA>\n"
        "SPEAKER ep 1 10.0 0.5 <NA> <NA> person-b <NA> <NA>\n"
    )
    spec = load_episode(_bundle(tmp_path, turns=turns), root=tmp_path)
    utterances = plan_utterances(spec, load_turns(spec))

    assert [(item.person_id, item.start_s, item.end_s) for item in utterances] == [
        ("person-a", 0.0, 1.5),
        ("person-b", 1.0, 2.5),
        ("person-a", 5.0, 6.0),
        ("person-a", 7.0, 15.0),
        ("person-a", 15.0, 20.0),
    ]
    assert all(1.0 <= item.duration_s <= 8.0 for item in utterances)
    assert all(item.media.name == "dana.wav" for item in utterances if item.person_id == "person-a")
    assert all(item.media.name == "eli.wav" for item in utterances if item.person_id == "person-b")


def test_split_is_disjoint_and_deterministic() -> None:
    keys = ["e1", "e2", "e3", "e4", "e5"]

    train, validation = split_episodes(
        keys, holdout_episodes=["e5"], holdout_fraction=0.5
    )
    assert set(train).isdisjoint(validation)
    assert validation == ["e3", "e4", "e5"]
    assert train == ["e1", "e2"]
    assert split_episodes(keys, holdout_fraction=0.5) == split_episodes(
        keys, holdout_fraction=0.5
    )
    with pytest.raises(VoiceDataError, match="not found"):
        split_episodes(keys, holdout_episodes=["missing"])
    with pytest.raises(VoiceDataError, match="every episode"):
        split_episodes(keys, holdout_episodes=keys)


def test_prepare_dataset_writes_manifest_spk2utt_and_vendor_csv(tmp_path: Path) -> None:
    datasets = tmp_path / "datasets"
    _bundle(datasets, "ep1")
    _bundle(datasets, "ep2")
    _bundle(datasets, "ep3")

    result = prepare_dataset(
        datasets,
        tmp_path / "run",
        holdout_episodes=["ep3"],
        cut=False,
    )
    assert result.train_episodes == ("shows/show/ep1", "shows/show/ep2")
    assert result.val_episodes == ("shows/show/ep3",)
    header = result.manifest.read_text(encoding="utf-8").splitlines()[0]
    assert header == "wav,spk_id"
    assert result.spk2utt.read_text(encoding="utf-8").splitlines() == [
        "person-a "
        + " ".join(row.wav for row in result.rows if row.person_id == "person-a"),
        "person-b "
        + " ".join(row.wav for row in result.rows if row.person_id == "person-b"),
    ]
    vendor_header = result.train_csv.read_text(encoding="utf-8").splitlines()[0]
    assert vendor_header == "ID,path,spk"
    val_episodes = {row.episode for row in result.rows if row.episode in result.val_episodes}
    assert val_episodes == {"shows/show/ep3"}
    first = result.manifest.read_text(encoding="utf-8")
    prepare_dataset(
        datasets,
        tmp_path / "run",
        holdout_episodes=["ep3"],
        cut=False,
    )
    assert result.manifest.read_text(encoding="utf-8") == first


def _samples() -> list[ClusterSample]:
    vectors = {
        "person-a": np.array([1.0, 0.0, 0.0, 0.0]),
        "person-b": np.array([0.0, 1.0, 0.0, 0.0]),
        "person-c": np.array([0.0, 0.0, 1.0, 0.0]),
    }
    samples: list[ClusterSample] = []
    for episode in ("ep1", "ep2", "ep3"):
        for person, vector in vectors.items():
            samples.append(
                ClusterSample(
                    episode_id=episode,
                    cluster=person,
                    person_id=person,
                    vector=vector,
                )
            )
    return samples


def _dataset_result(tmp_path: Path) -> DatasetResult:
    rows = tuple(
        UtteranceRow(
            episode=episode,
            person_id=person,
            wav=f"episodes/{episode}/{person}.wav",
            media=tmp_path / "media.mp4",
            start_s=0.0,
            end_s=1.0,
            index=index,
        )
        for index, (episode, person) in enumerate(
            [("train-ep", "a"), ("train-ep", "b"), ("val-ep", "a"), ("val-ep", "b")],
            start=1,
        )
    )
    return DatasetResult(
        root=tmp_path,
        manifest=tmp_path / "manifest.csv",
        train_csv=tmp_path / "train.csv",
        val_csv=tmp_path / "val.csv",
        spk2utt=tmp_path / "spk2utt",
        train_episodes=("train-ep",),
        val_episodes=("val-ep",),
        rows=rows,
    )


def test_fake_training_selects_the_validation_best_epoch(tmp_path: Path, monkeypatch) -> None:
    from dossier_training.voice import train as voice_train

    dataset = _dataset_result(tmp_path)
    # Epoch 0 is the pretrained init: it is never a candidate even when its
    # embeddings are perfect.
    for epoch in (0, 1, 2, 3):
        checkpoint = tmp_path / "models" / f"CKPT-EPOCH-{epoch}-00"
        checkpoint.mkdir(parents=True)
        (checkpoint / "embedding_model.ckpt").write_bytes(b"state")

    monkeypatch.setattr(
        voice_train,
        "load_embedding_model",
        lambda *args, **kwargs: int(Path(args[0]).parent.name.split("-")[2]),
    )
    # Epoch 1 separates the speakers, epoch 2 mixes them, epoch 3 is worse.
    val_vectors = {
        0: {"a": np.array([1.0, 0.0, 0.0]), "b": np.array([0.0, 1.0, 0.0])},
        1: {"a": np.array([1.0, 0.0, 0.0]), "b": np.array([0.0, 1.0, 0.0])},
        2: {"a": np.array([0.6, 0.8, 0.0]), "b": np.array([0.8, 0.6, 0.0])},
        3: {"a": np.array([0.5, 0.5, 0.0]), "b": np.array([0.5, 0.5, 0.0])},
    }

    def fake_embed(model, wav, config):
        person = Path(wav).stem
        if person in ("a", "b") and "val-ep" in str(wav):
            return val_vectors[int(model)][person]
        return {"a": np.array([1.0, 0.0, 0.0]), "b": np.array([0.0, 1.0, 0.0])}[person]

    monkeypatch.setattr(voice_train, "embed_utterance", fake_embed)

    records = voice_train.evaluate_epochs(tmp_path / "models", dataset, VoiceTrainConfig(
        datasets_dir=tmp_path, runs_dir=tmp_path
    ))
    assert [record.epoch for record in records] == [1, 2, 3]
    assert voice_train.select_epoch(records).epoch == 1


def test_duplicate_epoch_checkpoints_are_rejected(tmp_path: Path) -> None:
    from dossier_training.voice.train import VoiceTrainError, evaluate_epochs

    dataset = _dataset_result(tmp_path)
    for name in ("CKPT-EPOCH-1-00", "CKPT-EPOCH-1-01"):
        checkpoint = tmp_path / "models" / name
        checkpoint.mkdir(parents=True)
        (checkpoint / "embedding_model.ckpt").write_bytes(b"state")

    with pytest.raises(VoiceTrainError, match="duplicate checkpoints for epoch 1"):
        evaluate_epochs(
            tmp_path / "models",
            dataset,
            VoiceTrainConfig(datasets_dir=tmp_path, runs_dir=tmp_path),
        )


def test_select_epoch_fails_when_every_epoch_is_unscored() -> None:
    from dossier_training.voice.train import EpochMetrics, VoiceTrainError, select_epoch

    records = [
        EpochMetrics(epoch=1, eer=None, min_dcf=None, cllr=None, n_target=0, n_non_target=0),
        EpochMetrics(epoch=2, eer=None, min_dcf=None, cllr=None, n_target=0, n_non_target=0),
    ]
    with pytest.raises(VoiceTrainError, match="no epoch has a computable min_dcf"):
        select_epoch(records)


def test_select_epoch_breaks_ties_by_earliest_epoch() -> None:
    from dossier_training.voice.train import EpochMetrics, select_epoch

    records = [
        EpochMetrics(epoch=1, eer=0.1, min_dcf=0.20, cllr=0.2, n_target=5, n_non_target=9),
        EpochMetrics(epoch=2, eer=0.2, min_dcf=0.20, cllr=0.3, n_target=5, n_non_target=9),
        EpochMetrics(epoch=3, eer=0.05, min_dcf=0.30, cllr=0.1, n_target=5, n_non_target=9),
    ]
    assert select_epoch(records).epoch == 1
    assert select_epoch(records, metric="eer").epoch == 3
    # An epoch with no computable metric never beats one that has one.
    missing = [
        EpochMetrics(epoch=1, eer=None, min_dcf=None, cllr=None, n_target=0, n_non_target=0),
        EpochMetrics(epoch=2, eer=0.9, min_dcf=0.9, cllr=0.9, n_target=1, n_non_target=1),
    ]
    assert select_epoch(missing).epoch == 2


def test_no_validation_episodes_is_a_hard_failure(tmp_path: Path) -> None:
    from dataclasses import replace

    from dossier_training.voice.train import VoiceTrainError, require_validation

    dataset = replace(_dataset_result(tmp_path), val_episodes=())
    with pytest.raises(VoiceTrainError, match="val.csv"):
        require_validation(dataset)


def test_calibration_splits_are_disjoint_and_named() -> None:
    selection = [
        ClusterSample("ep1", "a", "person-a", np.array([1.0, 0.0, 0.0])),
        ClusterSample("ep1", "b", "person-b", np.array([0.0, 1.0, 0.0])),
        ClusterSample("ep2", "a", "person-a", np.array([1.0, 0.0, 0.0])),
        ClusterSample("ep2", "b", "person-b", np.array([0.0, 1.0, 0.0])),
    ]
    report = [
        ClusterSample("ep3", "a", "person-a", np.array([1.0, 0.0, 0.0])),
        ClusterSample("ep3", "b", "person-b", np.array([0.0, 1.0, 0.0])),
    ]
    result = calibrate(
        selection,
        report_samples=report,
        selection_split="train",
        report_split="val",
    )
    payload = json.loads(render_calibration_json(result))
    assert payload["splits"] == {"selection": "train", "report": "val"}
    assert [fold["episode_id"] for fold in payload["folds"]] == ["ep3"]
    # Verification is the report split scored against the selection centroids:
    # two report clusters x two people = 2 target and 2 non-target trials.
    assert payload["verification"]["n_target"] == 2
    assert payload["verification"]["n_non_target"] == 2
    assert payload["verification"]["eer"]["value"] == pytest.approx(0.0)

    overlapping = [*report, ClusterSample("ep2", "c", "person-a", np.ones(3))]
    with pytest.raises(CalibrationError, match="overlap"):
        calibrate(selection, report_samples=overlapping)


def _nist_eer(target: np.ndarray, non_target: np.ndarray) -> float:
    """The vendor's compute_pmiss_pfa_rbst + compute_eer, without SciPy."""

    scores = np.concatenate([target, non_target])
    labels = np.concatenate(
        [np.ones(len(target)), np.zeros(len(non_target))], dtype=np.float64
    )
    labels = labels[np.argsort(scores)]
    miss = np.cumsum(labels == 1) / np.sum(labels == 1)
    false_alarm = 1.0 - np.cumsum(labels == 0) / np.sum(labels == 0)
    difference = miss - false_alarm
    first = int(np.flatnonzero(difference >= 0)[0])
    last = int(np.flatnonzero(difference < 0)[-1])
    share = (miss[first] - false_alarm[first]) / (
        false_alarm[last]
        - false_alarm[first]
        - (miss[last] - miss[first])
    )
    return float(miss[first] + share * (miss[last] - miss[first]))


def test_equal_error_rate_matches_the_nist_definition() -> None:
    from dossier_training.voice.verification import equal_error_rate

    # The reviewer's counter-example: sorting the DET points by (Pfa, Pmiss)
    # used to interpolate between non-adjacent points and return 0.5.
    assert equal_error_rate(
        np.array([0.18, 0.77, 0.49, 0.13, 0.41, 0.52]), np.array([0.28])
    ) == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert equal_error_rate(
        np.array([0.9, 0.8]), np.array([0.1, 0.2])
    ) == pytest.approx(0.0)
    assert equal_error_rate(
        np.array([0.5, 0.5]), np.array([0.5, 0.5])
    ) == pytest.approx(0.5)

    rng = np.random.default_rng(7)
    for _ in range(100):
        target = rng.normal(size=int(rng.integers(2, 15)))
        non_target = rng.normal(size=int(rng.integers(2, 15)))
        assert equal_error_rate(target, non_target) == pytest.approx(
            _nist_eer(target, non_target), abs=1e-12
        )


def test_verification_metrics_separate_targets_from_non_targets() -> None:
    from dossier_training.voice.verification import cllr, equal_error_rate, min_dcf

    target = np.array([0.9, 0.8, 0.7, 0.6])
    non_target = np.array([0.1, 0.2, 0.3, 0.4])
    assert equal_error_rate(target, non_target) == pytest.approx(0.0)
    assert min_dcf(target, non_target) == pytest.approx(0.0)
    assert cllr(target, non_target) < 0.1
    assert equal_error_rate(target, np.array([])) is None
    assert min_dcf(np.array([]), non_target) is None
    assert cllr(target, np.array([])) is None


def test_perfect_embeddings_choose_strict_thresholds() -> None:
    result = calibrate(_samples())

    assert result.thresholds() == {"match_floor": 0.95, "match_margin": 0.3}
    assert result.precision == pytest.approx(1.0)
    assert result.recall == pytest.approx(1.0)
    assert result.f1 == pytest.approx(1.0)
    assert result.unknown_rate == pytest.approx(0.0)
    assert result.precision_floor_met is True
    assert result.n_episodes == 3
    assert all(fold.f1 == pytest.approx(1.0) for fold in result.folds)
    assert "no failures" in result.worst_failure


def test_ambiguous_cluster_is_unknown_not_a_wrong_name() -> None:
    samples = [
        ClusterSample("ep1", "ambiguous", "person-c", np.array([0.7071, 0.7071])),
        ClusterSample("ep1", "clear", "person-b", np.array([0.0, 1.0])),
        ClusterSample("ep2", "a", "person-a", np.array([1.0, 0.0])),
        ClusterSample("ep2", "b", "person-b", np.array([0.0, 1.0])),
    ]
    scores = {score.cluster: score for score in loo_scores(samples) if score.episode_id == "ep1"}
    ambiguous = scores["ambiguous"]
    assert ambiguous.best_score == pytest.approx(0.7071, abs=1e-4)
    assert ambiguous.margin == pytest.approx(0.0, abs=1e-6)
    assert predict(ambiguous, 0.65, 0.06) is None

    # person-c exists only in ep1, so no centroid competes with person-a/b there.
    result = calibrate(samples)
    assert predict(ambiguous, result.floor, result.margin) is None


def test_leave_one_episode_out_does_not_leak() -> None:
    samples = [
        ClusterSample("ep1", "a", "person-a", np.array([1.0, 0.0])),
        ClusterSample("ep2", "a", "person-a", np.array([0.0, 1.0])),
    ]
    scores = {score.episode_id: score for score in loo_scores(samples)}

    # ep1's centroid comes from ep2 (and vice versa), never from the scored episode.
    assert scores["ep1"].best_score == pytest.approx(0.0)
    assert scores["ep2"].best_score == pytest.approx(0.0)


def test_thresholds_toml_matches_plan_section_11() -> None:
    result = calibrate(_samples())

    # Parsed [show] values only: the framing/asd defaults in the file are
    # covered by their own consumers, not by restating the whole document.
    parsed = tomllib.loads(render_thresholds_toml(result))
    assert parsed["show"] == {"match_floor": 0.95, "match_margin": 0.3}
    overridden = tomllib.loads(
        render_thresholds_toml(
            result,
            framing=FramingConfig(min_score=0.9),
            asd=AsdConfig(floor=0.6),
        )
    )
    assert overridden["show"] == parsed["show"]


def test_calibration_is_deterministic_and_reports_folds(tmp_path: Path) -> None:
    first = calibrate(_samples())
    second = calibrate(_samples())
    assert render_calibration_json(first) == render_calibration_json(second)

    thresholds, calibration = write_outputs(tmp_path / "out", first)
    assert thresholds.is_file()
    assert calibration.is_file()
    payload = json.loads(calibration.read_text(encoding="utf-8"))
    assert payload["thresholds"] == {"match_floor": 0.95, "match_margin": 0.3}
    assert [fold["episode_id"] for fold in payload["folds"]] == ["ep1", "ep2", "ep3"]
    assert payload["identification"]["micro"]["f1"] == pytest.approx(1.0)
    assert payload["n_episodes"] == 3


def test_calibration_rejects_bad_input(tmp_path: Path) -> None:
    duplicate = [
        ClusterSample("ep1", "c", "person-a", np.array([1.0, 0.0])),
        ClusterSample("ep1", "c", "person-b", np.array([0.0, 1.0])),
    ]
    with pytest.raises(CalibrationError, match="duplicate cluster"):
        loo_scores(duplicate)
    with pytest.raises(CalibrationError, match="zero vector"):
        loo_scores([ClusterSample("ep1", "c", "person-a", np.zeros(2))])
    with pytest.raises(CalibrationError, match="dimension"):
        loo_scores(
            [
                ClusterSample("ep1", "c1", "person-a", np.ones(2)),
                ClusterSample("ep1", "c2", "person-b", np.ones(3)),
            ]
        )

    path = tmp_path / "clusters.json"
    path.write_text(
        json.dumps(
            [{"episode_id": "ep1", "cluster": "c", "person_id": "p", "vector": [1, 0]}]
        ),
        encoding="utf-8",
    )
    assert len(load_samples(path)) == 1


def test_calibrate_cli_writes_the_export_contract(tmp_path: Path) -> None:
    path = tmp_path / "clusters.json"
    path.write_text(
        json.dumps(
            [
                {
                    "episode_id": sample.episode_id,
                    "cluster": sample.cluster,
                    "person_id": sample.person_id,
                    "vector": sample.vector.tolist(),
                }
                for sample in _samples()
            ]
        ),
        encoding="utf-8",
    )
    code = train_run.main(
        ["calibrate", "--clusters", str(path), "--calibrate-out", str(tmp_path / "out")]
    )
    assert code == 0
    thresholds = tomllib.loads((tmp_path / "out" / "thresholds.toml").read_text(encoding="utf-8"))
    assert thresholds["show"] == {"match_floor": 0.95, "match_margin": 0.3}
    payload = json.loads((tmp_path / "out" / "calibration.json").read_text(encoding="utf-8"))
    assert payload["thresholds"] == {"match_floor": 0.95, "match_margin": 0.3}
    assert payload["n_episodes"] == 3
    assert [fold["episode_id"] for fold in payload["folds"]] == ["ep1", "ep2", "ep3"]


def test_voice_cli_help_works_without_torch() -> None:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(TRAINING)
    for arguments in (
        ["--help"],
        ["train-voice", "--help"],
        ["export-voice", "--help"],
        ["calibrate", "--help"],
    ):
        completed = subprocess.run(
            [sys.executable, "-m", "dossier_training.run", *arguments],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
            env=environment,
        )
        assert completed.returncode == 0, completed.stderr
        assert "usage:" in completed.stdout


def test_generated_vendor_config_sets_run_fields(tmp_path: Path) -> None:
    config = VoiceTrainConfig(
        datasets_dir=tmp_path / "datasets",
        runs_dir=tmp_path / "runs",
        epochs=2,
        batch_size=4,
        lr=0.001,
        embedding_size=192,
        m_channels=32,
        aug_prob=0.0,
    )
    payload = build_vendor_config(
        config,
        data_csv=tmp_path / "train.csv",
        exp_dir=tmp_path / "exp",
        num_classes=2,
    )

    assert BASELINE_CONFIG.is_file()
    assert payload["data"] == str(tmp_path / "train.csv")
    assert payload["exp_dir"] == str(tmp_path / "exp")
    assert payload["num_epoch"] == 2
    assert payload["batch_size"] == 4
    assert payload["lr"] == pytest.approx(0.001)
    assert payload["num_classes"] == 2
    assert payload["fbank_dim"] == 80
    assert payload["embedding_size"] == 192
    assert payload["noise"] is None
    assert payload["reverb"] is None
    assert payload["checkpointer"]["args"]["recoverables"] == {
        "embedding_model": "<embedding_model>"
    }
    with pytest.raises(VoiceConfigError, match="epochs"):
        build_vendor_config(
            VoiceTrainConfig(
                datasets_dir=tmp_path,
                runs_dir=tmp_path,
                epochs=0,
            ),
            data_csv=tmp_path / "train.csv",
            exp_dir=tmp_path / "exp",
            num_classes=2,
        )


def test_speed_perturb_and_lm_stay_in_step_and_specaugment_is_opt_in(tmp_path: Path) -> None:
    def payload(**overrides):
        return build_vendor_config(
            VoiceTrainConfig(datasets_dir=tmp_path, runs_dir=tmp_path, **overrides),
            data_csv=tmp_path / "train.csv",
            exp_dir=tmp_path / "exp",
            num_classes=2,
        )

    off = payload()
    assert off["speed_pertub"] is False
    assert off["wav_reader"]["args"]["lm"] is False
    assert off["feature_extractor"]["obj"] == "speakerlab.process.processor.FBank"

    on = payload(speed_perturb=True)
    assert on["speed_pertub"] is True
    assert on["wav_reader"]["args"]["lm"] is True

    augmented = payload(spec_augment=True)
    assert (
        augmented["feature_extractor"]["obj"]
        == "dossier_training.voice.augment.SpecAugmentFBank"
    )


def test_fallback_baseline_matches_the_vendored_yaml_when_pyyaml_is_present() -> None:
    yaml = pytest.importorskip("yaml")
    from dossier_training.voice.config import _FALLBACK_BASELINE

    # Critical keys only: the fallback copy must not drift from the vendored
    # YAML on the fields the generated vendor config is built from.
    parsed = yaml.safe_load(BASELINE_CONFIG.read_text(encoding="utf-8"))
    for key in (
        "num_epoch",
        "batch_size",
        "lr",
        "fbank_dim",
        "m_channels",
        "embedding_size",
        "wav_reader",
        "feature_extractor",
        "embedding_model",
        "checkpointer",
    ):
        assert parsed[key] == _FALLBACK_BASELINE[key], key


def test_voice_worker_params_and_registration() -> None:
    params = train_worker._voice_train_params(
        {"holdout_episode": ["e1"], "epochs": 2, "lr": 0.001}
    )
    assert params["holdout_episodes"] == ["e1"]
    assert params["epochs"] == 2
    assert params["filename"] == "voice.onnx"
    assert params["precision_floor"] == pytest.approx(0.8)

    with pytest.raises(train_worker.WorkerError, match="epochs"):
        train_worker._voice_train_params({"epochs": 0})
    with pytest.raises(train_worker.WorkerError, match="filename"):
        train_worker._voice_train_params({"filename": "voice.pt"})
    with pytest.raises(train_worker.WorkerError, match="precision_floor"):
        train_worker._voice_train_params({"precision_floor": 2.0})
    # A string "false" must not become True through bool().
    assert (
        train_worker._voice_train_params({"speed_perturb": "false"})["speed_perturb"]
        is False
    )
    assert (
        train_worker._voice_train_params({"speed_perturb": "true"})["speed_perturb"]
        is True
    )
    assert train_worker._voice_train_params({"spec_augment": True})["spec_augment"] is True
    assert train_worker._voice_train_params({})["spec_augment"] is False
    with pytest.raises(train_worker.WorkerError, match="speed_perturb"):
        train_worker._voice_train_params({"speed_perturb": 1})
    with pytest.raises(train_worker.WorkerError, match="filename"):
        train_worker._voice_train_params({"filename": "../x.onnx"})
    with pytest.raises(train_worker.WorkerError, match="run_name"):
        train_worker._voice_train_params({"run_name": "../x"})


def test_run_vendor_forwards_the_configured_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dossier_training.voice import train as voice_train

    captured: dict[str, list[str]] = {}

    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        captured["argv"] = list(argv)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(voice_train, "_torch", lambda: object())
    monkeypatch.setattr(voice_train.subprocess, "run", fake_run)
    config = VoiceTrainConfig(
        datasets_dir=tmp_path / "datasets",
        runs_dir=tmp_path / "runs",
        seed=42,
        device="0",
    )
    voice_train._run_vendor(
        config, tmp_path / "config.yaml", tmp_path / "data", tmp_path / "train.log"
    )

    argv = captured["argv"]
    assert "--seed" in argv
    assert argv[argv.index("--seed") + 1] == "42"


def test_vendored_3d_speaker_license_present_and_size_bounded() -> None:
    vendor = ROOT / "training" / "dossier_training" / "voice" / "vendor" / "3d_speaker"
    assert (vendor / "LICENSE").is_file()
    total = sum(path.stat().st_size for path in vendor.rglob("*") if path.is_file())
    assert total < 3_000_000


def test_fbank_front_end_shape_and_mean_norm() -> None:
    from app.embed.fbank import fit_frames, log_mel_fbank, mean_normalise

    features = log_mel_fbank(np.zeros(16_000, dtype=np.float32))
    assert features.shape == (98, 80)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()

    normalised = mean_normalise(features)
    assert np.allclose(normalised.mean(axis=0), 0.0, atol=1e-6)
    assert fit_frames(features, 300).shape == (300, 80)
    assert fit_frames(features, 20).shape == (20, 80)
    assert log_mel_fbank(np.zeros(100, dtype=np.float32)).shape == (0, 80)


def _tiny_voice_onnx(path: Path) -> dict[str, str]:
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    weight = np.zeros((80, 192), dtype=np.float32)
    for index in range(80):
        weight[index, index] = 1.0
        weight[index, 80 + index] = 0.5
    nodes = [
        helper.make_node("ReduceMean", ["feature"], ["mean"], axes=[1], keepdims=1),
        helper.make_node("Reshape", ["mean", "shape"], ["flat"]),
        helper.make_node("MatMul", ["flat", "weight"], ["embedding"]),
    ]
    graph = helper.make_graph(
        nodes,
        "synthetic-eres2net",
        [helper.make_tensor_value_info("feature", TensorProto.FLOAT, [1, 300, 80])],
        [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [1, 192])],
        initializer=[
            numpy_helper.from_array(weight, name="weight"),
            numpy_helper.from_array(np.array([1, 80], dtype=np.int64), name="shape"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    metadata = {
        "model_type": "eres2net",
        "sample_rate": "16000",
        "normalize": "true",
        "output_dim": "192",
        "fbank_dim": "80",
        "mean_norm": "true",
        "input_frames": "300",
    }
    onnx.helper.set_model_props(model, metadata)
    onnx.save(model, str(path))
    return metadata


def test_eres2net_onnx_backend_loads_and_normalises(tmp_path: Path) -> None:
    model = tmp_path / "voice.onnx"
    _tiny_voice_onnx(model)

    from app.embed.voice import Eres2NetOnnxEmbedder

    embedder = Eres2NetOnnxEmbedder(model)
    assert embedder.dimension == 192
    assert embedder.fbank_dim == 80
    assert embedder.sample_rate == 16_000
    assert embedder.input_frames == 300

    time = np.arange(16_000) / 16_000
    vector = np.asarray(
        embedder.embed_blocking([0.2 * np.sin(2 * np.pi * 220 * time).astype(np.float32)])[0]
    )
    assert vector.shape == (192,)
    assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-5)


def test_export_voice_round_trips_through_the_app_backend(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    from dossier_training.voice.config import VoiceExportConfig
    from dossier_training.voice.export import export_checkpoint
    from dossier_training.voice.train import eres2net

    model = eres2net(80, 192, 32)
    checkpoint = tmp_path / "best.ckpt"
    import torch

    torch.save(model.state_dict(), checkpoint)
    result = export_checkpoint(
        VoiceExportConfig(
            checkpoint=checkpoint,
            models_dir=tmp_path / "models",
            windows=50,
        )
    )
    assert result.onnx.is_file()
    assert result.metadata["output_dim"] == "192"
    assert result.metadata["input_frames"] == "50"

    from app.embed.voice import Eres2NetOnnxEmbedder

    embedder = Eres2NetOnnxEmbedder(result.onnx)
    vector = np.asarray(
        embedder.embed_blocking([np.zeros(16_000, dtype=np.float32)])[0]
    )
    assert vector.shape == (192,)
    assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-5)


def test_voice_export_rejects_a_path_filename(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from dossier_training.voice.config import VoiceExportConfig
    from dossier_training.voice.export import ExportError, export_checkpoint

    checkpoint = tmp_path / "best.ckpt"
    checkpoint.write_bytes(b"not a checkpoint")
    with pytest.raises(ExportError, match="filename"):
        export_checkpoint(
            VoiceExportConfig(
                checkpoint=checkpoint,
                models_dir=tmp_path / "models",
                filename="../x.onnx",
            )
        )
