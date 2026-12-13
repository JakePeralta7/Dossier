"""M6 ASD dataset/label helpers plus a torch-gated export smoke test.

The pure half never imports torch or OpenCV: it exercises episode parsing,
the half-open label rule, episode-held-out splitting, window planning, and the
copied MFCC/crop front end. The export test skips cleanly in the base
environment (`pytest.importorskip('torch')`) and, when torch is present, proves
the app's own `LightAsdScorer` loads the TorchScript artifact.
"""

from __future__ import annotations

import json
import socket
from dataclasses import fields
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pytest

pytest.importorskip("dossier_training")  # training/ is put on sys.path by conftest

from dossier_training import worker as train_worker  # noqa: E402
from dossier_training.asd import mfcc as mfcc_module  # noqa: E402
from dossier_training.asd.config import VENDOR_WEIGHTS  # noqa: E402
from dossier_training.asd.dataset import (  # noqa: E402
    AsdDataError,
    FaceClip,
    frame_labels,
    load_episode,
    load_face_clips,
    load_people,
    load_turns,
    split_episodes,
    windows_for_clip,
)
from dossier_training.asd.mfcc import prepare_crop  # noqa: E402
from dossier_training.eval import Segment  # noqa: E402


def _database_reachable() -> bool:
    """Short TCP probe of the DSN the test would connect to (no auth attempt)."""

    parsed = urlparse(train_worker.database_dsn())
    try:
        with socket.create_connection(
            (parsed.hostname or "localhost", parsed.port or 5432), timeout=2
        ):
            return True
    except OSError:
        return False


DATABASE_REACHABLE = _database_reachable()
requires_database = pytest.mark.skipif(
    not DATABASE_REACHABLE,
    reason="test database is not reachable at the configured DSN host",
)


def _bundle(root: Path, *, name: str = "ep1") -> Path:
    episode = root / "shows" / "show" / name
    (episode / "angles").mkdir(parents=True)
    (episode / "labels").mkdir()
    (episode / "episode.toml").write_text(
        'kind = "bundle"\n'
        "[[angles]]\n"
        'key = "wide"\n'
        'path = "angles/wide.mp4"\n'
        'role = "program"\n',
        encoding="utf-8",
    )
    (episode / "angles" / "wide.mp4").write_bytes(b"")
    (episode / "labels" / "people.json").write_text(
        json.dumps([{"id": "person-a", "name": "Dana", "role": "host"}]) + "\n",
        encoding="utf-8",
    )
    (episode / "labels" / "turns.rttm").write_text(
        "SPEAKER ep 1 0.000 1.000 <NA> <NA> person-a <NA> <NA>\n", encoding="utf-8"
    )
    (episode / "labels" / "faces.json").write_text(
        json.dumps(
            [
                {
                    "person_id": "person-a",
                    "track_id": "track-1",
                    "source_id": "source-1",
                    "source_key": "wide",
                    "start_s": 0.0,
                    "end_s": 2.0,
                    "box": {"cx": 0.5, "cy": 0.4, "w": 0.2, "h": 0.3},
                    "quality": 0.9,
                }
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return episode


def test_episode_and_face_clips_parse(tmp_path: Path) -> None:
    episode = _bundle(tmp_path)

    spec = load_episode(episode, root=tmp_path)
    clips = load_face_clips(spec)

    assert spec.key == "shows/show/ep1"
    assert [angle.key for angle in spec.angles] == ["wide"]
    assert load_people(spec) == ("person-a",)
    assert len(clips) == 1
    clip = clips[0]
    assert clip.person_id == "person-a"
    assert clip.media == (episode / "angles" / "wide.mp4").resolve()
    assert clip.audio == clip.media  # no audio[] block: the angle's audio is used
    assert clip.frame_count == 50
    assert load_turns(spec)[0].speaker == "person-a"


def test_frame_labels_use_half_open_confirmed_turns(tmp_path: Path) -> None:
    turns = (
        # Adjacent turns must not label the shared boundary twice.
        Segment(start_s=1.0, end_s=1.2, speaker="person-a"),
        Segment(start_s=1.2, end_s=1.4, speaker="person-b"),
    )
    times = [1.0, 1.16, 1.2, 1.36, 1.4]

    assert frame_labels(times, "person-a", turns).tolist() == [1, 1, 0, 0, 0]
    assert frame_labels(times, "person-b", turns).tolist() == [0, 0, 1, 1, 0]
    assert frame_labels(times, "person-c", turns).tolist() == [0, 0, 0, 0, 0]


def test_split_episodes_is_disjoint_and_deterministic() -> None:
    keys = ["e1", "e2", "e3", "e4", "e5"]

    train, validation = split_episodes(
        keys, holdout_episodes=["e5"], holdout_fraction=0.5
    )
    assert train == ["e1", "e2"]
    assert validation == ["e3", "e4", "e5"]
    assert set(train).isdisjoint(validation)

    assert split_episodes(keys, holdout_fraction=0.5) == split_episodes(
        keys, holdout_fraction=0.5
    )
    train, validation = split_episodes(keys, holdout_episodes=["shows/s/show/e2"])
    assert train == ["e1", "e3", "e4", "e5"]
    assert validation == ["e2"]


def test_split_rejects_unknown_or_all_holdout() -> None:
    with pytest.raises(AsdDataError, match="not found"):
        split_episodes(["e1", "e2"], holdout_episodes=["missing"])
    with pytest.raises(AsdDataError, match="holds out every"):
        split_episodes(["e1", "e2"], holdout_episodes=["e1", "e2"])
    with pytest.raises(AsdDataError, match="no episodes"):
        split_episodes([], holdout_fraction=0.5)
    with pytest.raises(AsdDataError, match="no episodes"):
        split_episodes(["e1"], holdout_fraction=0.0)


def test_pad_window_batch_handles_a_short_track_in_a_long_batch() -> None:
    from dossier_training.asd.dataset import pad_window_batch

    short = (
        np.zeros((30 * 4, 13), dtype=np.float32),
        np.zeros((30, 112, 112), dtype=np.float32),
        np.ones(30, dtype=np.int64),
    )
    long = (
        np.ones((100 * 4, 13), dtype=np.float32),
        np.ones((100, 112, 112), dtype=np.float32),
        np.zeros(100, dtype=np.int64),
    )

    padded = pad_window_batch([short, long])

    assert padded.video.shape == (2, 100, 112, 112)
    assert padded.audio.shape == (2, 400, 13)
    assert padded.labels.shape == (2, 100)
    assert padded.lengths.tolist() == [30, 100]
    assert padded.video[0, :30].sum() == 0.0
    assert not padded.video[0, 30:].any()
    assert not padded.audio[0, 120:].any()
    assert not padded.labels[0, 30:].any()
    assert padded.labels[0, :30].all()

    with pytest.raises(AsdDataError, match="empty batch"):
        pad_window_batch([])
    with pytest.raises(AsdDataError, match="four MFCC"):
        pad_window_batch([(np.zeros((10, 13)), np.zeros((5, 4, 4)), np.zeros(5))])


def test_epoch_selection_uses_validation_ap_with_deterministic_ties() -> None:
    from dossier_training.asd.selection import select_best_epoch

    history = [
        {"epoch": 1, "val_ap": 0.60, "val_loss": 0.50},
        {"epoch": 2, "val_ap": 0.70, "val_loss": 0.40},
        {"epoch": 3, "val_ap": 0.65, "val_loss": 0.30},
    ]
    # A later epoch with worse validation does not win.
    assert select_best_epoch(history)["epoch"] == 2
    # Equal AP: the lower validation loss wins.
    tied = [
        {"epoch": 1, "val_ap": 0.70, "val_loss": 0.40},
        {"epoch": 2, "val_ap": 0.70, "val_loss": 0.35},
    ]
    assert select_best_epoch(tied)["epoch"] == 2
    # Full tie: the earliest epoch wins.
    same = [
        {"epoch": 1, "val_ap": 0.70, "val_loss": 0.40},
        {"epoch": 2, "val_ap": 0.70, "val_loss": 0.40},
    ]
    assert select_best_epoch(same)["epoch"] == 1


def test_threshold_is_calibrated_on_a_separate_split() -> None:
    from dossier_training.asd.selection import calibrate_threshold
    from dossier_training.eval import AsdFrame

    train = [
        AsdFrame(t=0.0, ref=1, score=0.9),
        AsdFrame(t=0.1, ref=1, score=0.8),
        AsdFrame(t=0.2, ref=0, score=0.3),
        AsdFrame(t=0.3, ref=0, score=0.2),
    ]
    threshold = calibrate_threshold(train)
    assert threshold == pytest.approx(0.8)

    validation = [
        AsdFrame(t=0.0, ref=1, score=0.85),
        AsdFrame(t=0.1, ref=0, score=0.75),
    ]
    from dossier_training.asd.selection import prf_at

    precision, recall, f1 = prf_at(validation, threshold)
    assert precision == pytest.approx(1.0)
    assert recall == pytest.approx(1.0)
    assert f1 == pytest.approx(1.0)
    with pytest.raises(Exception, match="without frames"):
        calibrate_threshold([])


def test_windows_cover_the_clip_once_each() -> None:
    clip = FaceClip(
        episode="e",
        track_id="t",
        person_id="p",
        source_key="wide",
        media=Path("wide.mp4"),
        audio=Path("wide.mp4"),
        start_s=0.0,
        end_s=2.0,
        cx=0.5,
        cy=0.5,
        w=0.2,
        h=0.2,
    )
    windows = windows_for_clip(clip, window_frames=20, stride=20)
    assert [(window.start_frame, window.end_frame) for window in windows] == [
        (0, 20),
        (20, 40),
        (30, 50),
    ]
    assert windows[1].start_s == pytest.approx(0.8)


def test_malformed_faces_are_rejected(tmp_path: Path) -> None:
    episode = _bundle(tmp_path)
    spec = load_episode(episode, root=tmp_path)

    (episode / "labels" / "faces.json").write_text(
        json.dumps([{"person_id": "p", "track_id": "t"}]), encoding="utf-8"
    )
    with pytest.raises(AsdDataError, match="box"):
        load_face_clips(spec)

    (episode / "labels" / "faces.json").write_text(
        json.dumps(
            [
                {
                    "person_id": "p",
                    "track_id": "t",
                    "source_key": "missing-angle",
                    "start_s": 0.0,
                    "end_s": 1.0,
                    "box": {"cx": 0.5, "cy": 0.5, "w": 0.2, "h": 0.2},
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(AsdDataError, match="source_key"):
        load_face_clips(spec)

    (episode / "labels" / "turns.rttm").write_text("not an rttm\n", encoding="utf-8")
    with pytest.raises(AsdDataError, match="turns.rttm"):
        load_turns(spec)


def test_mfcc_and_crop_match_the_app_contract() -> None:
    features = mfcc_module.mfcc(np.zeros(16_000, dtype=np.float32))

    assert features.shape == (99, 13)
    assert features.dtype == np.float32
    from app.detect.asd import mfcc as app_mfcc

    probe = np.sin(np.arange(16_000, dtype=np.float64) / 16_000.0 * 440.0).astype(
        np.float32
    )
    np.testing.assert_allclose(
        mfcc_module.mfcc(probe), app_mfcc(probe), atol=1e-4, rtol=1e-4
    )
    crop = prepare_crop(np.zeros((112, 112), dtype=np.uint8))
    assert crop.shape == (112, 112)
    assert crop.dtype == np.float32
    assert float(crop.mean()) == pytest.approx(-0.4161 / 0.1688)


def test_vendored_light_asd_license_and_weights_exist() -> None:
    vendor = Path(mfcc_module.__file__).resolve().parent / "vendor" / "light_asd"
    assert (vendor / "LICENSE").is_file()
    assert VENDOR_WEIGHTS.is_file()


def test_train_params_defaults_and_validation() -> None:
    params = train_worker._train_params(
        {"holdout_episode": ["e1"], "epochs": 2, "lr": 0.001}
    )
    assert params["holdout_episodes"] == ["e1"]
    assert params["epochs"] == 2
    assert params["lr"] == pytest.approx(0.001)
    assert params["filename"] == "asd.pt"

    with pytest.raises(train_worker.WorkerError, match="epochs"):
        train_worker._train_params({"epochs": 0})
    with pytest.raises(train_worker.WorkerError, match="holdout_fraction"):
        train_worker._train_params({"holdout_fraction": 2.0})
    with pytest.raises(train_worker.WorkerError, match="filename"):
        train_worker._train_params({"filename": "asd.onnx"})
    with pytest.raises(train_worker.WorkerError, match="filename"):
        train_worker._train_params({"filename": "../x.pt"})
    with pytest.raises(train_worker.WorkerError, match="run_name"):
        train_worker._train_params({"run_name": "../x"})


def test_window_cache_keys_include_the_episode(monkeypatch: pytest.MonkeyPatch) -> None:
    # ``asd.train`` imports the torch-bound model module, so this stays
    # behind the same guard as the other trainer tests.
    pytest.importorskip("torch")

    from dossier_training.asd import train as asd_train
    from dossier_training.asd.dataset import ClipData, ClipWindow, FaceClip

    def clip(episode: str) -> FaceClip:
        return FaceClip(
            episode=episode,
            track_id="track-1",
            person_id="person-a",
            source_key="wide",
            media=Path("wide.mp4"),
            audio=Path("audio.wav"),
            start_s=0.0,
            end_s=2.0,
            cx=0.5,
            cy=0.4,
            w=0.2,
            h=0.3,
        )

    windows = [
        ClipWindow(clip("ep-a"), 0, 10),
        ClipWindow(clip("ep-b"), 0, 10),
    ]
    calls: list[str] = []

    def fake_load_clip(
        clip_obj: FaceClip, turns: object, window: ClipWindow
    ) -> ClipData:
        calls.append(clip_obj.episode)
        fill = 1.0 if clip_obj.episode == "ep-a" else 2.0
        return ClipData(
            video=np.full((10, 4, 4), fill, dtype=np.float32),
            audio=np.full((40, 13), fill, dtype=np.float32),
            labels=np.full((10,), fill, dtype=np.float32),
        )

    monkeypatch.setattr(asd_train, "load_clip", fake_load_clip)
    dataset = asd_train.AsdWindowDataset(windows, {"ep-a": (), "ep-b": ()})

    first = dataset[0]
    second = dataset[1]

    assert first is not None
    assert second is not None
    assert calls == ["ep-a", "ep-b"]
    assert float(first[2][0]) == 1.0
    assert float(second[2][0]) == 2.0
    # A repeat access hits each episode's own cache entry, not a reload.
    assert dataset[0] is not None
    assert dataset[1] is not None
    assert calls == ["ep-a", "ep-b"]


def test_export_rejects_a_path_filename(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from dossier_training.asd.export import ExportError, export_checkpoint

    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"not a checkpoint")
    with pytest.raises(ExportError, match="filename"):
        export_checkpoint(
            checkpoint, tmp_path / "models", filename="../x.pt", onnx=False
        )


@requires_database
def test_register_artifact_is_idempotent_and_never_overwrites(tmp_path: Path) -> None:
    import uuid

    import psycopg

    from dossier_training.asd.export import register_artifact
    from dossier_training.lineage import LINEAGE_KEYS, RegistrationConflict, file_sha256

    artifact = tmp_path / "asd.pt"
    artifact.write_bytes(b"synthetic artifact")
    name = f"synthetic-asd-{uuid.uuid4().hex[:8]}"
    model_id = None
    try:
        first = register_artifact(
            artifact,
            name=name,
            version="v1",
            metrics={"val_f1": 0.1, "heldout_episodes": ["e1"]},
            seed=7,
            config={"epochs": 2},
            opset=17,
        )
        second = register_artifact(
            artifact,
            name=name,
            version="v1",
            metrics={"val_f1": 0.2, "heldout_episodes": ["e1"]},
            seed=7,
            config={"epochs": 2},
        )
        model_id = first
        assert first == second

        with psycopg.connect(train_worker.database_dsn()) as conn, conn.cursor() as cursor:
            cursor.execute(
                "SELECT kind, path, metrics FROM model WHERE id = %s", (first,)
            )
            kind, path, metrics = cursor.fetchone()
        assert kind == "asd"
        assert path == str(artifact.resolve())
        # The first registration wins; a re-register never rewrites metrics.
        assert metrics["val_f1"] == 0.1
        assert metrics["artifact"] == "asd.pt"
        assert metrics["sha256"] == file_sha256(artifact)
        assert metrics["seed"] == 7
        assert metrics["config"] == {"epochs": 2}
        assert metrics["opset"] == 17
        assert set(LINEAGE_KEYS) <= set(metrics)

        other = tmp_path / "other.pt"
        other.write_bytes(b"different bytes")
        with pytest.raises(RegistrationConflict, match="already registered"):
            register_artifact(other, name=name, version="v1", metrics={"val_f1": 0.3})
    finally:
        if model_id is not None:
            with psycopg.connect(train_worker.database_dsn()) as conn, conn.cursor() as cursor:
                cursor.execute("DELETE FROM model WHERE id = %s", (model_id,))


def test_register_artifact_rejects_a_missing_artifact(tmp_path: Path) -> None:
    from dossier_training.asd.export import ExportError, register_artifact

    with pytest.raises(ExportError, match="missing artifact"):
        register_artifact(tmp_path / "missing.pt", name="missing", version="v1")


def test_asd_config_dict_carries_the_whole_training_config(tmp_path: Path) -> None:
    from dossier_training.asd.config import TrainConfig, asd_config_dict

    config = TrainConfig(
        datasets_dir=tmp_path / "datasets",
        runs_dir=tmp_path / "runs",
        episodes=("ep1",),
        run_name="nightly",
        weights=None,
        num_workers=3,
        limit_windows=9,
    )
    payload = asd_config_dict(config)

    assert set(payload) == {field.name for field in fields(TrainConfig)}
    assert payload["episodes"] == ["ep1"]
    assert payload["run_name"] == "nightly"
    assert payload["weights"] is None
    assert payload["num_workers"] == 3
    assert payload["limit_windows"] == 9


@requires_database
def test_register_artifact_recovers_from_a_concurrent_insert(
    tmp_path: Path, monkeypatch
) -> None:
    import uuid

    import psycopg
    from psycopg.types.json import Jsonb

    from dossier_training import lineage
    from dossier_training.asd.export import register_artifact

    artifact = tmp_path / "asd.pt"
    artifact.write_bytes(b"racing artifact")
    dsn = train_worker.database_dsn()
    real_connect = psycopg.connect
    name = f"race-asd-{uuid.uuid4().hex[:8]}"
    winner: dict[str, object] = {
        "sha": lineage.file_sha256(artifact),
        "id": None,
        "version": "v1",
    }

    class RacingCursor:
        """Lets a second connection win the identity just before our INSERT."""

        def __init__(self, cursor):
            self._cursor = cursor
            self._raced = False

        def execute(self, sql, params=None):
            if not self._raced and "INSERT INTO model" in sql:
                self._raced = True
                with real_connect(dsn) as other, other.cursor() as winner_cursor:
                    winner_cursor.execute(
                        "INSERT INTO model (kind, name, version, path, metrics) "
                        "VALUES ('asd', %s, %s, 'winner', %s) RETURNING id",
                        (
                            name,
                            winner["version"],
                            Jsonb({"sha256": winner["sha"]}),
                        ),
                    )
                    winner["id"] = winner_cursor.fetchone()[0]
            return self._cursor.execute(sql, params)

        def fetchone(self):
            return self._cursor.fetchone()

        def __enter__(self):
            self._cursor.__enter__()
            return self

        def __exit__(self, *exc):
            return self._cursor.__exit__(*exc)

        def __getattr__(self, item):
            return getattr(self._cursor, item)

    class RacingConnection:
        def __init__(self, connection):
            self._connection = connection

        def cursor(self):
            return RacingCursor(self._connection.cursor())

        def transaction(self):
            return self._connection.transaction()

        def __enter__(self):
            self._connection.__enter__()
            return self

        def __exit__(self, *exc):
            return self._connection.__exit__(*exc)

    monkeypatch.setattr(
        lineage, "_connect", lambda url: RacingConnection(real_connect(url))
    )
    try:
        model_id = register_artifact(
            artifact, name=name, version="v1", metrics={"val_f1": 0.1}
        )
        # The identical-bytes winner is reused rather than duplicated.
        assert str(model_id) == str(winner["id"])

        # A concurrent winner with different bytes is a conflict, not a reuse.
        other = tmp_path / "other.pt"
        other.write_bytes(b"different bytes")
        winner.update(
            {"sha": lineage.file_sha256(other), "id": None, "version": "v2"}
        )
        with pytest.raises(lineage.RegistrationConflict, match="already registered"):
            register_artifact(artifact, name=name, version="v2", metrics={"val_f1": 0.2})
    finally:
        with real_connect(dsn) as conn, conn.cursor() as cursor:
            cursor.execute("DELETE FROM model WHERE name = %s", (name,))


def test_vendored_weights_load_into_the_finetune_model() -> None:
    pytest.importorskip("torch")
    from dossier_training.asd.model import LightAsdModel, load_pretrained

    model = LightAsdModel()
    report = load_pretrained(model, VENDOR_WEIGHTS)

    assert report.loaded > 100
    assert not report.unexpected


def test_onnx_export_is_primary_and_matches_eager(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import numpy as np
    import onnxruntime

    from dossier_training.asd.export import PARITY_TOLERANCE, export_checkpoint
    from dossier_training.asd.model import LightAsdModel, save_checkpoint

    checkpoint = save_checkpoint(tmp_path / "best.pt", LightAsdModel(), metrics={})
    result = export_checkpoint(checkpoint, tmp_path / "models", onnx=True)

    assert result.onnx is not None
    assert result.artifact == result.onnx
    assert result.parity_max_abs_diff is not None
    assert result.parity_max_abs_diff <= PARITY_TOLERANCE

    session = onnxruntime.InferenceSession(
        str(result.onnx), providers=["CPUExecutionProvider"]
    )
    names = [item.name for item in session.get_inputs()]
    # Dynamic time axes accept a length other than the export example.
    frames = 9
    feeds = {
        names[0]: np.zeros((1, frames * 4, 13), dtype=np.float32),
        names[1]: np.zeros((1, frames, 1, 112, 112), dtype=np.float32),
    }
    scores = session.run(None, feeds)[0]
    assert scores.shape == (1, frames)


def test_torchscript_export_loads_in_the_app_scorer(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    import torch

    from app.detect.asd import LightAsdScorer
    from dossier_training.asd.export import export_checkpoint
    from dossier_training.asd.model import LightAsdModel, save_checkpoint

    checkpoint = save_checkpoint(
        tmp_path / "best.pt", LightAsdModel(), metrics={"val_f1": 0.5, "val_ap": 0.5}
    )
    result = export_checkpoint(checkpoint, tmp_path / "models", onnx=False)

    assert result.torchscript.is_file()
    assert result.metrics["val_f1"] == 0.5
    loaded = torch.jit.load(str(result.torchscript), map_location="cpu")
    frames = 16 if not result.dynamic_time_axis else 8
    output = loaded(
        torch.zeros(1, frames * 4, 13), torch.zeros(1, frames, 1, 112, 112)
    )
    assert tuple(output.shape) == (1, frames)

    scorer = LightAsdScorer(result.torchscript, device="cpu")
    crops = [np.zeros((112, 112, 3), dtype=np.uint8) for _ in range(frames)]
    score = scorer.score_track_blocking(crops, np.zeros(frames * 640, dtype=np.float32))
    assert 0.0 <= score <= 1.0
