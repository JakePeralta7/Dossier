# Dossier training (separate environment)

Long-form training documentation moved here from `training/README.md`; the
package-local pointer is [training/README.md](../training/README.md). See
also [training/AGENTS.md](../training/AGENTS.md) for agent commands.

`training/` is never imported by `app/`. The evaluation core needs only
`numpy`; the train worker adds `arq` and `psycopg`. The ASD recipe adds
`opencv-python-headless`; the voice recipe adds `pyyaml`; the train image
supplies `torch`/`torchaudio`.

## Evaluation CLI (M5a)

```bash
PYTHONPATH=training python -m dossier_training.run eval \
  --reference turns.rttm \
  [--hypothesis hypothesis.rttm] \
  [--mapping clusters.json] \
  [--asd asd.json] \
  [--out report.json] \
  [--frame-s 0.01] [--collar-s 0.25] [--keep-overlap] [--print]
```

* `--reference` is an RTTM using the M4 export shape
  (`SPEAKER file 1 start dur <NA> <NA> person_id <NA> <NA>`).
* `--hypothesis` is an RTTM whose field 8 is a diarizer cluster name. Omitting
  it evaluates the reference against itself (DER 0, ID F1 1).
* `--mapping` is a JSON object `{"cluster": "person_id" | null}`. `null` and
  omitted clusters are unknown predictions. Without a mapping, DER derives a
  deterministic greedy cluster-to-person assignment and identification treats
  cluster names as person ids.
* `--asd` accepts `{"frames": [{"t": 0.0, "ref": 1, "score": 0.9}, ...]}` or
  parallel `t`/`ref`/`score` arrays.
* `--out` writes deterministic JSON; `--print` also writes it to stdout. With
  neither flag the JSON goes to stdout. The `summary` field carries the short
  human text.
* Exit code 0 means a report was produced; 2 means malformed input (bad RTTM,
  JSON, or a non-positive frame size).

The JSON report has `der`, `identification`, `asd`, `worst_failure`, and
`summary`. It contains no clock timestamps. `der` reports miss, false-alarm,
and confusion seconds plus the worst cluster/person confusion pair;
`identification` reports per-person and micro/macro precision, recall, F1,
unknown rate, and separate missed/wrong-name seconds; `asd` reports F1 at the
best threshold, average precision (`map`), and the full threshold sweep.

Exact definitions (frame grid, collar, overlap, AP ranking, and the
micro/macro conventions) are in the module docstrings under
`training/dossier_training/eval/`.

## Train worker (M5b)

The `train` profile runs `python -m dossier_training.worker` (arq,
`queue_name="train"`). The API enqueues `eval_run` there after creating the
`model` and `job` rows. The worker is torch-free for eval:

* reads the reference from `<episode>/labels/turns.rttm` (M4 export);
* reads the hypothesis from `speaker_turn` + `person_match` (unconfirmed rows
  included, a NULL person is unknown);
* resolves the episode directory from `source.path` and `episode.toml`, or an
  explicit `params.dataset_dir`;
* writes the eval report verbatim to `model.metrics` and finishes the job.

Environment: `DOSSIER_DATABASE_URL` (the SQLAlchemy suffix is stripped for
psycopg), `DOSSIER_VALKEY_URL`, `DOSSIER_DATASETS_DIR`. Compose starts the
runtime train service with `docker compose -f compose.yaml --profile train up train`;
for the writable local-dev target add `-f compose.override.yaml`.

Missing labels, an unknown model or an unreadable report fail the job with the
exception text instead of leaving it running.

## ASD fine-tune and export (M6)

The `train` worker also serves `train_asd`. It fine-tunes the vendored MIT
Light-ASD network on confirmed Dossier labels, exports a TorchScript artifact
to `DOSSIER_MODELS_DIR` (default `/data/models`), and writes `model.path` plus
`model.metrics` (train loss, validation F1/mAP, held-out episodes, artifact
paths, dynamic-axis flag).

```bash
# CLI (train image or anywhere with torch + OpenCV)
PYTHONPATH=training python -m dossier_training.run train-asd \
  --datasets /data/datasets --holdout-episode shows/s/ep12 --epochs 10
PYTHONPATH=training python -m dossier_training.run export-asd \
  --checkpoint /data/runs/asd/<run>/best.pt --models-dir /data/models --register
```

Dataset, label, split, and export-contract details are in
`dossier_training/asd/README.md`. Frames from one episode never cross the
train/validation split. Both commands print a clear message and exit non-zero
when torch/OpenCV is absent; their `--help` works in the base environment.

Worker params for `train_asd`: `holdout_episode` (string or list),
`holdout_fraction`, `epochs`, `batch_size`, `lr`, `device`, `run_name`,
`weights`, `window_frames`, `stride`,
`min_frames`, `num_workers`, `seed`, `limit_windows`, `filename`, `onnx`.
(The local `datasets_dir`/`runs_dir`/`models_dir` params were removed: the
bucket is authoritative and runs/models stage in local scratch.)
The run's `episode_id` is ignored: ASD training is dataset-wide and the held-out
episode is selected by `holdout_episode`.

## Voice fine-tune and calibration (M7)

The `train` worker also serves `train_voice`. It builds 1–8 s confirmed
utterances from `labels/` (split by episode), fine-tunes the vendored
Apache-2.0 3D-Speaker ERes2Net, exports a fixed-shape 192-d `voice.onnx`, runs
leave-one-episode-out threshold calibration, then writes `model.path` and
`model.metrics` (identification P/R/F1/unknown, measured `match_floor` /
`match_margin`, calibration paths, worst failure).

```bash
# CLI (train image: GPU + torch/torchaudio)
PYTHONPATH=training python -m dossier_training.run train-voice \
  --voice-datasets /data/datasets --voice-holdout-episode shows/s/ep12
PYTHONPATH=training python -m dossier_training.run export-voice \
  --export-voice-checkpoint /data/runs/voice/<run>/best.ckpt --export-voice-register
# Torch-free calibration from cluster embeddings
PYTHONPATH=training python -m dossier_training.run calibrate \
  --clusters clusters.json --calibrate-out exports/show
```

`calibrate` is pure numpy and deterministic; `train-voice`/`export-voice
--help` work without torch. The app loads the artifact through the
`eres2net-onnx` backend (`app/embed/voice.py`), which computes the
Kaldi-compatible 80-dim fbank front end; the published downstream consumer model keeps
using sherpa's `eres2net` backend. Dataset, provenance, Apache-2.0 obligations
and the GPU/data caveat are documented in `training/voice/README.md`.

Worker params for `train_voice`: `holdout_episode`, `holdout_fraction`,
`epochs`, `batch_size`, `lr`, `fbank_dim`, `embedding_size`, `m_channels`,
`device`, `run_name`, `weights`, `seed`, `num_workers`, `wav_len_s`,
`aug_prob`, `filename`, `windows`, `precision_floor`, `limit_utterances`.

## Tests

The eval tests are under `tests/test_eval.py`. `tests/conftest.py` adds
`training/` to `sys.path`; the package is not installed into the app
environment.
