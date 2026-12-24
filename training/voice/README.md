# Voice fine-tune — 3D-Speaker ERes2Net (M7)

Documentation for the M7 voice recipe, including provenance and the Apache-2.0
obligations of the vendored source.

## What lives where

| Path | Purpose |
|---|---|
| `training/dossier_training/voice/dataset.py` | Episode discovery, confirmed-turn utterances (1–8 s), episode-held-out split, `manifest.csv`/`spk2utt`/vendor CSV, lazy ffmpeg cuts. |
| `training/dossier_training/voice/config.py` | Torch-free CLI options and generation of the vendored `eres2net_lm.yaml`. |
| `training/dossier_training/voice/train.py` | Torch-side dataset preparation, vendor trainer subprocess, best checkpoint, calibration embeddings. |
| `training/dossier_training/voice/export.py` | Fixed-shape 192-d ONNX export with metadata for `app.embed.voice.Eres2NetOnnxEmbedder`. |
| `training/dossier_training/voice/ecapa.py` | Pinned SpeechBrain `spkrec-ecapa-voxceleb` (Apache-2.0) ECAPA-TDNN → fixed-shape 192-d `ecapa.onnx` export with metadata and eager-vs-ONNX parity for `app.embed.voice.EcapaOnnxEmbedder`; `--ecapa-fetch` downloads the sha256-pinned upstream checkpoints. |
| `training/dossier_training/voice/calibrate.py` | Leave-one-episode-out threshold sweep, identification metrics, `thresholds.toml` writer. |
| `training/dossier_training/voice/vendor/3d_speaker/` | Apache-2.0 3D-Speaker source, two configs and license. |

`training/dossier_training/run.py` exposes `train-voice`, `export-voice`,
`export-ecapa` and `calibrate`. The train worker exposes the same pipeline as
the arq `train_voice` task (`export-ecapa` is CLI-only). Nothing under `app/`
imports `dossier_training`.

## What fine-tuning needs

- The **show dataset**: exported `labels/turns.rttm` (confirmed person ids) and
  `labels/people.json` for enough episodes, with at least two confirmed people.
- The **train image / GPU**: the upstream trainer hard-codes CUDA and NCCL.
  `docker compose -f compose.yaml --profile train up train` (runtime targets; add
  `-f compose.override.yaml` for the local-dev target) is the supported path.
- `torch`, `torchaudio`, `scipy` and `scikit-learn` (provided by the train
  image; deliberately not pinned in `training/pyproject.toml`).
- No network downloads: the source is vendored and augmentation is disabled by
  default (`--aug-prob 0`), so no MUSAN/RIR corpus is required.

The base test environment has no torch/GPU/data. Tests therefore cover the pure
dataset/split/manifest, calibration, config generation and CLI surfaces; the
torch-dependent export test skips with a clear reason.

## Pipeline

1. `prepare_dataset` reads each `episode.toml`, `labels/turns.rttm` and
   `labels/people.json`, merges adjacent same-person turns up to 8 s, drops
   unknown/short turns, splits by episode, and writes:
   - `manifest.csv` — `wav,spk_id`
   - `spk2utt`
   - `train.csv` / `val.csv` — the vendor's `ID,path,spk` format
   - 16 kHz mono WAV cuts under `episodes/<episode-key>/`
2. `train.py` generates `config.yaml` from the vendored large-margin recipe and
   runs `speakerlab/bin/train.py`.
3. The highest-epoch vendor checkpoint is copied to `runs/voice/<run>/best.ckpt`
   and the fine-tuned embedder produces one averaged unit vector per
   `(episode, person)`.
4. `calibrate.py` builds person centroids from the **other** episodes only,
   sweeps `match_floor` × `match_margin`, and selects the pair with maximum F1
   subject to precision ≥ 0.8 (deterministic tie-break: precision, floor,
   margin).
5. `export.py` writes `voice.onnx` (feature input `(batch, 300, 80)`, 192-d
   normalised output) with metadata. The worker stores `model.path`, the
   leave-one-episode-out identification metrics, and the measured thresholds.

## App compatibility

3D-Speaker's ONNX export consumes 80-dim log-mel features, not raw waveforms;
sherpa-onnx's `SpeakerEmbeddingExtractor` drives its own front end and was not
proven to load this custom graph. Dossier therefore registers
`eres2net-onnx` in `app/embed/voice.py`: it computes the Kaldi-compatible fbank
front end in numpy, reads the graph metadata (`sample_rate`, `fbank_dim`,
`mean_norm`, `input_frames`, `output_dim`), runs onnxruntime lazily and
unit-normalises the result. The published Pensieve model keeps using the
`eres2net` sherpa backend, so Pensieve compatibility is not silently broken.
The exported graph is also kept as a checkpoint (`best.ckpt`) and its metadata
is written to `voice.meta.json` for future sherpa-compatible conversion.

**Caveat:** the ONNX export itself is only exercised when torch, onnx and
onnxruntime are installed (train image/dev extra). The base API image imports
`app.embed.voice` without any of them.

## Thresholds

`calibrate --clusters clusters.json --out <dir>` writes `thresholds.toml` in
the plan §11 layout: measured `[show] match_floor/match_margin` plus configured
`[edit.framing]` and `[edit.framing.asd]`. `calibration.json` carries overall
and per-fold precision/recall/F1/unknown rate, the M5 identification report and
the worst cluster/person confusion.

## Apache-2.0

The vendored tree is unmodified source from
`alibaba-damo-academy/3D-Speaker` at commit
`065629c313eaf1a01c65c640c46d77e61e9607b4`. Its `LICENSE` is included at
`training/dossier_training/voice/vendor/3d_speaker/LICENSE` and the provenance,
scope and obligations are recorded in `NOTICE.md` next to it. Dossier does not
endorse or claim endorsement by Alibaba DAMO Academy. Distributions containing
this tree must retain the license and notice.
