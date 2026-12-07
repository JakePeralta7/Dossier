# ASD fine-tune and export (M6)

This package vendors the MIT-licensed [Light-ASD](https://github.com/Junhua-Liao/Light-ASD)
network, derives frame-level speaking labels from Dossier's confirmed
diarization, fine-tunes the pretrained AVA weights on a Dossier dataset, and
exports an artifact the app's `app.detect.asd.LightAsdScorer` loads.

The brief's shorthand paths (`training/asd/dataset.py`, `training/asd/train.py`,
`training/asd/export.py`) are the files in this directory; the package lives at
`training/dossier_training/asd/` so the `train` image can `pip install -e .` it.
Training code never imports `app/`; the app never imports this package.

## Provenance

`vendor/light_asd/` holds the upstream network (`model/`), the pretrained
weights (`weight/pretrain_ava_cvpr.pt`, formerly `pretrain_AVA_CVPR.model`),
the upstream README, and the MIT `LICENSE`/`NOTICE.md`. See
`vendor/light_asd/NOTICE.md` for what was copied and why.

## Label rule

A frame at time `t` is positive for person P when a **confirmed** turn of P in
`labels/turns.rttm` satisfies `start_s <= t < end_s`. Frame times are
`track.start_s + k / 25` for `k = 0 .. frame_count-1`; the interval is
half-open so adjacent turns do not double-label the boundary frame. Turns are
read from the M4 export shape (field 8 is the person id); unconfirmed rows never
reach the labels.

## Dataset

`dataset.py` reads an episode bundle:

```
<episode>/episode.toml        angles[key].path, optional audio[]
<episode>/labels/faces.json   confirmed tracks only (person_id + box + interval)
<episode>/labels/turns.rttm   confirmed person turns
<episode>/labels/people.json  roster metadata (parsed but not needed for labels)
```

For every face track it builds 25 fps, 112×112 grayscale crops with a 1.5×
margin from the track's angle (`source_key`), normalised exactly like the app's
`_prepare_crop`, and 13 MFCCs at 100 fps from the angle's audio decoded to
16 kHz mono with `ffmpeg`. The MFCC front end is a copy of
`app/detect/asd.py`'s numpy implementation (`mfcc.py`); keep the two in sync.

`holdout-episode`/`holdout-fraction` split by episode before any clip is
extracted, so no frame from one episode can land on both sides. The split is
deterministic (sorted episode keys); explicit holdouts win.

## Training

```bash
PYTHONPATH=training python -m dossier_training.run train-asd \
  --datasets /data/datasets --holdout-episode shows/s/ep12 \
  --epochs 10 --batch-size 2 --device cuda
```

The vendored `ASD_Model` is loaded with `strict=False` and a report; the
2-class `lossAV.FC` head is converted to a single logit
(`w[1]-w[0]`, `b[1]-b[0]`) so the loss is `BCEWithLogitsLoss` on one logit, and
the export is `sigmoid(logit)`. Best validation checkpoint (F1/mAP from
`dossier_training.eval.asd`) is written under `runs/asd/<run>/best.pt` with
`metrics.json`. No wandb or network access.

Requires `torch` and `opencv-python-headless`; the train image supplies torch,
the package supplies OpenCV. The CLI fails with a clear message when either is
missing, and tests skip.

## Export

```bash
PYTHONPATH=training python -m dossier_training.run export-asd \
  --checkpoint runs/asd/<run>/best.pt --models-dir /data/models --register
```

`export.py` wraps the model as `(audio [B,T,13], video [B,T,1,112,112]) ->
sigmoid(logits) [B,T]`, the exact shapes and argument order the app's
`_run_torch` passes. Video is expected already normalised by the caller, so the
wrapper deliberately bypasses the vendored `/255` normalisation. It scripts the
module with a dynamic time axis (tracing fallback recorded in the result),
writes `asd.pt`, and writes `asd.onnx` when `onnx` is installed. `--register`
inserts or updates the `model` row (`kind='asd'`, path, metrics) through
psycopg; the train worker always does this.

Acceptance (documented, not run locally without media/GPU): a fine-tuned model
must beat the pretrained baseline on a held-out episode, and the exported
artifact must load in `LightAsdScorer` (112×112, 25 fps, 13 MFCCs).
