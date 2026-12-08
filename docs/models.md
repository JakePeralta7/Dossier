# Detection and embedding models

Dossier does not commit model weights. The worker image installs the inference
libraries (`opencv-python-headless`, `sherpa-onnx`, CPU `onnxruntime`) through
the `worker` optional-dependency group; the API image installs neither. Model
files live under `DOSSIER_MODELS_DIR` (default `/data/models`, the `models`
volume in Compose).

## Public artifacts

| Backend | Setting | Default file | Source |
|---|---|---|---|
| Face detection (YuNet) | `DOSSIER_FACE_MODEL_PATH` | `face_detection_yunet_2023mar.onnx` | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) |
| Diarization segmentation (pyannote 3.0) | `DOSSIER_DIARIZATION_SEGMENTATION_MODEL` | `sherpa-onnx-pyannote-segmentation-3-0/model.onnx` | [sherpa-onnx releases](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-segmentation-models) |
| Diarization/voice embeddings (ERes2Net, 192-d) | `DOSSIER_DIARIZATION_EMBEDDING_MODEL`, `DOSSIER_VOICE_MODEL_PATH` | `3dspeaker_speech_eres2net_sv_zh-cn_16k-common.onnx` | [sherpa-onnx releases](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) |
| Active speaker (Light-ASD) | `DOSSIER_ASD_MODEL_PATH` | `pretrain_ava_cvpr.pt` | M6 export (`training/asd/export.py`); an ONNX export is preferred |
| Face identity (ArcFace, optional) | `DOSSIER_FACE_EMBED_MODEL_PATH` | none | operator-supplied ONNX artifact |

```bash
# Download the three public artifacts; never run this in tests or CI.
uv run python tools/fetch_models.py
uv run python tools/fetch_models.py --check   # report what is missing
uv run python tools/fetch_models.py --force   # re-download
```

Individual paths can be overridden without moving `models_dir`. Defaults are
recomputed from `DOSSIER_MODELS_DIR` unless the corresponding environment
variable is set.

## Enabling the optional backends

V1 uses seats and manual mapping, not face identity. ArcFace is registered but
inert: constructing `ArcFaceEmbedder` without `DOSSIER_FACE_EMBED_MODEL_PATH`
raises "face identity is not enabled". InsightFace pretrained weights are
non-commercial; do not ship them in a commercial build or download them here.
The `light-asd` artifact is Dossier's own fine-tune (M6), not a download.

## Startup checks

`app.checks.run()` resolves `DOSSIER_FACE_BACKEND`, `DOSSIER_DIARIZER_BACKEND`,
`DOSSIER_ASD_BACKEND`, `DOSSIER_VOICE_BACKEND` and
`DOSSIER_FACE_EMBED_BACKEND` against the registries. A typo is a startup
failure (`UnknownRegistration`), while `app.checks --schema-only` never imports
a backend and still passes. `app.checks.expected_embedding_dimension()` and
`embedder_dimension_errors()` expose the ORM vector widths (192 voice, 512
face) for M3c to compare against `embedder.dimension` after construction.

Model files are checked when a backend is constructed, not at startup, so a
worker without the `models` volume can still boot and report the missing path.
Both `ffmpeg` (decode) and the worker extras are installed in
`docker/worker.Dockerfile`.

YuNet returns tall face boxes (width/height around 0.55–0.8 for the real
multicam recordings Dossier was built against), so the default
`DOSSIER_FACE_MIN_ASPECT` is `0.55`, not the plan's original `0.9`. The original
value rejected every face in the E10 smoke test. Raise it for stricter framing,
or lower it for unusually wide boxes.

## Licenses

Read each upstream model card before redistribution. YuNet and sherpa-onnx are
open source; the 3D-Speaker ERes2Net weights and the pyannote segmentation
weights carry their own terms. InsightFace/ArcFace weights are non-commercial.
Keep weights out of git and out of published images unless the license allows
it.
