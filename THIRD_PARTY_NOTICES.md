# Third-party notices

Dossier itself is MIT (see `LICENSE`). The optional speech-recognition stack
added for the `transcribe` task ships in the worker image through the `asr`
optional-dependency group. Its direct dependencies keep their upstream
licences:

| Package | Licence | Project |
|---|---|---|
| `faster-whisper` | MIT | <https://github.com/SYSTRAN/faster-whisper> |
| `CTranslate2` | MIT | <https://github.com/OpenNMT/CTranslate2> |
| `tokenizers` | Apache-2.0 | <https://github.com/huggingface/tokenizers> |
| `huggingface-hub` | Apache-2.0 | <https://github.com/huggingface/huggingface_hub> |

Transitive dependencies pulled in by the `asr` extra keep their own licences;
`uv.lock` is the exact record of what is installed. (`PyAV` also arrives
transitively through `faster-whisper`, but Dossier now depends on it
directly — see the base dependencies below.)

The object-store adapter (`app/storage/`) uses boto3 from the base
dependencies, so every app image carries it. PyAV (`av`, BSD 3-Clause,
<https://github.com/PyAV-Org/PyAV>) is likewise a base dependency because the
API process probes media on ingest and its image installs no extras; its
wheel bundles the FFmpeg libraries it is built against, which keep their own
upstream licences (the distribution `ffmpeg` kept in the FilmCraft and train
images, below, is a separate copy):

| Package | Licence | Project |
|---|---|---|
| `boto3` | Apache-2.0 | <https://github.com/boto/boto3> |
| `botocore` | Apache-2.0 | <https://github.com/boto/botocore> |
| `PyAV` (`av`) | BSD 3-Clause | <https://github.com/PyAV-Org/PyAV> |

Their transitive dependencies keep their own licences; `uv.lock` is the
exact record of what is installed.

Speech-recognition model weights are never committed or baked into an image;
they are fetched into the `models` volume with `tools/fetch_models.py`:

| Model | Licence |
|---|---|
| `deepdml/faster-whisper-large-v3-turbo-ct2` (default) | MIT |
| `ivrit-ai/whisper-large-v3-turbo-ct2` (Hebrew) | Apache-2.0 |
| `csukuangfj/sherpa-onnx-whisper-small` (sherpa fallback) | conversion of OpenAI Whisper weights (MIT) published by sherpa-onnx (Apache-2.0) |

The FilmCraft and train images also install `ffmpeg` from the distribution
(the FilmCraft CLI spawns it internally, and the training loaders shell out
to it); ffmpeg is a runtime dependency, not vendored code, and its build's
licence (LGPL or GPL depending on the enabled components) is unchanged by
Dossier. The API and worker images install no distribution ffmpeg: their
media decode/encode runs in-process through PyAV.

Model weights bundled in `app/model_assets/`:

| Model | Licence | Notes |
|---|---|---|
| `ecapa.onnx` (SpeechBrain ECAPA-TDNN export of `speechbrain/spkrec-ecapa-voxceleb` @ `0f99f2d0ebe89ac095bcc5903c4dd8f72b367286`) | Apache-2.0 | Weights licence per the upstream model card; SpeechBrain code is Apache-2.0. The exporter (`training/dossier_training/voice/ecapa.py`) converts the sha256-pinned upstream checkpoint using the vendored Apache-2.0 3D-Speaker ECAPA-TDNN implementation (see `training/dossier_training/voice/vendor/3d_speaker/NOTICE.md`). |
| `asd.onnx` and `asd.onnx.data` (pinned local export of the vendored Light-ASD checkpoint) | MIT (code/checkpoint); weights inferred MIT | The vendored Light-ASD `LICENSE` (`training/dossier_training/asd/vendor/light_asd/`) covers the checkpoint the export was made from; no separate weights licence was verified. See the licence audit in `docs/models.md`. |

Fetched face model weights with verified licences:

The following weights are fetched into the `models` volume/bucket by
`tools/fetch_models.py` (never committed or baked into an image). Licence
statuses below match the licence audit in `docs/models.md`:

| Model | Code/runtime licence | Weights licence | Status |
|---|---|---|---|
| YuNet face detection (OpenCV Zoo, 2023mar ONNX, `face_detection_yunet_2023mar.onnx`) | MIT | MIT | **Verified** - bundled default detector; see the licence audit in `docs/models.md`. |
| SFace face recognition (OpenCV Zoo, 2021dec ONNX, `face_recognition_sface_2021dec.onnx`) | Apache-2.0 | Apache-2.0 | **Verified** - bundled default face embedder; see the licence audit in `docs/models.md`. |

Fetched model weights with unverified licences:

The following weights are fetched into the `models` volume/bucket by
`tools/fetch_models.py` (never committed or baked into an image). Their
pretrained-weights licences have not been verified; see the licence audit in
`docs/models.md`:

| Model | Code/runtime licence | Weights licence | Status |
|---|---|---|---|
| pyannote segmentation 3.0 via sherpa-onnx (`sherpa-onnx-pyannote-segmentation-3-0/model.onnx`) | Apache-2.0 (sherpa-onnx) | Upstream pyannote terms, not checked | **Unverified** - verify before any redistribution. |
| ERes2Net speaker embeddings, 192-d (3D-Speaker via sherpa-onnx, `3dspeaker_speech_eres2net_sv_zh-cn_16k-common.onnx`) | Apache-2.0 | Not independently verified | **Unverified** - keep out of git/images until checked; verify before any redistribution. |
