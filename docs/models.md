# Detection and embedding models

Dossier does not commit fetched model weights (the pinned local exports
bundled under `app/model_assets/` are the documented exception — see
"Active speaker artifact" and "ECAPA-TDNN speaker backend" below). The
worker image installs the inference libraries
(`opencv-python-headless`, `sherpa-onnx`, CPU `onnxruntime`) through
the `worker` optional-dependency group, plus `faster-whisper` through the
`asr` group; the API image installs neither. Model files live under
`DOSSIER_MODELS_DIR` (default `/data/models` — under the `workcache` volume in Compose, where
the worker's download cache materializes the bucket's `models/` prefix at startup; the bucket
is the storage of record, the local tree is a cache).

## Public artifacts

| Backend | Setting | Default file | Source |
|---|---|---|---|
| Face detection (YuNet) | `DOSSIER_FACE_MODEL_PATH` | `face_detection_yunet_2023mar.onnx` | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) |
| Diarization segmentation (pyannote 3.0) | `DOSSIER_DIARIZATION_SEGMENTATION_MODEL` | `sherpa-onnx-pyannote-segmentation-3-0/model.onnx` | [sherpa-onnx releases](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-segmentation-models) |
| Diarization/voice embeddings (ERes2Net, 192-d) | `DOSSIER_DIARIZATION_EMBEDDING_MODEL`, `DOSSIER_VOICE_MODEL_PATH` | `3dspeaker_speech_eres2net_sv_zh-cn_16k-common.onnx` | [sherpa-onnx releases](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) |
| Voice embeddings (ECAPA-TDNN export, 192-d) | `DOSSIER_VOICE_BACKEND=ecapa-onnx`, `DOSSIER_VOICE_MODEL_PATH` | `ecapa.onnx` | Pinned local export of [speechbrain/spkrec-ecapa-voxceleb](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) (Apache-2.0; see below) |
| Active speaker (Light-ASD) | `DOSSIER_ASD_MODEL_PATH` | `asd.onnx` | Pinned local export of the vendored MIT Light-ASD checkpoint (see below); a release asset is the distribution path |
| Face identity (SFace, default) | `DOSSIER_FACE_EMBED_MODEL_PATH` | `face_recognition_sface_2021dec.onnx` | [OpenCV Zoo SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) (Apache-2.0) |
| Face identity (ArcFace, optional) | `DOSSIER_FACE_EMBED_MODEL_PATH` | none | operator-supplied ONNX artifact (non-commercial weights) |

```bash
# Download the public artifacts; never run this in tests or CI.
uv run python tools/fetch_models.py
uv run python tools/fetch_models.py --check   # report what is missing
uv run python tools/fetch_models.py --force   # re-download
```

`asd.onnx` has no download URL, so the fetch loop skips it with a note.
`--check` still lists it, verifies its pinned bytes when present, and prints
the export command when it is absent. With `--upload-to-s3` every present,
verified artifact (including a locally exported `asd.onnx`) is PUT to its
bucket key under the `models/` prefix; workers then materialize the
configured set at startup — that materialization is startup-only, so upload
new models and restart the workers (see "Startup checks" below).

Individual paths can be overridden without moving `models_dir`. Defaults are
recomputed from `DOSSIER_MODELS_DIR` unless the corresponding environment
variable is set.

## Active speaker artifact

The Light-ASD ONNX graph is exported from the vendored MIT checkpoint
(`training/dossier_training/asd/vendor/light_asd/weight/pretrain_ava_cvpr.pt`)
with `python -m dossier_training.run export-asd --checkpoint <best.pt>
--models-dir <models_dir>`. The pinned artifact is **283,290 bytes**, sha256
`14b9882c0f0970ce69eec8610c2d01015284735883271d988b247e69e7f3d4d5`,
exported under torch `2.15.0+cpu`, onnx `1.23.2`, opset 18 (eager-vs-ONNX max
absolute score difference `6.09e-08`). `tools/fetch_models.py` treats it as a
local/manual artifact and verifies those bytes.

A release asset built once is the distribution path; the local export is the
fallback. Do not regenerate the file with a different torch/onnx toolchain and
expect the same bytes: the same checkpoint can export to a different size and
hash. The pinned export is the exception to the usual keep-weights-out-of-git
rule: `asd.onnx` and its `asd.onnx.data` sidecar are tracked in git under
`app/model_assets/` (see `THIRD_PARTY_NOTICES.md`) and copied/verified from
there into the bucket's `models/` prefix and the worker's download cache.
Treat that tracked pair as the pinned artifact — do not replace it with a
differently-exported file. Its weights licence remains **inferred** MIT
(see the licence audit below), not separately verified.

`DOSSIER_INCLUDE_ASD` (default `true`) makes `analyze_episode` run ASD without
any API parameter; pass `include_asd=false` to the queue task to override it for
one run. `DOSSIER_ASD_DEVICE` (default `cpu`) is handed to the scorer: `cpu`
always works, and a CUDA device string enables the CUDA provider when the
worker's onnxruntime build has one.

## ECAPA-TDNN speaker backend (`ecapa-onnx`)

`ecapa.onnx` is a pinned local export of SpeechBrain's
`speechbrain/spkrec-ecapa-voxceleb` checkpoint (Apache-2.0 code and weights;
only the upstream `speechbrain` org artifact is used). Select it with
`DOSSIER_VOICE_BACKEND=ecapa-onnx` and
`DOSSIER_VOICE_MODEL_PATH=<models_dir>/ecapa.onnx`; the default downstream consumer
`eres2net` backend is unchanged. The backend (`app/embed/voice.py`) selects
its front end from the graph's `frontend` metadata: ECAPA graphs declare
`frontend=speechbrain-fbank` and compute SpeechBrain's own fbank
(`app/embed/sb_fbank.py` — the front end from the artifact's
`hyperparams.yaml`, whose only override is `n_mels: 80`: 25 ms Hamming
window, 10 ms hop, `n_fft=400`, power spectrum, triangular mel filters,
`10*log10` dB with a `1e-10` floor and per-utterance `max-80` clamp, then
sentence mean normalisation), while `eres2net-onnx` keeps the Kaldi fbank
(`app/embed/fbank.py`). The two feature definitions differ (windows,
pre-emphasis, filterbanks, floors, log base) and cannot be reconciled by a
constant scale, so ECAPA is never fed Kaldi features. The backend honours
the remaining graph metadata (`sample_rate`, `fbank_dim`, `mean_norm`,
`input_frames`, `output_dim`) and unit-normalises the output. Because
`voiceprint.embedding` is `vector(192)`, the backend hard-rejects any graph
that does not emit 192 dimensions — no padding or truncation of embeddings.
The genuine upstream graph was measured at 192 (`lin_neurons: 192` in its
`hyperparams.yaml`, plus the exported graph's output shape).

Front-end equivalence was measured against genuine SpeechBrain 1.1.2
extraction and embedding (classes instantiated with the artifact's
hyperparams values, pinned checkpoints): feature max abs diff ≤ `1.54e-3`
dB across real and synthetic waveforms; embedding cosine `1.00000000`
against SpeechBrain on identically-prepared features, and on a real-speech
waveform of exactly 300 frames (no padding/truncation) against natural
SpeechBrain pooling. Inputs shorter/longer than 300 frames are zero-padded
or truncated to the fixed graph input, which moves embeddings relative to
natural-length SpeechBrain pooling (measured cosine 0.844 for a 1.0 s crop,
0.995 for a 3.3 s crop); that fixed-frame behaviour is the same design as
the `eres2net-onnx` export and is the only remaining divergence from the
upstream pipeline. The feature-level parity is encoded as a
SpeechBrain-gated test in `tests/test_ecapa.py`.

Note the interaction with the default voice windows: a 4.0 s window
(`DOSSIER_VOICE_WINDOW_S`) yields 401 SpeechBrain frames (centred STFT,
10 ms hop), but the pinned graph's fixed input is 300 frames (~3 s), so
when `ecapa-onnx` is selected `fit_frames` truncates each window to its
first 300 frames before inference (per-utterance mean normalisation is
computed over the full window first). The trailing ~1 s of each 4 s
window therefore does not reach the network; reducing
`DOSSIER_VOICE_WINDOW_S` to ~3 s avoids the truncation.

Production path:

```bash
uv run python -m dossier_training.run export-ecapa --ecapa-fetch \
    --ecapa-models-dir <models_dir>
```

`--ecapa-fetch` downloads the two checkpoints at the pinned upstream commit
`0f99f2d0ebe89ac095bcc5903c4dd8f72b367286` and verifies them before use
(`embedding_model.ckpt`, 83,316,686 bytes, sha256
`0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2`;
`mean_var_norm_emb.ckpt`, 1,921 bytes, sha256
`cd70225b05b37be64fc5a95e24395d804231d43f74b2e1e5a513db7b69b34c33`).
The exporter (`training/dossier_training/voice/ecapa.py`, never imported by
`app/`) loads them into the vendored Apache-2.0 ECAPA-TDNN, folds in the
upstream global-mean embedding normalisation, and export-checks
eager-vs-ONNX parity on a fixed seeded input (max absolute embedding
difference at most `1e-4`; the pinned export measured `2.98e-07`).

The pinned artifact is **83,631,339 bytes**, sha256
`5e53ed4fe12e4beb9e8d596ea1a16dde96a53070c03b6d9f1d1b13478b8599b4`, exported
under torch `2.15.0+cpu`, onnx `1.23.2`, opset 17 (TorchScript exporter,
`dynamo=False`). It has no `.onnx.data` sidecar (the weights are inline);
the catalog/upload path carries a sidecar when one is present regardless.
`tools/fetch_models.py` treats it as a local/manual artifact like
Light-ASD: the bundled copy under `app/model_assets/` is copied and verified
by size+sha256, and the manual hint prints the export command. Do not
regenerate it with a different torch/onnx toolchain and expect the same
bytes.

ReDimNet/CAM++/ERes2Net2 candidates are not included (licence audits
pending).

## Face identity backends

SFace is the bundled default (`DOSSIER_FACE_EMBED_BACKEND=sface`). It emits
**128-d** vectors which are L2-normalised and **zero-padded to 512** before
storage, so `face_track.embedding`/`faceprint.embedding` stay `vector(512)` and
cosine kNN is unchanged (padding preserves the dot product). A variant that
returns 512 floats is accepted and normalised as-is; any other width fails
loudly.

ArcFace is still registered but inert unless an operator supplies weights:
constructing `ArcFaceEmbedder` without `DOSSIER_FACE_EMBED_MODEL_PATH` raises
"face identity is not enabled". InsightFace pretrained weights are
non-commercial; do not ship them in a commercial build or download them here.
SFace is Apache-2.0 and `tools/fetch_models.py` downloads it. The `light-asd`
artifact is a pinned local export of the vendored MIT checkpoint, not a
download; see [Active speaker artifact](#active-speaker-artifact).

`TrackService.analyze()` runs face identity automatically after detection when
a backend is configured and its artifact exists. A failure there is recorded as
`face_embed_error` in the result and logged as a warning; it never aborts the
rest of the analysis. Explicit `embed_faces` runs stay fail-fast.

Each embedded track records its provenance on `face_track`: `embedding_model`
is the configured `DOSSIER_FACE_EMBED_BACKEND` and `embedding_dim` is that
backend's raw output width before storage padding (128 for SFace, 512 for
ArcFace). The advisory identity suggester (`IdentityService`) skips tracks
whose stored model differs from the configured backend — their vectors are
not comparable to faceprints enrolled under the configured backend. Tracks
embedded before provenance was recorded carry NULL in both columns; those
legacy embeddings came from the historical default (SFace), so they are
accepted only while `DOSSIER_FACE_EMBED_BACKEND=sface` remains configured.
When `embedding_dim` is set it must also match the configured backend's
raw width (128 for SFace, 512 for ArcFace), so a same-name artifact swap
cannot mix semantics under one label. The same provenance gate guards
faceprint enrolment: `MatchService` never stores a faceprint from a track
whose model/dimension does not match the configured backend (the
confirmation itself still stands). Switching backends therefore requires
re-embedding legacy tracks; there is no migration backfill.

## Voice activity detection and speaker turns

`app.media.vad.speech_intervals()` is the single VAD entry point used by
`TrackService.diarize()` for the per-microphone path. It selects a backend from
`DOSSIER_VAD_BACKEND`:

| Setting | Default | Meaning |
|---|---|---|
| `DOSSIER_VAD_BACKEND` | `silero` | `silero` or `energy`; an unknown name fails startup validation |
| `DOSSIER_VAD_MODEL_PATH` | none | Silero VAD ONNX model; without it the energy VAD is used |
| `DOSSIER_VAD_ENERGY_MARGIN_DB` | `6.0` | Margin above the adaptive noise floor |
| `DOSSIER_VAD_ENERGY_FIXED_DB` | none | Legacy fixed threshold in dBFS; when set it wins over the adaptive floor |

`silero` uses the model only when a path is configured, `sherpa-onnx` is
importable and the model loads. Otherwise the reason is logged once at warning
level and the energy VAD runs, so a worker without the model still produces
turns. Silero runs at 16 kHz only (the rate `decode_audio` already produces); a
different rate raises a clear `ValueError` instead of being silently resampled.
`energy` never touches Silero.

The energy VAD windows the signal at 30 ms and gates each window on RMS. With
`DOSSIER_VAD_ENERGY_FIXED_DB` unset, the gate is the 10th percentile of window
energy (dBFS) plus `DOSSIER_VAD_ENERGY_MARGIN_DB`, clamped by the absolute
floor and capped 3 dB below the loudest window, so a recording that is entirely
speech still yields turns. Setting the fixed value restores the original
single-threshold behaviour exactly. Windowing, run merging, minimum speech
duration and minimum gap are unchanged.

Per-mic turns keep their `mic:<key>` cluster identity and `confidence=1.0`.
After all mics are VADed, every pair of turns from different clusters is
compared: when they share more than `OVERLAP_MIN_S = 0.05` seconds both turns
get `overlap=true` and both are kept (overlap is a signal, never a dedupe or
exclusivity rule). The single-source path instead asks the diarizer, passing
`speakers=<mic count>` when one mic exists, and stores the diarizer's
`overlap` (default `false`). `speaker_turn.overlap` is nullable: NULL means the
producer did not report it (legacy rows or human edits), not "no overlap".

## Speech recognition

The `transcribe` task (gpu queue when `DOSSIER_ASR_DEVICE` requests CUDA
on faster-whisper, else cpu queue) turns an episode's program audio into
`analysis/transcript.json` and `analysis/captions.srt`; the `filmcraft_build`
finish pass imports that SRT when it exists. `faster-whisper` is the default
backend and loads a CTranslate2 snapshot from disk with `local_files_only=True`,
so a run makes no model-hub call. `sherpa` reuses the worker's sherpa-onnx
whisper recognizer; it is built for one language and therefore cannot detect
one (`DOSSIER_ASR_LANGUAGE` or a Hebrew show is required).

| Model | Directory | Licence |
|---|---|---|
| [deepdml/faster-whisper-large-v3-turbo-ct2](https://huggingface.co/deepdml/faster-whisper-large-v3-turbo-ct2) (default, multilingual incl. Hebrew) | `faster-whisper-large-v3-turbo-ct2` | MIT |
| [ivrit-ai/whisper-large-v3-turbo-ct2](https://huggingface.co/ivrit-ai/whisper-large-v3-turbo-ct2) (Hebrew show language) | `faster-whisper-large-v3-turbo-ct2-he` | Apache-2.0 |

Each snapshot is five files (`model.bin`, `config.json`,
`preprocessor_config.json`, `tokenizer.json`, `vocabulary.json`) fetched from
`https://huggingface.co/<repo>/resolve/<pinned revision>/<file>` and verified
by size and sha256 by `tools/fetch_models.py`. The two
`tokenizer.json`/`vocabulary.json` pairs are byte-identical across the
snapshots. The sherpa fallback is
`csukuangfj/sherpa-onnx-whisper-small`'s int8 encoder/decoder plus tokens,
pinned by size and sha256 at a pinned revision.

| Setting | Default | Meaning |
|---|---|---|
| `DOSSIER_ASR_BACKEND` | `faster-whisper` | `faster-whisper` or `sherpa` (validated at startup) |
| `DOSSIER_ASR_MODEL_PATH` | `<models>/faster-whisper-large-v3-turbo-ct2` | Default snapshot |
| `DOSSIER_ASR_HEBREW_MODEL_PATH` | `<models>/faster-whisper-large-v3-turbo-ct2-he` | Snapshot for a Hebrew show |
| `DOSSIER_ASR_LANGUAGE` | unset (auto) | Whisper language code; a Hebrew show always uses `he` |
| `DOSSIER_ASR_DEVICE` | `cpu` | `cpu` (int8) or a CUDA device (float16) |
| `DOSSIER_ASR_MAX_CHARS_PER_CUE` | `42` | Per-cue character cap of the generated SRT |
| `DOSSIER_ASR_CPS` | `15` | Minimum caption reading speed (characters per second) |
| `DOSSIER_ASR_SHERPA_ENCODER` / `_DECODER` / `_TOKENS` | `sherpa-onnx-whisper-small/small-{encoder,decoder}.int8.onnx`, `small-tokens.txt` | Sherpa fallback triple |

Speaker labels on transcript segments come from the diarization turns by time
overlap (a turn must cover at least half of the segment); they are the turn's
cluster name, never a person identity, and no biometric data is written.

## Active speaker scoring and turn fusion

`TrackService.detect_asd()` scores every `angle` source (sorted by `key`). It
builds one `LightAsdScorer` per call and one crop provider per angle; the
provider probes the source frame rate once and resamples decoded frames onto
the 25 fps grid (a 30 fps source drops frames, a 15 fps source repeats them).
Each angle's audio is decoded once and reused for all of that angle's tracks.
For each face track it calls `ActiveSpeakerDetector.frame_scores(track, audio,
samples=...)`, which returns one score per 25 fps crop; frame `i` belongs to
`track.start_s + i / 25`. `analysis/asd.json` stores:

```json
{
  "source_id": "<first angle>",
  "fps": 25,
  "tracks": [{"source_id": "...", "track_id": "...", "frame_scores": [0.1, 0.2]}],
  "scores": [{"track_id": "...", "score": 0.15}]
}
```

`source_id` is the first angle for backwards compatibility, and `scores` keeps
the per-track mean the review/quality code already reads (0.0 with a warning
when a track has no frames). Empty runs write `{"scores": [], "tracks": []}`
plus `source_id` when an angle exists.

`analyze_episode` runs ASD by default (`DOSSIER_INCLUDE_ASD=true`) when the
episode has angles and turns. A failure is caught at the analysis boundary:
the result carries `asd_error` (`"Type: message"`) beside the other counts, a
warning is logged, and `analysis/asd.json` is rewritten with an error marker:

```json
{"error": {"type": "RuntimeError", "message": "..."}, "scores": [], "tracks": []}
```

The same cleanup clears every turn's `asd_score`/`face_track_id` in one
transaction, so an old score is never shown as current. A cleanup failure is
logged and never replaces the original `asd_error`. A disabled ASD run does not
clear anything. Explicit `detect_asd` and `backfill_asd_tracks` stay fail-fast,
and the backfill rejects an error-marked payload with a domain error.

After writing the file, the same pass sets `speaker_turn.asd_score` in one
transaction. The program angle is the angle with `role="program"`, else the
first angle by `key`; another angle's scores are never used. A turn considers
only program-angle tracks whose interval overlaps it
(`max(starts) < min(ends)`), and takes the maximum frame score whose timestamp
falls inside `[turn.start_s, turn.end_s]` (endpoints within `1e-6`). The value
is clamped to `[0, 1]`, and is NULL when no track overlaps or no frame falls
inside. `speaker_turn.asd_score` is nullable; the `asd_floor`/`asd_ratio`/
`asd_hold_s`/`asd_min_run_s` hysteresis settings are not used by this pass.

## Startup checks

`app.checks.run()` resolves `DOSSIER_FACE_BACKEND`, `DOSSIER_DIARIZER_BACKEND`,
`DOSSIER_ASD_BACKEND`, `DOSSIER_VOICE_BACKEND` and
`DOSSIER_FACE_EMBED_BACKEND` against the registries. A typo is a startup
failure (`UnknownRegistration`), while `app.checks --schema-only` never imports
a backend and still passes. `app.checks.expected_embedding_dimension()` and
`embedder_dimension_errors()` expose the ORM vector widths (192 voice, 512
face) for M3c to compare against `embedder.dimension` after construction.

At worker startup (once a bucket is configured) the worker materializes the
configured model files and snapshot trees into `models_dir` from the bucket
(`app/storage/models.py`); a missing or unreadable bucket copy **fails worker
startup** rather than deferring to the first job — every worker process does
this, including the `edit` worker, so keep the bucket's model set complete
for every worker sharing the settings. Pre-setup (no bucket configured yet)
materialization is skipped so the worker does not crash-loop while the wizard
is pending; restart the worker after setup completes so models materialize.
Backend construction still checks the resolved local paths.
The worker extras are installed in `docker/worker.Dockerfile`; media
decode runs in-process through PyAV, so that image installs no distribution
`ffmpeg`.

YuNet returns tall face boxes (width/height around 0.55–0.8 for the real
multicam recordings Dossier was built against), so the default
`DOSSIER_FACE_MIN_ASPECT` is `0.55`, not the plan's original `0.9`. The original
value rejected every face in the E10 smoke test. Raise it for stricter framing,
or lower it for unusually wide boxes.

## Face alignment, sampling and Faceprints

`app.media.crops.align_face()` performs ArcFace's five-point similarity warp
(OpenCV `estimateAffinePartial2D` with `LMEDS`, then `warpAffine` with linear
interpolation and replicated borders) onto the canonical 112x112 template:

```
(38.2946, 51.6963)  right eye
(73.5318, 51.5014)  left eye
(56.0252, 71.7366)  nose
(41.5493, 92.3655)  right mouth corner
(70.7299, 92.2041)  left mouth corner
```

YuNet reports those five points; `FaceDetection.landmarks` carries them in pixel
coordinates and `crop_at(..., landmarks=...)` aligns when exactly five finite
points are supplied. Without usable landmarks it falls back to resizing a
1.5x-expanded box around `(cx, cy)`. OpenCV's SFace uses the same five-point
template, so alignment is shared by both identity backends.

Preprocessing is backend-specific (both consume the aligned BGR crop, in CHW
layout):

- **ArcFace:** RGB, `(value - 127.5) / 127.5` (range -1..1).
- **SFace:** RGB, raw `0..255` values with no mean subtraction or scaling. This
  was verified against `cv2.FaceRecognizerSF.feature()` on synthetic and natural
  112x112 crops: the cosine similarity is 1.0 for this normalization and clearly
  lower for the ArcFace-style one, so the two must not be shared.

`TrackService.embed_faces()` samples up to `DOSSIER_FACE_EMBED_SAMPLES`
timestamps per track (default 10; `np.linspace(start_s, end_s, samples)`,
clamped to >= 0; a zero-length track yields one timestamp). On each frame it
re-detects faces, keeps the detection with the highest IoU against the track
box (ties by score), and rejects the sample when:

- its score is below `DOSSIER_FACE_SCORE_FLOOR` (default 0.8), or
- the grayscale Laplacian variance of the aligned crop is below
  `DOSSIER_FACE_BLUR_MIN_VARIANCE` (default 30, i.e. motion blur).

Each accepted sample carries a composite quality in [0, 1]: detector score x
blur factor `min(1, laplacian / DOSSIER_FACE_BLUR_MIN_VARIANCE)` (1 when that
floor is 0) x size factor (the detection's short side in px relative to the
112 px aligned crop, capped at 1). Accepted vectors (already 512-d: ArcFace
native, SFace zero-padded from 128) are pooled with the same robust trimmed
quality-weighted mean as voice windows — unit-normalise, trim the
`floor(n / 4)` samples furthest (lowest cosine) from the median vector when
at least four samples survive, average the rest weighted by quality, and
re-normalise — into `face_track.embedding`, recording
`embedding_model`/`embedding_dim` provenance (see above) in the same write.
A track with no accepted sample keeps its stored embedding untouched. The
track quality is the maximum detection score of its cluster.

On a confirmed match that references a face track with an embedding,
`MatchService.upsert()` keeps one Faceprint per `(person, model, episode)`.
A stored row with cosine similarity >= 0.90 (`FACE_PRINT_DEDUPE_COSINE`) is the
same face: it is replaced only when the new quality is strictly higher.
Otherwise a new sample is inserted. Faceprints are internal biometric data and
never appear in label or downstream consumer exports.

## Face track clustering

`TrackService.detect_faces()` turns each angle's detections into tracks in two
stages (`app/services/tracks.py`).

**Tracklets.** Detections are visited in timestamp order and, within a frame,
left to right by centre then by descending score. A detection joins an open
tracklet only when the tracklet's last detection is from an earlier frame, the
gap is at most `TRACKLET_MAX_GAP_FACTOR = 2.0` sampling intervals, and the
association cost is at most `TRACKLET_MAX_COST = 0.6`. The cost over
frame-normalised boxes is
`TRACKLET_IOU_WEIGHT * (1 - IoU) + TRACKLET_CENTER_WEIGHT * min(1, centre_distance / TRACKLET_CENTER_SCALE)`
with weights `0.5`/`0.5` and `TRACKLET_CENTER_SCALE = 0.5`. The cheapest match
wins; ties prefer the earliest tracklet start, then creation order. Unmatched
detections open new tracklets, and each tracklet accepts at most one detection
per frame, so two faces visible together can never share a tracklet.

**Constrained agglomeration.** Each tracklet has an interval
`[min timestamp, max timestamp]` and a median `(cx, cy, w, h)` feature. Two
tracklets may merge only when they share no timestamp: overlap is
`a.start <= b.end and b.start <= a.end`, so a tracklet ending where another
starts is a cannot-link (both were detected at that timestamp). Tracklet
distance is the Euclidean distance over the four medians and cluster distance
is average linkage (the mean pairwise tracklet distance). The closest pair
merges repeatedly while it is below `AGGLOMERATION_MAX_DISTANCE = 0.20`; ties
prefer the earliest start then a stable tuple of member creation indexes.
Overlapping tracklets are a hard cannot-link even when they are close.

A cluster survives when it holds at least two detections, or one detection
when that is the only detection for the source; there is no fraction-of-frames
support rule. Track start/end are the first/last member timestamps, `cx/cy/w/h`
are medians over all members, quality is the maximum detection score clamped
to `[0, 1]`, and landmarks plus frame size come from the highest-score
detection (ties by earliest timestamp). Names remain `{source.key}:c{n}`,
numbered by ascending median `cx`. Every accepted cluster member is also
stored on `face_track.detections` in timestamp order as
`{ts, cx, cy, w, h, score, landmarks}` in the same normalised coordinates
(landmarks normalised per detection, NULL when unusable); rows detected
before this column existed keep NULL.

## Voice identity scoring: AS-norm cohorts and the quality gate

The advisory suggester (`IdentityService`) scores a voice cluster against
per-person centroids with raw cosine similarity by default. Two opt-in
calibrations refine that scoring for voice evidence only; both ship
default-off and leave the raw behaviour unchanged:

| Setting | Default | Meaning |
|---|---|---|
| `DOSSIER_VOICE_ASNORM` | `false` | AS-norm score adjustment against an impostor cohort |
| `DOSSIER_VOICE_QMF_K` | `0.0` (`>= 0`) | Quality penalty on the voice gate (see below) |

AS-norm applies only inside the identity suggester's voice ranking: face
evidence is never adjusted, and the downstream consumer handoff keeps raw cosine
scores and gates. Cohort math stays in-process; biometric vectors are
never logged or exported (only the resulting scores leave the service).

**Cohort construction.** For each candidate person, the cohort is the
stored **sample** vectors of every *other* person on the show: the
unit-normalised `Voiceprint` rows returned by
`VoiceprintRepository.list_for_show` for the configured voice backend
(the same rows the centroids are averaged from). The candidate's own
samples are excluded, and the query cluster vector is never in the cohort
(it comes from `analysis/voiceprints.json`, a separate artifact; the
per-window vectors stored there are *query* windows, not enrollment
samples, so they are not used as impostors and no cohort entries are
fabricated from them). With `s = cos(query, enrollment_centroid)`, cohort
cosines of the query and of the candidate centroid give population
mean/std `(mu_q, sigma_q)` and `(mu_e, sigma_e)`, and the adjusted score
is the standard s-norm combination
`0.5 * ((s - mu_q) / sigma_q + (s - mu_e) / sigma_e)`. Ordering and gating
use the adjusted score. A candidate whose cohort has fewer than 8 usable
vectors — or zero variance on either side — keeps the raw cosine for that
candidate. Adjusted scores are z-like and unbounded, not cosines:
`match_floor`/`match_margin` were calibrated for cosine, so an operator
enabling AS-norm owns re-validating those gates for the new scale.

**Voiceprint entry quality.** The stored `quality` in
`analysis/voiceprints.json` combines the weighted per-window quality
factor with an evidence-amount component:
`quality = (Σq² / Σq) * min(1, surviving_speech_s / (4 × voice_window_s))`,
where `q` are the surviving windows' quality factors (the pooling
weights, unchanged) and `surviving_speech_s` is the total duration of
the windows that contributed to the centroid. The weighted factor alone
saturates at 1.0 for clean full-length windows however little speech a
cluster has, so a single 1 s window scores 0.015625 while a full
24-window cluster scores 1.0 at the default 4 s window — the stored
quality retains how much evidence backs the centroid, which is what the
penalty below consumes. Pooling weights and centroid math are unaffected.

**Quality gate (QMF-lite).** With `voice_qmf_k > 0`, a cluster's voice
gate becomes `effective_floor = floor + voice_qmf_k * (1 - query_quality)`,
where the query quality is the voiceprint entry's `quality` clamped to
`[0, 1]`. A perfect-quality query is gated at the resolved floor; a
zero-quality query pays the full penalty. The reported top-level
`match_floor` stays the resolved floor — the effective floor only gates
that cluster's top-1 verdict. This is a monotone quality penalty, not a
trained calibration: no golden labels exist yet to fit one.

**Why not PLDA?** Dossier's in-repo scoring evidence is cosine
throughout: the vendored 3D-Speaker speakerlab modules are adapted from
WeSpeaker, the vendor `compute_score_metrics` ranks by `cosine_similarity`,
and the training calibrator scores held-out clusters by cosine against
leave-split-out centroids (`training/dossier_training/voice/calibrate.py`)
and calibrates thresholds on those cosine scores. There is no PLDA
backend, artifact, hyperparameters or large labelled impostor population
in the repository to fit and validate one against, and a PLDA model is a
training-pipeline artifact (within/between-speaker covariance estimation
with held-out trials), not in-service math: `app/` must not import
`training/`. AS-norm is the training-free alternative that reuses the
enrollment samples already on the show, which is why it is implemented
here (default-off) and PLDA is not.

## Training rigor: validation, calibration, lineage

**Voice fine-tune.** `val.csv` (the held-out episodes) is evaluated after every
saved vendor epoch with EER, minDCF and Cllr. The checkpoint with the lowest
`min_dcf` wins; ties go to the earliest epoch. The pretrained epoch 0 is not a
candidate, and duplicate checkpoint directories for one epoch are an error. The
chosen epoch and every epoch's metrics are written to the run's `metrics.json`
under `selection`.
With no validation episodes/utterances the run fails before training with a
message naming `val.csv`; it never silently keeps the last epoch. The primary
metric is minDCF, not F1: F1 depends on a threshold, minDCF measures the
verification trade-off across all of them.

**Calibration splits.** `embed_dataset` embeds **training** episodes only.
Validation clusters are embedded separately and passed to `calibrate` as
`report_samples`: thresholds are selected on the training split and every
reported metric is measured on validation. `calibration.json` always carries
`"splits": {"selection": "train", "report": "val"}`; overlapping episode sets
are an error. The standalone `calibrate` CLI without `--report-clusters`
reports out-of-fold (leave-one-episode-out) scores and says so
(`{"selection": "loo", "report": "oof"}`). The JSON also reports EER, minDCF
and Cllr over target/non-target trials of the report split scored against the
selection centroids, with bootstrap 95% intervals when each class has at least
10 trials, plus an F1 interval. The existing precision-floor policy still leads
the F1 threshold sweep.

**Voice config.** `lm` and `speed_pertub` now always carry the same value
(both off by default): the vendor reader only speed-perturbs when both are
true while the trainer tripled `num_classes` on `speed_pertub` alone.
SpecAugment is opt-in (`--voice-spec-augment`); it swaps the vendor fbank for
`dossier_training.voice.augment.SpecAugmentFBank` instead of editing the
vendored tree. Checkpoints are loaded with `torch.load(..., weights_only=True)`;
the checkpoint must be a state dict, with config stored separately.

**ASD fine-tune.** Variable-length windows are padded to the batch maximum and
carried with per-item lengths, masked out of the BCE loss and the frame
metrics, so a 30-frame track trains in a 100-frame batch. The best epoch is
chosen by validation average precision (`val_ap`), ties by lower `val_loss`
then earliest epoch. The F1 decision threshold is calibrated afterwards on the
**training** frames and only applied to validation. `val_map` is gone;
`metrics.json` has `val_ap`, `val_f1` at the calibrated threshold,
`threshold_source: "train"` and per-video AP/AUC. The eval report's ASD object
has `ap` plus a deprecated `map` alias because `web/src/pages/ModelsPage.tsx`
still reads `map`; the two are always the same value.

**Diarization scoring.** DER maps hypothesis clusters to reference people with
the Hungarian algorithm over per-speaker co-active time (plain Python, no
SciPy), so a cluster split across two references is not forgiven. The 0.25 s
collar and overlap exclusion are unchanged. Identification keeps micro/macro
precision/recall/F1, unknown rate, missed/wrong-name durations, adds JER, and
deliberately applies no collar; DER and identification are reported side by
side and never summed.

**Registration and lineage.** `model.metrics` (JSONB) is immutable once
written. Registering an existing `(kind, name, version)` with identical
artifact bytes returns the existing row; different bytes are rejected
(`RegistrationConflict` in the training CLI, HTTP 409 `ConflictError` from the
training-run API for train tasks). The API still allows repeated eval runs on
an existing identity. Bump the version to register a new artifact. Lineage
keys stored in `metrics` are always present: `sha256`, `git_commit`
(`"unknown"` outside a checkout), `dataset_manifest_hash`, `seed`, `config`,
`opset` (ASD), `created_at`. No migration is needed; everything lives in the
existing JSONB column.

**ASD export.** ONNX is the primary artifact (opset 17, dynamic batch/time
axes). The exporter checks eager-vs-ONNX parity on a fixed seeded input:
max absolute score difference must be at most `1e-4` and the 0.5 decisions
must agree. TorchScript is still written as a labelled legacy fallback, and
`ExportResult.artifact` returns ONNX whenever it exists.

## License audit

Audit of the model code and weights Dossier fetches, vendors or may be offered.
Status meanings: **verified** — the licence text/record was located (in-repo
vendor `LICENSE`, upstream record cited, or `THIRD_PARTY_NOTICES.md`);
**inferred** — the weights licence follows the vendored code/checkpoint licence
but no separate weights licence was checked; **unverified** — not checked, so
do not redistribute those weights; **excluded** — not used, vendored or
downloaded by Dossier.

| Model | Code licence | Weights licence | Status | Notes |
|---|---|---|---|---|
| YuNet face detection (OpenCV Zoo, 2023mar ONNX) | MIT | MIT | verified | Bundled default detector (`tools/fetch_models.py`). |
| SFace face recognition (OpenCV Zoo, 2021dec ONNX) | Apache-2.0 | Apache-2.0 | verified | Bundled default face embedder. |
| pyannote segmentation 3.0 via sherpa-onnx | Apache-2.0 (sherpa-onnx) | upstream pyannote terms, not checked | unverified | Weights carry their own terms; verify before any redistribution. |
| ERes2Net speaker embeddings, 192-d (3D-Speaker via sherpa-onnx) | Apache-2.0 | **unverified** | unverified | Code is Apache-2.0 (in-tree 3D-Speaker `LICENSE`), but the pretrained weights licence was not independently verified. Keep out of git/images until checked. |
| ECAPA-TDNN (3D-Speaker vendor recipe) | Apache-2.0 | cleared | verified | Cleared: Apache-2.0 upstream (the ECAPA block is SpeechBrain-derived under Apache-2.0, per the vendor header). |
| ECAPA-TDNN (`speechbrain/spkrec-ecapa-voxceleb`, pinned local `ecapa.onnx` export) | Apache-2.0 | Apache-2.0 | verified | Weights licence from the HF cardData (`license: apache-2.0`) at commit `0f99f2d0ebe89ac095bcc5903c4dd8f72b367286`; only the upstream speechbrain org artifact is fetched, sha256-pinned in the exporter. |
| Light-ASD active speaker (vendored checkpoint, pinned ONNX export) | MIT | **inferred** MIT | inferred | MIT vendored `LICENSE` covers the checkpoint it was exported from; no separate weights licence was verified. |
| Silero VAD ONNX | MIT | MIT | verified | Used only when `DOSSIER_VAD_MODEL_PATH` is configured; otherwise the energy VAD runs. |
| Whisper large-v3-turbo CT2 (`deepdml/faster-whisper-large-v3-turbo-ct2`) | MIT | MIT | verified | Default ASR snapshot; see `THIRD_PARTY_NOTICES.md`. |
| Whisper large-v3-turbo CT2, Hebrew (`ivrit-ai/whisper-large-v3-turbo-ct2`) | Apache-2.0 | Apache-2.0 | verified | Hebrew-show ASR snapshot. |
| sherpa-onnx Whisper small (int8 fallback) | Apache-2.0 (sherpa-onnx) | MIT (conversion of OpenAI Whisper weights) | verified | Recorded in `THIRD_PARTY_NOTICES.md`. |
| InsightFace / ArcFace pretrained weights | none shipped | non-commercial | excluded | Never downloaded or shipped here; the `arcface` backend stays inert without an operator-supplied artifact whose licence the operator accepts. |
| DiariZen | none vendored | none vendored | excluded | Not used, vendored or downloaded by Dossier. |

Read each upstream model card before redistribution. Fine-tuned exports
produced by Dossier training (e.g. `voice.onnx`, ASD re-exports) inherit the
architecture licences above plus the operator's training-data terms, and are
operator artifacts: keep weights out of git and out of published images unless
the licence allows it.
