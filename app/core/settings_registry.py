"""Metadata registry for every persisted UI-owned Dossier setting.

The registry is the single source of truth for the settings API's section /
group / field metadata: labels, descriptions, types, option lists, numeric
bounds, secret flags and restart-required process metadata. It is derived from
the persisted field partition in :mod:`app.config` and validated against
``Settings.model_fields`` so types/bounds/options stay in sync with the
existing Pydantic validators.

Restart metadata reflects real consumption:

- ``models_dir`` is read by the worker at startup to materialize the model
  cache (runtime tasks read paths live, but a changed root needs a worker
  restart to populate the bucket cache there).
- ``filmcraft_expected_version`` is asserted at edit-worker startup only.
- ``queue_names`` is validated against configured task queues at worker
  startup.

Every other persisted field is consumed live: request/task loaders refresh the
PostgreSQL snapshot before handling each request/task and apply it to the live
Settings object (S3/OIDC/trusted hosts per request, worker tuning per task).
"""

from __future__ import annotations

import types
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from pydantic import SecretStr

from app.config import PERSISTED_SECRET_FIELDS, Settings

SettingType = Literal["string", "path", "bool", "number", "list", "enum", "secret"]


@dataclass(frozen=True, slots=True)
class SettingFieldSpec:
    key: str
    label: str
    description: str
    type: SettingType
    secret: bool = False
    options: tuple[str, ...] | None = None
    min: float | None = None
    max: float | None = None
    restart_required: bool = False
    restart_processes: tuple[str, ...] = ()
    section: str = ""
    group: str = ""
    #: Code default of the persisted field, JSON-serializable. Never a secret.
    default: Any = None


@dataclass(frozen=True, slots=True)
class SettingsGroupSpec:
    id: str
    label: str
    description: str
    fields: tuple[SettingFieldSpec, ...]
    #: Stable DOM/deep-link anchor, "settings-<section>-<group>".
    anchor: str = ""
    #: Safe to collapse behind an Advanced disclosure (contract S3).
    advanced: bool = False
    #: Mode condition (field -> required value) for contract S9.
    visible_when: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class SettingsSectionSpec:
    id: str
    label: str
    description: str
    groups: tuple[SettingsGroupSpec, ...]
    #: Stable DOM/deep-link anchor, "settings-<section>".
    anchor: str = ""


@dataclass(frozen=True, slots=True)
class _SectionMeta:
    id: str
    label: str
    description: str


@dataclass(frozen=True, slots=True)
class _GroupMeta:
    id: str
    label: str
    description: str
    section: str


_SECTIONS: tuple[_SectionMeta, ...] = (
    _SectionMeta(
        "storage",
        "Storage",
        "Object storage, model artifacts and data directories.",
    ),
    _SectionMeta(
        "matching",
        "Matching and identity",
        "Voice and face decision thresholds and identity calibration.",
    ),
    _SectionMeta(
        "authentication",
        "Authentication and access",
        "Optional OIDC single sign-on, cookie security and trusted hosts.",
    ),
    _SectionMeta(
        "processing",
        "Processing",
        "Analysis backends, tuning, uploads, limits and editor rendering.",
    ),
    _SectionMeta(
        "jobs",
        "Jobs and editor",
        "Queue routing, lease timings, websocket polling and FilmCraft CLI.",
    ),
)

_GROUPS: tuple[_GroupMeta, ...] = (
    _GroupMeta(
        "s3",
        "S3 object storage",
        "Endpoint, bucket and credentials for the external S3 backend.",
        "storage",
    ),
    _GroupMeta(
        "paths",
        "Data and cache directories",
        "Root directories for datasets, uploads, models, exports and caches.",
        "storage",
    ),
    _GroupMeta(
        "models",
        "Model artifacts",
        "Paths to the analyzer model files.",
        "storage",
    ),
    _GroupMeta(
        "thresholds",
        "Decision thresholds",
        "Match floors, margins and face scoring gates.",
        "matching",
    ),
    _GroupMeta(
        "identity",
        "Identity calibration",
        "Advisory voice score calibration options.",
        "matching",
    ),
    _GroupMeta(
        "oidc",
        "Single sign-on (OIDC)",
        "Optional OpenID Connect gate configuration; default off.",
        "authentication",
    ),
    _GroupMeta(
        "oidc_provider",
        "OIDC provider details",
        "Issuer, client, redirect and group values used when single sign-on is enabled.",
        "authentication",
    ),
    _GroupMeta(
        "access",
        "Session and host access",
        "Cookie security flag and the Host-header allowlist.",
        "authentication",
    ),
    _GroupMeta(
        "options",
        "Analysis options",
        "Active-speaker analysis toggles and aggregation choices.",
        "processing",
    ),
    _GroupMeta(
        "backends",
        "Backends and devices",
        "Backend selectors and device choices for analysis and ASR.",
        "processing",
    ),
    _GroupMeta(
        "face",
        "Face detection and embedding",
        "Face sampling, blur filtering and geometry bounds.",
        "processing",
    ),
    _GroupMeta(
        "voice",
        "Voice diarization and embedding",
        "Voice windowing, pooling and crosstalk gating.",
        "processing",
    ),
    _GroupMeta(
        "transcription",
        "Transcription",
        "ASR language and caption cue timing.",
        "processing",
    ),
    _GroupMeta(
        "asd_vad",
        "ASD and VAD",
        "Active-speaker hysteresis and voice-activity thresholds.",
        "processing",
    ),
    _GroupMeta(
        "limits",
        "Uploads, resources and retention",
        "Upload caps, resource quotas, cache limits and retention.",
        "processing",
    ),
    _GroupMeta(
        "editor_render",
        "Captions, render and export",
        "Caption styling and edit render/export limits.",
        "processing",
    ),
    _GroupMeta(
        "queues",
        "Queues, leases and websockets",
        "Queue names, device routing, cancellation and lease timings.",
        "jobs",
    ),
    _GroupMeta(
        "editor",
        "Editor capability sessions",
        "Editor token lifetime and project size cap.",
        "jobs",
    ),
    _GroupMeta(
        "filmcraft",
        "FilmCraft CLI",
        "Binary path and expected CLI version for the edit worker.",
        "jobs",
    ),
)

#: Groups safe to collapse behind an Advanced disclosure (S3): every field has
#: a code default, none is a secret, and none holds a mode selector or primary
#: endpoint. Grouping is registry-owned; the frontend has no group map.
_ADVANCED_GROUPS: frozenset[str] = frozenset(
    {
        "models",
        "identity",
        "face",
        "voice",
        "asd_vad",
        "editor_render",
        "editor",
        "filmcraft",
    }
)

#: Mode conditions for groups that only apply in one state (S9). The
#: condition key is never one of the group's own fields, so the selector
#: that turns the mode on stays visible when the group is collapsed.
_GROUP_CONDITIONS: dict[str, tuple[tuple[str, str], ...]] = {
    "oidc_provider": (("oidc_enabled", "true"),),
}

# (key, section, group, label, description, restart_processes)
_FIELD_ENTRIES: tuple[
    tuple[str, str, str, str, str, tuple[str, ...]],
    ...,
] = (
    # storage / s3
    (
        "s3_endpoint_url",
        "storage",
        "s3",
        "S3 endpoint URL",
        "HTTP(S) endpoint of the S3-compatible object store.",
        (),
    ),
    (
        "s3_bucket",
        "storage",
        "s3",
        "S3 bucket",
        "Bucket holding masters, resources and published exports.",
        (),
    ),
    (
        "s3_region",
        "storage",
        "s3",
        "S3 region",
        "Signing region for the S3 endpoint (default us-east-1).",
        (),
    ),
    (
        "s3_addressing_style",
        "storage",
        "s3",
        "S3 addressing style",
        "Path, virtual-hosted or automatic bucket addressing.",
        (),
    ),
    (
        "s3_access_key",
        "storage",
        "s3",
        "S3 access key",
        "Write-only S3 access key; stored encrypted in PostgreSQL.",
        (),
    ),
    (
        "s3_secret_key",
        "storage",
        "s3",
        "S3 secret key",
        "Write-only S3 secret key; stored encrypted in PostgreSQL.",
        (),
    ),
    # storage / paths
    (
        "datasets_dir",
        "storage",
        "paths",
        "Datasets directory",
        "Root directory for show datasets and workspaces.",
        (),
    ),
    (
        "upload_dir",
        "storage",
        "paths",
        "Upload staging directory",
        "Staging directory for multipart episode uploads.",
        (),
    ),
    (
        "models_dir",
        "storage",
        "paths",
        "Models directory",
        "Root directory for downloaded model artifacts; the worker fills its cache at startup.",
        ("worker",),
    ),
    (
        "exports_dir",
        "storage",
        "paths",
        "Exports directory",
        "Directory for local intermediate exports.",
        (),
    ),
    (
        "resources_dir",
        "storage",
        "paths",
        "Resources directory",
        "Root directory for show-scoped resource files.",
        (),
    ),
    (
        "storage_cache_dir",
        "storage",
        "paths",
        "Working-set cache directory",
        "Local cache for bounded object-store working sets.",
        (),
    ),
    # storage / models
    (
        "face_model_path",
        "storage",
        "models",
        "Face detector model path",
        "ONNX file for the face detector.",
        (),
    ),
    (
        "diarization_segmentation_model",
        "storage",
        "models",
        "Diarization segmentation model path",
        "ONNX file for speaker diarization segmentation.",
        (),
    ),
    (
        "diarization_embedding_model",
        "storage",
        "models",
        "Diarization embedding model path",
        "ONNX file for speaker diarization embeddings.",
        (),
    ),
    (
        "voice_model_path",
        "storage",
        "models",
        "Voice embedder model path",
        "ONNX file for the configured voice embedder.",
        (),
    ),
    (
        "asd_model_path",
        "storage",
        "models",
        "ASD model path",
        "ONNX file for active-speaker detection.",
        (),
    ),
    (
        "face_embed_model_path",
        "storage",
        "models",
        "Face embedder model path",
        "Optional ONNX file for face embeddings; null disables it.",
        (),
    ),
    (
        "vad_model_path",
        "storage",
        "models",
        "VAD model path",
        "Optional Silero VAD ONNX file; null uses energy VAD fallback.",
        (),
    ),
    (
        "asr_model_path",
        "storage",
        "models",
        "ASR model directory",
        "CTranslate2 faster-whisper snapshot directory.",
        (),
    ),
    (
        "asr_hebrew_model_path",
        "storage",
        "models",
        "Hebrew ASR model directory",
        "CTranslate2 faster-whisper Hebrew snapshot directory.",
        (),
    ),
    (
        "asr_sherpa_encoder",
        "storage",
        "models",
        "Sherpa ASR encoder path",
        "Encoder ONNX file for the sherpa ASR fallback.",
        (),
    ),
    (
        "asr_sherpa_decoder",
        "storage",
        "models",
        "Sherpa ASR decoder path",
        "Decoder ONNX file for the sherpa ASR fallback.",
        (),
    ),
    (
        "asr_sherpa_tokens",
        "storage",
        "models",
        "Sherpa ASR tokens path",
        "Token table for the sherpa ASR fallback.",
        (),
    ),
    # matching / thresholds
    (
        "match_floor",
        "matching",
        "thresholds",
        "Voice match floor",
        "Minimum cosine similarity for a voice suggestion.",
        (),
    ),
    (
        "match_margin",
        "matching",
        "thresholds",
        "Voice match margin",
        "Required gap between the best and second voice candidate.",
        (),
    ),
    (
        "face_match_floor",
        "matching",
        "thresholds",
        "Face match floor override",
        "Optional face-specific floor; null inherits the voice floor.",
        (),
    ),
    (
        "face_match_margin",
        "matching",
        "thresholds",
        "Face match margin override",
        "Optional face-specific margin; null inherits the voice margin.",
        (),
    ),
    (
        "face_score_floor",
        "matching",
        "thresholds",
        "Face score floor",
        "Minimum face detection score accepted for embedding.",
        (),
    ),
    # matching / identity
    (
        "voice_asnorm",
        "matching",
        "identity",
        "Voice AS-norm calibration",
        "Enable impostor-cohort score normalization for voice suggestions.",
        (),
    ),
    (
        "voice_qmf_k",
        "matching",
        "identity",
        "Voice quality penalty",
        "Quality-penalty multiplier applied to low-quality voice windows.",
        (),
    ),
    # authentication / oidc
    (
        "oidc_enabled",
        "authentication",
        "oidc",
        "OIDC enabled",
        "Require an authenticated session for protected API and WebSocket paths.",
        (),
    ),
    (
        "oidc_issuer_url",
        "authentication",
        "oidc_provider",
        "OIDC issuer URL",
        "Issuer base URL used for discovery and token validation.",
        (),
    ),
    (
        "oidc_client_id",
        "authentication",
        "oidc_provider",
        "OIDC client ID",
        "Public OAuth/OIDC client identifier.",
        (),
    ),
    (
        "oidc_client_secret",
        "authentication",
        "oidc_provider",
        "OIDC client secret",
        "Write-only client secret; stored encrypted in PostgreSQL.",
        (),
    ),
    (
        "oidc_redirect_uri",
        "authentication",
        "oidc_provider",
        "OIDC redirect URI",
        "Callback URL registered with the identity provider.",
        (),
    ),
    (
        "oidc_allowed_groups",
        "authentication",
        "oidc_provider",
        "OIDC allowed groups",
        "Groups from the validated id_token allowed to sign in; empty allows all.",
        (),
    ),
    # authentication / access
    (
        "cookie_secure",
        "authentication",
        "access",
        "Secure cookies",
        "Always mark auth cookies Secure regardless of request scheme.",
        (),
    ),
    (
        "trusted_hosts",
        "authentication",
        "access",
        "Trusted hosts",
        "Host-header allowlist; loopback names are always permitted.",
        (),
    ),
    # processing / options
    (
        "include_asd",
        "processing",
        "options",
        "Include ASD",
        "Run active-speaker detection during analysis.",
        (),
    ),
    (
        "asd_aggregation",
        "processing",
        "options",
        "ASD aggregation",
        "Turn-score aggregation across in-turn frames.",
        (),
    ),
    (
        "asd_smoothing_frames",
        "processing",
        "options",
        "ASD smoothing frames",
        "Median smoothing window over per-frame ASD scores.",
        (),
    ),
    (
        "asd_competition",
        "processing",
        "options",
        "ASD competition",
        "Normalize contested timestamps against the loudest competitor.",
        (),
    ),
    (
        "asd_tracked_crops",
        "processing",
        "options",
        "ASD tracked crops",
        "Use landmark-warped tracked crops for ASD when available.",
        (),
    ),
    # processing / backends
    (
        "face_backend",
        "processing",
        "backends",
        "Face detector backend",
        "Registered face detector implementation name.",
        (),
    ),
    (
        "diarizer_backend",
        "processing",
        "backends",
        "Diarizer backend",
        "Registered diarizer implementation name.",
        (),
    ),
    (
        "asd_backend",
        "processing",
        "backends",
        "ASD backend",
        "Registered active-speaker backend implementation name.",
        (),
    ),
    (
        "voice_backend",
        "processing",
        "backends",
        "Voice embedder backend",
        "Registered voice embedder implementation name.",
        (),
    ),
    (
        "face_embed_backend",
        "processing",
        "backends",
        "Face embedder backend",
        "Registered face embedder name; null or blank disables face identity.",
        (),
    ),
    (
        "asr_backend",
        "processing",
        "backends",
        "ASR backend",
        "Transcription backend implementation.",
        (),
    ),
    (
        "vad_backend",
        "processing",
        "backends",
        "VAD backend",
        "Voice-activity detector implementation.",
        (),
    ),
    (
        "asd_device",
        "processing",
        "backends",
        "ASD device",
        "Execution device for ASD inference (cpu or CUDA device id).",
        (),
    ),
    (
        "asr_device",
        "processing",
        "backends",
        "ASR device",
        "Execution device for faster-whisper transcription.",
        (),
    ),
    # processing / face
    (
        "face_embed_samples",
        "processing",
        "face",
        "Face embedding samples",
        "Number of evenly spaced crops embedded per face track.",
        (),
    ),
    (
        "face_sample_every_s",
        "processing",
        "face",
        "Face sample interval",
        "Seconds between sampled face-detection frames.",
        (),
    ),
    (
        "face_max_frames",
        "processing",
        "face",
        "Face maximum frames",
        "Base maximum frames sampled per face angle.",
        (),
    ),
    (
        "face_max_coverage_frames",
        "processing",
        "face",
        "Face coverage ceiling",
        "Upper bound on frames sampled across long episodes.",
        (),
    ),
    (
        "face_blur_min_variance",
        "processing",
        "face",
        "Face blur minimum variance",
        "Laplacian variance below which a crop is treated as blurred.",
        (),
    ),
    (
        "face_min_width",
        "processing",
        "face",
        "Face minimum width",
        "Minimum accepted face width as a fraction of the frame.",
        (),
    ),
    (
        "face_max_cy",
        "processing",
        "face",
        "Face maximum vertical center",
        "Maximum accepted vertical center as a fraction of frame height.",
        (),
    ),
    (
        "face_min_aspect",
        "processing",
        "face",
        "Face minimum aspect ratio",
        "Minimum accepted face box width/height ratio.",
        (),
    ),
    (
        "face_max_aspect",
        "processing",
        "face",
        "Face maximum aspect ratio",
        "Maximum accepted face box width/height ratio.",
        (),
    ),
    # processing / voice
    (
        "voice_window_s",
        "processing",
        "voice",
        "Voice window length",
        "Seconds per embedding window cut from a voice cluster.",
        (),
    ),
    (
        "voice_min_window_s",
        "processing",
        "voice",
        "Voice minimum window",
        "Minimum window length in seconds; shorter windows are dropped.",
        (),
    ),
    (
        "voice_max_windows",
        "processing",
        "voice",
        "Voice maximum windows",
        "Maximum windows embedded per voice cluster.",
        (),
    ),
    (
        "voice_join_gap_s",
        "processing",
        "voice",
        "Voice join gap",
        "Maximum gap in seconds joined before cutting voice windows.",
        (),
    ),
    (
        "voice_crosstalk_gate_db",
        "processing",
        "voice",
        "Voice crosstalk gate (dB)",
        "Optional mic-relative crosstalk gate; null disables the gate.",
        (),
    ),
    # processing / transcription
    (
        "asr_language",
        "processing",
        "transcription",
        "ASR language",
        "Forced two/three-letter language code; null detects per episode.",
        (),
    ),
    (
        "asr_max_chars_per_cue",
        "processing",
        "transcription",
        "ASR maximum characters per cue",
        "Maximum characters in a caption cue.",
        (),
    ),
    (
        "asr_cps",
        "processing",
        "transcription",
        "ASR characters per second",
        "Reading speed used for minimum caption cue duration.",
        (),
    ),
    # processing / asd_vad
    (
        "asd_floor",
        "processing",
        "asd_vad",
        "ASD score floor",
        "Minimum ASD score for an active-speaker decision.",
        (),
    ),
    (
        "asd_ratio",
        "processing",
        "asd_vad",
        "ASD ratio",
        "Required ratio over competing tracks for an ASD decision.",
        (),
    ),
    (
        "asd_hold_s",
        "processing",
        "asd_vad",
        "ASD hold time",
        "Seconds an ASD decision is held after evidence drops.",
        (),
    ),
    (
        "asd_min_run_s",
        "processing",
        "asd_vad",
        "ASD minimum run",
        "Minimum seconds for an active-speaker run.",
        (),
    ),
    (
        "vad_energy_margin_db",
        "processing",
        "asd_vad",
        "VAD energy margin (dB)",
        "Adaptive energy floor offset above the low percentile.",
        (),
    ),
    (
        "vad_energy_fixed_db",
        "processing",
        "asd_vad",
        "VAD fixed threshold (dBFS)",
        "Optional fixed energy threshold; null uses the adaptive floor.",
        (),
    ),
    # processing / limits
    (
        "upload_max_files",
        "processing",
        "limits",
        "Upload maximum files",
        "Maximum files accepted in one multipart ingest.",
        (),
    ),
    (
        "upload_max_bytes",
        "processing",
        "limits",
        "Upload maximum bytes",
        "Maximum total bytes accepted in one multipart ingest.",
        (),
    ),
    (
        "resources_max_bytes",
        "processing",
        "limits",
        "Resource maximum bytes",
        "Maximum size of one show resource file.",
        (),
    ),
    (
        "resources_max_per_show",
        "processing",
        "limits",
        "Resources per show",
        "Maximum active resources attached to one show.",
        (),
    ),
    (
        "resources_gc_grace_days",
        "processing",
        "limits",
        "Resource GC grace days",
        "Days an unreferenced resource is kept before collection.",
        (),
    ),
    (
        "exports_retention_days",
        "processing",
        "limits",
        "Exports retention days",
        "Days published exports are kept; 0 keeps every export.",
        (),
    ),
    (
        "storage_cache_max_bytes",
        "processing",
        "limits",
        "Working-set cache maximum bytes",
        "Byte cap for the local working-set cache.",
        (),
    ),
    (
        "storage_presigned_url_ttl_s",
        "processing",
        "limits",
        "Presigned URL TTL",
        "Lifetime in seconds of minted presigned GET URLs.",
        (),
    ),
    (
        "audio_cache",
        "processing",
        "limits",
        "Audio cache",
        "Cache decoded speaker audio locally.",
        (),
    ),
    # processing / editor_render
    (
        "captions_font_size",
        "processing",
        "editor_render",
        "Caption font size",
        "Caption font size in project units.",
        (),
    ),
    (
        "captions_margin",
        "processing",
        "editor_render",
        "Caption margin",
        "Caption vertical margin as a fraction of frame height.",
        (),
    ),
    (
        "captions_color",
        "processing",
        "editor_render",
        "Caption color",
        "Caption text color (CSS hex color).",
        (),
    ),
    (
        "render_still_timeout_s",
        "processing",
        "editor_render",
        "Render still timeout",
        "Per-still render timeout in seconds.",
        (),
    ),
    (
        "render_max_stills",
        "processing",
        "editor_render",
        "Render maximum stills",
        "Maximum QC stills requested per render call.",
        (),
    ),
    (
        "export_timeout_s",
        "processing",
        "editor_render",
        "Export timeout",
        "Per-call export timeout in seconds.",
        (),
    ),
    (
        "export_max_bytes",
        "processing",
        "editor_render",
        "Export maximum bytes",
        "Maximum byte size of an exported media file.",
        (),
    ),
    # jobs / queues
    (
        "queue_names",
        "jobs",
        "queues",
        "Queue names",
        "Comma-separated queue names validated at worker startup.",
        ("worker",),
    ),
    (
        "route_by_device",
        "jobs",
        "queues",
        "Route by device",
        "Experiment: route tasks by configured device instead of spec queue.",
        (),
    ),
    (
        "job_cancel_timeout_s",
        "jobs",
        "queues",
        "Job cancel timeout",
        "Seconds to wait for an arq abort before returning.",
        (),
    ),
    (
        "jobs_ws_poll_s",
        "jobs",
        "queues",
        "Jobs websocket poll interval",
        "Seconds between job-list polls on the websocket.",
        (),
    ),
    (
        "jobs_ws_limit",
        "jobs",
        "queues",
        "Jobs websocket limit",
        "Number of recent jobs pushed on the websocket.",
        (),
    ),
    (
        "lock_ttl_ms",
        "jobs",
        "queues",
        "GPU lease TTL (ms)",
        "Lease duration in milliseconds for GPU locks.",
        (),
    ),
    (
        "lock_heartbeat_s",
        "jobs",
        "queues",
        "GPU lease heartbeat",
        "Heartbeat interval in seconds; must stay below the lease TTL.",
        (),
    ),
    # jobs / editor
    (
        "edit_max_project_bytes",
        "jobs",
        "editor",
        "Editor project size cap",
        "Maximum bytes accepted for an editor project document.",
        (),
    ),
    (
        "editor_token_ttl_s",
        "jobs",
        "editor",
        "Editor token TTL",
        "Lifetime in seconds of editor capability tokens.",
        (),
    ),
    # jobs / filmcraft
    (
        "filmcraft_cli_path",
        "jobs",
        "filmcraft",
        "FilmCraft CLI path",
        "Path to the filmcraft-cli executable used by edit jobs.",
        (),
    ),
    (
        "filmcraft_expected_version",
        "jobs",
        "filmcraft",
        "FilmCraft expected version",
        "CLI version asserted at edit-worker startup.",
        ("worker",),
    ),
)

_UNION_ORIGINS = (Union, types.UnionType)


def _unwrap_annotation(annotation: object) -> object:
    current = annotation
    while True:
        origin = get_origin(current)
        if origin is Annotated:
            current = get_args(current)[0]
            continue
        if origin in _UNION_ORIGINS:
            args = [arg for arg in get_args(current) if arg is not type(None)]
            if len(args) == 1:
                current = args[0]
                continue
        return current


def _catalog_registry_options(catalog_name: str) -> tuple[str, ...] | None:
    """Registered keys for a metadata-declared backend catalog."""

    from app.composition import catalog_keys

    return catalog_keys(catalog_name)


def _derive_type(key: str) -> tuple[SettingType, tuple[str, ...] | None]:
    if key in PERSISTED_SECRET_FIELDS:
        return "secret", None
    field = Settings.model_fields[key]
    annotation = _unwrap_annotation(field.annotation)
    origin = get_origin(annotation)
    if origin is Literal:
        options = tuple(str(option) for option in get_args(annotation))
        return "enum", options
    if annotation is Path:
        return "path", None
    if annotation is bool:
        return "bool", None
    if annotation is int or annotation is float:
        return "number", None
    if annotation is str:
        extra = field.json_schema_extra
        registry_name = extra.get("options_registry") if isinstance(extra, dict) else None
        if isinstance(registry_name, str) and registry_name:
            registry_options = _catalog_registry_options(registry_name)
            if registry_options is not None:
                return "enum", registry_options
        return "string", None
    if origin is list:
        return "list", None
    raise TypeError(f"cannot derive settings metadata type for {key!r}: {annotation!r}")


def _jsonable(value: Any) -> Any:
    """Convert one Settings default into a JSON-serializable value.

    Secrets never leave the process as values, so a SecretStr default
    becomes None; paths become their string form and containers recurse.
    """

    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        # POSIX form on every host: a Windows store must not advertise
        # backslash defaults that a POSIX deployment then reads differently.
        return value.as_posix()
    if isinstance(value, SecretStr):
        return None
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return str(value)


def _field_default(key: str) -> Any:
    """The declared default of a persisted field, never a secret value."""

    # Keyed by the registry's secret set, not the runtime type: a future
    # secret declared as a plain string must not leak its default either.
    if key in PERSISTED_SECRET_FIELDS:
        return None
    field = Settings.model_fields[key]
    return _jsonable(field.get_default(call_default_factory=True))


def _derive_bounds(key: str) -> tuple[float | None, float | None]:
    minimum: float | None = None
    maximum: float | None = None
    for constraint in Settings.model_fields[key].metadata:
        ge = getattr(constraint, "ge", None)
        gt = getattr(constraint, "gt", None)
        le = getattr(constraint, "le", None)
        lt = getattr(constraint, "lt", None)
        if ge is not None:
            minimum = float(ge)
        elif gt is not None:
            minimum = float(gt)
        if le is not None:
            maximum = float(le)
        elif lt is not None:
            maximum = float(lt)
    return minimum, maximum


def _build_field_spec(
    *,
    key: str,
    section: str,
    group: str,
    label: str,
    description: str,
    restart_processes: tuple[str, ...],
) -> SettingFieldSpec:
    if key not in Settings.model_fields:
        raise RuntimeError(f"settings metadata references unknown field {key!r}")
    setting_type, options = _derive_type(key)
    minimum, maximum = _derive_bounds(key)
    return SettingFieldSpec(
        key=key,
        label=label,
        description=description,
        type=setting_type,
        secret=key in PERSISTED_SECRET_FIELDS,
        options=options,
        min=minimum,
        max=maximum,
        restart_required=bool(restart_processes),
        restart_processes=restart_processes,
        section=section,
        group=group,
        default=_field_default(key),
    )


def _validate_condition_value(group_id: str, key: str, value: str) -> None:
    """Reject a condition value the condition field can never hold."""

    setting_type, options = _derive_type(key)
    if setting_type == "secret":
        raise RuntimeError(
            f"settings group {group_id!r} is conditioned on secret field {key!r}, "
            "whose value is never exposed"
        )
    if setting_type == "bool":
        allowed: tuple[str, ...] = ("true", "false")
    elif setting_type == "enum":
        allowed = options or ()
    elif setting_type == "number":
        try:
            float(value)
        except ValueError:
            raise RuntimeError(
                f"settings group {group_id!r} condition on {key!r} has non-numeric value {value!r}"
            ) from None
        return
    else:
        return
    if value not in allowed:
        raise RuntimeError(
            f"settings group {group_id!r} condition on {key!r} has impossible value "
            f"{value!r}; expected one of {allowed}"
        )


def _validate_condition_cycles(sections: tuple[SettingsSectionSpec, ...]) -> None:
    """Reject mutual conditions: a group can never be reached if it waits on itself."""

    owner: dict[str, str] = {}
    conditions: dict[str, tuple[str, ...]] = {}
    for section in sections:
        for group in section.groups:
            for field in group.fields:
                owner[field.key] = group.anchor
            conditions[group.anchor] = tuple(key for key, _ in group.visible_when)
    state: dict[str, int] = {}
    trail: list[str] = []

    def visit(anchor: str) -> None:
        status = state.get(anchor, 0)
        if status == 2:
            return
        if status == 1:
            cycle = " -> ".join([*trail, anchor])
            raise RuntimeError(f"settings group conditions form a cycle: {cycle}")
        state[anchor] = 1
        trail.append(anchor)
        for key in conditions.get(anchor, ()):
            next_anchor = owner.get(key)
            if next_anchor is not None:
                visit(next_anchor)
        trail.pop()
        state[anchor] = 2

    for anchor in conditions:
        visit(anchor)


def _build_sections() -> tuple[SettingsSectionSpec, ...]:
    fields = [
        _build_field_spec(
            key=key,
            section=section,
            group=group,
            label=label,
            description=description,
            restart_processes=processes,
        )
        for key, section, group, label, description, processes in _FIELD_ENTRIES
    ]
    field_keys = {field.key for field in fields}
    fields_by_group: dict[tuple[str, str], list[SettingFieldSpec]] = {}
    for field in fields:
        fields_by_group.setdefault((field.section, field.group), []).append(field)
    sections: list[SettingsSectionSpec] = []
    for section_meta in _SECTIONS:
        groups: list[SettingsGroupSpec] = []
        for group_meta in _GROUPS:
            if group_meta.section != section_meta.id:
                continue
            group_fields = fields_by_group.get((section_meta.id, group_meta.id), [])
            advanced = group_meta.id in _ADVANCED_GROUPS
            visible_when = _GROUP_CONDITIONS.get(group_meta.id, ())
            if advanced:
                unsafe = [
                    field.key
                    for field in group_fields
                    if field.secret or Settings.model_fields[field.key].is_required()
                ]
                if unsafe:
                    raise RuntimeError(
                        f"advanced settings group {group_meta.id!r} hides unsafe fields: {unsafe}"
                    )
            for condition_key, condition_value in visible_when:
                if condition_key not in Settings.model_fields:
                    raise RuntimeError(
                        f"settings group {group_meta.id!r} references unknown condition "
                        f"field {condition_key!r}"
                    )
                if condition_key not in field_keys:
                    raise RuntimeError(
                        f"settings group {group_meta.id!r} references non-persisted "
                        f"condition field {condition_key!r}"
                    )
                if any(field.key == condition_key for field in group_fields):
                    raise RuntimeError(
                        f"settings group {group_meta.id!r} is conditioned on its own "
                        f"field {condition_key!r}"
                    )
                _validate_condition_value(group_meta.id, condition_key, condition_value)
            groups.append(
                SettingsGroupSpec(
                    id=group_meta.id,
                    label=group_meta.label,
                    description=group_meta.description,
                    fields=tuple(group_fields),
                    anchor=f"settings-{section_meta.id}-{group_meta.id}",
                    advanced=advanced,
                    visible_when=visible_when,
                )
            )
        sections.append(
            SettingsSectionSpec(
                id=section_meta.id,
                label=section_meta.label,
                description=section_meta.description,
                groups=tuple(groups),
                anchor=f"settings-{section_meta.id}",
            )
        )
    _validate_condition_cycles(tuple(sections))
    return tuple(sections)


SETTINGS_SECTIONS: tuple[SettingsSectionSpec, ...] = _build_sections()
SETTING_FIELDS: dict[str, SettingFieldSpec] = {
    field.key: field
    for section in SETTINGS_SECTIONS
    for group in section.groups
    for field in group.fields
}


def etag_for_revision(revision: int) -> str:
    """The strong entity tag for a settings revision."""

    return f'"settings-{int(revision)}"'


def parse_etag_revision(value: str) -> int:
    """Parse an If-Match entity-tag header into a revision.

    Accepts the emitted ``"settings-N"`` form (optionally weak/unquoted) and a
    bare ``"N"`` / ``N`` revision for tolerant clients. Raises ValueError for
    anything else, including ``*`` and lists of differing revisions.
    """

    candidates = [part.strip() for part in value.split(",") if part.strip()]
    if not candidates:
        raise ValueError("empty entity tag")
    revisions: set[int] = set()
    for candidate in candidates:
        text = candidate
        if text.startswith("W/"):
            text = text[2:].strip()
        if text.startswith('"') or text.endswith('"'):
            if not (text.startswith('"') and text.endswith('"')) or len(text) < 2:
                raise ValueError("malformed quoted entity tag")
            text = text[1:-1].strip()
        if not text or text == "*":
            raise ValueError("unsupported entity tag")
        if text.startswith("settings-"):
            text = text[len("settings-") :]
        if not text.isascii() or not text.isdigit():
            raise ValueError("entity tag is not a settings revision")
        revisions.add(int(text))
    if len(revisions) != 1:
        raise ValueError("conflicting entity tags")
    return revisions.pop()


__all__ = [
    "SETTINGS_SECTIONS",
    "SETTING_FIELDS",
    "SettingFieldSpec",
    "SettingType",
    "SettingsGroupSpec",
    "SettingsSectionSpec",
    "etag_for_revision",
    "parse_etag_revision",
]
