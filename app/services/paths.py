"""Safe episode-relative paths shared by analysis services and playback.

``source.path`` is relative to its ``source.root`` (the dataset for managed
episodes, or a configured read-only media root for reference episodes). The
writable episode workspace is recorded on ``episode.workspace``; legacy rows
fall back to the nearest ancestor that contains an ``episode.toml``. Every
analysis artifact (``analysis/``, thumbnails) lives in the workspace. Nothing
here touches the database or the API, so both a service and a router helper can
use it without breaking the layer contract.

Phase 2 adds the object-store twin of this vocabulary: episode workspaces live
under the ``datasets/<episode.workspace>/`` key prefix, and the suffixes mirror
the local layout verbatim (``analysis/edit/revisions/000001.fcproj`` and so on),
so a stored relative path means the same thing in both modes. The legacy
ancestor fallback becomes a HEAD on ``episode.toml`` at each ancestor prefix
(see :func:`resolve_workspace_prefix`); ``episode.toml`` itself stays a written
object in s3 mode (ingest PUTs it beside the local file it writes today) so
training discovery keeps working unchanged. The Path helpers below remain the
local mode and the Tier 2 working-set cache vocabulary.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from app.core.exceptions import (
    InvalidMediaError,
    InvalidOperationError,
    StorageError,
)
from app.media.bundle import SPEC_NAME
from app.media.roots import resolve_source_path
from app.media.storage import resolve_under
from app.models.episode import Episode
from app.models.source import Source
from app.storage.base import validate_object_key

if TYPE_CHECKING:
    from app.storage.base import ObjectStore


class SourcePathLike(Protocol):
    """Anything carrying a media root name and a root-relative path."""

    @property
    def root(self) -> str: ...

    @property
    def path(self) -> str: ...


def find_episode_root(
    datasets_dir: Path, sources: Sequence[Source]
) -> Path | None:
    """Return the first source's nearest ancestor with an ``episode.toml``."""

    base = datasets_dir.resolve()
    for source in sources:
        try:
            path = resolve_under(base, source.path)
        except ValueError:
            continue
        for parent in (path.parent, *path.parents):
            if not parent.is_relative_to(base):
                break
            if (parent / SPEC_NAME).is_file():
                return parent
    return None


def workspace_root(
    datasets_dir: Path, episode: Episode, sources: Sequence[Source]
) -> Path | None:
    """Return the writable episode directory.

    New episodes record it on the row, so a reference episode whose media lives
    on a read-only NAS mount still writes analysis and labels locally. Legacy
    rows without a workspace fall back to the manifest walk.
    """

    if episode.workspace:
        try:
            return resolve_under(datasets_dir, episode.workspace)
        except ValueError as exc:
            raise InvalidOperationError(
                f"episode workspace is outside the dataset: {episode.workspace}"
            ) from exc
    return find_episode_root(datasets_dir, sources)


def require_workspace(
    datasets_dir: Path, episode: Episode, sources: Sequence[Source]
) -> Path:
    """Like :func:`workspace_root` but raises a domain error when absent."""

    root = workspace_root(datasets_dir, episode, sources)
    if root is None:
        raise InvalidOperationError(
            "the episode has no workspace; re-ingest it to create one"
        )
    return root


def require_episode_root(
    datasets_dir: Path, sources: Sequence[Source]
) -> Path:
    """Like :func:`find_episode_root` but raises a domain error when absent."""

    root = find_episode_root(datasets_dir, sources)
    if root is None:
        raise InvalidOperationError(
            "the episode has no stored bundle root; re-ingest it with a manifest"
        )
    return root


def source_file(datasets_dir: Path, source: SourcePathLike) -> Path:
    """Resolve one stored source, rejecting traversal and missing files."""

    try:
        path = resolve_source_path(datasets_dir, source.root, source.path)
    except (ValueError, InvalidOperationError) as exc:
        raise InvalidOperationError(
            f"source path is outside its media root: {source.path}"
        ) from exc
    if not path.is_file():
        raise InvalidMediaError(f"source file is missing: {source.path}")
    return path


def audio_cache_file(root: Path, source_id: object) -> Path:
    """A local, derived copy of one embedded speaker stream."""

    return analysis_file(root, "audio", f"{source_id}.flac")


def analysis_dir(root: Path) -> Path:
    """``<episode>/analysis``; creation is the caller's (threaded) job."""

    return root / "analysis"


def analysis_file(root: Path, *parts: str) -> Path:
    """A file below ``<episode>/analysis``; ``parts`` must stay relative."""

    return analysis_dir(root).joinpath(*parts)


def edit_dir(root: Path) -> Path:
    """``<episode>/analysis/edit``: FilmCraft project artifacts (plan §4.3)."""

    return analysis_file(root, "edit")


def revision_file(root: Path, revision: int) -> Path:
    """``revisions/000007.fcproj``: one immutable canonical project."""

    return edit_dir(root) / "revisions" / f"{revision:06d}.fcproj"


def manifest_file(root: Path, revision: int) -> Path:
    """``manifests/000007.json``: input digests, version and command hash."""

    return edit_dir(root) / "manifests" / f"{revision:06d}.json"


def job_dir(root: Path, job_id: object) -> Path:
    """``jobs/<job_id>``: the JSONL script and log of one FilmCraft job."""

    return edit_dir(root) / "jobs" / str(job_id)


def qc_dir(root: Path, revision: int) -> Path:
    """``qc/000007``: rendered QC frames for one revision."""

    return edit_dir(root) / "qc" / f"{revision:06d}"


def proxy_file(root: Path, source_id: object, suffix: str) -> Path:
    """``proxies/<source_id><suffix>``: a derived proxy or probe JSON.

    ``suffix`` is an extension such as ``.mp4`` or ``.json``; it may not carry
    a path separator, so a caller-supplied extension cannot escape the folder.
    """

    extension = suffix if suffix.startswith(".") else f".{suffix}"
    if extension in {".", ".."} or "/" in extension or "\\" in extension:
        raise ValueError(f"invalid proxy suffix: {suffix!r}")
    return edit_dir(root) / "proxies" / f"{source_id}{extension}"


def labels_dir(root: Path) -> Path:
    """``<episode>/labels``: the exportable, human-confirmed ground truth."""

    return root / "labels"


def thumbnail_file(root: Path, track_id: object) -> Path:
    return analysis_file(root, "thumbs", f"{track_id}.jpg")


# ----------------------------------------------------------- object-store keys
#
# The s3 twin of the layout above: every workspace suffix mirrors its local
# relative path under the ``datasets/<workspace>`` prefix, so DB rows storing
# workspace-relative paths (edit revisions) resolve identically in both modes.

DATASETS_KEY_PREFIX = "datasets"
"""Every datasets-root object key starts here (the bucket is shared)."""


def workspace_prefix_for(workspace: str) -> str:
    """The key prefix for a stored ``episode.workspace`` value.

    Raises the same domain error as :func:`require_workspace` when the row has
    no workspace (legacy rows resolve through
    :func:`resolve_workspace_prefix` instead) or when the stored value is not a
    clean relative key.
    """

    normalized = workspace.strip().strip("/")
    if not normalized:
        raise InvalidOperationError(
            "the episode has no workspace; re-ingest it to create one"
        )
    try:
        validate_object_key(normalized)
    except StorageError as exc:
        raise InvalidOperationError(
            f"episode workspace is outside the dataset: {workspace}"
        ) from exc
    return f"{DATASETS_KEY_PREFIX}/{normalized}"


def workspace_relative(prefix: str) -> str:
    """The stored workspace value a prefix was built from (``""`` at the root)."""

    if prefix == DATASETS_KEY_PREFIX:
        return ""
    if not prefix.startswith(f"{DATASETS_KEY_PREFIX}/"):
        raise InvalidOperationError("the object key is outside the datasets prefix")
    return prefix.removeprefix(f"{DATASETS_KEY_PREFIX}/")


async def resolve_workspace_prefix(
    store: ObjectStore, episode: Episode, sources: Sequence[Source]
) -> str:
    """The episode's workspace key prefix, with the legacy fallback as HEADs.

    A recorded workspace resolves directly. A legacy row walks each source's
    ancestor prefixes nearest-first - including the datasets root itself,
    exactly like :func:`find_episode_root` includes the base - and takes the
    first whose ``episode.toml`` object exists. Sources whose stored path is
    not a clean relative key are skipped, mirroring the local walk. Absent
    everywhere raises the same error as :func:`require_workspace`.
    """

    if episode.workspace:
        return workspace_prefix_for(episode.workspace)
    for source in sources:
        raw = source.path.replace("\\", "/")
        parts = raw.split("/")
        if (
            not parts
            or raw.startswith("/")
            or any(part in {"", ".", ".."} for part in parts)
        ):
            continue
        dir_parts = parts[:-1]
        for depth in range(len(dir_parts), -1, -1):
            ancestor = "/".join(dir_parts[:depth])
            candidate = (
                f"{DATASETS_KEY_PREFIX}/{ancestor}"
                if ancestor
                else DATASETS_KEY_PREFIX
            )
            if await store.head(f"{candidate}/{SPEC_NAME}") is not None:
                return candidate
    raise InvalidOperationError(
        "the episode has no workspace; re-ingest it to create one"
    )


def object_key(prefix: str, *parts: str) -> str:
    """Join a workspace prefix and suffix parts into one validated key."""

    segments = [prefix, *[part.strip("/") for part in parts if part.strip("/")]]
    return validate_object_key("/".join(segments))


def revision_key(prefix: str, revision: int) -> str:
    """``analysis/edit/revisions/000007.fcproj`` below a workspace prefix."""

    return object_key(prefix, "analysis", "edit", "revisions", f"{revision:06d}.fcproj")


def manifest_key(prefix: str, revision: int) -> str:
    """``analysis/edit/manifests/000007.json`` below a workspace prefix."""

    return object_key(prefix, "analysis", "edit", "manifests", f"{revision:06d}.json")


def analysis_key(prefix: str, name: str) -> str:
    """One ``analysis/`` artifact (``name`` may itself contain slashes)."""

    return object_key(prefix, "analysis", name)


def labels_file_key(prefix: str, generation: str, name: str) -> str:
    """One data file of a labels generation: ``labels/<generation>/<name>``."""

    return object_key(prefix, "labels", generation, name)


def labels_manifest_key(prefix: str, generation: str) -> str:
    """The generation-numbered labels manifest: ``labels/manifest-<gen>.json``."""

    return object_key(prefix, "labels", f"manifest-{generation}.json")


def labels_current_key(prefix: str) -> str:
    """The labels pointer object: ``labels/current`` holds the generation."""

    return object_key(prefix, "labels", "current")


def audio_cache_key(prefix: str, source_id: object) -> str:
    """The extracted speaker FLAC: ``analysis/audio/<source_id>.flac``."""

    return object_key(prefix, "analysis", "audio", f"{source_id}.flac")


def audio_cache_sidecar_key(prefix: str, source_id: object) -> str:
    """The FLAC validity sidecar: the cache key plus ``.json``."""

    return object_key(prefix, "analysis", "audio", f"{source_id}.flac.json")


def transcript_key(prefix: str, generation: int) -> str:
    """One transcript generation: ``analysis/transcript/gen-<n>.json``."""

    return object_key(prefix, "analysis", "transcript", f"gen-{generation}.json")


def captions_key(prefix: str, generation: int) -> str:
    """One captions generation: ``analysis/captions/gen-<n>.srt``."""

    return object_key(prefix, "analysis", "captions", f"gen-{generation}.srt")


def episode_toml_key(prefix: str) -> str:
    """The ``episode.toml`` object at a workspace prefix (training parity)."""

    return object_key(prefix, SPEC_NAME)


def is_generation_id(value: object) -> bool:
    """Whether ``value`` is a publish generation id (``uuid4().hex``).

    Markers (export/proxy sidecars, QC and Pensieve pointers) name their
    generation object; a tampered marker must never point a reader outside
    the generation prefix, so readers accept only this exact shape.
    """

    return (
        isinstance(value, str)
        and len(value) == 32
        and all(char in "0123456789abcdef" for char in value)
    )


# ------------------------------------------------------------ deliverable keys
#
# The exports-root twin of the workspace vocabulary above (Phase 3): rendered
# exports, browser proxies and the Pensieve handoff live under an ``exports/``
# prefix on the shared bucket. Media bytes always land at a unique generation
# key first; the sidecar/marker object at the final key is PUT last and is
# the only authority a reader resolves through, so an in-flight reader keeps
# reading the generation it resolved even after a proxy marker flips.

EXPORTS_KEY_PREFIX = "exports"
"""Every exports-root object key starts here (the bucket is shared)."""


def export_marker_key(episode_id: object, revision: int, name: str) -> str:
    """The export sidecar (publish marker): ``exports/<ep>/<rev>/<name>.json``."""

    return object_key(EXPORTS_KEY_PREFIX, str(episode_id), str(revision), f"{name}.json")


def export_media_key(
    episode_id: object, revision: int, name: str, generation: str
) -> str:
    """One export generation's media: ``exports/<ep>/<rev>/generations/<gen>/<name>``."""

    return object_key(
        EXPORTS_KEY_PREFIX,
        str(episode_id),
        str(revision),
        "generations",
        generation,
        name,
    )


def proxy_marker_key(episode_id: object, source_id: object) -> str:
    """The proxy sidecar (publish marker): ``exports/<ep>/proxies/<source>.json``."""

    return object_key(
        EXPORTS_KEY_PREFIX, str(episode_id), "proxies", f"{source_id}.json"
    )


def proxy_media_key(episode_id: object, source_id: object, generation: str) -> str:
    """One proxy generation's media: ``exports/<ep>/proxies/generations/<gen>/<source>.mp4``."""

    return object_key(
        EXPORTS_KEY_PREFIX,
        str(episode_id),
        "proxies",
        "generations",
        generation,
        f"{source_id}.mp4",
    )


def pensieve_slug_key(slug: str) -> str:
    """``exports/pensieve/<slug>``: one show's handoff keyspace."""

    return object_key(EXPORTS_KEY_PREFIX, "pensieve", slug)


def pensieve_file_key(slug: str, generation: str, relative_path: str) -> str:
    """One handoff file of a generation: ``exports/pensieve/<slug>/generations/<gen>/<path>``."""

    return object_key(
        EXPORTS_KEY_PREFIX, "pensieve", slug, "generations", generation, relative_path
    )


def pensieve_manifest_key(slug: str, generation: str) -> str:
    """The generation's ``manifest.json`` marker (object digests last)."""

    return pensieve_file_key(slug, generation, "manifest.json")


def pensieve_current_key(slug: str) -> str:
    """The handoff pointer object: ``exports/pensieve/<slug>/current``."""

    return object_key(EXPORTS_KEY_PREFIX, "pensieve", slug, "current")


def _qc_base_key(prefix: str, revision: int, label: str | None) -> str:
    parts = [prefix, "analysis", "edit", "qc", f"{revision:06d}"]
    if label is not None:
        parts.append(label)
    return object_key(prefix, *parts[1:])


def qc_file_key(
    prefix: str, revision: int, label: str | None, generation: str, name: str
) -> str:
    """One still of a QC generation below its ``qc/<rev>[/<label>]`` base."""

    return object_key(_qc_base_key(prefix, revision, label), "generations", generation, name)


def qc_manifest_key(prefix: str, revision: int, label: str | None, generation: str) -> str:
    """The QC generation's ``manifest.json`` marker (file digests)."""

    return qc_file_key(prefix, revision, label, generation, "manifest.json")


def qc_current_key(prefix: str, revision: int, label: str | None) -> str:
    """The QC pointer object: ``qc/<rev>[/<label>]/current`` holds the generation."""

    return object_key(_qc_base_key(prefix, revision, label), "current")


# ------------------------------------------------------------ models/runs keys
#
# The Phase 5 twins: model artifacts (worker download cache sources) live
# under ``models/`` mirroring their ``models_dir``-relative paths, and
# training run trees live under ``runs/`` mirroring ``runs_dir`` (``asd/`` and
# ``voice/`` subtrees). The bucket is shared, so every root owns exactly one
# top-level prefix (resources keys carry none - they start with a show id).

MODELS_KEY_PREFIX = "models"
RUNS_KEY_PREFIX = "runs"
"""Every models-/runs-root object key starts here (the bucket is shared)."""

#: Top-level key segments owned by a non-resources root. Resource keys start
#: with a show UUID (or ``.thumbs``/``.staging``), never one of these, which
#: is what lets a bucket-wide resources listing tell roots apart.
NON_RESOURCE_KEY_PREFIXES: frozenset[str] = frozenset(
    {DATASETS_KEY_PREFIX, EXPORTS_KEY_PREFIX, MODELS_KEY_PREFIX, RUNS_KEY_PREFIX}
)


def model_key(relative_path: str) -> str:
    """One model artifact: ``models/<models_dir-relative path>``."""

    return object_key(MODELS_KEY_PREFIX, relative_path)


def run_key(relative_path: str) -> str:
    """One training-run file: ``runs/<runs_dir-relative path>``."""

    return object_key(RUNS_KEY_PREFIX, relative_path)


def scratch_workspace_path(datasets_dir: Path, prefix: str) -> Path:
    """The local scratch path mirroring a workspace prefix.

    Scratch only - ffmpeg temporaries, materialized FLAC working copies and
    build staging - never an authoritative workspace location in s3 mode. The
    datasets volume still exists in Phase 2 (masters stay local until Tier 2),
    so scratch paths keep working there.
    """

    relative = workspace_relative(prefix)
    if not relative:
        return Path(datasets_dir)
    return Path(datasets_dir).joinpath(*relative.split("/"))


__all__ = [
    "DATASETS_KEY_PREFIX",
    "EXPORTS_KEY_PREFIX",
    "MODELS_KEY_PREFIX",
    "NON_RESOURCE_KEY_PREFIXES",
    "RUNS_KEY_PREFIX",
    "analysis_dir",
    "analysis_file",
    "analysis_key",
    "audio_cache_file",
    "audio_cache_key",
    "audio_cache_sidecar_key",
    "captions_key",
    "edit_dir",
    "episode_toml_key",
    "export_marker_key",
    "export_media_key",
    "find_episode_root",
    "is_generation_id",
    "job_dir",
    "labels_current_key",
    "labels_dir",
    "labels_file_key",
    "labels_manifest_key",
    "manifest_file",
    "manifest_key",
    "model_key",
    "object_key",
    "pensieve_current_key",
    "pensieve_file_key",
    "pensieve_manifest_key",
    "pensieve_slug_key",
    "proxy_file",
    "proxy_marker_key",
    "proxy_media_key",
    "qc_current_key",
    "qc_dir",
    "qc_file_key",
    "qc_manifest_key",
    "require_episode_root",
    "require_workspace",
    "resolve_workspace_prefix",
    "revision_file",
    "revision_key",
    "run_key",
    "scratch_workspace_path",
    "source_file",
    "thumbnail_file",
    "transcript_key",
    "workspace_prefix_for",
    "workspace_relative",
    "workspace_root",
]
