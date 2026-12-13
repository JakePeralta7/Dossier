"""Pure translation of a FilmCraft v19 project for the browser editor.

The canonical project on disk names host media paths; the browser must never
see one. :func:`forward_project` rewrites every media item to a virtual
``/files/<name>`` path from the session's immutable manifest and strips every
other host path; :func:`reverse_project` accepts only those names, restores the
canonical fields from the verified base bytes and rejects everything else.

Both directions are pure: bytes and plain JSON in, bytes out, no I/O and no
FastAPI. :func:`bind_media` builds the manifest once from the verified base
revision, so a session can never learn a name after it was opened.

The allowlist is the defense: a browser path is accepted only when its exact
name is bound in the session manifest, so a traversal, a scheme, a UNC share,
a drive letter or an unknown name all fail the same 422.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from app.core.exceptions import InvalidOperationError, TranslationError

PROJECT_FORMAT = "filmcraft.project"
"""The only project format this build translates (FilmCraft 0.21.1)."""

PROJECT_SCHEMA_VERSION = 19
"""The only project schema this build translates."""

FILES_PREFIX = "/files/"
"""The virtual media prefix the host page maps to the session media route."""

BUNDLE_FILES_PREFIX = "files/"
"""The bundle folder a downloaded desktop project resolves its media from.

A desktop build takes a stored *relative* path from the project file's own
folder, so the bundle's project embeds ``files/<name>`` (no leading slash) and
the archive carries the same names under ``files/`` beside it.
"""

KNOWN_TOP_LEVEL = frozenset({"format", "schema_version", "generator", "project", "view"})
"""The v19 top-level keys; anything else is rejected in both directions."""

_REQUIRED_TOP_LEVEL = frozenset({"format", "schema_version", "project"})
_DRIVE = re.compile(r"^[A-Za-z]:[\\/]")
_FILE_SCHEME = re.compile(r"^file:", re.IGNORECASE)
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
# Names are one URL segment; the generator stays far below this bound.
_MAX_NAME_CHARS = 255


@dataclass(frozen=True, slots=True)
class MediaBinding:
    """One immutable name -> canonical media fact recorded for a session.

    ``canonical_path`` is the path the canonical project used for this media
    (the ``saved_media_paths`` override when one exists). One name may be
    shared by several canonical items; the reverse pass restores each item
    from its own verified base item, so the manifest deliberately records no
    single item id. ``proxy_json`` and ``identity_json`` are the canonical
    item's ``proxy``/``identity`` fields as JSON text, kept so the manifest
    itself records everything the name maps back to.
    """

    name: str
    canonical_path: str
    kind: str
    proxy_json: str
    identity_json: str


class _DuplicateKey(Exception):
    """A JSON object repeated a key; the key itself is never echoed."""


# --------------------------------------------------------------------- manifest


def bind_media(
    canonical: bytes, catalog: Mapping[str, tuple[str, str]]
) -> dict[str, MediaBinding]:
    """Record one binding per canonical media item, keyed by virtual name.

    ``catalog`` maps a canonical media path to ``(virtual name, kind)`` for
    every media the session serves. A canonical media item that names no
    catalog entry, or two items that resolve to one name, raise
    :class:`TranslationError`: a browser copy that cannot be saved back is
    never produced.
    """

    document = _parse_canonical(canonical)
    project = document["project"]
    assert isinstance(project, dict)
    items = project.get("items")
    saved = project.get("saved_media_paths")
    by_path: dict[str, tuple[str, str]] = {}
    for path, catalog_entry in catalog.items():
        # One name per canonical path, first in the session's source-then-
        # resource order. Two resources may share one content-addressed blob;
        # the unchosen name simply has no translation binding.
        by_path.setdefault(_normalize(path), catalog_entry)
    bindings: dict[str, MediaBinding] = {}
    for key, item in _items(items, canonical=True):
        media = _media_payload(item)
        if media is None:
            continue
        effective = _saved_media_path(saved, key) or _canonical_file_path(media)
        entry = by_path.get(_normalize(effective))
        if entry is None:
            raise TranslationError(
                "the canonical project references media that is not in the "
                "editor session"
            )
        name, kind = entry
        if name in bindings:
            # The same media imported twice: one binding is enough, because
            # the reverse pass restores each item from its own base item.
            continue
        bindings[name] = MediaBinding(
            name=name,
            canonical_path=effective,
            kind=kind,
            proxy_json=_json(media.get("proxy")),
            identity_json=_json(media.get("identity")),
        )
    return bindings


# --------------------------------------------------------------------- forward


def forward_project(
    canonical: bytes,
    bindings: Mapping[str, MediaBinding],
    *,
    host_roots: Sequence[str] = (),
) -> bytes:
    """Translate canonical v19 bytes into a host-path-free browser project.

    Every media item's ``File.path`` becomes ``/files/<name>`` (with ``proxy``
    and ``identity`` cleared and ``info`` preserved), ``saved_media_paths`` is
    removed and ``root``/``scratch``/``ingest.destination`` and any other
    absolute path under ``settings`` or ``view`` are cleared. A final recursive
    scan rejects anything that still looks like a host path instead of
    returning it.
    """

    document = _parse_canonical(canonical)
    by_path = _bindings_by_path(bindings)
    project = document["project"]
    assert isinstance(project, dict)
    saved = project.get("saved_media_paths")
    for key, item in _items(project.get("items"), canonical=True):
        media = _media_payload(item)
        if media is None:
            continue
        effective = _saved_media_path(saved, key) or _canonical_file_path(media)
        binding = by_path.get(_normalize(effective))
        if binding is None:
            raise TranslationError(
                "the canonical project references media that is not in the "
                "editor session"
            )
        file = media.get("File")
        assert isinstance(file, dict)
        file["path"] = FILES_PREFIX + binding.name
        # The browser never sees canonical file identity or a proxy path.
        # Remove the keys instead of nulling them: FilmCraft's v19 parser
        # rejects an explicit `identity: null` (and a `proxy: null` added to an
        # item that omitted it), so omission is the only parseable form.
        media.pop("proxy", None)
        media.pop("identity", None)
    project.pop("saved_media_paths", None)
    # `project.root` is an item tree, not a path: preserve it (the reverse
    # restores the canonical tree anyway). `settings.scratch` is a ScratchDisks
    # struct whose four fields are paths; null the values but keep the struct,
    # because FilmCraft rejects a string where it expects the struct.
    settings = project.get("settings")
    if isinstance(settings, dict):
        scratch = settings.get("scratch")
        if isinstance(scratch, dict):
            settings["scratch"] = {key: None for key in scratch}
        ingest = settings.get("ingest")
        if isinstance(ingest, dict) and "destination" in ingest:
            ingest["destination"] = None
        project["settings"] = _clear_paths(settings, by_path, host_roots)
    view = document.get("view")
    if isinstance(view, dict | list):
        document["view"] = _clear_paths(view, by_path, host_roots)
    _reject_host_paths(document, host_roots)
    return _dump(document)


def desktop_project(
    canonical: bytes,
    bindings: Mapping[str, MediaBinding],
    *,
    host_roots: Sequence[str] = (),
) -> bytes:
    """The head project as a desktop build opens it from a bundle folder.

    It is the browser translation with every *path-typed* virtual name made
    relative: the media items' ``File.path`` values (and the settings/view
    containers the forward pass rewrites), so ``/files/<name>`` becomes
    ``files/<name>``. A desktop build opens a stored relative path from the
    project file's own folder (an absolute one names a host path), so a project
    saved beside its ``files/`` folder opens directly after the archive is
    extracted. Everything else - the names, the cleared host paths, the removed
    ``saved_media_paths`` fallback, and every label or caption that merely
    starts with ``/files/`` - is the browser's.
    """

    document = _loads(
        forward_project(canonical, bindings, host_roots=host_roots), canonical=False
    )
    project = document["project"]
    assert isinstance(project, dict)
    for _, item in _items(project.get("items"), canonical=False):
        media = _media_payload(item)
        if media is None:
            continue
        file = media.get("File")
        if isinstance(file, dict) and isinstance(file.get("path"), str):
            file["path"] = _bundle_relative(file["path"])
    # `settings` and `view` are the only other containers the forward pass
    # rewrites known media paths in; user text lives in items and is untouched.
    settings = project.get("settings")
    if isinstance(settings, dict | list):
        project["settings"] = _reroot_paths(settings)
    view = document.get("view")
    if isinstance(view, dict | list):
        document["view"] = _reroot_paths(view)
    return _dump(document)


# --------------------------------------------------------------------- reverse


def reverse_project(
    browser: bytes,
    bindings: Mapping[str, MediaBinding],
    base: bytes,
    *,
    host_roots: Sequence[str] = (),
) -> bytes:
    """Translate saved browser or desktop bytes into a canonical v19 project.

    Only ``/files/<name>`` (the browser) or ``files/<name>`` (the desktop
    bundle, which resolves the same names from its own folder) with a name
    bound in ``bindings`` is accepted; each is rewritten to the canonical item
    path and its machine-specific records (``proxy``, ``identity``,
    ``last_read``, ``proxy_made_from``) are taken from the verified base item.
    ``saved_media_paths``, ``root``, ``scratch``, ``ingest.destination`` and every
    other stripped path are restored from ``base``, never from the browser or
    the desktop copy.
    """

    document = _loads(browser, canonical=False)
    base_document = _parse_canonical(base)
    schema = base_document["schema_version"]
    _require_document(document, schema=schema, canonical=False)
    project = document["project"]
    base_project = base_document["project"]
    assert isinstance(project, dict)
    assert isinstance(base_project, dict)
    # A desktop build writes each media's absolute location beside its relative
    # path (``saved_media_paths``), i.e. paths on the operator's own machine.
    # The canonical values come from the verified base, so the field is dropped
    # before the path scan instead of being validated against it.
    project.pop("saved_media_paths", None)
    _reject_browser_paths(document, host_roots)
    base_items = base_project.get("items")
    base_items = base_items if isinstance(base_items, dict) else {}
    base_saved = base_project.get("saved_media_paths")
    for key, item in _items(project.get("items"), canonical=False):
        media = _media_payload(item)
        if media is None:
            continue
        if isinstance(item, dict) and "id" in item and str(item["id"]) != str(key):
            raise _invalid("a media item id does not match its project key")
        name = _virtual_name(_browser_file_path(media))
        binding = bindings.get(name)
        if binding is None:
            raise _invalid("the project names media outside the editor session")
        base_item = base_items.get(str(key))
        base_media = _media_payload(base_item) if base_item is not None else None
        if not isinstance(base_item, dict) or base_media is None:
            raise _invalid(
                "the project has a media item the canonical project does not"
            )
        base_effective = _saved_media_path(
            base_saved, key
        ) or _canonical_file_path(base_media)
        if _normalize(base_effective) != _normalize(binding.canonical_path):
            raise _invalid("the project media does not match the canonical item")
        file = media.get("File")
        assert isinstance(file, dict)
        file["path"] = _canonical_file_path(base_media)
        # Machine-specific records never travel with an edit: the one that
        # describes this server's copy (or its absence) wins.
        for field in ("proxy", "identity", "last_read", "proxy_made_from"):
            if field in base_media:
                media[field] = _copy(base_media[field])
            else:
                media.pop(field, None)
    _restore_canonical_fields(project, base_project)
    base_view = base_document.get("view")
    if base_view is not None:
        document["view"] = _restore_paths(document.get("view"), base_view)
    _reject_leftover_names(document)
    return _dump(document)


# ---------------------------------------------------------------------- parsing


def _loads(content: bytes, *, canonical: bool) -> dict[str, Any]:
    """Parse one JSON object; duplicate keys and non-objects are rejected."""

    error = _untranslatable if canonical else _invalid
    try:
        parsed: Any = json.loads(
            content,
            object_pairs_hook=_no_duplicates,
            parse_constant=_reject_constant,
        )
    except _DuplicateKey:
        raise error("the project has duplicate object keys") from None
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise error("the project is not valid JSON") from None
    if not isinstance(parsed, dict):
        raise error("the project must be a JSON object")
    return parsed


def _parse_canonical(content: bytes) -> dict[str, Any]:
    """Parse the canonical base and require the translatable v19 shape."""

    document = _loads(content, canonical=True)
    _require_document(document, schema=PROJECT_SCHEMA_VERSION, canonical=True)
    return document


def _require_document(
    document: Mapping[str, Any], *, schema: int, canonical: bool
) -> None:
    """Reject unknown/missing top-level keys, a wrong format or schema."""

    error = _untranslatable if canonical else _invalid
    if set(document) - KNOWN_TOP_LEVEL:
        raise error("the project has an unknown top-level key")
    if _REQUIRED_TOP_LEVEL - set(document):
        raise error("the project is missing a required top-level key")
    if document.get("format") != PROJECT_FORMAT:
        raise error("the project format is not filmcraft.project")
    if document.get("schema_version") != schema:
        raise error("the project schema_version is not the expected one")
    if not isinstance(document.get("project"), dict):
        raise error("the project has no 'project' object")


def _no_duplicates(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKey
        result[key] = value
    return result


def _reject_constant(value: str) -> Any:
    """``NaN``/``Infinity`` are not JSON and would break the canonical writer."""

    raise ValueError(f"non-finite JSON constant {value!r}")


def _dump(document: Mapping[str, Any]) -> bytes:
    return json.dumps(
        document, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


# ---------------------------------------------------------------------- shape


def _items(items: Any, *, canonical: bool) -> Iterable[tuple[str, Any]]:
    """The v19 ``project.items`` object as (id string, item) pairs."""

    if items is None:
        return ()
    if not isinstance(items, dict):
        if canonical:
            raise _untranslatable("the project items are not an object")
        raise _invalid("the project items are not an object")
    return ((str(key), value) for key, value in items.items())


def _media_payload(item: Any) -> dict[str, Any] | None:
    """``item.kind.Media.media`` when the item is a media item, else None."""

    if not isinstance(item, dict):
        return None
    kind = item.get("kind")
    if not isinstance(kind, dict):
        return None
    media_kind = kind.get("Media")
    if not isinstance(media_kind, dict):
        return None
    media = media_kind.get("media")
    return media if isinstance(media, dict) else None


def _canonical_file_path(media: Mapping[str, Any]) -> str:
    file = media.get("File")
    path = file.get("path") if isinstance(file, dict) else None
    if not isinstance(path, str) or not path:
        raise _untranslatable("a canonical media item has no file path")
    return path


def _browser_file_path(media: Mapping[str, Any]) -> str:
    file = media.get("File")
    path = file.get("path") if isinstance(file, dict) else None
    if not isinstance(path, str) or not path:
        raise _invalid("a media item has no file path")
    return path


def _virtual_name(raw: str) -> str:
    """The name of one ``/files/<name>`` (or bundle ``files/<name>``) value.

    A desktop bundle's project names the same session files relative to itself,
    so both spellings resolve to the one virtual name and the manifest stays
    the only allowlist. An arbitrary relative path ("media/x.mov") or an
    absolute one is refused exactly as before.
    """

    for prefix in (FILES_PREFIX, BUNDLE_FILES_PREFIX):
        if raw.startswith(prefix):
            name = raw[len(prefix) :]
            break
    else:
        raise _invalid("a media path is not a /files/ name")
    unsafe = (
        not name
        or len(name) > _MAX_NAME_CHARS
        or name in {".", ".."}
        or "/" in name
        or "\\" in name
        or ":" in name
        or ".." in name
        or _CONTROL.search(name) is not None
        or name != name.strip()
    )
    if unsafe:
        raise _invalid("a media name is not a plain virtual file name")
    return name


def _saved_media_path(saved: Any, key: str) -> str | None:
    """The ``saved_media_paths`` override for one item, when it is a string."""

    if not isinstance(saved, dict):
        return None
    entry = saved.get(str(key))
    if not isinstance(entry, dict):
        return None
    value = entry.get("media")
    return value if isinstance(value, str) and value else None


def _normalize(path: str) -> str:
    """Case- and separator-insensitive comparison key for a host path."""

    return os.path.normcase(os.path.normpath(path))


def _bindings_by_path(
    bindings: Mapping[str, MediaBinding],
) -> dict[str, MediaBinding]:
    by_path: dict[str, MediaBinding] = {}
    for binding in bindings.values():
        # Same policy as the manifest: one name per canonical path, first wins.
        by_path.setdefault(_normalize(binding.canonical_path), binding)
    return by_path


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _copy(value: Any) -> Any:
    """A deep copy of parsed JSON, so a base value is never aliased."""

    return json.loads(json.dumps(value))


# --------------------------------------------------------------------- paths


def _reroot_paths(value: Any) -> Any:
    """Rewrite the virtual media names of one path container, recursively."""

    if isinstance(value, dict):
        return {key: _reroot_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_reroot_paths(item) for item in value]
    if isinstance(value, str):
        return _bundle_relative(value)
    return value


def _bundle_relative(path: str) -> str:
    """One virtual media path in its bundle-relative spelling."""

    if path.startswith(FILES_PREFIX):
        return BUNDLE_FILES_PREFIX + path[len(FILES_PREFIX) :]
    return path


def _is_absolute_path(value: str) -> bool:
    """Whether a *path-typed* string is absolute: drive, UNC, ``file:`` or ``/``."""

    return bool(
        _DRIVE.match(value)
        or value.startswith("\\\\")
        or value.startswith("/")
        or _FILE_SCHEME.match(value)
    )


def _contains_host_root(value: str, host_roots: Sequence[str]) -> bool:
    """Whether any string contains one of the configured host roots.

    This is the guarantee that matters for user text: a caption is free to say
    ``/sighs`` or ``C:\\take 2``, but the bytes can never carry a real storage
    root. Both sides are case-folded the same way (on Windows ``normcase`` also
    unifies separators).
    """

    folded = os.path.normcase(value)
    return any(root and os.path.normcase(root) in folded for root in host_roots)


def _clear_paths(
    value: Any,
    by_path: Mapping[str, MediaBinding],
    host_roots: Sequence[str],
) -> Any:
    """Rewrite known media paths and clear every other host path to null."""

    if isinstance(value, dict):
        return {
            key: _clear_paths(item, by_path, host_roots)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_clear_paths(item, by_path, host_roots) for item in value]
    if (
        isinstance(value, str)
        and not value.startswith(FILES_PREFIX)
        and (
            _is_absolute_path(value)
            or _contains_host_root(value, host_roots)
        )
    ):
        binding = by_path.get(_normalize(value))
        return FILES_PREFIX + binding.name if binding is not None else None
    return value


def _strings(value: Any) -> Iterable[str]:
    """Every string in a JSON tree."""

    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _reject_host_paths(
    document: Mapping[str, Any], host_roots: Sequence[str]
) -> None:
    """Defense in depth: never return bytes that carry a real host root."""

    for value in _strings(document):
        if _contains_host_root(value, host_roots):
            raise _untranslatable(
                "the canonical project still contains a host path after translation"
            )


def _reject_browser_paths(
    document: Mapping[str, Any], host_roots: Sequence[str]
) -> None:
    """Reject real host roots anywhere and host paths in path-typed fields.

    User text is not a path: a caption ``/sighs`` or a label ``C:\\take 2`` is
    kept. Only fields the forward pass treats as paths (media file/proxy,
    ``saved_media_paths``, settings and view) are checked strictly. ``root`` is
    an item tree and is restored from the base, so bin names there are not
    paths and are never trusted (a bin called ``/`` must not fail the save).
    """

    for value in _strings(document):
        if _contains_host_root(value, host_roots):
            raise _invalid("the project contains a host path")
    project = document.get("project")
    if isinstance(project, dict):
        _reject_absolute_paths(project.get("saved_media_paths"))
        _reject_absolute_paths(project.get("settings"))
        items = project.get("items")
        if isinstance(items, dict):
            for item in items.values():
                media = _media_payload(item)
                if media is not None:
                    _reject_absolute_paths(media.get("proxy"))
    _reject_absolute_paths(document.get("view"))


def _reject_absolute_paths(value: Any) -> None:
    """A path-typed field may not carry an absolute host path.

    ``/files/`` names are the editor's own namespace, not host paths; they are
    handled (or discarded) by the media walk.
    """

    for item in _strings(value):
        if _is_absolute_path(item) and not item.startswith(FILES_PREFIX):
            raise _invalid("the project has a host path in a path field")


def _reject_leftover_names(document: Mapping[str, Any]) -> None:
    """A virtual name left in a path field would corrupt the canonical project."""

    project = document.get("project")
    if isinstance(project, dict):
        _reject_name_strings(project.get("settings"))
    _reject_name_strings(document.get("view"))


def _reject_name_strings(value: Any) -> None:
    for item in _strings(value):
        if item.startswith(FILES_PREFIX) or item.startswith(BUNDLE_FILES_PREFIX):
            raise _invalid("the project still names a virtual media file")


# ------------------------------------------------------------------ restoring


def _restore_canonical_fields(
    project: dict[str, Any], base_project: Mapping[str, Any]
) -> None:
    """Put the stripped project fields back exactly as the base had them."""

    for key in ("root", "saved_media_paths"):
        if key in base_project:
            project[key] = _copy(base_project[key])
        else:
            project.pop(key, None)
    base_settings = base_project.get("settings")
    if isinstance(base_settings, dict):
        settings = project.get("settings")
        if not isinstance(settings, dict):
            settings = {}
            project["settings"] = settings
        project["settings"] = _restore_paths(settings, base_settings)


def _restore_paths(current: Any, canonical: Any) -> Any:
    """Overlay every host-path leaf of ``canonical`` onto ``current``.

    Only path leaves are restored: the browser's other edits to settings and
    view state survive, while a path the forward pass cleared (or removed)
    comes back from the verified base.
    """

    if isinstance(canonical, str) and _is_absolute_path(canonical):
        return canonical
    if isinstance(canonical, dict):
        mapping_target = current if isinstance(current, dict) else {}
        for key, value in canonical.items():
            if key in mapping_target:
                mapping_target[key] = _restore_paths(mapping_target[key], value)
            elif _contains_host_path(value):
                mapping_target[key] = _restore_paths(None, value)
        return mapping_target
    if isinstance(canonical, list):
        list_target = current if isinstance(current, list) else []
        for index, value in enumerate(canonical):
            if index < len(list_target):
                list_target[index] = _restore_paths(list_target[index], value)
            elif _contains_host_path(value):
                list_target.append(_restore_paths(None, value))
        return list_target
    return current


def _contains_host_path(value: Any) -> bool:
    return any(_is_absolute_path(item) for item in _strings(value))


# ---------------------------------------------------------------------- errors


def _invalid(message: str) -> InvalidOperationError:
    return InvalidOperationError(message)


def _untranslatable(message: str) -> TranslationError:
    return TranslationError(message)


__all__ = [
    "BUNDLE_FILES_PREFIX",
    "FILES_PREFIX",
    "KNOWN_TOP_LEVEL",
    "PROJECT_FORMAT",
    "PROJECT_SCHEMA_VERSION",
    "MediaBinding",
    "bind_media",
    "desktop_project",
    "forward_project",
    "reverse_project",
]
