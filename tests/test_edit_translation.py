"""Pure browser translation: forward sanitizes, reverse allowlists.

The canonical fixture models a real FilmCraft 0.21.1 v19 project: ``items`` is
an object keyed by id strings, media lives under ``kind.Media.media`` with a
``File.path``, ``proxy`` and ``identity``, ``saved_media_paths`` overrides an
item's media, and settings carry scratch/ingest/LUT paths.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.core.exceptions import InvalidOperationError, TranslationError
from app.edit.translation import (
    FILES_PREFIX,
    MediaBinding,
    bind_media,
    desktop_project,
    forward_project,
    reverse_project,
)

DATASETS = Path("D:/dossier-data")
RESOURCES = Path("E:/dossier-resources")
WORKSPACE = DATASETS / "episodes" / "ep-one"
CAM = WORKSPACE / "media" / "cam0.mp4"
MIC_ORIGINAL = WORKSPACE / "media" / "mic-original.wav"
MIC = WORKSPACE / "media" / "mic.wav"
BRAND = RESOURCES / "shows" / "brand.png"

CAM_NAME = "ds-0123456789abcdef-1-cam0.mp4"
MIC_NAME = "ds-0123456789abcdef-2-mic.wav"

CATALOG: dict[str, tuple[str, str]] = {
    str(CAM): (CAM_NAME, "angle"),
    str(MIC): (MIC_NAME, "audio"),
}

PROXY = {
    "File": {"path": str(WORKSPACE / "media" / "proxies" / "cam0.mp4")},
    "info": {"width": 640, "height": 360},
}
IDENTITY = {"size": 12345, "fingerprint": "sha256:abc"}


def canonical_project() -> dict[str, Any]:
    """The v19 document a worker build would save, with host paths everywhere."""

    return {
        "format": "filmcraft.project",
        "schema_version": 19,
        "generator": {"name": "FilmCraft", "version": "0.21.1"},
        "project": {
            "name": "Episode One",
            "settings": {
                # Real v19 shape: ScratchDisks is a struct of four paths, not a
                # single string; FilmCraft rejects a string here.
                "scratch": {
                    "captured": str(DATASETS / "scratch"),
                    "videoPreviews": None,
                    "audioPreviews": None,
                    "autoSave": str(DATASETS / "autosave"),
                },
                "ingest": {"destination": str(DATASETS / "ingest"), "copy": True},
                "lut": str(DATASETS / "luts" / "show.cube"),
                "frame_rate": 29.97,
                "audio": {"rate": 48_000},
            },
            # Real v19 shape: root is an item tree, not a path.
            "root": {"id": 0, "name": "root", "children": [{"Item": 1}, {"Item": 4}]},
            "items": {
                "1": {
                    "id": 1,
                    "name": "cam0",
                    "label": "A cam",
                    "metadata": {"note": "keep me"},
                    "created": "2026-12-01T10:00:00Z",
                    "kind": {
                        "Media": {
                            "media": {
                                "File": {"path": str(CAM), "kind": "video"},
                                "info": {
                                    "duration": 12.5,
                                    "width": 1920,
                                    "height": 1080,
                                },
                                "proxy": PROXY,
                                "identity": IDENTITY,
                            }
                        }
                    },
                },
                "4": {
                    "id": 4,
                    "name": "mic",
                    "label": "Lav",
                    "metadata": {},
                    "created": "2026-12-01T10:01:00Z",
                    "kind": {
                        "Media": {
                            "media": {
                                "File": {"path": str(MIC_ORIGINAL)},
                                "info": {"duration": 12.5, "channels": 2},
                                "proxy": None,
                                "identity": None,
                            }
                        }
                    },
                },
                "9": {
                    "id": 9,
                    "name": "Title",
                    "kind": {"Title": {"text": "Hello", "font": "Inter"}},
                },
            },
            "next_id": 10,
            "saved_media_paths": {
                "1": {"media": str(CAM)},
                "4": {"media": str(MIC)},
            },
            "sequence": {
                "id": 2,
                "name": "Program",
                "tracks": [
                    {
                        "id": 3,
                        "kind": "video",
                        "clips": [
                            {
                                "id": 5,
                                "item": 1,
                                "start": 0,
                                "duration": 254_016_000_000,
                                "effects": [
                                    {"id": "motion", "params": {"scale": 100}}
                                ],
                                "captions": [
                                    {"id": 6, "text": "one", "start": 0, "end": 10}
                                ],
                            }
                        ],
                    }
                ],
            },
        },
        "view": {
            "zoom": 1.5,
            "selection": [1, 4],
            "recent": str(WORKSPACE),
            "panel": {"scroll": 12},
        },
    }


def dumps(document: Any) -> bytes:
    return json.dumps(document).encode("utf-8")


def canonical_bytes(**overrides: Any) -> bytes:
    document = canonical_project()
    document.update(overrides)
    return dumps(document)


def bindings() -> dict[str, MediaBinding]:
    return bind_media(canonical_bytes(), CATALOG)


def browser_document() -> dict[str, Any]:
    return json.loads(forward_project(canonical_bytes(), bindings()))


def media_of(document: dict[str, Any], item: str) -> dict[str, Any]:
    return document["project"]["items"][item]["kind"]["Media"]["media"]


# ------------------------------------------------------------------ bind_media


def test_bind_media_records_the_canonical_item_facts() -> None:
    manifest = bindings()

    assert set(manifest) == {CAM_NAME, MIC_NAME}
    cam = manifest[CAM_NAME]
    assert cam.kind == "angle"
    assert cam.canonical_path == str(CAM)
    assert json.loads(cam.proxy_json) == PROXY
    assert json.loads(cam.identity_json) == IDENTITY
    # The override names the actual file for item 4, not its stale File.path.
    assert manifest[MIC_NAME].canonical_path == str(MIC)


def test_bind_media_rejects_media_without_a_session_name() -> None:
    with pytest.raises(TranslationError) as raised:
        bind_media(canonical_bytes(), {str(CAM): (CAM_NAME, "angle")})
    assert str(MIC) not in str(raised.value)


def test_bind_media_keeps_the_first_name_for_one_path() -> None:
    catalog = {
        str(CAM): (CAM_NAME, "angle"),
        # A second spelling that normalizes to the same host path.
        str(CAM) + "/.": ("ds-ffffffffffffffff-1-cam0.mp4", "angle"),
        str(MIC): (MIC_NAME, "audio"),
    }

    manifest = bind_media(canonical_bytes(), catalog)

    assert manifest[CAM_NAME].canonical_path == str(CAM)
    assert "ds-ffffffffffffffff-1-cam0.mp4" not in manifest


def test_bind_media_allows_two_items_for_one_name() -> None:
    document = canonical_project()
    items = document["project"]["items"]
    items["7"] = json.loads(json.dumps(items["1"]))
    items["7"]["id"] = 7
    document["project"]["saved_media_paths"]["7"] = {"media": str(CAM)}
    base = dumps(document)

    manifest = bind_media(base, CATALOG)

    assert set(manifest) == {CAM_NAME, MIC_NAME}
    translated = json.loads(forward_project(base, manifest))
    assert media_of(translated, "1")["File"]["path"] == FILES_PREFIX + CAM_NAME
    assert media_of(translated, "7")["File"]["path"] == FILES_PREFIX + CAM_NAME

    restored = json.loads(reverse_project(dumps(translated), manifest, base))
    original = json.loads(base)
    for item in ("1", "7"):
        assert restored["project"]["items"][item]["kind"]["Media"]["media"] == (
            original["project"]["items"][item]["kind"]["Media"]["media"]
        )


# --------------------------------------------------------------------- forward


def test_forward_removes_every_host_path() -> None:
    translated = forward_project(canonical_bytes(), bindings())
    text = translated.decode("utf-8")
    for host_path in (
        str(CAM),
        str(MIC),
        str(MIC_ORIGINAL),
        str(WORKSPACE),
        str(DATASETS),
        str(RESOURCES),
    ):
        assert host_path not in text
    assert "D:/dossier-data" not in text
    assert "E:/dossier-resources" not in text

    document = json.loads(translated)
    project = document["project"]
    assert "saved_media_paths" not in project
    # The item tree is preserved; the ScratchDisks struct keeps its keys but
    # every path value is null, so FilmCraft can still parse it.
    assert project["root"] == {
        "id": 0,
        "name": "root",
        "children": [{"Item": 1}, {"Item": 4}],
    }
    assert project["settings"]["scratch"] == {
        "captured": None,
        "videoPreviews": None,
        "audioPreviews": None,
        "autoSave": None,
    }
    assert project["settings"]["ingest"]["destination"] is None
    # An unknown path-like setting is cleared, not returned.
    assert project["settings"]["lut"] is None
    # Non-path settings survive.
    assert project["settings"]["frame_rate"] == 29.97
    assert project["settings"]["ingest"]["copy"] is True
    assert document["view"]["recent"] is None
    assert document["view"]["zoom"] == 1.5


def test_forward_maps_each_media_item_to_a_unique_virtual_name() -> None:
    document = browser_document()

    paths = [
        media_of(document, item)["File"]["path"] for item in ("1", "4")
    ]
    assert paths == [FILES_PREFIX + CAM_NAME, FILES_PREFIX + MIC_NAME]
    assert len(set(paths)) == 2
    for path in paths:
        assert path.startswith(FILES_PREFIX)
        assert "/" not in path[len(FILES_PREFIX) :]
        assert "\\" not in path
        assert ".." not in path


def test_forward_preserves_ids_times_effects_captions_and_view() -> None:
    source = canonical_project()
    document = browser_document()

    assert document["project"]["sequence"] == source["project"]["sequence"]
    assert document["project"]["next_id"] == source["project"]["next_id"]
    assert document["view"] == {
        **source["view"],
        "recent": None,
    }
    for item in ("1", "4", "9"):
        assert document["project"]["items"][item]["id"] == (
            source["project"]["items"][item]["id"]
        )
        assert document["project"]["items"][item]["name"] == (
            source["project"]["items"][item]["name"]
        )
        assert document["project"]["items"][item].get("created") == (
            source["project"]["items"][item].get("created")
        )
    # metadata and probe info are not host data: they stay for the editor.
    assert document["project"]["items"]["1"]["metadata"] == {"note": "keep me"}
    assert media_of(document, "1")["info"] == {
        "duration": 12.5,
        "width": 1920,
        "height": 1080,
    }
    assert "proxy" not in media_of(document, "1")
    assert "identity" not in media_of(document, "1")
    # Item 4 carried explicit nulls: v19 rejects `identity: null` and a
    # `proxy: null` added to a media item, so both keys must be gone.
    assert "proxy" not in media_of(document, "4")
    assert "identity" not in media_of(document, "4")


def test_forward_rejects_untranslatable_media() -> None:
    document = canonical_project()
    item = document["project"]["items"]["1"]
    item["kind"]["Media"]["media"]["File"]["path"] = str(
        RESOURCES / "shows" / "brand.png"
    )
    document["project"]["saved_media_paths"]["1"] = {
        "media": str(RESOURCES / "shows" / "brand.png")
    }

    with pytest.raises(TranslationError) as raised:
        forward_project(dumps(document), bindings())
    assert str(BRAND) not in str(raised.value)


def test_forward_rejects_a_host_path_it_cannot_sanitize() -> None:
    document = canonical_project()
    document["project"]["items"]["9"]["metadata"] = {"source": str(CAM)}

    with pytest.raises(TranslationError) as raised:
        forward_project(
            dumps(document), bindings(), host_roots=[str(DATASETS), str(RESOURCES)]
        )
    assert str(CAM) not in str(raised.value)


def test_forward_keeps_user_text_that_looks_like_a_path() -> None:
    document = canonical_project()
    document["project"]["items"]["1"]["label"] = "C:\\take 2"
    document["project"]["sequence"]["tracks"][0]["clips"][0]["captions"][0][
        "text"
    ] = "/sighs"
    base = dumps(document)
    manifest = bind_media(base, CATALOG)
    roots = [str(DATASETS), str(RESOURCES)]

    translated = forward_project(base, manifest, host_roots=roots)
    browser = json.loads(translated)
    assert browser["project"]["items"]["1"]["label"] == "C:\\take 2"
    assert (
        browser["project"]["sequence"]["tracks"][0]["clips"][0]["captions"][0][
            "text"
        ]
        == "/sighs"
    )

    restored = json.loads(
        reverse_project(translated, manifest, base, host_roots=roots)
    )
    assert restored == json.loads(base)


@pytest.mark.parametrize(
    "document",
    [
        pytest.param(
            {"format": "filmcraft.project", "schema_version": 19}, id="no-project"
        ),
        pytest.param(
            {
                "format": "filmcraft",
                "schema_version": 19,
                "project": {"items": {}},
            },
            id="wrong-format",
        ),
        pytest.param(
            {
                "format": "filmcraft.project",
                "schema_version": 18,
                "project": {"items": {}},
            },
            id="wrong-schema",
        ),
        pytest.param(
            {
                "format": "filmcraft.project",
                "schema_version": 19,
                "project": {"items": {}},
                "extra": True,
            },
            id="unknown-key",
        ),
    ],
)
def test_forward_rejects_a_shape_it_cannot_translate(document: Any) -> None:
    with pytest.raises(TranslationError):
        forward_project(dumps(document), {})


# --------------------------------------------------------------------- reverse


def test_reverse_round_trips_to_the_canonical_document() -> None:
    base = canonical_bytes()
    manifest = bind_media(base, CATALOG)

    translated = forward_project(base, manifest)
    restored = reverse_project(translated, manifest, base)

    assert json.loads(restored) == json.loads(base)
    # The restored bytes carry the canonical media path again (not /files/).
    restored_media = json.loads(restored)["project"]["items"]["1"]["kind"]
    assert restored_media["Media"]["media"]["File"]["path"] == str(CAM)


def test_desktop_project_round_trips_through_reverse() -> None:
    """The bundle's own project saves back as the same canonical project."""

    document = canonical_project()
    # User text is not a path: a label or caption may start with /files/.
    document["project"]["items"]["1"]["metadata"]["note"] = "/files/keep me"
    document["project"]["sequence"]["tracks"][0]["clips"][0]["captions"][0][
        "text"
    ] = "/files/sighs"
    base = dumps(document)
    manifest = bind_media(base, CATALOG)

    desktop = desktop_project(base, manifest)
    bundle = json.loads(desktop)
    assert media_of(bundle, "1")["File"]["path"] == f"files/{CAM_NAME}"
    assert media_of(bundle, "4")["File"]["path"] == f"files/{MIC_NAME}"
    # Only path-typed fields are re-rooted; user text keeps its spelling.
    assert bundle["project"]["items"]["1"]["metadata"]["note"] == "/files/keep me"
    assert (
        bundle["project"]["sequence"]["tracks"][0]["clips"][0]["captions"][0]["text"]
        == "/files/sighs"
    )

    restored = json.loads(reverse_project(desktop, manifest, base))

    assert restored == json.loads(base)
    assert media_of(restored, "1")["File"]["path"] == str(CAM)
    assert media_of(restored, "4")["File"]["path"] == str(MIC_ORIGINAL)


def test_reverse_accepts_the_fallbacks_a_desktop_save_adds() -> None:
    """A desktop build writes absolute fallbacks and read records; drop them."""

    base = canonical_bytes()
    manifest = bind_media(base, CATALOG)
    document = json.loads(desktop_project(base, manifest))
    operator = "C:/Users/op/Downloads/episode"
    document["project"]["saved_media_paths"] = {
        "1": {"media": f"{operator}/files/{CAM_NAME}"},
        "4": {"media": f"/home/op/episode/files/{MIC_NAME}"},
    }
    media_of(document, "1")["last_read"] = {
        "file": f"{operator}/files/{CAM_NAME}",
        "stamp": "0x1234-0x5678",
        "identity": {"size": 1, "fingerprint": "operator"},
    }
    media_of(document, "4")["last_read"] = {"file": "/home/op/mic.wav"}
    media_of(document, "1")["proxy_made_from"] = {"file": "/home/op/proxy.mp4"}

    restored = json.loads(reverse_project(dumps(document), manifest, base))

    # The base's fallback paths and records win: nothing from the operator's
    # machine is stored, and the canonical document is unchanged.
    assert restored == json.loads(base)
    assert restored["project"]["saved_media_paths"]["4"]["media"] == str(MIC)
    assert "last_read" not in media_of(restored, "1")
    assert "proxy_made_from" not in media_of(restored, "1")


def test_reverse_rejects_a_bundle_name_outside_the_manifest() -> None:
    base = canonical_bytes()
    manifest = bind_media(base, CATALOG)
    document = json.loads(desktop_project(base, manifest))
    media_of(document, "1")["File"]["path"] = "files/unknown.mp4"

    with pytest.raises(InvalidOperationError):
        reverse_project(dumps(document), manifest, base)


def test_reverse_takes_media_identity_from_the_base_not_the_browser() -> None:
    base = canonical_bytes()
    manifest = bind_media(base, CATALOG)
    document = browser_document()
    # The browser edits these fields; the verified base must win.
    media_of(document, "1")["proxy"] = {"File": {"path": FILES_PREFIX + "evil.mp4"}}
    media_of(document, "1")["identity"] = {"size": 1, "fingerprint": "evil"}

    restored = json.loads(reverse_project(dumps(document), manifest, base))

    assert media_of(restored, "1")["proxy"] == PROXY
    assert media_of(restored, "1")["identity"] == IDENTITY


def test_reverse_drops_media_fields_the_base_omits() -> None:
    document = canonical_project()
    media = document["project"]["items"]["4"]["kind"]["Media"]["media"]
    media.pop("proxy")
    media.pop("identity")
    base = dumps(document)
    manifest = bind_media(base, CATALOG)
    browser = browser_document()
    media_of(browser, "4")["proxy"] = {"File": {"path": FILES_PREFIX + "evil.mp4"}}
    media_of(browser, "4")["identity"] = {"size": 9, "fingerprint": "evil"}

    restored = json.loads(reverse_project(dumps(browser), manifest, base))

    assert "proxy" not in media_of(restored, "4")
    assert "identity" not in media_of(restored, "4")


def test_reverse_accepts_bin_names_that_look_like_paths() -> None:
    # `root` is an item tree, not a path field, and is restored from the base:
    # a bin called "/" or "C:\Footage" must not turn a browser save into a 422.
    base = canonical_bytes()
    manifest = bind_media(base, CATALOG)
    document = browser_document()
    document["project"]["root"]["name"] = "/"
    document["project"]["root"]["children"] = [
        {"Bin": {"name": "C:\\Footage", "children": [{"Item": 1}]}}
    ]

    restored = json.loads(reverse_project(dumps(document), manifest, base))

    assert restored["project"]["root"] == canonical_project()["project"]["root"]


def test_reverse_restores_stripped_fields_from_the_base_not_the_browser() -> None:
    base = canonical_bytes()
    manifest = bind_media(base, CATALOG)
    document = browser_document()
    project = document["project"]
    project["saved_media_paths"] = {"1": {"media": FILES_PREFIX + MIC_NAME}}
    project["root"] = {"id": 0, "name": "tampered", "children": []}
    project["settings"]["scratch"] = {
        "captured": None,
        "videoPreviews": None,
        "audioPreviews": None,
        "autoSave": None,
    }
    project["settings"]["ingest"]["destination"] = None
    project["settings"]["lut"] = None

    restored = json.loads(reverse_project(dumps(document), manifest, base))

    assert restored["project"]["saved_media_paths"] == {
        "1": {"media": str(CAM)},
        "4": {"media": str(MIC)},
    }
    assert restored["project"]["root"] == {
        "id": 0,
        "name": "root",
        "children": [{"Item": 1}, {"Item": 4}],
    }
    assert restored["project"]["settings"]["scratch"] == {
        "captured": str(DATASETS / "scratch"),
        "videoPreviews": None,
        "audioPreviews": None,
        "autoSave": str(DATASETS / "autosave"),
    }
    assert restored["project"]["settings"]["ingest"]["destination"] == str(
        DATASETS / "ingest"
    )
    assert restored["project"]["settings"]["lut"] == str(
        DATASETS / "luts" / "show.cube"
    )


@pytest.mark.parametrize(
    "bad_path",
    [
        "http://evil.example/cam0.mp4",
        "https://evil.example/cam0.mp4",
        "file:///D:/dossier-data/episodes/ep-one/media/cam0.mp4",
        "\\\\server\\share\\cam0.mp4",
        "//server/share/cam0.mp4",
        "C:\\dossier-data\\episodes\\ep-one\\media\\cam0.mp4",
        "D:/dossier-data/episodes/ep-one/media/cam0.mp4",
        "/etc/passwd",
        "../cam0.mp4",
        "cam0.mp4",
        "/files/../cam0.mp4",
        "/files/" + CAM_NAME + "/extra",
        "/files/unknown.mp4",
        "/files/with\x00nul.mp4",
        "/files/with:stream.mp4",
    ],
)
def test_reverse_rejects_any_media_path_outside_the_manifest(bad_path: str) -> None:
    base = canonical_bytes()
    manifest = bind_media(base, CATALOG)
    document = browser_document()
    media_of(document, "1")["File"]["path"] = bad_path

    with pytest.raises(InvalidOperationError) as raised:
        reverse_project(dumps(document), manifest, base)
    # The client never learns a canonical path from a rejection.
    assert str(CAM) not in str(raised.value)


def test_reverse_rejects_a_duplicate_media_name() -> None:
    base = canonical_bytes()
    manifest = bind_media(base, CATALOG)
    document = browser_document()
    media_of(document, "4")["File"]["path"] = FILES_PREFIX + CAM_NAME

    with pytest.raises(InvalidOperationError):
        reverse_project(dumps(document), manifest, base)


def test_reverse_rejects_a_media_item_the_base_does_not_have() -> None:
    base = canonical_bytes()
    manifest = bind_media(base, CATALOG)
    document = browser_document()
    copied = json.loads(json.dumps(document["project"]["items"]["1"]))
    copied["id"] = 99
    media_of(document, "1")["File"]["path"] = FILES_PREFIX + CAM_NAME
    document["project"]["items"]["99"] = copied

    with pytest.raises(InvalidOperationError):
        reverse_project(dumps(document), manifest, base)


def test_reverse_rejects_a_name_that_does_not_match_the_item() -> None:
    base = canonical_bytes()
    manifest = bind_media(base, CATALOG)
    document = browser_document()
    media_of(document, "1")["File"]["path"] = FILES_PREFIX + MIC_NAME

    with pytest.raises(InvalidOperationError):
        reverse_project(dumps(document), manifest, base)


def test_reverse_rejects_an_item_id_that_does_not_match_its_key() -> None:
    base = canonical_bytes()
    manifest = bind_media(base, CATALOG)
    document = browser_document()
    document["project"]["items"]["1"]["id"] = 99

    with pytest.raises(InvalidOperationError):
        reverse_project(dumps(document), manifest, base)


def test_reverse_rejects_a_non_finite_json_constant() -> None:
    base = canonical_bytes()
    manifest = bind_media(base, CATALOG)
    body = (
        b'{"format":"filmcraft.project","schema_version":19,'
        b'"project":{"items":{}},"view":{"zoom":NaN}}'
    )

    with pytest.raises(InvalidOperationError):
        reverse_project(body, manifest, base)


def test_reverse_rejects_a_host_path_in_another_field() -> None:
    base = canonical_bytes()
    manifest = bind_media(base, CATALOG)
    document = browser_document()
    document["project"]["items"]["9"]["metadata"] = {"source": str(CAM)}

    with pytest.raises(InvalidOperationError):
        reverse_project(
            dumps(document),
            manifest,
            base,
            host_roots=[str(DATASETS), str(RESOURCES)],
        )


@pytest.mark.parametrize(
    "mutate",
    [
        # `root` is an item tree restored from the base, not a path field; bin
        # names that look like paths are covered by
        # test_reverse_accepts_bin_names_that_look_like_paths.
        pytest.param(
            lambda d: d["project"]["settings"].__setitem__(
                "scratch", "\\\\server\\share"
            ),
            id="scratch",
        ),
        pytest.param(
            lambda d: d["project"]["settings"]["ingest"].__setitem__(
                "destination", "/etc"
            ),
            id="ingest",
        ),
        pytest.param(
            lambda d: media_of(d, "1").__setitem__(
                "proxy", {"File": {"path": "C:\\evil.mp4"}}
            ),
            id="proxy",
        ),
        pytest.param(
            lambda d: d["view"].__setitem__("recent", "file:///etc"),
            id="view",
        ),
    ],
)
def test_reverse_rejects_a_host_path_in_a_path_typed_field(mutate: Any) -> None:
    base = canonical_bytes()
    manifest = bind_media(base, CATALOG)
    document = browser_document()
    mutate(document)

    with pytest.raises(InvalidOperationError) as raised:
        reverse_project(dumps(document), manifest, base)
    assert str(CAM) not in str(raised.value)


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda d: d.__setitem__("extra", 1), id="unknown-key"),
        pytest.param(
            lambda d: d.pop("format"), id="missing-format"
        ),
        pytest.param(
            lambda d: d.__setitem__("format", "filmcraft"), id="wrong-format"
        ),
        pytest.param(
            lambda d: d.__setitem__("schema_version", 18), id="wrong-schema"
        ),
        pytest.param(
            lambda d: d.pop("project"), id="missing-project"
        ),
    ],
)
def test_reverse_rejects_a_shape_it_cannot_accept(mutate: Any) -> None:
    base = canonical_bytes()
    manifest = bind_media(base, CATALOG)
    document = browser_document()
    mutate(document)

    with pytest.raises(InvalidOperationError):
        reverse_project(dumps(document), manifest, base)


def test_reverse_rejects_duplicate_json_keys() -> None:
    base = canonical_bytes()
    manifest = bind_media(base, CATALOG)
    translated = forward_project(base, manifest)
    # A duplicate top-level key is invisible to a plain json.loads.
    duplicated = b'{"format":"filmcraft.project",' + translated[1:]

    with pytest.raises(InvalidOperationError):
        reverse_project(duplicated, manifest, base)


def test_reverse_rejects_a_name_from_another_session() -> None:
    base = canonical_bytes()
    this_session = bind_media(base, CATALOG)
    other_session = bind_media(
        base,
        {
            str(CAM): ("ds-fedcba9876543210-1-cam0.mp4", "angle"),
            str(MIC): ("ds-fedcba9876543210-2-mic.wav", "audio"),
        },
    )
    document = json.loads(forward_project(base, other_session))
    # The body was produced for another session: its names are not ours.
    media_of(document, "1")["File"]["path"] = (
        FILES_PREFIX + "ds-fedcba9876543210-1-cam0.mp4"
    )

    with pytest.raises(InvalidOperationError):
        reverse_project(dumps(document), this_session, base)
