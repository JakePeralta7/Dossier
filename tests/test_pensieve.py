"""Pensieve handoff export (M8): seed, thresholds, weights and consent gate."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from httpx import ASGITransport, AsyncClient

from app import __version__
from app.api.deps import get_job_queue, get_pensieve_export_service, get_uow
from app.config import settings
from app.core.exceptions import InvalidOperationError
from app.core.ids import new_uuid7
from app.main import app
from app.models.faceprint import Faceprint
from app.models.mic import Mic
from app.models.model import Model
from app.models.person import Person
from app.models.seat import Seat
from app.models.show import Show
from app.models.voiceprint import Voiceprint
from app.repositories.person import (
    FaceprintRepository,
    MicRepository,
    SeatRepository,
    VoiceprintRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.paths import pensieve_current_key, pensieve_file_key
from app.services.pensieve import (
    MANIFEST_NAME,
    PENSIEVE_APPLICATION_ID,
    PENSIEVE_SHOW_SCHEMA_VERSION,
    SHOW_V1,
    THIRD_PARTY_NOTICES,
    PensieveExportService,
    export_directory,
)
from app.services.people import PersonService
from app.services.shows import ShowService
from tests.fakes import FakeObjectStore

ROOT = Path(__file__).resolve().parents[1]
PENSIEVE_ROOT = Path(os.environ.get("PENSIEVE_ROOT", r"E:\Git\Pensieve"))
SHOW_TABLES = {"person", "voiceprint", "faceprint", "seat", "mic", "term", "profile"}
PLAN_S11_TOML = (
    "[show]\n"
    "match_floor = 0.65\n"
    "match_margin = 0.06\n"
    "\n"
    "[edit.framing]\n"
    "min_score = 0.8\n"
    "min_face_width = 0.03\n"
    "max_cy = 0.68\n"
    "min_track_support = 0.25\n"
    "\n"
    "[edit.framing.asd]\n"
    "floor = 0.5\n"
    "ratio = 1.4\n"
    "hold_s = 0.4\n"
    "min_run_s = 0.3\n"
)


# --------------------------------------------------------------------------- fixtures


async def _show(uow: UnitOfWork) -> Show:
    return await ShowService(uow).create(f"Pensieve {new_uuid7().hex[:8]}")


async def _person(
    uow: UnitOfWork,
    show_id: UUID,
    name: str,
    *,
    consent: dict[str, Any] | None = None,
) -> Person:
    return await PersonService(uow).create(
        show_id,
        name,
        role="host",
        aliases=[f"{name}-alias"],
        consent=consent,
    )


async def _seat(
    uow: UnitOfWork, person_id: UUID, camera: str = "wide", cx: float = 0.4
) -> Seat:
    return await uow.repo(SeatRepository).add(
        Seat(
            person_id=person_id,
            camera_key=camera,
            cx=cx,
            cy=0.31,
            confidence=0.8,
        )
    )


async def _mic(
    uow: UnitOfWork, person_id: UUID, title: str = "Mic 1", gain: float | None = -6.0
) -> Mic:
    return await uow.repo(MicRepository).add(
        Mic(person_id=person_id, track_title=title, gain_db=gain)
    )


def _fake_model_file(directory: Path, name: str, body: bytes) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(body)
    return path


async def _model(
    uow: UnitOfWork,
    kind: str,
    *,
    name: str,
    path: str,
    metrics: dict[str, Any] | None = None,
) -> Model:
    return await uow.repository(Model).add(
        Model(
            kind=kind,
            name=name,
            version="v1",
            path=path,
            dim=192 if kind == "voice" else None,
            normalized=True,
            metrics=metrics or {},
        )
    )


def _connect(seed: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(seed)
    connection.row_factory = sqlite3.Row
    return connection


@pytest.fixture
def fake_store() -> FakeObjectStore:
    return FakeObjectStore()


def _materialize_tree(
    store: FakeObjectStore, show: Show, manifest: Any, dest: Path
) -> Path:
    """Download the published generation tree to ``dest`` for assertions."""

    assert manifest.generation is not None
    slug = export_directory(dest, show.name).name
    assert store.objects[pensieve_current_key(slug)].decode() == manifest.generation
    prefix = f"exports/pensieve/{slug}/generations/{manifest.generation}/"
    for key, body in sorted(store.objects.items()):
        if key.startswith(prefix):
            target = dest / key[len(prefix) :]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(body)
    return dest


# --------------------------------------------------------------------------- seed


async def test_seed_is_show_v1_with_only_roster_rows(
    uow: UnitOfWork, tmp_path: Path,
    fake_store: FakeObjectStore,
) -> None:
    show = await _show(uow)
    dana = await _person(uow, show.id, "Dana", consent={"granted": True})
    noa = await _person(uow, show.id, "Noa", consent={"status": "granted"})
    await _seat(uow, dana.id, "wide", 0.4)
    await _seat(uow, dana.id, "tight", 0.6)
    await _seat(uow, noa.id)
    await _mic(uow, dana.id, "Mic 1", -6.0)
    await _mic(uow, noa.id, "Mic 2", None)
    # Biometric rows exist in Dossier and must not leave it.
    await uow.repo(VoiceprintRepository).add(
        Voiceprint(
            person_id=dana.id,
            model="fake-voice",
            embedding=[0.123456] * 192,
            quality=0.9,
            episode_id=None,
        )
    )
    await uow.repo(FaceprintRepository).add(
        Faceprint(
            person_id=dana.id,
            model="fake-face",
            embedding=[0.654321] * 512,
            quality=0.9,
            episode_id=None,
        )
    )

    exports = tmp_path / "exports"
    manifest = await PensieveExportService(uow, exports_dir=exports, exports_store=fake_store, models_store=fake_store).export(show.id)
    directory = _materialize_tree(fake_store, show, manifest, tmp_path / "tree")

    assert manifest.person_count == 2
    assert manifest.seat_count == 3
    assert manifest.mic_count == 2
    assert manifest.generation is not None
    slug = export_directory(exports, show.name).name
    assert slug == "pensieve-" + show.name.rsplit(" ", 1)[1]
    assert fake_store.objects[pensieve_current_key(slug)].decode() == manifest.generation

    seed = directory / "show.db.seed"
    connection = _connect(seed)
    try:
        assert connection.execute("PRAGMA application_id").fetchone()[0] == (
            PENSIEVE_APPLICATION_ID
        )
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 1
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' "
                "AND name NOT LIKE 'sqlite_%'"
            )
        }
        assert tables == SHOW_TABLES
        indices = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' "
                "AND (name LIKE 'voiceprint_%' OR name LIKE 'faceprint_%')"
            )
        }
        assert {"voiceprint_person", "faceprint_person"} <= indices

        people = [
            dict(row)
            for row in connection.execute(
                "SELECT * FROM person ORDER BY name"
            )
        ]
        assert [row["name"] for row in people] == ["Dana", "Noa"]
        assert [row["id"] for row in people] == [str(dana.id), str(noa.id)]
        assert people[0]["role"] == "host"
        assert json.loads(people[0]["aliases_json"]) == ["Dana-alias"]
        assert "T" in people[0]["created_at"]

        seats = [
            dict(row)
            for row in connection.execute(
                "SELECT * FROM seat ORDER BY person_id, camera_key"
            )
        ]
        assert len(seats) == 3
        assert {row["camera_key"] for row in seats} == {"wide", "tight"}
        assert all(row["episode_id"] == "" for row in seats)
        assert all(row["updated_at"] for row in seats)
        assert {row["person_id"] for row in seats} == {str(dana.id), str(noa.id)}

        mics = {
            row["track_title"]: dict(row)
            for row in connection.execute("SELECT * FROM mic")
        }
        assert mics["Mic 1"]["gain_db"] == pytest.approx(-6.0)
        assert mics["Mic 2"]["gain_db"] is None
        assert mics["Mic 1"]["person_id"] == str(dana.id)

        for table in ("voiceprint", "faceprint", "term"):
            assert connection.execute(
                f"SELECT COUNT(*) FROM {table}"  # noqa: S608 - fixed table names
            ).fetchone()[0] == 0
        profile = {
            row["key"]: json.loads(row["value_json"])
            for row in connection.execute("SELECT * FROM profile")
        }
        assert set(profile) == {"dossier"}
        assert profile["dossier"]["version"] == __version__
        assert "T" in profile["dossier"]["exported_at"]
        assert list(connection.execute("PRAGMA foreign_key_check")) == []
    finally:
        connection.close()

    # No vector bytes anywhere in the exported tree.
    for path in directory.rglob("*"):
        if path.is_file():
            body = path.read_bytes()
            assert b"0.123456" not in body
            assert b"0.654321" not in body
    # Every BLOB-typed column is empty (the schema keeps the columns, not data).
    connection = _connect(seed)
    try:
        for table in ("voiceprint", "faceprint"):
            for column in connection.execute(f"PRAGMA table_info({table})"):
                if str(column["type"]).upper() == "BLOB":
                    count = connection.execute(
                        f"SELECT COUNT(*) FROM {table} "  # noqa: S608
                        f"WHERE typeof(\"{column['name']}\") = 'blob'"
                    ).fetchone()[0]
                    assert count == 0
    finally:
        connection.close()

    readme = (directory / "README.md").read_text(encoding="utf-8")
    assert show.name in readme
    assert "People: 2" in readme
    assert "Seats: 3" in readme
    assert "Microphones: 2" in readme
    assert "voiceprint" in readme and "faceprint" in readme
    assert "No media, no masters and no embeddings" in readme

    assert (directory / "thresholds.toml").read_text(
        encoding="utf-8"
    ) == PLAN_S11_TOML


@pytest.mark.parametrize(
    ("consent", "reason_word"),
    [
        ({"status": "pending"}, "consent"),
        (None, "consent"),
        ({"granted": True, "expires_at": "2020-01-01T00:00:00Z"}, "expired"),
    ],
)
async def test_non_active_consent_is_skipped_and_reported(
    uow: UnitOfWork,
    tmp_path: Path,
    fake_store: FakeObjectStore,
    consent: dict[str, Any] | None,
    reason_word: str,
) -> None:
    show = await _show(uow)
    skipped = await _person(uow, show.id, "Skipped", consent=consent)
    active = await _person(uow, show.id, "Granted", consent={"granted": True})
    await _seat(uow, skipped.id)
    await _seat(uow, active.id)
    await _mic(uow, skipped.id)

    manifest = await PensieveExportService(uow, exports_dir=tmp_path / "exports", exports_store=fake_store, models_store=fake_store).export(show.id)
    directory = _materialize_tree(fake_store, show, manifest, tmp_path / "tree")

    assert manifest.person_count == 1
    assert manifest.seat_count == 1
    assert manifest.mic_count == 0
    assert len(manifest.skipped_people) == 1
    joined = "\n".join(manifest.skipped_people)
    assert "Skipped" in joined and str(skipped.id) in joined
    if reason_word == "expired":
        assert "expired" in joined
    assert any(reason_word in warning for warning in manifest.warnings)
    readme = (directory / "README.md").read_text(encoding="utf-8")
    assert "Skipped" in readme
    if reason_word == "expired":
        assert "expired" in readme

    connection = _connect(directory / "show.db.seed")
    try:
        names = [
            row[0] for row in connection.execute("SELECT name FROM person ORDER BY name")
        ]
        assert names == ["Granted"]
    finally:
        connection.close()


# --------------------------------------------------------------------------- thresholds


@pytest.mark.parametrize("measured", [True, False])
async def test_thresholds_measured_or_settings_parsed_values(
    uow: UnitOfWork,
    tmp_path: Path,
    fake_store: FakeObjectStore,
    measured: bool,
) -> None:
    import tomllib

    show = await _show(uow)
    await _person(uow, show.id, "Dana", consent={"granted": True})
    if measured:
        model_path = _fake_model_file(tmp_path / "models", "voice.onnx", b"VOICE")
        await _model(
            uow,
            "voice",
            name="finetuned",
            path=str(model_path),
            metrics={"thresholds": {"match_floor": 0.91, "match_margin": 0.07}},
        )
    else:
        await _model(uow, "voice", name="uncalibrated", path="", metrics={})

    manifest = await PensieveExportService(uow, exports_dir=tmp_path / "exports", exports_store=fake_store, models_store=fake_store).export(show.id)
    directory = _materialize_tree(fake_store, show, manifest, tmp_path / "tree")

    parsed = tomllib.loads((directory / "thresholds.toml").read_text(encoding="utf-8"))
    if measured:
        assert parsed["show"]["match_floor"] == pytest.approx(0.91)
        assert parsed["show"]["match_margin"] == pytest.approx(0.07)
        assert parsed["edit"]["framing"]["min_score"] == pytest.approx(0.8)
        assert manifest.match_floor == pytest.approx(0.91)
        assert manifest.match_margin == pytest.approx(0.07)
        assert "finetuned" in manifest.threshold_source
        readme = (directory / "README.md").read_text(encoding="utf-8")
        assert "finetuned" in readme
    else:
        expected = tomllib.loads(PLAN_S11_TOML)
        assert parsed == expected
        assert manifest.threshold_source.startswith("settings")


# --------------------------------------------------------------------------- weights


async def test_weights_are_copied_from_the_latest_readable_models(
    uow: UnitOfWork, tmp_path: Path,
    fake_store: FakeObjectStore,
) -> None:
    show = await _show(uow)
    await _person(uow, show.id, "Dana", consent={"granted": True})
    voice = _fake_model_file(tmp_path / "models", "voice.onnx", b"VOICE-ONNX-BYTES")
    asd = _fake_model_file(tmp_path / "models", "asd.pt", b"ASD-PT-BYTES")
    await _model(uow, "voice", name="voice-v1", path=str(voice))
    await _model(uow, "asd", name="asd-v1", path=str(asd))

    manifest = await PensieveExportService(uow, exports_dir=tmp_path / "exports", exports_store=fake_store, models_store=fake_store).export(show.id)
    directory = _materialize_tree(fake_store, show, manifest, tmp_path / "tree")

    assert {weight.kind for weight in manifest.weights} == {"voice", "asd"}
    assert (directory / "weights" / "voice.onnx").read_bytes() == (
        b"VOICE-ONNX-BYTES"
    )
    assert (directory / "weights" / "asd.pt").read_bytes() == b"ASD-PT-BYTES"
    assert not (directory / "weights" / "README.md").exists()
    readme = (directory / "README.md").read_text(encoding="utf-8")
    assert "voice-v1" in readme and "asd-v1" in readme


async def test_missing_weights_warn_but_do_not_fail(
    uow: UnitOfWork, tmp_path: Path,
    fake_store: FakeObjectStore,
) -> None:
    show = await _show(uow)
    await _person(uow, show.id, "Dana", consent={"granted": True})

    manifest = await PensieveExportService(uow, exports_dir=tmp_path / "exports", exports_store=fake_store, models_store=fake_store).export(show.id)
    directory = _materialize_tree(fake_store, show, manifest, tmp_path / "tree")

    assert manifest.weights == ()
    assert (directory / "weights").is_dir()
    assert (directory / "weights" / "README.md").is_file()
    assert (directory / "show.db.seed").is_file()
    assert any("voice.onnx" in warning for warning in manifest.warnings)
    assert any("asd.pt" in warning for warning in manifest.warnings)


async def test_explicit_model_ids_and_seed_only_export(
    uow: UnitOfWork, tmp_path: Path,
    fake_store: FakeObjectStore,
) -> None:
    show = await _show(uow)
    await _person(uow, show.id, "Dana", consent={"granted": True})
    voice = _fake_model_file(tmp_path / "models", "chosen.onnx", b"CHOSEN")
    model = await _model(uow, "voice", name="chosen", path=str(voice))

    manifest = await PensieveExportService(uow, exports_dir=tmp_path / "exports", exports_store=fake_store, models_store=fake_store).export(show.id, voice_model_id=model.id, include_weights=False)
    directory = _materialize_tree(fake_store, show, manifest, tmp_path / "tree")

    assert manifest.weights == ()
    assert list((directory / "weights").iterdir()) == [
        directory / "weights" / "README.md"
    ]
    assert any("not requested" in warning for warning in manifest.warnings)


# --------------------------------------------------------------------------- tree


async def test_reexport_replaces_the_tree_atomically(
    uow: UnitOfWork, tmp_path: Path,
    fake_store: FakeObjectStore,
) -> None:
    show = await _show(uow)
    await _person(uow, show.id, "Dana", consent={"granted": True})
    exports = tmp_path / "exports"
    service = PensieveExportService(uow, exports_dir=exports, exports_store=fake_store, models_store=fake_store)
    slug = export_directory(exports, show.name).name

    first = await service.export(show.id)
    assert first.generation is not None
    stale_key = f"exports/pensieve/{slug}/generations/{first.generation}/stale.txt"
    fake_store.objects[stale_key] = b"old"
    second = await service.export(show.id)

    assert second.generation is not None and second.generation != first.generation
    assert fake_store.objects[pensieve_current_key(slug)].decode() == second.generation
    assert not any(
        key == stale_key.replace(first.generation, second.generation)
        for key in fake_store.objects
    )
    seed_key = pensieve_file_key(slug, second.generation, "show.db.seed")
    assert seed_key in fake_store.objects


async def test_show_name_is_slugged_and_contained(
    uow: UnitOfWork, tmp_path: Path,
    fake_store: FakeObjectStore,
) -> None:
    show = await ShowService(uow).create(f"../../Evil {new_uuid7().hex[:8]}")
    await _person(uow, show.id, "Dana", consent={"granted": True})
    exports = tmp_path / "exports"

    manifest = await PensieveExportService(uow, exports_dir=exports, exports_store=fake_store, models_store=fake_store).export(show.id)
    _materialize_tree(fake_store, show, manifest, tmp_path / "tree")

    slug = export_directory(exports, show.name).name
    assert ".." not in slug
    assert "\\" not in slug
    assert fake_store.objects[pensieve_current_key(slug)].decode() == manifest.generation


async def test_manifest_lists_every_written_file_with_digest(
    uow: UnitOfWork, tmp_path: Path,
    fake_store: FakeObjectStore,
) -> None:
    show = await _show(uow)
    dana = await _person(
        uow,
        show.id,
        "Dana",
        consent={"granted": True, "evidence": "signed-form-42"},
    )
    await _seat(uow, dana.id)
    await _mic(uow, dana.id)
    await uow.repo(VoiceprintRepository).add(
        Voiceprint(
            person_id=dana.id,
            model="fake-voice",
            embedding=[0.123456] * 192,
            quality=0.9,
            episode_id=None,
        )
    )
    await uow.repo(FaceprintRepository).add(
        Faceprint(
            person_id=dana.id,
            model="fake-face",
            embedding=[0.654321] * 512,
            quality=0.9,
            episode_id=None,
        )
    )

    manifest = await PensieveExportService(uow, exports_dir=tmp_path / "exports", exports_store=fake_store, models_store=fake_store).export(show.id)
    directory = _materialize_tree(fake_store, show, manifest, tmp_path / "tree")
    payload = json.loads(
        (directory / MANIFEST_NAME).read_text(encoding="utf-8")
    )

    written = {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file()
    } - {MANIFEST_NAME}
    assert set(payload["files"]) == written
    for name, entry in payload["files"].items():
        body = (directory / name).read_bytes()
        assert entry == {
            "sha256": hashlib.sha256(body).hexdigest(),
            "bytes": len(body),
        }

    assert payload["schema"] == 1
    assert payload["show_id"] == str(show.id)
    assert payload["dossier_version"] == __version__
    assert payload["generated_at"].endswith("+00:00")
    assert payload["pensieve_schema"] == {
        "application_id": PENSIEVE_APPLICATION_ID,
        "user_version": PENSIEVE_SHOW_SCHEMA_VERSION,
        "ddl_sha256": hashlib.sha256(SHOW_V1.encode("utf-8")).hexdigest(),
    }
    assert payload["roster"]["person_ids"] == [str(dana.id)]
    assert payload["roster"]["digest"] == hashlib.sha256(
        json.dumps(
            [str(dana.id)], sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()

    # The manifest is an identity snapshot, never consent evidence or biometrics.
    raw = json.dumps(payload)
    assert "signed-form-42" not in raw
    assert "consent" not in raw
    assert "0.123456" not in raw and "0.654321" not in raw
    assert "embedding" not in raw and "faceprint" not in raw

    notices = (directory / THIRD_PARTY_NOTICES).read_text(encoding="utf-8")
    for fragment in (
        "Light-ASD",
        "3D-Speaker",
        "Apache-2.0",
        "YuNet",
        "MIT",
        "sherpa-onnx",
        "ffmpeg",
        "LGPL",
    ):
        assert fragment in notices


def test_write_seed_verifies_and_records_profile_metadata(tmp_path: Path) -> None:
    from app.services.pensieve import _write_seed

    path = tmp_path / "show.db.seed"
    _write_seed(
        path,
        [("p1", "Dana", "host", "[]", "2026-01-01T00:00:00+00:00")],
        [("p1", "wide", 0.4, 0.3, 0.8, "", "2026-01-01T00:00:00+00:00")],
        [("p1", "Mic 1", -6.0)],
        version="9.9.9",
        exported_at="2026-01-02T03:04:05+00:00",
    )

    connection = sqlite3.connect(path)
    try:
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert list(connection.execute("PRAGMA foreign_key_check")) == []
        assert connection.execute("PRAGMA application_id").fetchone()[0] == (
            PENSIEVE_APPLICATION_ID
        )
        assert connection.execute("PRAGMA user_version").fetchone()[0] == (
            PENSIEVE_SHOW_SCHEMA_VERSION
        )
        row = connection.execute(
            "SELECT value_json FROM profile WHERE key = 'dossier'"
        ).fetchone()
        assert row is not None
        assert json.loads(row[0]) == {
            "version": "9.9.9",
            "exported_at": "2026-01-02T03:04:05+00:00",
        }
    finally:
        connection.close()


def test_write_seed_rejects_an_invalid_foreign_key(tmp_path: Path) -> None:
    from app.services.pensieve import _write_seed

    with pytest.raises(InvalidOperationError, match="Pensieve seed"):
        _write_seed(
            tmp_path / "bad.seed",
            [],
            [("missing", "wide", 0.4, 0.3, 0.8, "", "2026-01-01T00:00:00+00:00")],
            [],
            version="0.1.0",
            exported_at="2026-01-01T00:00:00+00:00",
        )


async def test_failed_export_keeps_the_previous_tree(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    fake_store: FakeObjectStore,
) -> None:
    show = await _show(uow)
    await _person(uow, show.id, "Dana", consent={"granted": True})
    exports = tmp_path / "exports"
    service = PensieveExportService(uow, exports_dir=exports, exports_store=fake_store, models_store=fake_store)
    first = await service.export(show.id)
    assert first.generation is not None
    slug = export_directory(exports, show.name).name
    prefix = f"exports/pensieve/{slug}/generations/{first.generation}/"
    before = {
        key.removeprefix(prefix): body
        for key, body in fake_store.objects.items()
        if key.startswith(prefix)
    }
    assert before

    def failing_write_seed(path: Path, *_args: object, **_kwargs: object) -> None:
        Path(path).write_bytes(b"partial")
        raise RuntimeError("simulated seed failure")

    monkeypatch.setattr("app.services.pensieve._write_seed", failing_write_seed)

    with pytest.raises(RuntimeError, match="simulated seed failure"):
        await service.export(show.id)

    # The pointer still names the first generation, byte-identical.
    assert fake_store.objects[pensieve_current_key(slug)].decode() == first.generation
    after = {
        key.removeprefix(prefix): body
        for key, body in fake_store.objects.items()
        if key.startswith(prefix)
    }
    assert after == before


def test_schema_copy_is_structurally_show_v1() -> None:
    """The frozen DDL still has every SHOW_V1 table (parsed, not substring).

    The exact text is compared with a real checkout in
    ``tests/test_pensieve_contract.py``; this structural check always runs.
    """
    import re

    tables = set(re.findall(r"CREATE TABLE\s+(\w+)", SHOW_V1))
    assert tables == SHOW_TABLES


# --------------------------------------------------------------------------- API / task


class FakeJobQueue:
    def __init__(self) -> None:
        self.enqueued: list[dict[str, Any]] = []

    async def enqueue(
        self,
        *,
        kind: str,
        queue: str,
        job_id: UUID,
        params: dict[str, Any] | None = None,
    ) -> bool:
        self.enqueued.append(
            {"kind": kind, "queue": queue, "job_id": job_id, "params": params}
        )
        return True

    async def abort(self, *, job_id: UUID, queue: str) -> bool:
        return True


@pytest.fixture
async def client(
    uow: UnitOfWork, fake_store: FakeObjectStore
) -> AsyncIterator[tuple[AsyncClient, FakeJobQueue]]:
    queue = FakeJobQueue()

    async def override_uow() -> AsyncIterator[UnitOfWork]:
        yield uow

    app.dependency_overrides[get_uow] = override_uow
    app.dependency_overrides[get_job_queue] = lambda: queue
    app.dependency_overrides[get_pensieve_export_service] = lambda: (
        PensieveExportService(uow, exports_store=fake_store, models_store=fake_store)
    )
    transport = ASGITransport(app=app)
    try:
        async with AsyncClient(
            transport=transport, base_url="http://test"
        ) as test_client:
            yield test_client, queue
    finally:
        app.dependency_overrides.clear()


@pytest.mark.parametrize("with_models", [False, True])
async def test_api_enqueues_the_cpu_job(
    client: tuple[AsyncClient, FakeJobQueue],
    uow: UnitOfWork,
    tmp_path: Path,
    with_models: bool,
) -> None:
    http, queue = client
    show = await _show(uow)
    payload: dict[str, Any] = {}
    expected_params: dict[str, Any] = {
        "show_id": str(show.id),
        "voice_model_id": None,
        "asd_model_id": None,
        "include_weights": True,
    }
    if with_models:
        voice = await _model(
            uow, "voice", name="pinned", path=str(tmp_path / "missing.onnx")
        )
        asd = await _model(uow, "asd", name="pinned-asd", path=str(tmp_path / "a.pt"))
        payload = {
            "voice_model_id": str(voice.id),
            "asd_model_id": str(asd.id),
            "include_weights": False,
        }
        expected_params = {
            "show_id": str(show.id),
            "voice_model_id": str(voice.id),
            "asd_model_id": str(asd.id),
            "include_weights": False,
        }

    response = await http.post(f"/api/shows/{show.id}/export/pensieve", json=payload)
    assert response.status_code == 202
    job = response.json()
    assert job["kind"] == "export_pensieve"
    assert job["status"] == "queued"
    assert job["episode_id"] is None

    assert len(queue.enqueued) == 1
    entry = queue.enqueued[0]
    assert entry["kind"] == "export_pensieve"
    assert entry["queue"] == "cpu"
    assert entry["job_id"] == UUID(job["id"])
    assert entry["params"] == expected_params

    repeated = await http.post(f"/api/shows/{show.id}/export/pensieve", json=payload)
    assert repeated.status_code == 202
    assert repeated.json()["id"] == job["id"]

    missing = await http.post(
        "/api/shows/01a251e0-0000-7000-8000-000000000000/export/pensieve", json={}
    )
    assert missing.status_code == 404


async def test_task_exports_seed_outcome(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    fake_store: FakeObjectStore,
) -> None:
    from contextlib import asynccontextmanager

    from app.queue.tasks import export_pensieve

    show = await _show(uow)
    await _person(uow, show.id, "Dana", consent={"granted": True})
    monkeypatch.setattr(settings, "exports_dir", tmp_path / "exports")
    monkeypatch.setattr(
        "app.queue.tasks.PensieveExportService",
        lambda uow_: PensieveExportService(
            uow_, exports_store=fake_store, models_store=fake_store
        ),
    )

    @asynccontextmanager
    async def fake_open_uow() -> AsyncIterator[UnitOfWork]:
        yield uow

    async def no_progress(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr("app.queue.tasks.open_uow", fake_open_uow)
    monkeypatch.setattr("app.queue.tasks.report_progress", no_progress)

    payload = await export_pensieve({"job_id": None}, str(show.id))

    assert payload["person_count"] == 1
    assert payload["weights"] == []
    assert "generation" in payload
    slug = export_directory(tmp_path / "exports", show.name).name
    assert pensieve_file_key(slug, str(payload["generation"]), "show.db.seed") in (
        fake_store.objects
    )


# --------------------------------------------------------------------------- Pensieve


def _pensieve_python() -> Path | None:
    candidates = [
        PENSIEVE_ROOT / ".venv" / "Scripts" / "python.exe",
        PENSIEVE_ROOT / ".venv" / "bin" / "python",
    ]
    return next((path for path in candidates if path.is_file()), None)


def _pensieve_src() -> Path | None:
    src = PENSIEVE_ROOT / "src"
    return src if (src / "pensieve" / "store" / "schema.py").is_file() else None


async def test_generated_seed_opens_with_pensieve(
    uow: UnitOfWork, tmp_path: Path,
    fake_store: FakeObjectStore,
) -> None:
    """Read the seed through Pensieve itself (skipped without a checkout)."""

    python = _pensieve_python()
    src = _pensieve_src()
    if python is None or src is None:
        pytest.skip("Pensieve checkout/venv is not available on this machine")

    show = await _show(uow)
    dana = await _person(uow, show.id, "Dana", consent={"granted": True})
    await _seat(uow, dana.id)
    await _mic(uow, dana.id)
    manifest = await PensieveExportService(uow, exports_dir=tmp_path / "exports", exports_store=fake_store, models_store=fake_store).export(show.id)
    directory = _materialize_tree(fake_store, show, manifest, tmp_path / "tree")

    result = subprocess.run(
        [
            str(python),
            str(ROOT / "tools" / "check_pensieve_seed.py"),
            str(directory / "show.db.seed"),
            "--pensieve-src",
            str(src),
            "--expect-people",
            "1",
            "--expect-seats",
            "1",
            "--expect-mics",
            "1",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["failures"] == []
    assert report["people"] == ["Dana"]
    assert report["application_id"] == hex(PENSIEVE_APPLICATION_ID)


async def test_pensieve_exports_store_is_lazy_like_models_store(
    uow: UnitOfWork,
    fake_store: FakeObjectStore,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Construction builds nothing; the first export builds the store once."""
    from app.services import pensieve as pensieve_module

    builds: list[dict[str, Any]] = []

    def fake_make_exports_store(cfg: Any, *, injected: Any = None) -> FakeObjectStore:
        builds.append({"injected": injected})
        return fake_store

    monkeypatch.setattr(
        pensieve_module, "make_exports_store", fake_make_exports_store
    )

    service = PensieveExportService(
        uow,
        exports_dir=tmp_path / "exports",
        exports_store=None,
        models_store=fake_store,
    )
    assert builds == []  # nothing built at construction time

    show = await _show(uow)
    await service.export(show.id)
    assert len(builds) == 1
    await service.export(show.id)
    assert len(builds) == 1  # cached across exports, no private-seam asserts
