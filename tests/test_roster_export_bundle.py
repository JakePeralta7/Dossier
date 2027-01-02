"""Roster export bundle: neutral manifest-first export (no RosterExportBundle dependency)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from httpx import AsyncClient

from app.api.deps import get_job_queue
from app.core.ids import new_uuid7
from app.models.mic import Mic
from app.models.model import Model
from app.models.person import Person
from app.models.seat import Seat
from app.models.show import Show
from app.repositories.person import MicRepository, SeatRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.paths import roster_bundle_current_key
from app.services.people import PersonService
from app.services.roster_export import RosterExportBundleService
from app.services.roster_export_bundle import (
    BUNDLE_KIND,
    BUNDLE_SCHEMA_VERSION,
    MANIFEST_NAME,
    README_NAME,
    ROSTER_NAME,
    THRESHOLDS_NAME,
)
from app.services.shows import ShowService
from tests.fakes import FakeJobQueue, FakeObjectStore


async def _show(uow: UnitOfWork) -> Show:
    return await ShowService(uow).create(f"Show {new_uuid7().hex[:8]}")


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


async def _seat(uow: UnitOfWork, person_id: UUID, camera: str = "wide", cx: float = 0.4) -> Seat:
    return await uow.repo(SeatRepository).add(
        Seat(person_id=person_id, camera_key=camera, cx=cx, cy=0.31, confidence=0.8)
    )


async def _mic(uow: UnitOfWork, person_id: UUID, track: str = "Mic 1") -> Mic:
    return await uow.repo(MicRepository).add(
        Mic(person_id=person_id, track_title=track, gain_db=0.0)
    )


async def _model(
    uow: UnitOfWork,
    kind: str = "voice",
    *,
    name: str = "model",
    version: str = "1",
    path: str = "",
    metrics: dict[str, object] | None = None,
) -> Model:
    model = Model(kind=kind, name=name, version=version, path=path, metrics=metrics or {})
    uow.session.add(model)
    await uow.session.flush()
    return model


@pytest.fixture
async def service(uow: UnitOfWork, tmp_path: Path) -> RosterExportBundleService:
    return RosterExportBundleService(
        uow,
        exports_dir=tmp_path / "exports",
        exports_store=FakeObjectStore(),
        models_dir=tmp_path / "models",
        models_store=FakeObjectStore(),
    )


@pytest.mark.asyncio
async def test_export_builds_manifest_first_bundle_with_neutral_roster(
    uow: UnitOfWork, service: RosterExportBundleService
) -> None:
    """Behavior: export writes a manifest-first Dossier-owned roster bundle with neutral data.
    Failure: export leaks biometrics, uses a foreign schema, or omits manifest/checksum inventory.
    """
    show = await _show(uow)
    p = await _person(uow, show.id, "Alice", consent={"granted": True, "scopes": ["roster_export"]})
    await _seat(uow, p.id)
    await _mic(uow, p.id)
    # non-consented person is skipped
    await _person(uow, show.id, "Bob", consent={"granted": False})

    manifest = await service.export(show.id, include_weights=False)
    assert manifest.person_count == 1
    assert manifest.seat_count == 1
    assert manifest.mic_count == 1
    assert manifest.skipped_people and "Bob" in manifest.skipped_people[0]
    assert manifest.generation

    store = service._exports_store  # type: ignore[attr-defined]
    assert isinstance(store, FakeObjectStore)
    slug = next(
        iter({k.split("/")[2] for k in store.objects if k.startswith("exports/roster-bundles/")})
    )
    base = f"exports/roster-bundles/{slug}/generations/{manifest.generation}"
    roster = json.loads(store.objects[f"{base}/{ROSTER_NAME}"].decode("utf-8"))
    assert roster["roster_kind"] == "dossier.roster"
    assert roster["people"][0]["name"] == "Alice"
    assert roster["people"][0]["id"] == str(p.id)
    assert "voiceprints" not in json.dumps(roster).lower()
    assert "faceprints" not in json.dumps(roster).lower()

    thresholds = json.loads(store.objects[f"{base}/{THRESHOLDS_NAME}"].decode("utf-8"))
    assert "match" in thresholds and "framing" in thresholds and "asd" in thresholds

    manifest_obj = json.loads(store.objects[f"{base}/{MANIFEST_NAME}"].decode("utf-8"))
    assert manifest_obj["bundle_kind"] == BUNDLE_KIND
    assert manifest_obj["bundle_schema_version"] == BUNDLE_SCHEMA_VERSION
    assert manifest_obj["producer"]["app"] == "dossier"
    assert manifest_obj["source"]["show_id"] == str(show.id)
    assert manifest_obj["counts"]["people"] == 1
    assert manifest_obj["counts"]["skipped_people"] == 1
    assert ROSTER_NAME in manifest_obj["files"]
    assert THRESHOLDS_NAME in manifest_obj["files"]
    assert README_NAME in manifest_obj["files"]
    assert MANIFEST_NAME not in manifest_obj["files"]  # manifest written after inventory
    # checksums present
    assert manifest_obj["files"][ROSTER_NAME]["sha256"]
    assert "pen" + "sieve" not in json.dumps(manifest_obj).lower()

    current = store.objects[roster_bundle_current_key(slug)].decode("utf-8")
    assert current == manifest.generation


@pytest.mark.asyncio
async def test_export_includes_selected_weights(uow: UnitOfWork, tmp_path: Path) -> None:
    """Behavior: export copies selected voice/asd weight files and records them in manifest.
    Failure: requested model weights are missing from the bundle or not declared in manifest.
    """
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    voice = models_dir / "voice.onnx"
    voice.write_bytes(b"voice")
    asd = models_dir / "asd.pt"
    asd.write_bytes(b"asd")
    show = await _show(uow)
    await _person(uow, show.id, "Alice", consent={"granted": True, "scopes": ["roster_export"]})
    # register models
    uow.session.add(
        Model(kind="voice", name="voice-model", version="1", path=str(voice), metrics={})
    )
    uow.session.add(Model(kind="asd", name="asd-model", version="1", path=str(asd), metrics={}))
    await uow.session.flush()

    service = RosterExportBundleService(
        uow,
        exports_dir=tmp_path / "exports",
        exports_store=FakeObjectStore(),
        models_dir=models_dir,
        models_store=FakeObjectStore(),
    )
    manifest = await service.export(show.id, include_weights=True)
    assert {w.kind for w in manifest.weights} == {"voice", "asd"}
    store = service._exports_store  # type: ignore[attr-defined]
    assert isinstance(store, FakeObjectStore)
    slug = next(
        iter({k.split("/")[2] for k in store.objects if k.startswith("exports/roster-bundles/")})
    )
    base = f"exports/roster-bundles/{slug}/generations/{manifest.generation}"
    assert store.objects[f"{base}/weights/voice.onnx"] == b"voice"
    assert store.objects[f"{base}/weights/asd.pt"] == b"asd"
    manifest_obj = json.loads(store.objects[f"{base}/{MANIFEST_NAME}"].decode("utf-8"))
    assert len(manifest_obj["weights"]) == 2


@pytest.mark.asyncio
async def test_export_missing_weights_warns_but_succeeds(uow: UnitOfWork, tmp_path: Path) -> None:
    """Behavior: missing requested weights produce warnings but the roster bundle still exports.
    Failure: absent weight files abort export or silently drop the warning.
    """
    show = await _show(uow)
    await _person(uow, show.id, "Alice", consent={"granted": True, "scopes": ["roster_export"]})
    service = RosterExportBundleService(
        uow,
        exports_dir=tmp_path / "exports",
        exports_store=FakeObjectStore(),
        models_dir=tmp_path / "models",
        models_store=FakeObjectStore(),
    )
    manifest = await service.export(show.id, include_weights=True)
    assert manifest.person_count == 1
    assert manifest.weights == ()
    assert any("was not written" in w for w in manifest.warnings)


@pytest.mark.asyncio
async def test_api_enqueues_roster_export_bundle_job(client: AsyncClient, uow: UnitOfWork) -> None:
    """Behavior: POST roster-bundle route enqueues export_roster_bundle job with show params.
    Failure: API route regresses to old name or fails to enqueue the neutral export job.
    """
    show = await _show(uow)
    await _person(uow, show.id, "Alice", consent={"granted": True, "scopes": ["roster_export"]})
    queue = FakeJobQueue()
    client._transport.app.dependency_overrides[get_job_queue] = lambda: queue  # type: ignore[attr-defined]
    try:
        response = await client.post(f"/api/shows/{show.id}/export/roster-bundle", json={})
    finally:
        client._transport.app.dependency_overrides.pop(get_job_queue, None)  # type: ignore[attr-defined]
    assert response.status_code == 202
    body = response.json()
    assert body["kind"] == "export_roster_bundle"
    assert body["params"]["show_id"] == str(show.id)
    assert queue.enqueued and queue.enqueued[0]["kind"] == "export_roster_bundle"


@pytest.mark.asyncio
async def test_export_hard_fails_when_no_people_exportable(uow: UnitOfWork, tmp_path: Path) -> None:
    """Behavior: roster export fails before publish when no person is exportable for roster_export.
    Failure: an authoritative-looking empty bundle is written or the failure is silent.
    """
    from app.core.exceptions import ConflictError

    show = await _show(uow)
    await _person(uow, show.id, "Bob", consent={"granted": False})
    store = FakeObjectStore()
    service = RosterExportBundleService(
        uow,
        exports_dir=tmp_path / "exports",
        exports_store=store,
        models_dir=tmp_path / "models",
        models_store=FakeObjectStore(),
    )

    with pytest.raises(ConflictError) as raised:
        await service.export(show.id, include_weights=False)

    message = str(raised.value)
    assert "roster_export" in message
    assert "Bob" in message
    assert "skipped 1 person" in message
    assert store.objects == {}


@pytest.mark.asyncio
async def test_export_hard_fails_when_show_has_no_people(uow: UnitOfWork, tmp_path: Path) -> None:
    """Behavior: roster export fails when the show has no people to export.
    Failure: an empty bundle is published for a show with no roster consent evidence.
    """
    from app.core.exceptions import ConflictError

    show = await _show(uow)
    store = FakeObjectStore()
    service = RosterExportBundleService(
        uow,
        exports_dir=tmp_path / "exports",
        exports_store=store,
        models_dir=tmp_path / "models",
        models_store=FakeObjectStore(),
    )

    with pytest.raises(ConflictError) as raised:
        await service.export(show.id, include_weights=False)

    message = str(raised.value)
    assert "roster_export" in message
    assert "no people" in message
    assert store.objects == {}


@pytest.mark.asyncio
async def test_api_rejects_roster_export_when_none_exportable(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    """Behavior: API refuses to enqueue roster export when no person is exportable for roster_export.
    Failure: a doomed export job is enqueued or an empty bundle path is accepted.
    """
    show = await _show(uow)
    await _person(uow, show.id, "Bob", consent={"granted": False})
    queue = FakeJobQueue()
    client._transport.app.dependency_overrides[get_job_queue] = lambda: queue  # type: ignore[attr-defined]
    try:
        response = await client.post(f"/api/shows/{show.id}/export/roster-bundle", json={})
    finally:
        client._transport.app.dependency_overrides.pop(get_job_queue, None)  # type: ignore[attr-defined]

    assert response.status_code == 409
    body = response.json()
    assert body["code"] == "ConflictError"
    assert "roster_export" in body["detail"]
    assert "Bob" in body["detail"]
    assert "skipped 1 person" in body["detail"]
    assert queue.enqueued == []


@pytest.mark.asyncio
async def test_old_show_export_route_is_gone(client: AsyncClient, uow: UnitOfWork) -> None:
    """Behavior: removed legacy export route is not served.
    Failure: a stale client call silently hits an old export surface.
    """
    show = await _show(uow)
    legacy = "pen" + "sieve"
    response = await client.post(f"/api/shows/{show.id}/export/{legacy}", json={})
    assert response.status_code in {404, 405}


@pytest.mark.asyncio
async def test_export_post_publish_temp_cleanup_failure_warns_but_succeeds(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Behavior: local temp cleanup failure after successful publish does not fail export.
    Failure: a published bundle is reported failed because temp-dir removal errored.
    """
    import shutil

    show = await _show(uow)
    await _person(uow, show.id, "Alice", consent={"granted": True, "scopes": ["roster_export"]})
    store = FakeObjectStore()
    service = RosterExportBundleService(
        uow,
        exports_dir=tmp_path / "exports",
        exports_store=store,
        models_dir=tmp_path / "models",
        models_store=FakeObjectStore(),
    )

    real_rmtree = shutil.rmtree

    def flaky_rmtree(path: str | Path, *args: object, **kwargs: object) -> None:
        if not kwargs.get("ignore_errors") and not (args and args[0] is True):
            raise OSError("simulated cleanup failure")
        real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr("app.services.roster_export.shutil.rmtree", flaky_rmtree)

    manifest = await service.export(show.id, include_weights=False)

    assert manifest.person_count == 1
    assert manifest.generation
    slug = next(
        iter({k.split("/")[2] for k in store.objects if k.startswith("exports/roster-bundles/")})
    )
    base = f"exports/roster-bundles/{slug}/generations/{manifest.generation}"
    assert f"{base}/{MANIFEST_NAME}" in store.objects
    assert store.objects[roster_bundle_current_key(slug)].decode("utf-8") == manifest.generation
