"""Contract test: Dossier-owned roster export bundle format is stable."""

from __future__ import annotations

from app.services.roster_export_bundle import (
    BUNDLE_KIND,
    BUNDLE_SCHEMA_VERSION,
    MANIFEST_NAME,
    NOTICES_NAME,
    README_NAME,
    ROSTER_NAME,
    THRESHOLDS_NAME,
    WEIGHT_NAMES,
    WEIGHTS_DIR_NAME,
    build_manifest,
    build_roster_payload,
    render_thresholds,
)


def test_bundle_contract_constants_are_dossier_owned() -> None:
    """Behavior: bundle constants name Dossier-owned artifacts and schema.
    Failure: export contract drifts back to foreign names or wrong bundle layout.
    """
    assert BUNDLE_KIND == "dossier.roster_export_bundle"
    assert BUNDLE_SCHEMA_VERSION == "1.0.0"
    assert MANIFEST_NAME == "manifest.json"
    assert ROSTER_NAME == "roster.json"
    assert THRESHOLDS_NAME == "thresholds.json"
    assert README_NAME == "README.md"
    assert NOTICES_NAME == "THIRD_PARTY_NOTICES.md"
    assert WEIGHTS_DIR_NAME == "weights"
    assert WEIGHT_NAMES == {"voice": "voice.onnx", "asd": "asd.pt"}


def test_manifest_shape_is_dossier_owned() -> None:
    """Behavior: manifest builder emits Dossier-owned bundle kind/version/provenance.
    Failure: manifest loses required identity/provenance fields or reintroduces foreign branding.
    """
    # Minimal smoke on shape (full behavior covered in service tests).
    manifest = build_manifest(
        bundle_id="bundle-1",
        created_at="2026-01-01T00:00:00+00:00",
        dossier_version="0.1.0",
        git_sha="abc123",
        show=type("S", (), {"id": "00000000-0000-0000-0000-000000000001", "name": "Show"})(),
        exported_people=[],
        seat_count=0,
        mic_count=0,
        skipped=[],
        warnings=[],
        threshold_source="settings",
        floor=0.6,
        margin=0.1,
        weights=[],
        files={MANIFEST_NAME: {"sha256": "x", "bytes": 1}},
    )
    assert manifest["bundle_kind"] == BUNDLE_KIND
    assert manifest["bundle_schema_version"] == BUNDLE_SCHEMA_VERSION
    assert manifest["producer"]["app"] == "dossier"
    assert "pen" + "sieve" not in str(manifest).lower()
    assert "files" in manifest
    assert "checksums" not in manifest or isinstance(manifest.get("checksums"), dict)


def test_thresholds_and_roster_payload_are_neutral() -> None:
    """Behavior: thresholds/roster payloads contain only neutral Dossier-owned fields.
    Failure: exported payloads leak foreign schema names or omit required neutral sections.
    """
    thresholds = render_thresholds(floor=0.6, margin=0.1)
    assert thresholds["match"]["match_floor"] == 0.6
    assert "framing" in thresholds and "asd" in thresholds
    roster = build_roster_payload(
        show=type("S", (), {"id": "00000000-0000-0000-0000-000000000001", "name": "Show"})(),
        people=[],
        seats=[],
        mics=[],
    )
    assert roster["roster_kind"] == "dossier.roster"
    assert roster["people"] == []
    assert "pen" + "sieve" not in str(roster).lower()
