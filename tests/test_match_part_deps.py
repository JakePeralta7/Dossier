"""DB-free ratchets for MatchService parts' explicit dependencies (OOP-07)."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from typing import cast

from app.repositories.unit_of_work import UnitOfWork
from app.services.match_auto import MatchAuto
from app.services.match_face import MatchFace
from app.services.match_mic import MatchMic
from app.services.match_reads import MatchReads
from app.services.match_seats import MatchSeats
from app.services.match_write import MatchWrite
from app.services.matches import MatchService
from app.storage.base import ObjectStore

PARTS = (MatchWrite, MatchSeats, MatchFace, MatchMic, MatchAuto)
SOURCES = tuple(
    Path("app/services") / f"{name}.py"
    for name in ("match_write", "match_seats", "match_face", "match_mic", "match_auto")
)


def test_constructors_take_explicit_dependencies() -> None:
    for part in PARTS:
        params = inspect.signature(part.__init__).parameters
        assert "host" not in params, part.__name__
        assert "uow" in params, part.__name__


def test_no_host_attribute_remains() -> None:
    offenders: list[tuple[str, int]] = []
    for source in SOURCES:
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "self"
                and node.attr == "_host"
            ):
                offenders.append((str(source), node.lineno))
    assert offenders == []


def test_facade_passthroughs_are_removed() -> None:
    for name in (
        "_apply_derived_seats",
        "_carryover_template",
        "_cluster_overview",
        "_enrolled_centroids",
        "_face_grouping",
        "_face_overview",
        "_face_suggestions",
        "_group_by_key",
        "_group_containing",
        "_lock_episode",
        "_mic_cluster_by_person",
        "_record_event",
        "_refresh_attribution",
        "_refresh_speaker_audit",
        "_refresh_speaker_resolution",
        "_representative",
        "_require_known_cluster",
        "_sync_faceprint",
        "_voiceprint_entries",
    ):
        assert not hasattr(MatchService, name), name


def test_parts_construct_without_a_host() -> None:
    uow = cast(UnitOfWork, object())
    reads = cast(MatchReads, object())
    store = cast(ObjectStore, object())
    write = MatchWrite(uow, store=store, reads=reads)
    seats = MatchSeats(uow, reads=reads, write=write)
    face = MatchFace(uow, reads=reads, write=write, seats=seats)
    mic = MatchMic(uow, reads=reads, write=write)
    auto = MatchAuto(uow, reads=reads, write=write, seats=seats, face=face)
    assert isinstance(write, MatchWrite)
    assert isinstance(seats, MatchSeats)
    assert isinstance(face, MatchFace)
    assert isinstance(mic, MatchMic)
    assert isinstance(auto, MatchAuto)
