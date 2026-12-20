"""Tool shaping: representative read/write tools over a recording fake client."""

from __future__ import annotations

from uuid import uuid4

import pytest

from dossier_mcp import operations, runtime
from dossier_mcp.helpers import (
    episodes,
    identity,
    jobs,
    people,
    resources,
    seasons,
    shows,
    stats,
    tracks,
    training,
    transcript,
    turns,
)
from tests.fakes import FakeClient, make_result


def _client(*outcomes: object) -> FakeClient:
    client = FakeClient(outcomes)
    runtime.set_client(client)  # type: ignore[arg-type]
    return client


def test_shows_list_shapes_a_page() -> None:
    client = _client(make_result(data={"items": [{"id": 1}, {"id": 2}, {"id": 3}], "total": 3}))
    result = shows.shows_list(limit=2)
    assert result["items"] == [{"id": 1}, {"id": 2}]
    assert result["has_more"] is True
    assert result["next_offset"] == 2
    assert result["total"] == 3
    assert result["returned_count"] == 2
    call = client.calls[0]
    assert call.operation_id == "shows_list"
    assert call.query == {"limit": 3, "offset": 0}


def test_paged_probe_never_exceeds_the_dossier_limit() -> None:
    # Dossier validates list limits with le=500, so a max-rows cap of 500 (or
    # more) must still send limit=500 at most: page 499 + one probe row.
    runtime.set_max_rows(500)
    client = _client(make_result(data={"items": [], "total": 0}))
    result = shows.shows_list(limit=500)
    assert client.calls[0].query == {"limit": 500, "offset": 0}
    assert result["has_more"] is False


def test_shows_get_passes_the_path_parameter() -> None:
    show_id = uuid4()
    client = _client(make_result(data={"id": str(show_id), "name": "Pilot"}))
    assert shows.shows_get(show_id) == {"id": str(show_id), "name": "Pilot"}
    assert client.calls[0].path_params == {"show_id": str(show_id)}


def test_people_list_forwards_filters() -> None:
    client = _client(make_result(data={"items": [], "total": 0}))
    people.people_list(show_id=None, search="ann", limit=10)
    assert client.calls[0].query == {"search": "ann", "limit": 11, "offset": 0}


def test_jobs_list_forwards_filters() -> None:
    episode_id = uuid4()
    client = _client(make_result(data={"items": [], "total": 0}))
    jobs.jobs_list(status="failed", episode_id=episode_id)
    assert client.calls[0].query == {
        "status": "failed",
        "episode_id": str(episode_id),
        "limit": 51,
        "offset": 0,
    }


def test_seasons_list_caps_bare_arrays() -> None:
    runtime.set_max_rows(2)
    _client(make_result(data=[{"id": 1}, {"id": 2}, {"id": 3}]))
    result = seasons.seasons_list(uuid4())
    assert result["items"] == [{"id": 1}, {"id": 2}]
    assert result["total_count"] == 3
    assert result["truncated"] is True


def test_identity_matches_is_an_array() -> None:
    _client(make_result(data=[{"cluster": "a"}, {"cluster": "b"}]))
    result = identity.identity_matches(uuid4())
    assert result["returned_count"] == 2
    assert result["truncated"] is False


def test_transcript_get_returns_an_object() -> None:
    _client(make_result(data={"segments": [{"text": "hello"}]}))
    assert transcript.transcript_get(uuid4()) == {"segments": [{"text": "hello"}]}


def test_stats_show_uses_show_path() -> None:
    show_id = uuid4()
    client = _client(make_result(data={"episodes": 2}))
    assert stats.stats_show(show_id) == {"episodes": 2}
    assert client.calls[0].operation_id == "stats_show"
    assert client.calls[0].path_params == {"show_id": str(show_id)}


def test_tracks_list_pages() -> None:
    client = _client(make_result(data={"items": [{"id": "t"}], "total": 1}))
    result = tracks.tracks_list(uuid4(), limit=5)
    assert result["items"] == [{"id": "t"}]
    assert client.calls[0].query == {"limit": 6, "offset": 0}


def test_turns_list_unattributed_pages() -> None:
    _client(make_result(data={"items": [], "total": 0}))
    turns.turns_list_unattributed(uuid4())
    assert runtime.get_client().calls[0].operation_id == "turns_list_unattributed"


def test_training_list_runs_forwards_kind() -> None:
    client = _client(make_result(data={"items": [], "total": 0}))
    training.training_list_runs(kind="asd")
    assert client.calls[0].query == {"kind": "asd", "limit": 51, "offset": 0}


def test_resources_list_forwards_filters() -> None:
    client = _client(make_result(data={"items": [], "total": 0}))
    resources.resources_list(uuid4(), kind="video", include_archived=True)
    assert client.calls[0].query == {
        "kind": "video",
        "include_archived": True,
        "limit": 51,
        "offset": 0,
    }


def test_write_tool_returns_the_object() -> None:
    runtime.set_read_only(False)
    _client(make_result(data={"id": "new"}))
    assert shows.shows_create({"name": "Pilot"}) == {"id": "new"}


def test_write_tool_normalizes_an_empty_body() -> None:
    runtime.set_read_only(False)
    _client(make_result(status=202))
    assert jobs.jobs_cancel(uuid4()) == {"success": True, "status": 202}


def test_delete_tool_returns_the_deleted_envelope() -> None:
    runtime.set_read_only(False)
    _client(make_result(status=204))
    assert episodes.episodes_delete(uuid4(), confirm=True) == {"deleted": True, "status": 204}


DESTRUCTIVE_CALLS = {
    "episodes_delete": lambda: episodes.episodes_delete(uuid4()),
    "seasons_delete": lambda: seasons.seasons_delete(uuid4(), uuid4()),
    "people_delete": lambda: people.people_delete(uuid4()),
    "identity_merge_face_clusters": lambda: identity.identity_merge_face_clusters(uuid4(), {}),
    "identity_split_face_cluster": lambda: identity.identity_split_face_cluster(uuid4(), {}),
    "identity_merge_clusters": lambda: identity.identity_merge_clusters(uuid4(), {}),
    "identity_split_cluster": lambda: identity.identity_split_cluster(uuid4(), "c", {}),
    "identity_carryover_confirm": lambda: identity.identity_carryover_confirm(uuid4(), {}),
    "identity_enrol_face_exemplar": lambda: identity.identity_enrol_face_exemplar(uuid4(), "c", {}),
    "identity_auto_assign_faces": lambda: identity.identity_auto_assign_faces(uuid4()),
}


def test_destructive_table_covers_every_registry_destructive_operation() -> None:
    assert set(DESTRUCTIVE_CALLS) == {
        operation.id for operation in operations.destructive_operations()
    }


@pytest.mark.parametrize("name", sorted(DESTRUCTIVE_CALLS))
def test_destructive_tools_require_confirm(name: str) -> None:
    runtime.set_read_only(False)
    _client()
    with pytest.raises(runtime.DossierMcpError) as caught:
        DESTRUCTIVE_CALLS[name]()
    assert caught.value.code == "CONFIRMATION_REQUIRED"
    assert name in caught.value.message
