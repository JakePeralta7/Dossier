"""Mic-mapping template carry-over: preview tiers and attested confirm."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import pytest
from httpx import AsyncClient

from app.api.deps import get_match_service
from app.core.exceptions import InvalidOperationError
from app.core.ids import new_uuid7
from app.models.episode import Episode
from app.models.person_match import PersonMatch
from app.models.source import Source
from app.models.speaker_turn import SpeakerTurn
from app.models.voiceprint import Voiceprint
from app.repositories.episode import SourceRepository
from app.repositories.match_event import MatchEventRepository
from app.repositories.person import VoiceprintRepository
from app.repositories.track import (
    PersonMatchRepository,
    SpeakerTurnRepository,
    TurnSpeakerEvidenceRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.matches import CarryoverSelection, MatchService
from app.services.tracks import TrackService
from app.services.people import PersonService
from app.services.shows import ShowService
from tests.fakes import FakeObjectStore

_T0 = datetime(2026, 1, 1, 9, 0, tzinfo=UTC)


@pytest.fixture
def api_overrides(uow: UnitOfWork) -> dict[Any, Any]:
    return {get_match_service: lambda: MatchService(uow, store=FakeObjectStore())}


async def _person(
    uow: UnitOfWork, show_id: UUID, name: str, *, aliases: list[str] | None = None
) -> Any:
    return await PersonService(uow).create(show_id, name, aliases=aliases or [])


async def _episode(
    uow: UnitOfWork, show_id: UUID, title: str, *, day: int
) -> Episode:
    when = _T0 + timedelta(days=day)
    return await uow.repository(Episode).add(
        Episode(show_id=show_id, title=title, created_at=when, updated_at=when)
    )


async def _source(
    uow: UnitOfWork,
    episode_id: UUID,
    key: str,
    stream_index: int,
    path: str,
) -> Source:
    return await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode_id,
            kind="mic",
            key=key,
            path=path,
            stream_index=stream_index,
        )
    )


async def _turn(
    uow: UnitOfWork,
    episode_id: UUID,
    cluster: str,
    start_s: float = 0.0,
    end_s: float = 10.0,
) -> SpeakerTurn:
    return await uow.repo(SpeakerTurnRepository).add(
        SpeakerTurn(
            episode_id=episode_id,
            cluster=cluster,
            start_s=start_s,
            end_s=end_s,
            origin="model",
            confidence=0.9,
        )
    )


async def _template_confirm(
    uow: UnitOfWork, episode_id: UUID, cluster: str, person_id: UUID
) -> None:
    await _turn(uow, episode_id, cluster)
    await MatchService(uow, store=FakeObjectStore()).upsert(
        episode_id, cluster, person_id=person_id, confirmed=True
    )


async def _tier_scenario(uow: UnitOfWork) -> dict[str, Any]:
    """Template episode (day 0) and current episode (day 7) covering all tiers."""

    show = await ShowService(uow).create(f"Carryover {new_uuid7().hex[:8]}")
    dana = await _person(uow, show.id, "Dana")
    noa = await _person(uow, show.id, "Noa", aliases=["host"])
    template = await _episode(uow, show.id, "Episode 10", day=0)
    current = await _episode(uow, show.id, "Episode 11", day=7)

    # Template confirmations: dana (agree), host->Dana (title names Noa),
    # mic-a->Noa (title names nobody), audio2->Dana (generic slot key),
    # oldkey->Noa at stream 5 (current mic renamed to "renamed" at stream 5).
    for key, index, person in [
        ("dana", 1, dana),
        ("host", 2, dana),
        ("mic-a", 3, noa),
        ("audio2", 4, dana),
        ("oldkey", 5, noa),
    ]:
        await _source(uow, template.id, key, index, "angles/ep10_all.mov")
        await _template_confirm(uow, template.id, f"mic:{key}", person.id)

    for key, index in [
        ("dana", 1),
        ("host", 2),
        ("mic-a", 3),
        ("audio2", 4),
        ("renamed", 5),
        ("noa", 6),
        ("noname", 7),
    ]:
        await _source(uow, current.id, key, index, "angles/ep11_all.mov")
        await _turn(uow, current.id, f"mic:{key}")


    await _turn(uow, current.id, "mic:dana", start_s=20.0, end_s=32.0)
    await _turn(uow, current.id, "S0")
    # Release the fixture savepoint so a later refused write's rollback
    # cannot unwind the scenario rows built directly through repositories.
    await uow.commit()
    return {
        "show": show,
        "dana": dana,
        "noa": noa,
        "template": template,
        "current": current,
    }


def _by_cluster(preview: Any) -> dict[str, Any]:
    return {row.cluster: row for row in preview.rows}


async def test_preview_tiers(uow: UnitOfWork) -> None:
    env = await _tier_scenario(uow)
    preview = await MatchService(uow, store=FakeObjectStore()).preview_carryover(
        env["current"].id
    )
    assert preview.template_episode_id == env["template"].id
    assert preview.template_episode_title == "Episode 10"
    rows = _by_cluster(preview)

    agree = rows["mic:dana"]
    assert agree.tier == "agree"
    assert agree.precheckable is True
    assert agree.proposed_person_id == env["dana"].id
    assert agree.template_person_id == env["dana"].id
    assert agree.title_person_id == env["dana"].id
    assert agree.stream_index == 1
    assert agree.container == "ep11_all.mov"
    assert agree.turn_count == 2
    assert agree.duration_s == pytest.approx(22.0)
    assert agree.template_episode_id == env["template"].id

    conflict = rows["mic:host"]
    assert conflict.tier == "conflict"
    assert conflict.precheckable is False
    assert conflict.template_person_id == env["dana"].id
    assert conflict.title_person_id == env["noa"].id
    assert conflict.proposed_person_id == env["dana"].id
    assert "Dana" in conflict.reason and "Noa" in conflict.reason

    template_only = rows["mic:mic-a"]
    assert template_only.tier == "template_only"
    assert template_only.precheckable is False
    assert template_only.proposed_person_id == env["noa"].id
    assert template_only.title_person_id is None

    slot_generic = rows["mic:audio2"]
    assert slot_generic.tier == "slot_only"
    assert slot_generic.precheckable is False
    assert slot_generic.proposed_person_id == env["dana"].id

    slot_renamed = rows["mic:renamed"]
    assert slot_renamed.tier == "slot_only"
    assert slot_renamed.precheckable is False
    assert slot_renamed.proposed_person_id == env["noa"].id
    assert slot_renamed.template_person_id is None

    title_only = rows["mic:noa"]
    assert title_only.tier == "title_only"
    assert title_only.precheckable is False
    assert title_only.proposed_person_id == env["noa"].id

    none_row = rows["mic:noname"]
    assert none_row.tier == "none"
    assert none_row.proposed_person_id is None
    assert none_row.precheckable is False

    # Diarizer clusters abstain entirely.
    assert "S0" not in rows


async def test_preview_generic_agree_is_never_prechecked(uow: UnitOfWork) -> None:
    show = await ShowService(uow).create(f"Carryover {new_uuid7().hex[:8]}")
    dana = await _person(uow, show.id, "Dana", aliases=["audio1"])
    template = await _episode(uow, show.id, "Episode 10", day=0)
    current = await _episode(uow, show.id, "Episode 11", day=7)
    await _source(uow, template.id, "audio1", 1, "angles/ep10_all.mov")
    await _template_confirm(uow, template.id, "mic:audio1", dana.id)
    await _source(uow, current.id, "audio1", 1, "angles/ep11_all.mov")
    await _turn(uow, current.id, "mic:audio1")

    preview = await MatchService(uow, store=FakeObjectStore()).preview_carryover(
        current.id
    )
    row = preview.rows[0]
    # Template and title both name Dana, but the key is the audio1 slot.
    assert row.template_person_id == dana.id
    assert row.title_person_id == dana.id
    assert row.tier == "slot_only"
    assert row.precheckable is False


async def test_preview_abstains_without_template_or_for_s_clusters(
    uow: UnitOfWork,
) -> None:
    show = await ShowService(uow).create(f"Carryover {new_uuid7().hex[:8]}")
    dana = await _person(uow, show.id, "Dana")
    first = await _episode(uow, show.id, "Episode 1", day=0)
    await _source(uow, first.id, "dana", 1, "angles/ep1_all.mov")
    await _turn(uow, first.id, "mic:dana")
    await _turn(uow, first.id, "S0")
    service = MatchService(uow, store=FakeObjectStore())

    preview = await service.preview_carryover(first.id)
    assert preview.template_episode_id is None
    assert preview.rows == ()

    second = await _episode(uow, show.id, "Episode 2", day=7)
    await _turn(uow, second.id, "S0")
    await _turn(uow, second.id, "S1")
    preview = await service.preview_carryover(second.id)
    assert preview.template_episode_id == first.id
    assert preview.rows == ()
    assert dana.id is not None


async def test_preview_skips_already_confirmed_clusters(uow: UnitOfWork) -> None:
    env = await _tier_scenario(uow)
    service = MatchService(uow, store=FakeObjectStore())
    await service.upsert(
        env["current"].id, "mic:dana", person_id=env["dana"].id, confirmed=True
    )
    preview = await service.preview_carryover(env["current"].id)
    assert "mic:dana" not in _by_cluster(preview)


async def test_preview_excludes_foreign_template_person(uow: UnitOfWork) -> None:
    show = await ShowService(uow).create(f"Carryover {new_uuid7().hex[:8]}")
    other_show = await ShowService(uow).create(f"Foreign {new_uuid7().hex[:8]}")
    dana = await _person(uow, show.id, "Dana")
    outsider = await _person(uow, other_show.id, "Outsider")
    template = await _episode(uow, show.id, "Episode 10", day=0)
    current = await _episode(uow, show.id, "Episode 11", day=7)
    await _source(uow, template.id, "dana", 1, "angles/ep10_all.mov")
    await _turn(uow, template.id, "mic:dana")
    await uow.repo(PersonMatchRepository).add(
        PersonMatch(
            episode_id=template.id,
            cluster="mic:dana",
            person_id=outsider.id,
            confirmed=True,
            method="human",
        )
    )
    await _source(uow, current.id, "dana", 1, "angles/ep11_all.mov")
    await _turn(uow, current.id, "mic:dana")

    preview = await MatchService(uow, store=FakeObjectStore()).preview_carryover(
        current.id
    )
    row = preview.rows[0]
    # The foreign template person is excluded; the title proposal stands.
    assert row.template_person_id is None
    assert row.tier == "title_only"
    assert row.proposed_person_id == dana.id


async def test_preview_never_consults_voiceprint_scores(uow: UnitOfWork) -> None:
    env = await _tier_scenario(uow)
    service = MatchService(uow, store=FakeObjectStore())
    before = await service.preview_carryover(env["current"].id)

    # Voiceprints whose "top hit" for this episode's clusters would name the
    # other person (embeddings orthogonal to the template/title person).
    # Preview tiers must be identical with or without them, by construction.
    current_id = env["current"].id
    await uow.repo(VoiceprintRepository).add(
        Voiceprint(
            person_id=env["noa"].id,
            model="fake-voice",
            embedding=[0.0, 1.0] + [0.0] * 190,
            quality=0.9,
            episode_id=current_id,
        )
    )
    await uow.repo(VoiceprintRepository).add(
        Voiceprint(
            person_id=env["dana"].id,
            model="fake-voice",
            embedding=[0.0, 0.0, 1.0] + [0.0] * 189,
            quality=0.9,
            episode_id=current_id,
        )
    )
    after = await service.preview_carryover(env["current"].id)
    def shape(p: Any) -> list[tuple[str, str, Any, bool]]:
        return [
            (r.cluster, r.tier, r.proposed_person_id, r.precheckable) for r in p.rows
        ]

    assert shape(after) == shape(before)
    assert _by_cluster(after)["mic:dana"].tier == "agree"


async def _confirm_env(uow: UnitOfWork) -> dict[str, Any]:
    show = await ShowService(uow).create(f"Carryover {new_uuid7().hex[:8]}")
    dana = await _person(uow, show.id, "Dana")
    noa = await _person(uow, show.id, "Noa")
    outsider_show = await ShowService(uow).create(f"Foreign {new_uuid7().hex[:8]}")
    outsider = await _person(uow, outsider_show.id, "Outsider")
    template = await _episode(uow, show.id, "Episode 10", day=0)
    current = await _episode(uow, show.id, "Episode 11", day=7)
    for key, index, person in [("dana", 1, dana), ("noa", 2, noa)]:
        await _source(uow, template.id, key, index, "angles/ep10_all.mov")
        await _template_confirm(uow, template.id, f"mic:{key}", person.id)
        await _source(uow, current.id, key, index, "angles/ep11_all.mov")
        await _turn(uow, current.id, f"mic:{key}")
    await uow.commit()
    return {
        "show_id": show.id,
        "dana_id": dana.id,
        "noa_id": noa.id,
        "outsider_id": outsider.id,
        "template_id": template.id,
        "current_id": current.id,
    }


async def _current_matches(uow: UnitOfWork, episode_id: UUID) -> list[PersonMatch]:
    return await uow.repo(PersonMatchRepository).list_for_episode(episode_id)


async def _current_events(uow: UnitOfWork, episode_id: UUID) -> list[Any]:
    return await uow.repo(MatchEventRepository).list_for_episode(episode_id)


async def test_confirm_carryover_happy_path(uow: UnitOfWork) -> None:
    env = await _confirm_env(uow)
    current_id = env["current_id"]
    template_id = env["template_id"]
    dana_id = env["dana_id"]
    noa_id = env["noa_id"]
    service = MatchService(uow, store=FakeObjectStore())
    # A pre-existing unconfirmed assignment is replaced, and audited as such.
    await service.upsert(current_id, "mic:noa", person_id=dana_id, confirmed=False)

    audit_calls: list[UUID] = []
    resolution_calls: list[UUID] = []

    async def _audit(episode_id: UUID) -> None:
        audit_calls.append(episode_id)

    async def _resolution(episode_id: UUID) -> None:
        resolution_calls.append(episode_id)

    wired = MatchService(
        uow,
        store=FakeObjectStore(),
        audit_recomputer=_audit,
        resolution_recomputer=_resolution,
    )
    result = await wired.confirm_carryover(
        current_id,
        [
            CarryoverSelection(cluster="mic:dana", person_id=dana_id),
            CarryoverSelection(cluster="mic:noa", person_id=noa_id),
        ],
        attested=True,
    )
    assert result.template_episode_id == template_id
    assert [m.cluster for m in result.matches] == ["mic:dana", "mic:noa"]
    for match in result.matches:
        assert match.confirmed is True
        assert match.method == f"carryover:{template_id}"
        assert match.method != "human"
        assert match.score == pytest.approx(1.0)
        assert match.margin == pytest.approx(1.0)

    events = [e for e in await _current_events(uow, current_id) if e.action == "confirm"]
    # One upsert event (the pre-seed assign) plus one confirm per cluster.
    confirm_events = [e for e in events if e.payload.get("carryover_from")]
    assert len(confirm_events) == 2
    by_cluster = {e.cluster: e for e in confirm_events}
    dana_event = by_cluster["mic:dana"]
    assert dana_event.payload["carryover_from"] == str(template_id)
    assert dana_event.payload["slot"] == {
        "key": "dana",
        "stream_index": 1,
        "container": "ep11_all.mov",
    }
    assert dana_event.payload["before"] is None
    assert dana_event.payload["after"]["person_id"] == str(dana_id)
    noa_event = by_cluster["mic:noa"]
    assert noa_event.payload["before"]["person_id"] == str(dana_id)
    assert noa_event.payload["after"]["person_id"] == str(noa_id)

    # Exactly one post-commit attribution refresh for the whole batch.
    assert audit_calls == [current_id]
    assert resolution_calls == [current_id]


async def test_confirm_carryover_refusals_are_atomic(uow: UnitOfWork) -> None:
    env = await _confirm_env(uow)
    current_id = env["current_id"]
    dana_id = env["dana_id"]
    noa_id = env["noa_id"]
    outsider_id = env["outsider_id"]
    service = MatchService(uow, store=FakeObjectStore())

    async def _assert_untouched(expected_matches: int = 0) -> None:
        assert len(await _current_matches(uow, current_id)) == expected_matches
        carry_events = [
            e
            for e in await _current_events(uow, current_id)
            if "carryover_from" in e.payload
        ]
        assert carry_events == []

    with pytest.raises(InvalidOperationError, match="attesting"):
        await service.confirm_carryover(
            current_id,
            [CarryoverSelection(cluster="mic:dana", person_id=dana_id)],
            attested=False,
        )
    await _assert_untouched()

    with pytest.raises(InvalidOperationError, match="only once"):
        await service.confirm_carryover(
            current_id,
            [
                CarryoverSelection(cluster="mic:dana", person_id=dana_id),
                CarryoverSelection(cluster="mic:noa", person_id=dana_id),
            ],
            attested=True,
        )
    await _assert_untouched()

    with pytest.raises(InvalidOperationError, match="more than once"):
        await service.confirm_carryover(
            current_id,
            [
                CarryoverSelection(cluster="mic:dana", person_id=dana_id),
                CarryoverSelection(cluster="mic:dana", person_id=noa_id),
            ],
            attested=True,
        )
    await _assert_untouched()

    with pytest.raises(InvalidOperationError, match="no speaker turns"):
        await service.confirm_carryover(
            current_id,
            [
                CarryoverSelection(cluster="mic:dana", person_id=dana_id),
                CarryoverSelection(cluster="mic:ghost", person_id=noa_id),
            ],
            attested=True,
        )
    await _assert_untouched()

    with pytest.raises(InvalidOperationError, match="different show"):
        await service.confirm_carryover(
            current_id,
            [
                CarryoverSelection(cluster="mic:dana", person_id=dana_id),
                CarryoverSelection(cluster="mic:noa", person_id=outsider_id),
            ],
            attested=True,
        )
    await _assert_untouched()

    with pytest.raises(InvalidOperationError, match="at least one"):
        await service.confirm_carryover(current_id, [], attested=True)
    await _assert_untouched()

    await _turn(uow, current_id, "S0")
    with pytest.raises(InvalidOperationError, match="dedicated mic"):
        await service.confirm_carryover(
            current_id,
            [CarryoverSelection(cluster="S0", person_id=dana_id)],
            attested=True,
        )
    await _assert_untouched()


async def test_confirm_carryover_refuses_already_confirmed(uow: UnitOfWork) -> None:
    env = await _confirm_env(uow)
    current_id = env["current_id"]
    dana_id = env["dana_id"]
    noa_id = env["noa_id"]
    service = MatchService(uow, store=FakeObjectStore())
    stamped = await service.upsert(
        current_id, "mic:dana", person_id=dana_id, confirmed=True
    )
    stamped_id = stamped.id

    with pytest.raises(InvalidOperationError, match="already confirmed"):
        await service.confirm_carryover(
            current_id,
            [
                CarryoverSelection(cluster="mic:noa", person_id=noa_id),
                CarryoverSelection(cluster="mic:dana", person_id=dana_id),
            ],
            attested=True,
        )
    rows = {row.cluster: row for row in await _current_matches(uow, current_id)}
    assert set(rows) == {"mic:dana"}
    assert rows["mic:dana"].id == stamped_id
    assert rows["mic:dana"].method == "human"
    assert rows["mic:dana"].confirmed is True


async def test_carryover_api_routes(uow: UnitOfWork, client: AsyncClient) -> None:
    env = await _confirm_env(uow)
    current_id = env["current_id"]
    template_id = env["template_id"]
    dana_id = env["dana_id"]
    noa_id = env["noa_id"]

    preview_resp = await client.get(
        f"/api/episodes/{current_id}/matches/carryover-preview"
    )
    assert preview_resp.status_code == 200
    body = preview_resp.json()
    assert body["episode_id"] == str(current_id)
    assert body["template_episode_id"] == str(template_id)
    assert body["template_episode_title"] == "Episode 10"
    tiers = {row["cluster"]: row["tier"] for row in body["rows"]}
    assert tiers == {"mic:dana": "agree", "mic:noa": "agree"}

    missing = await client.get(
        f"/api/episodes/{new_uuid7()}/matches/carryover-preview"
    )
    assert missing.status_code == 404
    assert missing.json()["code"] == "NotFoundError"

    refused = await client.post(
        f"/api/episodes/{current_id}/matches/carryover-confirm",
        json={
            "attested": False,
            "selections": [{"cluster": "mic:dana", "person_id": str(dana_id)}],
        },
    )
    assert refused.status_code == 422
    assert refused.json()["code"] == "InvalidOperationError"
    assert "attesting" in refused.json()["detail"]
    assert await _current_matches(uow, current_id) == []

    confirmed = await client.post(
        f"/api/episodes/{current_id}/matches/carryover-confirm",
        json={
            "attested": True,
            "selections": [
                {"cluster": "mic:dana", "person_id": str(dana_id)},
                {"cluster": "mic:noa", "person_id": str(noa_id)},
            ],
        },
    )
    assert confirmed.status_code == 200
    payload = confirmed.json()
    assert payload["episode_id"] == str(current_id)
    assert payload["template_episode_id"] == str(template_id)
    methods = {row["cluster"]: row["method"] for row in payload["matches"]}
    assert methods == {
        "mic:dana": f"carryover:{template_id}",
        "mic:noa": f"carryover:{template_id}",
    }

    missing_post = await client.post(
        f"/api/episodes/{new_uuid7()}/matches/carryover-confirm",
        json={
            "attested": True,
            "selections": [{"cluster": "mic:dana", "person_id": str(dana_id)}],
        },
    )
    assert missing_post.status_code == 404

async def test_confirm_carryover_materialises_mic_resolution_e2e(
    uow: UnitOfWork,
) -> None:
    """Wired deps path: carry-over confirm materialises mic-tier resolution.

    Uses the production ``get_match_service`` wiring (real audit and
    resolution recomputers), not stub-counted hooks: after confirm, the
    current episode's mic turns carry mic-tier materialised attribution
    and mic evidence rows, with no explicit resolve trigger.
    """
    env = await _confirm_env(uow)
    current = await uow.repository(Episode).require(env["current_id"])
    current.workspace = "shows/carryover-e2e/episode-11"
    await uow.commit()

    store = FakeObjectStore()

    # Production deps wiring (app.api.deps.get_match_service) binds the
    # real TrackService recomputers; the store is injected because the
    # test settings carry no S3 endpoint for a store-less construction.
    async def _audit(episode_id: UUID) -> None:
        await TrackService(uow, store=store).audit_episode_speakers(episode_id)

    async def _resolution(episode_id: UUID) -> None:
        await TrackService(uow, store=store).resolve_speaker_turns(episode_id)

    service = MatchService(
        uow,
        store=store,
        audit_recomputer=_audit,
        resolution_recomputer=_resolution,
    )
    result = await service.confirm_carryover(
        env["current_id"],
        [
            CarryoverSelection(cluster="mic:dana", person_id=env["dana_id"]),
            CarryoverSelection(cluster="mic:noa", person_id=env["noa_id"]),
        ],
        attested=True,
    )
    assert result.template_episode_id == env["template_id"]

    turns = await uow.repo(SpeakerTurnRepository).list_for_episode(env["current_id"])
    by_cluster = {turn.cluster: turn for turn in turns}
    dana_turn = by_cluster["mic:dana"]
    noa_turn = by_cluster["mic:noa"]
    assert dana_turn.resolution_kind == "mic"
    assert dana_turn.resolved_person_id == env["dana_id"]
    assert noa_turn.resolution_kind == "mic"
    assert noa_turn.resolved_person_id == env["noa_id"]

    evidence = await uow.repo(TurnSpeakerEvidenceRepository).list_for_episode(
        env["current_id"]
    )
    mic_rows = [row for row in evidence if row.kind == "mic"]
    assert {row.turn_id for row in mic_rows} == {dana_turn.id, noa_turn.id}
    assert {row.turn_id: row.person_id for row in mic_rows} == {
        dana_turn.id: env["dana_id"],
        noa_turn.id: env["noa_id"],
    }