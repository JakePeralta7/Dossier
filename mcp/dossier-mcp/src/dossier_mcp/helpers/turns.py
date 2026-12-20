"""Speaker-turn tools: turns, audit, unattributed turns and overrides."""

from __future__ import annotations

from typing import Any

from dossier_client.models import SpeakerOverrideRequest

from dossier_mcp import runtime
from dossier_mcp.helpers._shared import paged, write
from dossier_mcp.results import ListResult
from dossier_mcp.schema import EpisodeId, Limit, Offset, TurnId

__all__ = [
    "register_writes",
    "turns_list",
    "turns_list_unattributed",
    "turns_override_speaker",
    "turns_resolve_speakers",
    "turns_speaker_audit",
]


@runtime.dossier_errors
def turns_list(episode_id: EpisodeId, limit: Limit = 50, offset: Offset = 0) -> ListResult:
    """List an episode's speaker turns (paginated envelope)."""
    return paged(
        runtime.get_client(),
        "turns_list",
        path_params={"episode_id": str(episode_id)},
        limit=limit,
        offset=offset,
    )


@runtime.dossier_errors
def turns_speaker_audit(episode_id: EpisodeId, limit: Limit = 50, offset: Offset = 0) -> ListResult:
    """List an episode's speaker audit rows (paginated envelope)."""
    return paged(
        runtime.get_client(),
        "turns_speaker_audit",
        path_params={"episode_id": str(episode_id)},
        limit=limit,
        offset=offset,
    )


@runtime.dossier_errors
def turns_list_unattributed(
    episode_id: EpisodeId, limit: Limit = 50, offset: Offset = 0
) -> ListResult:
    """List an episode's unattributed turns (paginated envelope)."""
    return paged(
        runtime.get_client(),
        "turns_list_unattributed",
        path_params={"episode_id": str(episode_id)},
        limit=limit,
        offset=offset,
    )


@runtime.dossier_errors
def turns_resolve_speakers(episode_id: EpisodeId) -> dict[str, Any]:
    """Run speaker resolution for an episode."""
    return write(
        runtime.get_client(),
        "turns_resolve_speakers",
        path_params={"episode_id": str(episode_id)},
    )


@runtime.dossier_errors
def turns_override_speaker(
    episode_id: EpisodeId, turn_id: TurnId, body: SpeakerOverrideRequest
) -> dict[str, Any]:
    """Override the speaker of one turn."""
    return write(
        runtime.get_client(),
        "turns_override_speaker",
        path_params={"episode_id": str(episode_id), "turn_id": str(turn_id)},
        body=body,
    )


def register_writes() -> None:
    """Register this domain's write tools (called only when writes are enabled)."""
    runtime.register_tool(turns_resolve_speakers, "turns_resolve_speakers")
    runtime.register_tool(turns_override_speaker, "turns_override_speaker")


runtime.register_tool(turns_list, "turns_list")
runtime.register_tool(turns_speaker_audit, "turns_speaker_audit")
runtime.register_tool(turns_list_unattributed, "turns_list_unattributed")
