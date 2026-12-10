"""SFX placement and gain for the finish pass.

Each active SFX asset gets one deterministic cue on A2 (the first cut, then the
end-card start) and a modest gain. The service caps each cue's duration at the
gap to the next cue, so two stingers can never overlap.
"""

from __future__ import annotations

from app.edit.commands import Command

# Audible accent under the program, not a jump-scare.
SFX_GAIN_DB = -12.0

# Used when the catalog row carries no probed duration.
SFX_DEFAULT_S = 1.0
SFX_MIN_S = 0.25


def sfx_place_commands(
    *, item: int, start_s: float, duration_s: float
) -> list[Command]:
    """Place one imported SFX asset on A2 at its cue."""

    return [
        Command(
            id="timeline.place",
            params={
                "item": item,
                "track": "A2",
                "seconds": start_s,
                "duration": {"seconds": duration_s},
                "video": False,
                "audio": True,
            },
        )
    ]


def sfx_gain_commands(*, clip: int, gain_db: float = SFX_GAIN_DB) -> list[Command]:
    """Set the placed SFX clip's gain (the default is already modest)."""

    return [
        Command(
            id="clip.audioGain",
            params={"clips": [clip], "mode": "set", "db": gain_db},
        )
    ]


__all__ = [
    "SFX_DEFAULT_S",
    "SFX_GAIN_DB",
    "SFX_MIN_S",
    "sfx_gain_commands",
    "sfx_place_commands",
]
