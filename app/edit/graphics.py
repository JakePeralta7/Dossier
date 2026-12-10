"""Brand overlay and end-card commands for the finish pass.

Placement commands go into the assembly pass (they need only imported item
ids); effect commands go into the finish pass, which targets the clip ids the
assembly returned. FilmCraft clips already carry a built-in Motion and Opacity
effect, so the effects are configured with ``effects.setParam`` instead of
``effects.apply``, which would add a duplicate effect.

The brand sits on V2 above the program, the end card follows the last cut on
V1 (with its audio on A1 when the asset has one), and captions keep their own
track so nothing here can cover them.
"""

from __future__ import annotations

from app.edit.commands import Command

# A conservative overlay: visible without hiding the program underneath.
BRAND_OPACITY = 80.0

# A still end card is held for this long; a video uses its own duration,
# bounded so a rogue asset cannot stall the program.
END_CARD_DEFAULT_S = 3.0
END_CARD_MIN_S = 1.0
END_CARD_MAX_S = 10.0

# ~half a second at 25 fps; short enough to read as a cut, long enough to see.
END_CARD_TRANSITION_FRAMES = 12


def brand_place_commands(
    *, item: int, start_s: float, duration_s: float
) -> list[Command]:
    """Place the imported brand asset on V2 over the program."""

    return [
        Command(
            id="timeline.place",
            params={
                "item": item,
                "track": "V2",
                "seconds": start_s,
                "duration": {"seconds": duration_s},
                "video": True,
                "audio": False,
            },
        )
    ]


def brand_effect_commands(*, clip: int, opacity: float = BRAND_OPACITY) -> list[Command]:
    """Fit the brand clip and set its built-in Opacity effect."""

    return [
        Command(id="clip.fitToFrame", params={"clips": [clip]}),
        Command(
            id="effects.setParam",
            params={
                "clip": clip,
                "effect": "opacity",
                "param": "opacity",
                "value": opacity,
            },
        ),
    ]


def end_card_place_commands(
    *, item: int, start_s: float, duration_s: float, audio: bool
) -> list[Command]:
    """Place the end card after the last cut, with audio on A1 when it has any."""

    video: dict[str, object] = {
        "item": item,
        "track": "V1",
        "seconds": start_s,
        "duration": {"seconds": duration_s},
        "video": True,
        "audio": False,
    }
    commands = [Command(id="timeline.place", params=video)]
    if audio:
        commands.append(
            Command(
                id="timeline.place",
                params={
                    **video,
                    "track": "A1",
                    "video": False,
                    "audio": True,
                },
            )
        )
    return commands


def end_card_transition_commands(*, clip: int) -> list[Command]:
    """A short cross dissolve into a video end card (images hold instead)."""

    return [
        Command(
            id="sequence.applyVideoTransition",
            params={
                "clip": clip,
                "effect": "cross_dissolve",
                "frames": END_CARD_TRANSITION_FRAMES,
                "edge": "in",
                "align": "center",
            },
        )
    ]


__all__ = [
    "BRAND_OPACITY",
    "END_CARD_DEFAULT_S",
    "END_CARD_MAX_S",
    "END_CARD_MIN_S",
    "END_CARD_TRANSITION_FRAMES",
    "brand_effect_commands",
    "brand_place_commands",
    "end_card_place_commands",
    "end_card_transition_commands",
]
