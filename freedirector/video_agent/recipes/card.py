"""Short planning advice paired with partial arguments to one real operation."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Recipe:
    key: str
    tool: str
    cues: str                 # Phrases separated by |. Use actions, relations and ordinary object classes.
    tip: str                  # Enough to choose a method before asking for the full card.
    method: str
    recovery: str
    defaults: dict = field(default_factory=dict)
    origin: str = "either"    # imported, generated or either
    requires: tuple = ()      # Other tools essential to this route
    file_only: bool = False
    inputs: tuple[str, ...] | None = None  # Only when the method takes its own arguments.
    control: str | None = None  # Prefer this direct control when offered by the session.


@dataclass(frozen=True)
class Group:
    path: str
    purpose: str
    constraint: str
    cards: tuple[Recipe, ...]


def patch(key, mode, cues, tip, method, recovery, **defaults):
    return Recipe(key, "edit_region", cues, tip, method, recovery, dict(mode=mode, **defaults), "imported")


def action(key, mode, cues, tip, method, recovery):
    return Recipe(key, "place_reference", cues, tip, method, recovery, dict(mode=mode), "imported")


def removal(key, camera, cues, tip, method, recovery, **kwargs):
    return Recipe(key, "layer_remove", cues, tip, method, recovery, dict(camera=camera, **kwargs), "imported")
