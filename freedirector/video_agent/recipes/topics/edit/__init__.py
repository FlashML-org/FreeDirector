"""Editing topics."""
from .appearance import COLOUR, LIGHT, STYLE
from .compose import COMPOSE
from .lighting import LIGHTING
from .motion import MOTION
from .objects import OBJECTS
from .performance import PERFORMANCE
from .remove import BACKGROUND, CAMERA, SELECTION
from .repose import REPOSE

GROUPS = (COLOUR, LIGHT, LIGHTING, STYLE, PERFORMANCE, OBJECTS, MOTION, REPOSE, SELECTION, BACKGROUND, CAMERA, COMPOSE)

# Browsing an ambiguous topic should explain the choices without selecting a mode.
MENUS = {
    **dict.fromkeys(("light", "lighting", "relight", "relighting", "spotlight", "光照", "灯光", "打光"), LIGHTING),
    **dict.fromkeys(("repose", "subject rotation", "物体朝向"), REPOSE),
}
