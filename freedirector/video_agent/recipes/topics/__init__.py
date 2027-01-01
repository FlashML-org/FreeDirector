"""Recipes in topic order."""
from . import edit
from .deliver import DELIVER
from .inspect import INSPECT
from .locate import LOCATE
from .recover import RECOVER
from .verify import RESULT, VERIFY_MOTION


GROUPS = (INSPECT, LOCATE, *edit.GROUPS, VERIFY_MOTION, RESULT, RECOVER, DELIVER)
CARDS = tuple(card for group in GROUPS for card in group.cards)
PARENT = {card.key: group for group in GROUPS for card in group.cards}
assert len(PARENT) == len(CARDS)
