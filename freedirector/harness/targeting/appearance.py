# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Literal colour and phrase handling for short appearance requests.

The source query belongs to the caller. Only the output description and paint
parameters are derived here. Tracking always gets the original query.
"""
import colorsys
import re

from PIL import ImageColor

from freedirector.harness.targeting import grounding

_COLORS = grounding.COLOURS | ImageColor.colormap.keys()


def _color(text):
    """An exact CSS value, words for the colour tool, or None for a non-colour."""
    parts = text.lower().replace("-", " ").split()
    name = "".join(parts)
    if name in ImageColor.colormap:
        return [c / 255 for c in ImageColor.getrgb(name)]
    # A shade and its hue can name a single pigment, e.g. "navy blue".
    if len(parts) == 2 and all(w in ImageColor.colormap for w in parts):
        first, second = (colorsys.rgb_to_hsv(*ImageColor.getrgb(w)) for w in parts)
        if first[1] and second[1] and first[0] == second[0]:
            return _color(parts[0])
    color = " ".join(parts)
    while parts and parts[0] in grounding.SHADES:
        parts.pop(0)
    return color if "".join(parts) in _COLORS else None


def _words(text):
    words = text.split()
    if len(words) > 1 and words[0].lower() in grounding.LEAD | grounding.OWNERS:
        return words[1:]
    return words


def surface(query):
    """Keep an explicit owner intact when formatting a new appearance.

    Only a colour on the named part can select paint. The owner remains in
    the caption and never becomes the tracking target.
    """
    owner, part = re.fullmatch(r"(.*['’]s?\s+)?(.*)", " ".join(query.split())).groups()
    words = _words(part)
    for end in range(len(words) - 1, 0, -1):
        color = _color(" ".join(words[:end]))
        if color is None:
            continue
        if words[end].lower() in grounding.BREAK or _color(words[end]):
            break
        return owner or "", " ".join(words[end:]), color
    return owner or "", " ".join(words), None


def color_request(subject, target):
    """Accept a colour alone or a colour followed by the same subject."""
    color = _color(target or "")
    if color is not None or not target:
        return color
    words = _words(target.lower())
    name = subject.lower().split()
    if name and words[-len(name):] == name:
        return _color(" ".join(words[:-len(name)]))
    return None


def describe(owner, subject, target, action):
    """Preserve complete requested descriptions. Supply a subject for a bare colour or texture, not for a description
    naming the subject's noun ("brushed copper mug" for the coffee mug). A recolour's words are a colour ("dusty
    rose tracksuit jacket")."""
    phrase = " ".join(target.split())
    if action == "replace":
        return dict(phrase=phrase, new_query=phrase)
    named = re.search(rf"(?<!\w){re.escape(subject.split()[-1])}(?!\w)", phrase, re.I)
    if _color(phrase) or (action == "recolor" and not named):
        phrase = f"{phrase} {subject}"
    elif not named:
        if len(phrase.split()) == 1:
            phrase = f"{phrase} {subject}"
        else:
            phrase = f"{subject} with {phrase.removeprefix('with ')}"
    return dict(phrase=phrase if phrase.startswith(owner) else owner + phrase, new_query=owner + subject)
