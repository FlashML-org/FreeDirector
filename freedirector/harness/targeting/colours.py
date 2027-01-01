# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The main colour of a thing named in words as a photograph shows it, the RGB it is painted with (a recolour's, a
replacement's first): Qwen3-VL's answer to COLOUR read as three numbers 0..255."""
import re

COLOUR = ('Real paint, fabric and fur in a photograph are never a pure primary: a red one measures about 205, 35, 35, a yellow '
          'one 245, 195, 25, a blue one 30, 85, 190, a green one 50, 130, 55, a black one 28, 28, 30 and a white one 240, 240, '
          '238. What does the surface of a {} measure in a photograph? Answer with its red, green and blue values, three numbers '
          'from 0 to 255, and nothing else.')


def rgb(answer):
    """The first three numbers in Qwen3-VL's answer as fractions [r, g, b], else None (fewer, or one past 255)."""
    found = [int(v) for v in re.findall(r"\b\d{1,3}\b", answer or "")][:3]
    return [round(v / 255, 3) for v in found] if len(found) == 3 and all(v <= 255 for v in found) else None
