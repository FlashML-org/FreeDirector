# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""`guide`: the use cards of the kinds of edit and of the tools (guide.md beside this file), one topic a call, so an
agent reads how to use a kind before its first try without every card in its system prompt."""
import json
import os
import re

from freedirector.harness.rendering import ladders
from freedirector.harness.registry import tool

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "guide.md")


def _fixes(changes):
    """The rows of the defects' table (ladders.FIXES) for some changes, a line each: what one sees, what the next call sets, why."""
    return "\n".join(f"  - {', '.join(c for c in changes if c in f.of)}{' by ' + ' or '.join(f.on) if f.on else ''}: {f.seen}: "
                     + (f"`{json.dumps(f.how)}` ({f.does})" if f.how else f.does)
                     for f in ladders.FIXES if set(changes) & set(f.of))


def cards():
    """{topic: its card} from guide.md in its order: each `## topic` section's text, its heading dropped."""
    with open(PATH) as fh:
        text = re.sub(r"^\{fixes ([\w ]+)\}$", lambda m: _fixes(m[1].split()), fh.read(), flags=re.M)
    parts = re.split(r"^## (\w+)\n", text, flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


TOPICS = tuple(cards())


@tool("guide", "observe", """
Look up an edit or tool by topic. Each card covers its purpose, entry step, suggested settings,
observations, checks, common pitfalls, possible retries and alternatives. You can read the card of each kind before its first try.
Omit the topic to list all topics with one-line summaries.""", dict(
    topic={"type": "string", "enum": list(TOPICS), "description": "a kind of edit (remove, mirror, move, count, "
           "duplicate, replace, replace_shape, look, effect), a situation (choose, observe, prompt, check, pixels, layers, imported, film, "
           "restyle, long) or a tool (place_reference, edit_region, restyle_by_repair, remove_by_repair; for clips from outside restyle_by_draft, "
           "remove_by_layers, composite)"}))
def guide(topic=None, dry_run=False):
    every = cards()
    if topic is None:
        return {"topics": {name: card.split("\n", 1)[0] for name, card in every.items()}}
    return {"topic": topic, "card": every[topic]}
