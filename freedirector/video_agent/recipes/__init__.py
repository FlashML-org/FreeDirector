# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Shared recipe discovery for video files and existing takes.

Only hand-authored text is sent in the planning hint. User text is used to select cards,
never interpolated into instructions. Lookup does not execute. bind expands an explicit tool_call.
"""
from copy import deepcopy
import re

from freedirector.harness import TOOLS
from freedirector.harness.jobs import NATIVE_TRAJECTORY_TOOLS
from freedirector.harness.rendering import ladders

from . import bind
from .topics import CARDS, GROUPS, PARENT
from .topics.edit import MENUS


_COLOUR = (r"(?:red|orange|yellow|green|blue|purple|pink|black|white|gr[ae]y|brown|cyan|"
           r"magenta|gold|silver|teal|violet|turquoise|crimson|navy|maroon)\b")
_MATERIAL_NOUN = (r"(?:leather|metal|metallic|wood|wooden|glass|stone|chrome|brass|"
                  r"velvet|denim|silk|wool|plastic|ceramic|material|texture)\b")
_PIGMENT_CHANGE = re.compile(
    r"\b(?:change|turn|switch|convert)\b[^.,!?;\n]*?\b(?:to|into) "
    r"(?:(?:a|an|the) )?(?:[a-z-]+ ){0,2}" + _COLOUR + r"(?!\s+" + _MATERIAL_NOUN + r")"
    r"|\b(?:paint|dye|make)\b[^.,!?;\n]*?\b" + _COLOUR + r"(?=\s*(?:[.,!?;\n]|$))"
    r"|(?:换成|变成|改成|染成|涂成)[\u4e00-\u9fff]{1,3}色")

STOP = frozenset({
    "a", "an", "the", "of", "in", "on", "to", "for", "is", "it", "by", "at",
    "or", "as", "be", "this", "that", "with", "from", "and", "are", "was",
    "its", "not", "into", "over", "up", "out", "about", "there", "some",
})


LAYER_QUERIES = {"layer", "layers", "layer control", "layer controls", "layer tools", "图层", "图层控制"}
FIX_QUERIES = {"fixes", "fix", "defects", "defect", "troubleshoot", "修复表", "常见缺陷"}


def layer_routes(cards):
    """Show entry points across the existing topics. Skip unavailable methods."""
    paths = {
        "Select and protect": ("track_subject", "foreground_guard"),
        "Recolour": ("tint_preview", "hybrid_restyle"),
        "Remove or move": ("instance_removal", "cast_shadow", "visible_background",
                           "unknown_background", "place_subject"),
        "Repair a draft": ("complete_plate", "donor_retouch"),
        "Isolate a render and deliver": ("pixel_finish", "delivery"),
    }
    return {task: available for task, keys in paths.items() if (available := [k for k in keys if k in cards])}


def _normalize(text):
    text = text.casefold()
    # A colour on a protected item or the subject of a removal alone is weak evidence.
    if _PIGMENT_CHANGE.search(text):
        text += " color change"
    return " " + " ".join(re.findall(r"[a-z0-9]+|[\u3400-\u9fff]+", text)) + " "


def _score(card, text, words=None):
    # Distinct phrases count once. Longer phrases beat incidental single words.
    score = 0.0
    words = set(text.split()) if words is None else words
    for cue in card.cues.split("|"):
        if cue.isascii():
            if f" {cue} " in text:
                score += 1 + cue.count(" ")
            elif " " in cue:
                cue_words = set(cue.split())
                if len(cue_words - STOP) >= 2 and cue_words <= words:
                    score += 0.5 * (1 + cue.count(" "))
        elif cue in text:
            score += 1 + (len(cue) >= 4)
    return score


def _fixes_table():
    """Shared actor defect-fix table filtered from ladders.FIXES via subject._actor_fix."""
    from freedirector.video_agent.workflow.subject import _actor_fix
    return [{"for": "/".join(f.of), "from": "/".join(f.on) or "any", "seen": f.seen,
             **({"how": how} if how else {}), "why": does}
            for f in ladders.FIXES if (actor := _actor_fix(f)) is not None for how, does in (actor,)]


def inputs(card):
    """Use the tool contract unless the recipe binds a different set of inputs."""
    if card.inputs is not None:
        return list(card.inputs)
    names = [k for k in TOOLS[card.tool].parameters["required"] if k not in card.defaults]
    if card.tool in bind.SHOT_TOOLS:
        names.append("optional job shot or first/end in frames")
    if card.tool == "remove_by_layers":
        names.append("prompt for missing background")
    if card.tool == "flowedit":
        names.append("prompt or prompt_file")
    if card.tool in ("place_reference", "edit_region"):
        mode = card.defaults["mode"]
        target = ["source", "prompt if no saved or fixed target"]
        if mode == "compose":
            return target + ["regions with shot or first/end", "or a timed box, measured track or saved writes"]
        fields = {"shot": ["reference"], "restore": ["donor"], "merge": ["donor", "base"],
                  "fix": ["box, region or track"], "replace": ["box, region or track"],
                  "transition": ["box", "references (two)"], "transfer": ["box", "attenuate", "donor or references"],
                  "texture": ["box", "donor or references"], "residual": ["box", "base", "donor or references (one)"]}
        return target + fields.get(mode, ["box"]) + ["shot or first/end"]
    return names


_CONTROL_REQUIRES = {"open_span": ("import_video",)}


class Planner:
    def __init__(self, enabled, *, native=False, file=False, controls=()):
        self.enabled = frozenset(enabled)
        if not native or file:
            self.enabled -= NATIVE_TRAJECTORY_TOOLS
        self.controls = {
            t["function"]["name"]: t["function"]["parameters"]
            for t in controls
            if self.enabled.issuperset(_CONTROL_REQUIRES.get(t["function"]["name"], ()))
        }
        self.origin = "unknown" if native is None else "generated" if native else "imported"
        self.cards = {c.key: c for c in CARDS if c.origin in ("either", self.origin)
                      and (c.tool in self.enabled or c.control in self.controls)
                      and self.enabled.issuperset(c.requires)
                      and (file or not c.file_only)}

    def match(self, query, *, limit=3, key_phrases=False):
        # Explicit keys can be batched. Natural-language lookup keeps the response small.
        keys = list(dict.fromkeys(s.strip() for s in query.casefold().split(",")))
        if any(k in PARENT for k in keys) and all(k.isidentifier() for k in keys):
            return [self.cards[k] for k in keys] if all(k in self.cards for k in keys) else []
        # An identifier inside a question is stronger evidence than an incidental noun.
        explicit = [k for k in dict.fromkeys(re.findall(r"\b[a-z][a-z0-9_]*_[a-z0-9_]+\b", query.casefold(), re.ASCII))
                    if k in self.cards]
        text = _normalize(query)
        if key_phrases:
            # Explicit lookup also recognizes canonical multiword key text ("compose edits" -> compose_edits).
            hits = sorted(
                ((text.find(f" {k.replace('_', ' ')} "), -len(k), k)
                 for k in self.cards if "_" in k and k not in explicit and f" {k.replace('_', ' ')} " in text),
            )
            explicit.extend(k for _, _, k in hits)
        words = set(text.split())
        ranked = sorted(((_score(c, text, words), c) for c in self.cards.values()),
                        key=lambda item: -item[0])
        result = [self.cards[k] for k in explicit]
        result.extend(c for score, c in ranked if score and c.key not in explicit)
        return result[:limit]

    def hint(self, brief):
        """Keep first-turn planning useful even when the agent never calls search."""
        matches = self.match(brief, limit=6)
        if not matches:
            return ""
        shown = {c.key for c in matches}
        lines = ["", "Suggested recipe keys for this " + self.origin + " source. Check fit against the shot."]
        for c in matches[:3]:
            mode = c.defaults.get("mode") or c.defaults.get("camera")
            route = c.control if c.control in self.controls else c.tool
            if mode:
                route += f" ({mode})"
            tip = c.tip
            if (c.key == "visible_background"
                    and "instance_removal" in self.cards
                    and "instance_removal" not in shown):
                tip += " See instance_removal."
            lines.append(f"- {c.key} via {route}. {tip}")
            if c.key == "pixel_finish" and "make_mask" in self.enabled:
                lines.append("  " + _TRACKS)
        if len(matches) > 3:
            lines.append("Related keys if needed: " + ", ".join(c.key for c in matches[3:6]))
        return "\n".join(lines) + "\n"

    def lookup(self, query=""):
        """Group enabled keys for browsing. A key or an intent goes straight to the method."""
        text = query.strip().casefold()
        if text in LAYER_QUERIES:
            return dict(origin=self.origin, routes=layer_routes(self.cards),
                        note="These are Recipe keys, not raw tool names. Use edit_recipe(query=key) for inputs and "
                             "tool_call(recipe=key, args={...}) to run. Keep edits on jobs if a continuous model render is required.")
        if text in FIX_QUERIES:
            return dict(origin=self.origin, fixes=_fixes_table(),
                        note="Shared repair table (ladders.FIXES). Also browse edit_recipe('recover') or guide().")
        if text in MENUS:
            choices = [c for c in MENUS[text].cards if c.key in self.cards]
            if choices:
                single = len({c.tool for c in choices}) == 1
                show_modes = single and len(choices) > 1
                methods = {c.key: c.defaults.get("mode", c.tool) if show_modes else c.tool for c in choices}
                menu = dict(origin=self.origin, methods=methods, when={c.key: c.tip for c in choices},
                            note="Choose by what should move or change. Use edit_recipe(query=key) for the steps.")
                if single:
                    menu["tool"] = choices[0].tool
                return menu
        if text in self.enabled and text not in PARENT:
            # A raw operation often has several recipes with incompatible modes.
            methods = {c.key: c.defaults.get("mode") or c.tip for c in self.cards.values() if c.tool == text}
            if methods:
                return dict(origin=self.origin, tool=text, methods=methods,
                            note="Look up a method key for its inputs, or request the raw schema with tool_call(name=tool).")
        groups = [g for g in GROUPS if not text or g.path == text or g.path.startswith(text + "/")]
        if groups:
            index = {g.path: [c.key for c in g.cards if c.key in self.cards] for g in groups}
            result = dict(origin=self.origin, index={path: keys for path, keys in index.items() if keys})
            if text:
                result["guidance"] = {g.path: g.purpose for g in groups if index[g.path]}
            if text == "verify" or text.startswith("verify/"):
                result["when"] = {key: self.cards[key].tip for keys in result["index"].values() for key in keys}
            return result
        if text in self.enabled and text not in PARENT:
            from .. import catalog
            return dict(origin=self.origin, tool=text, summary=catalog.summary(text),
                        tool_call=dict(name=text),
                        note="No wrapper recipe. Call tool_call(name=tool) for its schema or pass args directly.")

        cards = self.match(query, key_phrases=True)
        if not cards:
            return dict(origin=self.origin, recipes={},
                        note="No recipe matched. Browse edit_recipe() for topics, edit_recipe('fixes') or "
                             "edit_recipe('recover') for defect recovery, or raw=true for tools.")
        return dict(origin=self.origin, recipes={c.key: _method(c, self.controls) for c in cards},
                    guidance=_guidance_for(cards, self.enabled))

    def lookup_on(self, box, query, take):
        """Read-only contextual lookup bound to an explicit current-session take."""
        from . import context
        return context.lookup(self, box, query, take)


def _guidance_for(cards, enabled):
    guidance = {PARENT[c.key].path: PARENT[c.key].constraint for c in cards}
    tools = {c.tool for c in cards}
    if tools & bind.SHOT_TOOLS:
        guidance["layers"] = (
            "Use source=job ID. The recipe accepts shot or first/end in valid job frames; "
            "the raw tool uses shots=[[start,end]] in seconds. Keep dry_run next to args, never nested inside args. "
            "When using a locator point on the same job, copy its source (ground.video when an imported job), "
            "actual detector query and [x,y,job_seconds] together (words describes intent; deliberate new queries "
            "remain allowed). Do not transfer points across shots, jobs or clocks."
        )
    if any(c.key == "pixel_finish" for c in cards) and "make_mask" in enabled:
        guidance["measured"] = (_TRACKS + " Get each outline from track_subject on its own job. Use "
                                "foreground_guard on original spanning the selection. Omit timing and keep_source.")
    if tools & {"edit_region", "place_reference"}:
        guidance["film"] = _FILM + (" " + _PROTECT if "make_mask" in enabled else "")
    if "place_reference" in tools:
        guidance["place_reference"] = ("Omit follow and phrase. Only carry takes shift=[dx,dy], "
                                 "the total travel in screen fractions, positive right and down.")
    if any(c.defaults.get("mode") == "compose" for c in cards):
        guidance["compose"] = _COMPOSE
    return guidance


def preview_by_default(card):
    """Preview edits and delivery writes. Run inspections when requested."""
    return TOOLS[card.tool].group == "act" or card.tool in ("export_video", "hold_static")


def _method(card, controls):
    """Recommend exactly one enabled call. An edit template always starts with a preview."""
    row = dict(when=card.tip, method=card.method, recovery=card.recovery)
    if card.control in controls:
        return dict(row, inputs=list(controls[card.control]["required"]),
                    direct=dict(name=card.control, args=dict(dry_run=True)))
    call = dict(recipe=card.key, args={})
    if preview_by_default(card):
        call["dry_run"] = True
    if card.defaults:
        row["defaults"] = deepcopy(card.defaults)
    return dict(row, tool=card.tool, inputs=inputs(card), tool_call=call)


_TRACKS = ("For saved outlines use pixel_finish with original, edited, optional base_video and "
           "tracks={take: old track ID, take_edit: new track ID, keep: [guard IDs]}. Omit unused roles.")
_FILM = ("Use source=job ID and zero-based job frames [first,end). Omit prompt for a fixed target. "
         "Otherwise give prompt if none is saved. The box sets first. "
         "Additional anchors start after first and end at end-1.")
_PROTECT = ("Use guard from foreground_guard on this parent, or protect with a zero-feather mask. "
            "In edit_region fix, replace or compose use track from track_subject as a region. "
            "Keep detectors outside resolved masks.")
_COMPOSE = ("Different time windows can share one entry. Give named regions with box or region. "
            "Choose explicit entry or variant. On 8 steps, ~8-entry NFE.")


def browse(query="", *, origin="file", finish_edit=False, raw=False):
    """Read the same filtered catalog as an agent, without a video or session directory."""
    from ... import agent
    from .. import catalog, controls
    if origin not in ("generated", "imported", "file"):
        raise ValueError("origin must be generated, imported or file")
    enabled = {t["function"]["name"] for t in agent.offered(agent.harness_tools(), finish_edit)}
    file = origin == "file"
    specs = controls(agent.fn, with_rectangle=finish_edit and "layer_retouch" in enabled) if file else ()
    planner = Planner(enabled, native=origin == "generated", file=file, controls=specs)
    return catalog.search(planner, query) if raw else planner.lookup(query)
