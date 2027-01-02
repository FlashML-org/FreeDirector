# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Compact file input and on-demand tool discovery for the existing freedirector agent session."""
import json
import os
from pathlib import Path

from freedirector.harness import AUTONOMOUS, TOOLS, ToolError, client, registry
from freedirector.harness.composition import layertools
from freedirector.harness.rendering.cinema import BOX, FRAME, check_film_timing, check_patch_bounds
from . import catalog, recipes
from .session import source, survey, takes
from .session.handles import BRANCH_MASK_REF, Handles, OP_REF
from .workflow import layers, passes, review, subject, workflows

TEXT = {"type": "string", "minLength": 1}
FLAG = {"type": "boolean"}
RECT_INT = {"type": "integer", "minimum": 0}
RECTANGLE = {
    "type": "object",
    "additionalProperties": False,
    "required": ["take", "box", "first", "last", "donor"],
    "properties": {
        "take": dict(TEXT, description="Exact active take name (e.g. take1)."),
        "box": {
            "type": "array", "items": RECT_INT, "minItems": 4, "maxItems": 4,
            "description": "Full-canvas pixel edges [left, top, right, bottom].",
        },
        "first": RECT_INT,
        "last": RECT_INT,
        "donor": {"type": "string", "enum": ["source", "draft"]},
        "frame": dict(RECT_INT, description="Draft only: one aligned clean frame outside [first, last]."),
    },
    "description": "Optional dry-run patch preview. Use alone without other tool_call fields. " + review.RECT_ENTRY_ADVICE,
}
WRITE = dict(type="object", additionalProperties=False, required=["box"],
             properties=dict(box=BOX, name=TEXT, follow=FLAG, phrase=TEXT, protect=BOX))
SCENE = dict(type="object", additionalProperties=False, required=["before"],
             properties=dict(first=FRAME, shot=dict(type="integer", minimum=1),
                             view=dict(TEXT, description="Camera, action and occlusions unchanged in this shot."),
                             before=dict(TEXT, description="What is visible in the source here."),
                             after=dict(TEXT, description="Replace before with all intended changes in this shot."),
                             write=WRITE))


def contract(name):
    """Fold repeated mask and region definitions, retaining all fields for on-demand tools."""
    definitions = {}

    def compact(node):
        if isinstance(node, list):
            return [compact(item) for item in node]
        if not isinstance(node, dict):
            return node
        title = node.get("title")
        if isinstance(title, str) and title in registry.SHARED:
            if title not in definitions:
                definitions[title] = compact({k: v for k, v in registry.SHARED[title].items() if k != "title"})
            extra = {k: v for k, v in node.items() if registry.SHARED[title].get(k) != v}
            return {"$ref": f"#/$defs/{title}", **compact(extra)}
        return {k: compact(v) for k, v in node.items()}

    spec = TOOLS[name].spec()
    params = compact(spec["parameters"])
    props = params["properties"]
    for section in (props, definitions.get("edit", {}).get("properties", {}) if name == "branch" else {}):
        if "state_ops" in section:
            section["state_ops"] = {"anyOf": [section["state_ops"], OP_REF]}
    if name in ("branch", "repair", "relight"):
        definitions["mask_ref"] = BRANCH_MASK_REF
        for section, fields in ((props, ("mask",)), (definitions.get("edit", {}).get("properties", {}), ("mask",)),
                                (definitions.get("state op", {}).get("properties", {}),
                                 ("mask", "blur_mask", "subject", "exclude", "donor_mask"))):
            for field in fields:
                if field in section:
                    section[field] = {"anyOf": [section[field], {"$ref": "#/$defs/mask_ref"}]}
    if definitions:
        params["$defs"] = definitions
    return dict(spec, parameters=params)


def controls(fn, *, with_rectangle=False, with_open_span=True):
    specs = []
    if with_open_span:
        specs.append(
            fn("open_span", "Import the chosen source interval at native speed. first and end are absolute "
               "24 fps frames, end exclusive. Give each scene's first or candidate shot. Omit for one scene "
               "inside a single candidate. Both prompts include "
               "context and view. Omit after on unchanged shots. "
               "Optional write saves a box for a compose recipe without rendering. Returns a source job, "
               "job-relative first/end, cut alignment, and a reusable target prompt. Dry run plans without importing.",
               dict(first=FRAME, end=FRAME, scenes=dict(type="array", items=SCENE, minItems=1),
                    context=dict(TEXT, description="Unchanged facts only. Copied into every shot of both prompts."),
                    soundscape=TEXT, music=TEXT, dry_run=FLAG), ["first", "end", "scenes"]),
        )
    specs.extend(discovery(fn, with_on=True, with_rectangle=with_rectangle))
    return specs


def discovery(fn, *, with_on=False, with_rectangle=False):
    props = dict(query={"type": "string"}, raw=FLAG)
    desc = ("Find a method by intent in English or Chinese, topic or comma-separated keys. "
            "Empty query lists topics. Fill the returned call from inputs. Set raw=true to search enabled "
            "low-level tools by task or name instead. Lookup runs nothing.")
    if with_on:
        props["on"] = dict(TEXT, description="Optional current-session take name (e.g. take1) for read-only "
                           "contextual advice and verified bindings. Not valid with raw=true.")
        desc += " Pass on='takeN' with query='fixes', a symptom or a recipe key for take-specific advice."
    call_props = dict(
        recipe=dict(TEXT, description="Recipe key to run with args."),
        args={"type": "object", "description": "Only inputs for the selected tool."},
        dry_run=dict(FLAG, description="Preview switch at the top level, next to args. Recipe edits preview by default."),
        name=TEXT, reuse=dict(TEXT, description="Saved handle ID from a previous call only."),
        full=FLAG,
    )
    if with_rectangle:
        call_props["rectangle"] = RECTANGLE
    return [
        fn("edit_recipe", desc, props, []),
        fn("tool_call", "Give recipe and args. Recipe edits preview by default. To execute, submit prepared "
           "unchanged or set dry_run=false on the recipe. For raw access give name alone "
           "for the schema, name and args to run, dry_run=true to preview. Reuse selects its tool. Omit args to read "
           "or pass args={} to execute. Supply changed fields to override. Use full=true for inline arrays.",
           call_props, []),
    ]


_LAYER_RECIPE_DECODE = frozenset({"shots", "at", "keep", "subjects", "rgb"})


class Toolbox:
    """Discovery and prepared arguments for either origin, dispatched through the same session."""

    def __init__(self, session, offered, *, file_controls=None, native=False):
        self.folder = Path(session.dir)
        self.names = {t["function"]["name"] for t in offered} & TOOLS.keys()
        self.session = session
        can_rect = bool(file_controls and getattr(session.a, "finish_edit", False) and "layer_retouch" in self.names)
        can_open = "import_video" in self.names
        self.tools = (controls(file_controls, with_rectangle=can_rect, with_open_span=can_open)
                      if file_controls else [])
        self.planner = recipes.Planner(self.names, native=native, controls=self.tools,
                                       file=bool(getattr(session.a, "video", None)))
        self.names.intersection_update(self.planner.enabled)
        self.flags = {}
        self.shown_plans = set()
        self.recent_paint = []
        self.retouch_inputs = {}
        self.layer_exports = {}
        self.unfinished_layers = set()
        self._scan_cache = {}
        self._attached_sheets = set()
        self.handles = Handles(self.folder)
        self._state_path = self.folder / "toolbox_state.json"
        self._load_state()

    def _load_state(self):
        if not self._state_path.is_file():
            return
        try:
            data = json.loads(self._state_path.read_text())
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        raw_flags = data.get("flags")
        if isinstance(raw_flags, dict):
            self.flags = dict(raw_flags)
        elif isinstance(raw_flags, list):
            for item in raw_flags:
                if not (isinstance(item, list) and len(item) == 4):
                    continue
                kind, key, vkind, val = item
                if kind == "str" and isinstance(key, str):
                    k = key
                elif kind == "span" and isinstance(key, list) and len(key) == 3:
                    k = tuple(key)
                else:
                    continue
                self.flags[k] = set(val) if vkind == "set" and isinstance(val, list) else val
        if isinstance(data.get("shown_plans"), list):
            self.shown_plans = set(data["shown_plans"])
        raw_retouch = data.get("retouch_inputs")
        if isinstance(raw_retouch, dict):
            self.retouch_inputs = dict(raw_retouch)
        elif isinstance(raw_retouch, list):
            for item in raw_retouch:
                if isinstance(item, list) and len(item) == 3 and all(isinstance(x, str) for x in item):
                    self.retouch_inputs[(item[0], item[1])] = item[2]
        raw_exports = data.get("layer_exports")
        if isinstance(raw_exports, list):
            for item in raw_exports:
                if isinstance(item, list) and len(item) == 2 and all(isinstance(x, str) for x in item):
                    self.layer_exports[item[0]] = item[1]
        if isinstance(data.get("unfinished_layers"), list):
            self.unfinished_layers = {
                (x[0], os.path.realpath(x[1])) if isinstance(x[1], str) and x[1] else tuple(x)
                for x in data["unfinished_layers"] if isinstance(x, list) and len(x) == 2
            }

    def _save_state(self):
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            tmp = self._state_path.with_suffix(".json.tmp")
            enc_flags = []
            for k, v in self.flags.items():
                vkind, val = ("set", sorted(v)) if isinstance(v, set) else ("val", v)
                if isinstance(k, str):
                    enc_flags.append(["str", k, vkind, val])
                elif isinstance(k, tuple) and len(k) == 3:
                    enc_flags.append(["span", list(k), vkind, val])
            enc_retouch = [[s, d, h] for (s, d), h in self.retouch_inputs.items()
                           if isinstance(s, str) and isinstance(d, str) and isinstance(h, str)]
            enc_exports = [[p, h] for p, h in self.layer_exports.items()
                           if isinstance(p, str) and isinstance(h, str)]
            tmp.write_text(json.dumps({
                "flags": enc_flags,
                "shown_plans": sorted(self.shown_plans),
                "retouch_inputs": sorted(enc_retouch),
                "layer_exports": sorted(enc_exports),
                "unfinished_layers": sorted(list(x) for x in self.unfinished_layers),
            }))
            tmp.replace(self._state_path)
        except (OSError, TypeError, ValueError):
            pass

    def call(self, name, args):
        if name == "edit_recipe":
            query = args.get("query", "")
            on = args.get("on")
            raw = bool(args.get("raw"))
            if on is not None:
                if not hasattr(self, "takes"):
                    raise ToolError("edit_recipe(on=...) is only available in file sessions with takes. Omit on.")
                if raw:
                    raise ToolError("Cannot combine raw=true with on in edit_recipe. Omit on to search raw tools, "
                                    "or omit raw for contextual lookup on a take.")
                if not isinstance(on, str) or not on.strip():
                    raise ToolError("Pass an explicit current-session take name (e.g. take1) in on, or omit on.")
                take = self.takes.read(on.strip())
                return self.planner.lookup_on(self, query, take)
            return catalog.search(self.planner, query) if raw else self.planner.lookup(query)
        if name == "tool_call":
            if "rectangle" in args:
                if set(args) != {"rectangle"}:
                    raise ToolError(
                        "Use rectangle alone in tool_call without recipe, name, reuse, args, dry_run, or full."
                    )
                reuse_key, patch = review.expand_rectangle(self, args["rectangle"])
                return self.invoke("layer_retouch", {"patches": [patch], "dry_run": True}, reuse=reuse_key, full=False)
            values = args.get("args")
            if isinstance(values, dict) and "dry_run" in values:
                raise ToolError("Put dry_run beside recipe/name, outside args (at the top level of tool_call).")
            if "recipe" in args:
                return self.recipe(**args)
            tool = args.get("name")
            if tool is None and "reuse" in args:
                tool = self.handles.tool_for(args["reuse"])
            if tool is None:
                raise ToolError("Give recipe, reuse or a raw tool name. Browse with edit_recipe().")
            if values is not None and args.get("dry_run"):
                values = dict(values, dry_run=True)
            return self.invoke(tool, values, reuse=args.get("reuse"), full=args.get("full", False))
        raise ToolError(f"Unknown control {name}")

    def recipe(self, name=None, recipe=None, args=None, dry_run=None, reuse=None, full=False):
        card = self.planner.cards.get(recipe)
        if reuse is not None:
            try:
                saved = self.handles.read(reuse)
            except ToolError as error:
                raise ToolError(f"Cannot combine recipe with reuse={reuse!r}: {error}") from error
            if saved["kind"] in ("preview", "part", "layer"):
                action_hint = f" or tool_call(reuse={reuse!r}, args={{}}) to execute"
            elif saved["kind"] == "retouch":
                action_hint = (f" or tool_call(name='layer_retouch', reuse={reuse!r}, "
                               f"args={{'patches': [...]}}, dry_run=true) to preview")
            else:
                action_hint = ""
            raise ToolError(
                f"Cannot combine recipe with reuse={reuse!r}. Omit recipe and pass "
                f"tool_call(reuse={reuse!r}) to inspect this {saved['tool']} {saved['kind']} handle "
                f"read-only{action_hint}."
            )
        if not card:
            raise ToolError(f"Unknown or disabled recipe {recipe!r}. Use edit_recipe() and copy an enabled key.")
        if name not in (None, card.tool):
            raise ToolError(f"{recipe} uses {card.tool}. Omit name to let the recipe choose its tool.")
        name = card.tool
        self.session.recipe_tool = card.control if card.control in self.planner.controls else name
        values = dict(args or {})
        if "dry_run" in values:
            raise ToolError("Put dry_run beside recipe/name, outside args (at the top level of tool_call).")
        if not values and dry_run is not False and recipes.inputs(card):
            return self.planner.lookup(recipe)
        if card.control in self.planner.controls:
            control = dict(values, dry_run=dry_run is not False)
            problem = registry.misfit(card.control, control, self.planner.controls[card.control])
            if problem:
                raise ToolError(problem)
            return self.call(card.control, control)
        if recipe == "shot_survey":
            return self.survey_frames(values, dry_run)
        dry = recipes.preview_by_default(card) if dry_run is None else dry_run
        if dry:
            # Binding and mask validation can fail before the harness sees the preview.
            self.session.tool_preview = True
        if recipe in workflows.WORKFLOWS:
            return workflows.run(self, card, values, dry, full)
        # Composition checks phrases before dispatch. Use the same target the session will enforce.
        if (name in ("place_reference", "edit_region") and not {"prompt", "prompt_file"} & values.keys()
                and getattr(self.session.a, "prompt_file", None)):
            self.session.fixed(name, values)
        values = recipes.bind.expand(card, values, self.folder)
        result = self.bound(name, values, dry or None, full)
        if recipe == "object_pose" and not dry and not self.session.a.dry_run_only:
            from .recipes.topics.edit.repose import after_projection
            return after_projection(args or {}, result)
        if recipe == "shot_subject" and not dry and not result.get("error"):
            return workflows.subject(self, result, full, values.get("video"))
        return result

    def bound(self, name, args, dry, full=False):
        """Submit a recipe's ordinary inputs through the same resolver as a direct call."""
        if dry is not None:
            args = dict(args, dry_run=dry)
        if name in TOOLS and TOOLS[name].parameters["properties"].get("shots") is layertools.SHOTS:
            props = TOOLS[name].parameters["properties"]
            allowed = {k: props[k] for k in _LAYER_RECIPE_DECODE if k in props}
            if allowed:
                args = registry.decode_containers(args, {"type": "object", "properties": allowed})
        return self.invoke(name, args, full=full, validate=True)

    def invoke(self, name, args, *, reuse=None, full=False, validate=False):
        if name not in self.names:
            if name in self.planner.cards:
                raise ToolError(f"{name} is a Recipe key, not a raw tool name. "
                                f"Use edit_recipe(query={name!r}) for its inputs or "
                                f"tool_call(recipe={name!r}, args={{...}}).")
            raise ToolError(f"{name} unavailable. Use edit_recipe(raw=true) for the enabled tools.")
        if (not validate and reuse is None and args in ({}, {"dry_run": True})
                and TOOLS[name].parameters.get("required")):
            return contract(name)
        if args is None:
            if reuse is not None:
                saved = self.handles.read(reuse)
                if saved["tool"] != name:
                    raise ToolError("Read a handle with the tool that produced it")
                if saved["kind"] in ("preview", "part", "layer"):
                    return dict(saved, executed=False, run_call=dict(name=name, reuse=reuse, args={}),
                                note="Read only. Pass args={} to run unchanged, even with dry_run=false.")
                return saved
            return contract(name)
        schema = TOOLS[name].parameters
        film = name in ("place_reference", "edit_region")
        if film:
            args = registry.decode_containers(args, schema)
        args = self._inputs(name, args, reuse)
        if film and "prompt" not in args:
            if getattr(self.session.a, "prompt_file", None):
                # The session injects its pinned prompt immediately before the harness call.
                schema = dict(schema, required=[key for key in schema["required"] if key != "prompt"])
            elif args.get("source"):
                target = recipes.bind.span(self.folder, args["source"]).get("target")
                if target:
                    args = dict(args, prompt=target)
        if validate or film:
            problem = registry.misfit(name, {k: v for k, v in args.items() if k != "dry_run"}, schema)
            if problem:
                raise ToolError(problem)
        if film and validate:
            passes.check_recipe(name, args)
        if film:
            check_film_timing(name, args, self.folder)
        self.session.invoked_tool = name
        result = self.session.run_tool(name, dict(args))
        out = self._response(name, args, result, reuse, full)
        self._save_state()
        return out

    def _inputs(self, name, args, reuse):
        args = self.handles.resolve(name, args, reuse)
        if name == "layer_retouch" and reuse is not None:
            from freedirector import agent
            from freedirector.video_agent.workflow import review
            from .recipes import context
            saved_kind = self.handles.read(reuse).get("kind")
            src, draft = args.get("source"), args.get("draft")
            if isinstance(draft, str):
                draft = agent.expand_path(draft)
            masks = args.get("masks")
            if isinstance(masks, str):
                masks = agent.expand_path(masks)
            canvas, _ = context._record_info(src)
            src_vid = review._source_video(src)
            is_source_video = (saved_kind == "preview" and isinstance(src_vid, str)
                               and isinstance(draft, str) and os.path.realpath(draft) == os.path.realpath(src_vid))
            bad_file = not isinstance(draft, str) or os.path.islink(draft) or not os.path.isfile(draft)
            bad_mask = masks is not None and not context._mask_ok(masks, src)
            bad_record = saved_kind == "retouch" and canvas is None
            bad_grid = canvas is not None and review.video_dimensions(draft) != (canvas[0], canvas[1])
            bad_owner = canvas is not None and not is_source_video and not review.owner_ok(
                self, draft, src, require_program=False
            )
            if bad_file or bad_mask or bad_record or bad_grid or bad_owner:
                raise ToolError("Stale or invalid layer_retouch binding: verify the source, full-grid draft, "
                                "ownership, and masks, then preview again.")
        if name == "remove_by_layers" and reuse is not None:
            saved = self.handles.read(reuse)
            val = saved.get("value")
            if saved.get("kind") == "layer" and isinstance(val, dict) and val.get("draw") is False:
                from .recipes import context
                src = args.get("source")
                spans_dir = self.folder / "spans"
                owned = set(getattr(self.session, "jobs", ())) | (
                    {p.stem for p in spans_dir.glob("*.json")} if spans_dir.is_dir() else set()
                )
                clean, _ = context.valid_call(
                    self, {"name": name, "reuse": reuse, "args": {}},
                    expected_tool="remove_by_layers", expected_kinds=("layer",), require_draw=False,
                )
                if clean is None or args.get("draw") is not False or (owned and src not in owned):
                    raise ToolError(layers.DRAFT_FALLBACK_TIP)
        if "recipe" in args and "recipe" not in TOOLS[name].parameters["properties"]:
            raise ToolError("Put recipe at the top of tool_call, outside args. "
                            "Use args for the recipe inputs and dry_run=false beside recipe to run an edit.")
        if name == "detect" and {"hue", "min_chroma"} & args.keys() and "track_subject" in self.planner.cards:
            raise ToolError("detect returns boxes for the query. To filter tracked pixels by colour use "
                            "tool_call(recipe='track_subject', args={source, query, first, end, "
                            "hue, min_chroma}). Use job frames and CIE Lab hue degrees. min_chroma defaults to 10.")
        if {"shots", "at", "keep", "phrase", "subjects"} & args.keys():
            layers.check_inputs(self.folder, name, args)
        if name in ("place_reference", "edit_region"):
            args = passes.film_inputs(args)
        if (name == "draft_tint" and "tint_reference" in self.planner.cards and "guard" not in args
                and (args.get("protect") or args.get("leave"))):
            # The held cells keep the original colour on a native branch. The
            # extra ring for a repair of an imported draft would leave a halo.
            args = dict(args, guard="touch")
        return args

    def _response(self, name, args, result, reuse, full):
        if (name == "check_relative_motion" and result.get("error") and isinstance(args.get("reference"), str)
                and "motion_check" in self.planner.cards):
            result = dict(result, recipe_tip="Use motion_check with two canvas-pixel boxes for relative flow. "
                          "For job-to-job displacement use check_position with video, ref, query and shot.")
        if name in ("place_reference", "edit_region") and "make_mask" in self.names:
            result = passes.mask_help(args, result)
            if result.get("mask_calls"):
                return result
        try:
            result = self.handles.describe(name, args, result, full)
            if self.planner.origin == "imported":
                result = layers.next_layer(self, name, args, result)
            elif name == "draft_tint" and "tint_reference" in self.planner.cards:
                result = layers.offer_tint(self, args, result)
            elif self.planner.origin == "generated":
                result = layers.offer_export(self, name, args, result)
            if name in ("place_reference", "branch", "relight") and result.get("write_preview"):
                result = workflows.show_plan(self, result, full)
            if name == "edit_region" and args.get("mode") == "compose" and args.get("regions"):
                result = self.handles.scope(args, result, reuse)
                if args.get("dry_run") and not result.get("error"):
                    result = workflows.show_plan(self, result, full)
                    if not full:
                        result = self.handles.compact_preview(name, result)
            if name == "layer_retouch" and not result.get("error"):
                if args.get("dry_run") or result.get("dry_run"):
                    extra = {}
                    if result.get("prepared"):
                        extra["preview_note"] = review.VERIFIED_PREVIEW_NOTE
                    if review.identical_donor(args, result):
                        extra["warning"] = review.SELF_COPY_WARNING
                    crop = review.render_preview_crop(self, args, result)
                    if crop:
                        extra["preview_crop"] = crop
                    if extra:
                        result = dict(result, **extra)
                elif result.get("finish_args"):
                    result = dict(result, next_step=review.VERIFIED_APPLY_NOTE)
        except (ValueError, OSError) as error:
            result = dict(result, reuse_warning=str(error))
        job = self._descendant(name, args, result)
        if job:
            try:
                plan = self.inherit_target(args.get("source"), job)
                if plan and len(plan.get("requested_shots", [])) > 1:
                    result = dict(result, shot_support=passes.shot_support(job, plan, "check_story" in self.planner.cards))
            except (ValueError, KeyError, OSError) as error:
                result = dict(result, target_warning=f"Give prompt explicitly on this edit: {error}")
            if name in ("edit_region", "place_reference") and not getattr(self.session.a, "autonomous", False):
                result = self.review(args, result)
            result = passes.continuation(job, result)
        if name in ("edit_region", "place_reference") and result.get("met") is False:
            if any(isinstance(i, dict) and i.get("kind") == "seam" for i in result.get("issues") or []):
                return self.options(result, "check_seams", "layer_retouch", "composite", "repair")
        if name == "layer_remove" and result.get("draft"):
            keys, options = layers.after_draft(result)
            tips = {key: self.planner.cards[key].tip for key in keys if key in self.planner.cards}
            if tips:
                result = dict(result, recipe_tips=tips)
            return self.options(result, *options)
        return result

    def _descendant(self, name, args, result):
        if result.get("error") or result.get("dry_run") or args.get("dry_run") or self.session.a.dry_run_only:
            return None
        if name in ("edit_region", "place_reference", "branch", "repair", "latent_edit", "flowedit", "relight",
                    "rotate_subject"):
            if result.get("status") in ("done", "cached"):
                return result.get("job")
        elif name in ("restyle_by_repair", "restyle_by_draft", "remove_by_repair"):
            # A composite file in take is never a job. The last repair shares the source clock.
            return result.get("take_job")
        return None

    def inherit_target(self, parent, job):
        """A new job can reuse the original scene description without an extra model turn."""
        if not all(isinstance(j, str) and client.ID.fullmatch(j) for j in (parent, job)):
            return
        folder = self.folder / "spans"
        src, dest = folder / f"{parent}.json", folder / f"{job}.json"
        if src.is_file():
            plan = json.loads(src.read_text())
            if not dest.exists():
                keys = ("target", "timeline", "first", "end", "requested_shots")
                dest.write_text(json.dumps({k: plan[k] for k in keys if k in plan}))
            return plan

    def review(self, args, result):
        result = dict(result, review=passes.guidance(args, result, self.flags))
        if "frames" not in self.names:
            return result
        # Comparison is observational. Its failure must not hide a completed edit.
        sheets = {}
        try:
            for key, sample in passes.comparisons(args, result):
                sheets[key] = self.invoke("frames", sample)
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            result["comparison_error"] = str(error)
        if sheets:
            result["comparison"] = sheets if args.get("regions") else sheets["edit"]
        return result

    def options(self, result, *names):
        """Offer relevant alternatives without scheduling an edit or altering the recorded check."""
        return dict(result, alternatives={n: catalog.summary(n) for n in names if n in self.names})


_GUIDE_DESC = (
    "Optional reference cards on failure modes, trade-offs and common pitfalls. "
    "Use edit_recipe to find an executable path; read a guide topic only when you need deeper reference. "
    "With no topic, lists every topic with a one-line summary."
)


def _reference_guide(tool):
    """Replace the imperative raw-harness guide prompt with optional reference wording in Recipe interfaces."""
    if tool["function"]["name"] != "guide":
        return tool
    return {**tool, "function": {**tool["function"], "description": _GUIDE_DESC}}


class Take(Toolbox):
    """Work directly on an existing job without staging a file or importing it again."""

    def __init__(self, session, fn, offered):
        from freedirector.harness.rendering.film import _import_record
        job = getattr(session.a, "take", None)
        native = False
        # A missing ancestor should not prevent inspection or a new plan.
        try:
            if job and (client.record(job) or {}).get("job") and _import_record(job) is None:
                native = True
        except ToolError:
            native = None
        if native and client.native_entry(job) is None:
            # A pixel reimport may still use the generated take as its audio owner.
            from freedirector.harness.jobs import NATIVE_TRAJECTORY_TOOLS
            offered = [t for t in offered if t["function"]["name"] not in NATIVE_TRAJECTORY_TOOLS]
        super().__init__(session, offered, native=native)
        self.tools = discovery(fn)
        self.controls = {t["function"]["name"] for t in self.tools}
        direct = {"frames", "guide", "generate", "job"}
        self.tools.extend(_reference_guide(t) for t in offered if t["function"]["name"] not in TOOLS
                          or t["function"]["name"] in direct)


class Video(Toolbox):
    """Only advertise everyday tools. All writes still use Session.run_tool and the harness trace."""

    def __init__(self, session, fn, offered, *, direct_edit=False):
        super().__init__(session, offered, file_controls=fn)
        self.path, self.info = source.stage(session.a.video, self.folder)
        self.refs = source.references(session.a.reference, self.folder)
        self.clips = source.reference_videos(getattr(session.a, "reference_video", []), self.folder)
        self.takes, self.direct = takes.Takes(self.folder), direct_edit
        if getattr(session.a, "finish_edit", False) and subject.REQUIRES <= self.names:
            self.tools.insert(0, subject.control(fn, direct=direct_edit,
                                                 autonomous=getattr(session.a, "autonomous", False)))
        if (self.refs or self.clips) and "import_video" in self.names:
            desc = ("Import a reference as a donor for edit_region. Use its 1-based index after the source "
                    "overview. Still images become stationary takes. Uses VAE encoding without denoising.")
            fields = dict(index=dict(type="integer", minimum=1, maximum=len(self.refs)+len(self.clips)),
                          prompt=TEXT, dry_run=FLAG)
            if self.clips:
                desc += (" For a video give first and end in that clip's 24 fps frames, end exclusive. "
                         "Subtract donor.offset from a reference frame to address the returned job.")
                fields.update(first=FRAME, end=FRAME)
            self.tools.append(fn("reference_take", desc, fields, ["index", "prompt"]))
        self.controls = {t["function"]["name"] for t in self.tools}
        direct = {"frames", "export_video", "guide", "view_image", "finish"}
        for tool in offered:
            function = tool["function"]
            if function["name"] not in direct:
                continue
            self.tools.append(_reference_guide(tool))

    def messages(self, brief, fixed):
        autonomous = getattr(self.session.a, "autonomous", False)
        if autonomous:
            skill = AUTONOMOUS + """
Use enabled controls only. frames(video="@source", indices=[...]) uses the 24 fps source grid.
open_span imports [first,end); subtract its offset for job frames. Each donor has its own clock.
Recipes and raw tools are both available through tool_call. Recipe edits preview by default;
dry_run=false beside args executes directly. Use export_video with the saved interval for delivery.
Call finish with the chosen finish_args and your report. You can request frames for a take or file."""
        else:
            skill = Path(__file__).with_name("playbook.md").read_text()
        details = {k: v for k, v in self.info.items() if k not in ("sha256", "survey")}
        ctx = f"Source file: {self.path}\nSource metadata: {json.dumps(details)}"
        ctx += survey.summary(self.info.get("survey", []))
        ctx += self.planner.hint(brief)
        if "layer_remove" in self.names and not autonomous:
            ctx += "\n" + Path(__file__).with_name("layers.md").read_text()
        if "edit_subject" in self.controls and not self.session.a.dry_run_only:
            ctx += ("\nedit_subject returns a take; finish(final_run='take1', report=...) delivers it. "
                    "Use on='take1' to build on that result." if autonomous else subject.HINT)
            if self.refs or self.clips or len(self.info.get("survey", ())) != 1:
                ctx += subject.SPANS
        if self.session.a.dry_run_only:
            ctx += "\nDry run only. No real edit will be made."
        show = getattr(self.session.a, "keep_images", None) != 0
        if show:
            self.session.images.append(str(self.folder / "overview.jpg"))
        if self.refs:
            if show:
                ctx += f"\nThe overview is followed by {len(self.refs)} reference images in priority order."
                self.session.images.extend(str(p) for p in self.refs)
            else:
                ctx += f"\nThere are {len(self.refs)} local reference images in priority order."
                for i, path in enumerate(self.refs, 1):
                    ctx += f"\nReference {i} still. File {path}"
        if self.clips:
            if show:
                ctx += ("\nThe remaining images are reference video overviews in order. Each has its own frame "
                        "clock. Use frames on the listed path or shot_survey with reference=index.")
            ctx += "\nUse reference_take for a donor. Keep open_span and delivery on the source."
            for i, (path, info, sheet) in enumerate(self.clips, len(self.refs)+1):
                ctx += f"\nReference {i} video [0, {info['frames']}) at 24 fps. File {path}"
                ctx += survey.summary(info["survey"])
                if show:
                    self.session.images.append(str(sheet))
        parts = self.session.image_message(brief=brief)["content"] if show else brief
        return [dict(role="system", content=f"{skill}\n{ctx}{fixed}"), dict(role="user", content=parts)]

    def survey_frames(self, values, dry_run):
        if set(values) - {"shots", "crop", "scale", "reference"}:
            raise ToolError("Use shots with optional crop, scale and reference video index for the survey")
        path, info = self.path, self.info
        if "reference" in values:
            path, info, _ = self.reference_clip(values.pop("reference"))
        rows, labels, times = survey.sample(info.get("survey", []), values.pop("shots", None))
        sheets = []
        for i in range(0, len(times), 12):
            batch = dict(values, video=str(path), times=times[i:i+12])
            sheet = self.bound("frames", batch, bool(dry_run))
            if sheet.get("error"):
                return sheet
            sheets.append(dict(sheet=sheet["sheet"], source_frames=labels[i:i+12]))
        attached = not dry_run and getattr(self.session.a, "keep_images", None) != 0
        return dict(shots=rows, sheets=sheets, images_attached=attached,
                    note="Dry run only." if dry_run else "Sheets attached in order." if attached else
                    "Image input disabled. The local sheets have not been seen.")

    def reference_clip(self, index):
        if type(index) is not int or not len(self.refs) < index <= len(self.refs) + len(self.clips):
            raise ToolError("Use the index of a supplied reference video after the source overview")
        return self.clips[index - len(self.refs) - 1]

    def reference_take(self, index, prompt, first=None, end=None, dry_run=False):
        if 1 <= index <= len(self.refs):
            if first is not None or end is not None:
                raise ToolError("Omit first and end for a stationary reference image")
            path, size = source.still(self.refs[index-1])
            args = dict(path=str(path), input_sha256=source.digest(path), width=size[0],
                        height=size[1], frames=22, prompt=prompt)
            result = self.invoke("import_video", dict(args, dry_run=dry_run))
            cards = self.planner.cards
            if (result.get("error") or result.get("status") == "failed" or not result.get("job")
                    or not {"reference_identity", "compose_edits"}.issubset(cards)):
                return result
            tip = ("After import use reference_identity (transfer) with a target box, attenuate mask "
                   "and references=[{job,box}] for donor crops. Omit weight or set it on all references to sum to 1. "
                   "For compose_edits put guides=[{job,box}] in a named region. The replace mode rejects references.")
            if "foreground_guard" in cards:
                tip += " For occlusions use guard from foreground_guard on source."
            return dict(result, guide_tip=tip)
        path, info, _ = self.reference_clip(index)
        args, span = source.donor(path, info, prompt, first, end)
        result = self.invoke("import_video", dict(args, dry_run=dry_run))
        if result.get("error") or result.get("status") == "failed":
            return result
        return dict(result, donor=dict(index=index, **span), guide_tip=(
            "Choose a single matching shot in the donor job. In a compose region use "
            "guides=[{job,box,weight,window:[first,end]}] with that donor crop and job-relative "
            "interval, end exclusive. The region's own box and interval are on the destination."))

    def open_span(self, first, end, scenes, soundscape="Original scene sound", music="Original score",
                  dry_run=False, context=""):
        plan = source.plan(self.path, self.info, first, end, scenes, soundscape, music, context)
        dry = dry_run or self.session.a.dry_run_only
        result = self.invoke("import_video", dict(plan["arguments"], dry_run=dry))
        if "error" in result or result.get("status") == "failed":
            return result
        job = result.get("job")
        if not dry and job:
            folder = self.folder / "spans"
            folder.mkdir(exist_ok=True)
            (folder / f"{job}.json").write_text(json.dumps(plan, indent=2))
            if "compose_edits" in self.planner.cards and any("write" in s for s in plan["timeline"]):
                plan["preview"] = dict(recipe="compose_edits", args=dict(source=job),
                                       dry_run=True)
        return dict(source=job, dry_run=dry, status=result.get("status"), **{
            k: v for k, v in plan.items() if k != "arguments"})

    def _inputs(self, name, args, reuse):
        return super()._inputs(name, subject.opened(self, name, args), reuse)

    def call(self, name, args):
        if name == "edit_subject" and name in self.controls:
            self._in_subject = True
            try:
                return subject.run(self, **args)
            finally:
                self._in_subject = False
        if name == "open_span" and name in self.controls:
            return self.open_span(**args)
        if name == "reference_take" and name in self.controls:
            return self.reference_take(**args)
        return super().call(name, args)
