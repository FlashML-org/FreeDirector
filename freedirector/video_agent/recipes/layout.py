# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Short geometric colour guides for a denoised branch on a single shot."""
from freedirector.vision import maskspec
from freedirector.harness import ToolError

from freedirector.video_agent.session.handles import Handles
from . import bind, locate


def _shape(spec, label):
    errors = maskspec.problems(dict(shape=spec), where=label)
    if errors:
        raise ToolError(" ".join(errors))
    return spec


def effect(folder, values):
    """A single moving colour core, or the original explicit branch arguments."""
    if {"mask", "state_ops", "edits"} & values.keys() and not {"box", "path", "rgb"} & values.keys():
        return dict(values), {}
    if not isinstance(values.get("path"), list) or len(values["path"]) < 2 or "rgb" not in values:
        raise ToolError("Give rgb and at least two path points [job_frame,dx,dy]. For a fixed guide use colour_layout.")
    return prepare(folder, values, traveling=True)


def _protect(folder, args, grid):
    from freedirector.worker import shape_cells

    spec = args.get("protect")
    if "guard" in args or (isinstance(spec, dict) and "ref" in spec):
        part = args if "guard" in args else dict(guard=spec)
        bind._measured(part, args, Handles(folder))
        return locate._base(part["protect"])
    if "protect" not in args:
        return None
    if isinstance(spec, dict) and set(spec) == {"box"}:
        spec = spec["box"]
    shape = _shape(dict(kind="rectangle", box=spec), "protect")
    if not shape_cells(shape, *grid).any():
        raise ToolError("The protect box misses all 16 px cell centres. Enlarge it or use a foreground_guard mask_ref.")
    return dict(shape=shape)


def prepare(folder, values, *, traveling=False):
    """Use only whole latent groups and the same path for the support, colours and steering."""
    from freedirector.film import phrase_problem, unique_phrase
    from freedirector.harness.tools import _canvas
    from freedirector.worker import shape_cells

    args = dict(values)
    name = bind.branch_name(args)
    bind.only(args, ("source", "shot", "first", "end", "box", "path", "start", "prompt", "phrase", "protect", "guard",
                     "rgb" if traveling else "layers"))
    source = args.get("source")
    plan = bind.span(folder, source)
    prompt, phrase = args.get("prompt", plan.get("target")), args.get("phrase")
    if not isinstance(prompt, str) or not isinstance(phrase, str) or not phrase.strip():
        raise ToolError("Supply a resulting prompt and a unique phrase from it")
    if not unique_phrase(prompt, phrase):
        raise ToolError(phrase_problem(prompt, phrase, "guide"))
    start = args.get("start", 5)
    if type(start) is not int or not 1 <= start < 8:
        raise ToolError("Use a stored start from 1 to 7 to retain the guide signal")
    timeline = plan.get("timeline", [])
    bind.interval(args, timeline)
    first, end = args.get("first"), args.get("end")
    w, h, n = _canvas(source)
    lo, hi = bind.whole_groups(source, n, first, end)
    if any(first < row["first"] < end for row in timeline):
        raise ToolError("Keep the layout in one shot. Restart it at each cut.")
    move = {}
    if "path" in args:
        locate.check_path(args["path"], first, end)
        move["shift_path"] = [[frame/24, dy, dx] for frame, dx, dy in args["path"]]
    frame = _shape(dict(kind="ellipse" if traveling else "rectangle", box=args.get("box")), "redraw")
    area = shape_cells(frame, h//16, w//16)
    guard = _protect(folder, args, area.shape)

    def placed(shape):
        # Subtract after translation so the foreground stays on its own path, including for steering.
        shifted = dict(shape=shape, **move)
        return dict(minus=[shifted, guard]) if guard else shifted

    region = placed(frame)
    layers = [dict(frame, rgb=args["rgb"])] if traveling else args.get("layers")
    if not isinstance(layers, list) or not layers:
        raise ToolError("Give layers=[{kind,box,rgb}, ...] in back-to-front order")
    ops, sizes = [], []
    for i, layer in enumerate(layers):
        if not isinstance(layer, dict):
            raise ToolError(f"layers[{i}] needs kind, box and rgb")
        rgb = layer.get("rgb")
        if (not isinstance(rgb, list) or len(rgb) != 3
                or not all(type(c) in (int, float) and 0 <= c <= 1 for c in rgb)):
            raise ToolError(f"layers[{i}].rgb needs three numbers in 0..1")
        shape = _shape({k: v for k, v in layer.items() if k != "rgb"}, f"layers[{i}]")
        selected = shape_cells(shape, *area.shape)
        if not selected.any() or (selected & ~area).any():
            raise ToolError(f"layers[{i}] must occupy 16 px cells inside the redraw box. "
                            "Check the size, rotation and inner fraction.")
        sizes.append(int(selected.sum()))
        ops.append(dict(type="renoise", mask=placed(shape), fill_rgb=rgb, seed="take"))
    time = [lo/24, hi/24]
    scope = dict(first=lo, end=hi, start=start, layer_cells_before_overlap_and_motion=sizes)
    if traveling or guard:
        from freedirector.inference.sampler import canvas
        from freedirector.worker import Masks
        # Compare positions before clipping by the guard. An occluder alone can change the visible cells.
        masks, cv = Masks("cpu"), canvas(w, h, n)
        cells, _ = masks.grid_mask(dict(shape=frame, time=time, **move), source, None, cv)
        visible = cells if not guard else cells & ~masks.lat_mask(guard, source, None, cv).bool()
        positions = cells[visible.any(dim=(1, 2))]
        if not len(positions):
            raise ToolError("No visible redraw cells. Check the path and foreground coverage.")
        if traveling and not (positions != positions[0]).any():
            raise ToolError("The core needs distinct visible positions in at least two complete groups.")
        scope["visible_groups"] = len(positions)
    inputs = dict(name, source=source, start=start, prompt=prompt, keep_audio=True, time=time,
                  start_reason="Redraw the local colour layout on the stored signal and preserve motion outside it.",
                  mask=dict(region, feather=0), state_ops=ops,
                  region_bias=[dict(phrase=phrase, region=region, inside=4., outside=0., steps=list(range(start, 8)))])
    return inputs, scope
