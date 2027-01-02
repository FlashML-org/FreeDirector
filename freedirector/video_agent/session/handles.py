# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Session-local reuse of prepared inputs. The harness still sees full, ordinary arguments."""
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import stat

from freedirector.harness import TOOLS, ToolError, client, registry


_BOUND_KINDS = ("preview", "layer", "part", "plan", "retouch")


def _resolved_only(wire, view, resolved):
    """Preserve original wire representations except where a real reference was resolved."""
    if view == resolved:
        return wire
    if isinstance(wire, dict) and isinstance(view, dict) and isinstance(resolved, dict):
        return {k: _resolved_only(wire[k], view[k], v) if k in wire and k in view else v
                for k, v in resolved.items()}
    if (isinstance(wire, list) and isinstance(view, list) and isinstance(resolved, list)
            and len(wire) == len(view) == len(resolved)):
        return [_resolved_only(w, v, r) for w, v, r in zip(wire, view, resolved)]
    return resolved


def _pin_view(name, kind, value):
    if kind not in _BOUND_KINDS or not isinstance(value, dict):
        return value
    from freedirector import agent
    return agent.effective_files(name, value, expand_top=True)


OP_REF = dict(type="object", required=["ref"], additionalProperties=False,
              description="A state_ops handle from this session. Optional overrides apply to all reference ops.",
              properties=dict(ref=dict(type="string"), gain=dict(type="number"), full_state=dict(type="boolean")))
MASK_REF = dict(type="object", required=["ref"], additionalProperties=False,
                description="A track or guard handle measured on this source. Keeps the exact mask.",
                properties=dict(ref=dict(type="string")))
BRANCH_MASK_REF = dict(MASK_REF, description="Copy mask_ref from make_mask on this source, including the grid and guard.")


def _out_ancestors(out, *, base=None):
    """Exact prefixes of client.OUT (following any OS ancestor symlinks) that belong to OUT itself."""
    ancestors = set()
    p = Path(out)
    if p.is_absolute():
        cur, parts = Path(p.anchor), p.parts[1:]
    elif base is not None:
        cur, parts = base, p.parts
    else:
        return ancestors
    for part in parts:
        if part == ".":
            continue
        if part == "..":
            cur = cur.parent
            continue
        nxt = cur / part
        ancestors.add(nxt)
        try:
            st = os.lstat(nxt)
            cur = nxt.resolve(strict=True) if stat.S_ISLNK(st.st_mode) else nxt
        except OSError:
            break
    return ancestors


def _ordinary_file(path, out_ancestors, *, base=None):
    """Resolve an existing non-symlink regular file without traversing any symlink detour
    or lexically collapsing missing intermediate directories. Returns resolved Path or None."""
    if not path or "\x00" in path or path.endswith(os.sep):
        return None
    is_abs = os.path.isabs(path)
    if not is_abs and base is None:
        return None
    parts = [part for part in path.split(os.sep) if part]
    if not parts:
        return None
    cur = Path(os.sep) if is_abs else base
    for part in parts[:-1]:
        if part == ".":
            continue
        if part == "..":
            cur = cur.parent
            continue
        nxt = cur / part
        try:
            st = os.lstat(nxt)
        except OSError:
            return None
        if stat.S_ISLNK(st.st_mode):
            if nxt not in out_ancestors:
                return None
            try:
                cur = nxt.resolve(strict=True)
                st = os.stat(cur)
            except OSError:
                return None
        else:
            cur = nxt
        if not stat.S_ISDIR(st.st_mode):
            return None
    leaf = parts[-1]
    if leaf in (".", ".."):
        return None
    target = cur / leaf
    try:
        st = os.lstat(target)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return target


def _real_dir(root):
    try:
        return root.resolve(strict=True) if not root.is_symlink() and root.is_dir() else None
    except OSError:
        return None


def _fingerprints(value, *, layer=False, name=None):
    """Pin harness outputs and the video versions used by pixel measurements."""
    from freedirector.harness.tools import _files
    if os.path.isabs(client.OUT):
        base = None
    else:
        try:
            base = Path(os.getcwd()).resolve(strict=True)
        except OSError:
            base = None
    out_ancestors = _out_ancestors(client.OUT, base=base)
    masks_real = _real_dir(Path(client.OUT, "masks"))
    guides_real = _real_dir(Path(client.OUT, "guides"))
    layer_roots = {r for r in (_real_dir(Path(client.OUT, "layers")), _real_dir(Path(client.OUT, "finish"))) if r}
    videos = set()
    result = {}
    if layer:
        paths = [value.get(k) for k in ("draft", "masks", "edited", "base_video", "layer_video")]
        if isinstance(value, dict) and name in (None, "composite"):
            if isinstance(value.get("cast"), list):
                paths.extend(c for c in value["cast"] if isinstance(c, str))
            if isinstance(value.get("subjects"), list):
                for s in value["subjects"]:
                    if isinstance(s, dict):
                        paths.append(s.get("fill"))
                        if isinstance(s.get("cast"), list):
                            paths.extend(c for c in s["cast"] if isinstance(c, str))
        if isinstance(value, dict) and name in (None, "layer_retouch") and isinstance(value.get("patches"), list):
            paths.extend(p.get("plate") for p in value["patches"] if isinstance(p, dict))
    else:
        paths = _files(value)
        if isinstance(value, dict) and isinstance(value.get("regions"), list):
            paths.extend(r.get("protect_pixels") for r in value["regions"] if isinstance(r, dict))
        if isinstance(value, dict) and name in (None, "hold_static") and isinstance(value.get("layers"), list):
            for item in value["layers"]:
                if isinstance(item, dict):
                    paths.extend((item.get("protect_pixels"), item.get("contour")))
        if isinstance(value, dict) and ("tracked_pixels" in value or "tracks" in value):
            if isinstance(value.get("tracks"), dict):
                from freedirector.harness.composition.compositing import track_paths
                paths.extend(track_paths(value["tracks"]))
            for field in ("source", "original", "edited"):
                job = value.get(field)
                if isinstance(job, str) and client.ID.fullmatch(job) and not job.endswith(".mp4"):
                    videos.add(client.video(job))
            paths.extend(sorted(videos))
    for path in paths:
        if not isinstance(path, str) or path in result:
            continue
        if not layer and path in videos:
            p = Path(path)
            if not p.is_symlink() and p.is_file():
                with p.open("rb") as f:
                    result[path] = hashlib.file_digest(f, "sha256").hexdigest()
            continue
        target = _ordinary_file(path, out_ancestors, base=base)
        if target is None:
            continue
        local = (target.parent in layer_roots if layer else
                 (masks_real is not None and target.parent == masks_real)
                 or (guides_real is not None and target.parent == guides_real
                     and fnmatch.fnmatchcase(target.name, "mask_*.pt")))
        if local:
            try:
                fd = os.open(target, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            except OSError:
                continue
            with os.fdopen(fd, "rb") as f:
                result[path] = hashlib.file_digest(f, "sha256").hexdigest()
    return result


def _conflict_groups(parts, conflicts):
    """Pack nonintersecting parts while keeping each conflicting pair in request order."""
    if (not isinstance(conflicts, list) or not conflicts
            or any(p.get("kind") in ("plate", "median") for p in parts)):
        return []
    order = {p["name"]: i for i, p in enumerate(parts)}
    previous = {name: set() for name in order}
    for hit in conflicts:
        if not isinstance(hit, dict):
            return []
        a, b = hit.get("earlier"), hit.get("later")
        if (not isinstance(a, str) or not isinstance(b, str) or a not in order or b not in order
                or order[a] >= order[b]):
            return []
        previous[b].add(a)
    groups, levels = [], {}
    for p in parts:
        name = p["name"]
        level = levels[name] = max((levels[v] + 1 for v in previous[name]), default=0)
        if level == len(groups):
            groups.append([])
        groups[level].append(p)
    return groups if len(groups) < len(parts) else []


def _revise(plan, args):
    """Replace whole fields by exact region name. Never infer, append or drop a region."""
    changes = args.get("region_changes")
    if (plan.get("mode") != "compose" or args.get("mode", "compose") != "compose" or "regions" in args
            or not isinstance(changes, dict) or not changes):
        raise ToolError("To revise a compose plan use region_changes={name: {field: value}} without regions.")
    known = {p["name"] for p in plan["regions"]}
    for name, fields in changes.items():
        if name not in known:
            raise ToolError(f"Unknown region_changes key {name!r}. Choose from {sorted(known)}.")
        if not isinstance(fields, dict) or not fields or "name" in fields:
            raise ToolError("Give replacement fields in region_changes for each named part. Keep the names.")
    inputs = {k: v for k, v in args.items() if k != "region_changes"}
    parts = [{**p, **changes.get(p["name"], {})} for p in plan["regions"]]
    return {**plan, **inputs, "regions": parts}


class Handles:
    def __init__(self, folder):
        self.directory = Path(folder) / "handles"

    def save_track(self, value, result, kind="track"):
        # A missing pixel sidecar need not invalidate the measured latent cells.
        path = result.get("tracked_pixels")
        if path and (digest := _fingerprints(dict(file=path)).get(path)):
            value = dict(value, tracked_pixels=path, pixel_sha256=digest)
        return self.save("make_mask", kind, value)

    @staticmethod
    def track_pixels(value):
        path = value.get("tracked_pixels")
        if not path or _fingerprints(dict(file=path)).get(path) != value.get("pixel_sha256"):
            raise ToolError("Missing or changed tracked_pixels. Measure the reference again with track_subject.")
        return path

    def pixel_tracks(self, args, *, require_handles=False):
        """Bind session IDs in the same positions as raw tracked_pixels paths."""
        view = registry.decode_containers(args, TOOLS["composite"].parameters)
        tracks = view["tracks"]
        if not isinstance(tracks, dict) or not tracks.keys() <= {"take", "take_edit", "keep"}:
            raise ToolError("Give tracks={take: old, take_edit: new, keep: [guards]}.")
        guards = tracks.get("keep", [])
        if not isinstance(guards, list) or ("keep" in tracks and not guards):
            raise ToolError("Give tracks.keep as a list of guards, or omit it.")
        targets = {"take": "original", "take_edit": "edited"}
        refs = [tracks[k] for k in targets if k in tracks] + guards
        if not any(isinstance(v, dict) or isinstance(v, str) and re.fullmatch("[0-9a-f]{20}", v) for v in refs):
            if require_handles:
                raise ToolError("Use session track and guard IDs in pixel_finish. For measured .npz paths "
                                "use raw composite with tracks on the corresponding jobs.")
            return args  # Raw paths. The harness checks their full frame grid.
        if guards and (view.get("keep") or view.get("keep_source") == "base_video"):
            raise ToolError("Measured guards belong to original. Omit keep and keep_source for tracks.keep.")
        resolved = dict(view, tracks={})
        intervals = []

        def read(ref, kind, owner):
            item = self.read(ref["ref"] if isinstance(ref, dict) and set(ref) == {"ref"} else ref)
            if item["tool"] != "make_mask" or item["kind"] != kind:
                raise ToolError(f"Use a {kind} handle on {owner} for this contour.")
            row = item["value"]
            if resolved.setdefault(owner, row["source"]) != row["source"]:
                raise ToolError(f"This {kind} belongs to {owner}={row['source']}. Measure it on the selected job.")
            if kind == "track":
                intervals.append((row["first"], row["end"]))
            elif any(lo < row["first"] or hi > row["end"] for lo, hi in intervals):
                raise ToolError("Measure foreground_guard over the entire selection on original.")
            return self.track_pixels(row)

        for role, owner in targets.items():
            if role in tracks:
                resolved["tracks"][role] = read(tracks[role], "track", owner)
        if not intervals:
            raise ToolError("Give tracks.take or tracks.take_edit for the selected subject.")
        if guards:
            resolved["tracks"]["keep"] = [read(ref, "guard", "original") for ref in guards]
        return _resolved_only(args, view, resolved)

    def save(self, name, kind, value, *, plan=None):
        record = dict(tool=name, kind=kind, value=value)
        target = _pin_view(name, kind, value)
        pins = ("make_mask", "branch", "repair", "relight", "draft_tint", "edit_region", "place_reference", "composite",
                "hold_static")
        if name in pins and (files := _fingerprints(target, name=name)):
            record["mask_sha256"] = files
        if name in ("layer_retouch", "composite", "export_video") and (files := _fingerprints(target, layer=True, name=name)):
            record["layer_sha256"] = files
        if plan:
            record["plan"] = plan
        data = json.dumps(record, allow_nan=False).encode()
        key = hashlib.sha256(data).hexdigest()[:20]
        self.directory.mkdir(exist_ok=True)
        path = self.directory / f"{key}.json"
        try:
            with path.open("xb") as out:
                out.write(data)
        except FileExistsError:
            if path.is_symlink() or path.read_bytes() != data:
                raise ToolError("A saved input has changed. Prepare it again in a clean session.")
        return key

    def _load(self, key):
        if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{20}", key):
            raise ToolError("Use the exact handle returned by this session")
        path = self.directory / f"{key}.json"
        if not path.is_file() or path.is_symlink():
            raise ToolError("Unknown handle in this session")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest()[:20] != key:
            raise ToolError("Saved input changed. Refusing to substitute different arguments.")
        return json.loads(data)

    def tool_for(self, key):
        """Resolve routing only. The normal read verifies any measured files before use."""
        return self._load(key)["tool"]

    def read(self, key):
        saved = self._load(key)
        target = _pin_view(saved["tool"], saved["kind"], saved["value"])
        if "layer_sha256" in saved:
            current = _fingerprints(target, layer=True, name=saved["tool"])
            if any(current.get(p) != digest for p, digest in saved["layer_sha256"].items()):
                raise ToolError("The draft or removal masks changed, or a layer file was replaced. Inspect it again.")
        if "mask_sha256" in saved:
            current = _fingerprints(target, name=saved["tool"])
            for p, digest in saved["mask_sha256"].items():
                if current.get(p) == digest:
                    continue
                if p.endswith("/video.mp4"):
                    raise ToolError("A measured video changed. Inspect the job and measure its tracks again.")
                if saved["kind"] == "paint":
                    raise ToolError("The painted region changed or disappeared. Run draft_tint again.")
                raise ToolError("A measured mask file changed or disappeared. Run make_mask again with a fresh name.")
        return saved

    def _ops(self, args):
        ref = args.get("state_ops")
        if not isinstance(ref, dict) or "ref" not in ref:
            return args
        saved = self.read(ref["ref"])
        if saved["kind"] != "state_ops" or set(ref) - {"ref", "gain", "full_state"}:
            raise ToolError("Use a state_ops ref, optionally with gain or full_state for reference operations")
        ops = saved["value"]
        changes = {k: v for k, v in ref.items() if k != "ref"}
        if changes and any(op.get("type") != "reference" for op in ops):
            raise ToolError("gain and full_state overrides apply only to reference operations")
        return dict(args, state_ops=[dict(op, **changes) for op in ops])

    def _branch_masks(self, args):
        """Resolve source mask fields only. A donor can have a different timeline."""
        def resolve(mask, owner):
            if not isinstance(mask, dict) or "ref" not in mask:
                return mask
            saved = self.read(mask["ref"])
            if (len(mask) != 1 or saved["tool"] != "make_mask" or
                    saved["kind"] not in ("mask", "track", "guard", "envelope")):
                raise ToolError("Copy mask_ref alone from make_mask. Set any modifiers when measuring the mask.")
            value = saved["value"]
            if not owner or value.get("source") != owner:
                raise ToolError(f"Mask measured on {value.get('source')!r}. Use a mask measured on {owner!r}.")
            return value["mask"]

        def part(values):
            if not isinstance(values, dict):
                return values
            values = self._ops(values)
            out = dict(values)
            if "mask" in values:
                out["mask"] = resolve(values["mask"], args.get("source"))
            if isinstance(values.get("state_ops"), list):
                ops = []
                for op in values["state_ops"]:
                    if isinstance(op, dict):
                        op = dict(op)
                        for k in ("mask", "blur_mask", "subject", "exclude", "donor_mask"):
                            if k in op:
                                op[k] = resolve(op[k], op.get("donor") if k == "donor_mask" else args.get("source"))
                    ops.append(op)
                out["state_ops"] = ops
            return out

        resolved = part(args)
        if isinstance(args.get("edits"), list):
            resolved["edits"] = [part(v) for v in args["edits"]]
        return resolved

    def _box(self, values, source, frame):
        """Resolve one exact observation. A detector rank never follows an object across frames."""
        spec = values.get("box")
        if not isinstance(spec, dict) or "ref" not in spec:
            return values
        item = self.read(spec["ref"])
        if (set(spec) - {"ref", "rank"} or item["tool"] != "detect" or item["kind"] != "detail"
                or not isinstance(source, str) or not client.ID.fullmatch(source) or source.endswith(".mp4")
                or item["value"].get("video") != client.video(source)):
            raise ToolError("Use box_ref from shot_subject on this source job with only an optional rank.")
        if type(frame) is not int:
            raise ToolError("Give the first frame for this box_ref or the exact frame of the anchor.")
        boxes = next((r["boxes"] for r in item["value"]["samples"] if round(24*r["t"]) == frame), [])
        if not boxes:
            raise ToolError(f"No box sampled at frame {frame}. Inspect the detection or supply a measured box.")
        rank = spec.get("rank", 1 if len(boxes) == 1 else None)
        if type(rank) is not int or not 1 <= rank <= len(boxes):
            raise ToolError(f"Frame {frame} has {len(boxes)} boxes. Choose rank from 1 to {len(boxes)}.")
        return dict(values, box=boxes[rank - 1][:4])

    def _film(self, args):
        """Resolve explicit masks and measured boxes after expanding shot intervals."""
        source = args.get("source")

        def part(values, prefix=""):
            values = self._box(values, source, values.get("first", args.get("first")))
            changes = {}
            if isinstance(values.get("anchors"), list):
                changes["anchors"] = [self._box(a, source, a.get("frame")) if isinstance(a, dict) else a
                                      for a in values["anchors"]]
            for field in ("protect", "region", "attenuate"):
                mask = values.get(field)
                if not isinstance(mask, dict) or "ref" not in mask:
                    continue
                item = self.read(mask["ref"])
                where = prefix + field
                if len(mask) != 1 or item["tool"] != "make_mask" or item["kind"] not in ("guard", "track"):
                    raise ToolError(f"Use {{ref: track_or_guard}} measured on this source for {where}")
                owner = item["value"]["source"]
                if owner != args.get("source"):
                    raise ToolError(f"{where} uses {mask['ref']} measured on {owner}. "
                                    f"Use a track or guard measured on this source ({args.get('source')}).")
                changes[field] = item["value"]["mask"]
            return dict(values, **changes) if changes else values

        regions = args.get("regions")
        if isinstance(regions, list) and all(isinstance(r, dict) for r in regions):
            args = dict(args, regions=[part(r, f"regions[{i}].") for i, r in enumerate(regions)])
        return part(args)

    def resolve(self, name, args, reuse=None):
        if reuse is not None:
            saved = self.read(reuse)
            if saved["tool"] == name == "edit_region" and saved["kind"] == "plan":
                args = _revise(saved["value"], args)
            elif saved["tool"] == name == "layer_retouch" and saved["kind"] == "retouch":
                if any(k in args and args[k] != v for k, v in saved["value"].items()):
                    raise ToolError("Keep the source, draft and masks together. For another layer start a fresh call.")
                if not args.get("patches"):
                    raise ToolError("Add args.patches with the donor and keyed polygons for this layer.")
                args = {**saved["value"], **args}
            elif saved["tool"] != name or saved["kind"] not in ("preview", "part", "layer"):
                raise ToolError("Reuse a preview or a prepared layer call of the same tool. Pass an operation list in state_ops.")
            else:
                if name == "composite" and "tracks" in saved["value"]:
                    if any(k in args and args[k] != saved["value"][k] for k in ("original", "edited", "tracks")):
                        raise ToolError("These pixel tracks belong to the previewed jobs. Prepare a new selection.")
                if name == "remove_by_layers" and saved["value"].get("draw") is False:
                    if any(k != "dry_run" and args[k] != saved["value"].get(k) for k in args):
                        raise ToolError("Keep the exact bound draw=false replay settings unchanged (pass args={}), "
                                        "or call remove_by_layers directly with draw=false.")
                args = {**saved["value"], **args}
        if name == "edit_region" and "region_changes" in args:
            raise ToolError("Use region_changes with reuse set to the refused composition's plan handle.")
        if name in ("branch", "repair", "relight"):
            view = registry.decode_containers(args, TOOLS[name].parameters)
            return _resolved_only(args, view, self._branch_masks(view))
        if name == "composite" and "tracks" in args:
            return self.pixel_tracks(args)
        if name in TOOLS and "state_ops" in args:
            view = registry.decode_containers(args, TOOLS[name].parameters)
            args = _resolved_only(args, view, self._ops(view))
        else:
            args = self._ops(args)
        return self._film(args) if name in ("place_reference", "edit_region") else args

    def _brief(self, name, result):
        ops = result.get("state_ops")
        if (not isinstance(ops, list) or len(ops) < 2
                or not all(isinstance(op, dict) and isinstance(op.get("type"), str) for op in ops)):
            return result
        ref = self.save(name, "state_ops", ops)
        summary = dict(count=len(ops), types=sorted({op["type"] for op in ops}),
                       first=ops[0], last=ops[-1])
        return dict(result, state_ops=dict(ref=ref), operations=summary)

    def compact_preview(self, name, result):
        """Keep resolved geometry and checks visible. Save per-cell details for on-demand reading."""
        regions = result.get("regions")
        if (name != "edit_region" or not result.get("prepared") or not regions
                or not all(isinstance(p, dict) for p in regions)):
            return result
        brief = dict(result)
        parts = []
        for part in regions:
            row = {k: v for k, v in part.items() if k not in ("mask", "targets", "groups", "counts")}
            for key in ("targets", "groups"):
                values = part.get(key)
                if values:
                    row[key + "_span"] = [values[0], values[-1]]
            if part.get("counts"):
                row["min_cells"] = min(part["counts"])
            parts.append(row)
        brief["regions"] = parts
        if isinstance(brief.get("biases"), list):
            brief["biases"] = [{k: v for k, v in bias.items() if k != "region"} for bias in brief["biases"]]
        if len(json.dumps(result))-len(json.dumps(brief)) < 512:
            return result
        key = self.save(name, "detail", result)
        return dict(brief, read_full_preview=dict(name=name, reuse=key))

    def _separate(self, name, args, result):
        """Keep the requested regions available after a refused composition. Never run them here."""
        parts = args.get("regions")
        if (name != "edit_region" or args.get("mode") != "compose" or result.get("job")
                or not isinstance(parts, list) or len(parts) < 2):
            return result
        labels = [p.get("name") for p in parts if isinstance(p, dict)]
        if (len(labels) != len(parts) or not all(isinstance(n, str) and n.strip() for n in labels)
                or len(set(labels)) != len(parts)):
            return result
        # An ID or check replacement belongs to the original request. New calls get their own IDs.
        common = {k: v for k, v in args.items() if k not in ("regions", "id", "supersede", "dry_run")}
        plan = self.save(name, "plan", dict(common, regions=parts))
        result = dict(result, revise=(
            "To fix this plan together, use tool_call with name=edit_region, reuse=plan, dry_run=true and "
            "args.region_changes keyed by exact region name. Give only changed fields. Replace whole lists."))

        def preview(subset):
            values = dict(common, regions=subset)
            # Keep inherited bounds. Explicit bounds may narrow the pass but never expand it.
            for field, limit, extent in (("first", max, min), ("end", min, max)):
                bounds = [p.get(field) for p in subset]
                if all(type(v) is int for v in bounds):
                    outer = common.get(field)
                    values[field] = limit(outer, extent(bounds)) if type(outer) is int else extent(bounds)
            key = self.save(name, "part", values, plan=plan)
            return dict(name=name, reuse=key, args={}, dry_run=True)

        previews = {part["name"]: preview([part]) for part in parts}
        groups = _conflict_groups(parts, result.get("conflicts"))
        if groups:
            options = [dict(regions=[p["name"] for p in group], preview=preview(group)) for group in groups]
            return dict(result, plan=plan, part_previews=previews, group_previews=options, recovery=(
                "Group previews combine disjoint regions in fewer passes and keep conflicting pairs in input "
                "order. Check the order against occlusion or choose individual parts. For each later preview "
                "set args.source to the latest kept job and recheck the masks. Each render costs denoising."))
        return dict(result, plan=plan, part_previews=previews, recovery=(
            "Fix the reported error first. If the regions conflict, these separate previews retain each "
            "region and its protections. Set args.source to the latest kept job for each following part. "
            "Each actual pass has its own denoising cost."))

    def scope(self, args, result, reuse):
        """Keep the full plan ID through single-region preview, re-preview and execution."""
        names = [p.get("name") for p in args["regions"] if isinstance(p, dict)]
        prepared = result.get("prepared")
        plan = result.get("plan")
        if reuse:
            saved = self.read(reuse)
            plan = saved.get("plan") or plan
            if not plan and saved["kind"] == "preview":
                plan = reuse
            if not plan and not prepared and saved["kind"] == "plan" and not result.get("error"):
                revised = {k: v for k, v in args.items() if k not in ("id", "supersede", "dry_run")}
                plan = self.save("edit_region", "plan", revised)
        if prepared and plan:
            inputs = {k: v for k, v in args.items() if k != "dry_run"}
            key = self.save("edit_region", "preview", inputs, plan=plan)
            result = dict(result, prepared=dict(prepared, reuse=key))
        elif prepared:
            plan = prepared["reuse"]
        scope = dict(regions=names, parent=args.get("source"),
                     stage="failed" if result.get("error") else "preview" if args.get("dry_run")
                     else result.get("status", "unknown"))
        if plan:
            total = len(self.read(plan)["value"].get("regions", []))
            scope.update(plan=plan, planned_count=total)
            if len(names) < total:
                scope["note"] = "Partial call. Only the listed regions were requested on this parent."
        return dict(result, write_scope=scope)

    def describe(self, name, args, result, full=False):
        """The complete value remains readable by handle, including after a restart."""
        if "error" in result or result.get("status") == "failed":
            return self._separate(name, args, result)
        if name == "make_mask" and result.get("file_spec") and not (args.get("dry_run") or result.get("dry_run")):
            value = dict(source=args["source"], mask=result["file_spec"])
            window = result.get("track_window")
            coverage = result.get("coverage", {})
            if (window and window[0] < window[1] and value["mask"].get("latent_file")
                    and coverage.get("max") and coverage.get("grid")):
                value.update(first=window[0], end=window[1], grid=coverage["grid"])
                key = self.save_track(value, result)
                result = dict(result, track=key, mask_ref={"ref": key})
            else:
                result = dict(result, mask_ref={"ref": self.save(name, "mask", value)})
        if args.get("dry_run") and (TOOLS[name].group == "act" or name in ("export_video", "hold_static")):
            inputs = {k: v for k, v in args.items() if k != "dry_run"}
            key = self.save(name, "preview", inputs)
            result = dict(result, prepared=dict(name=name, reuse=key, args={}))
            if name == "export_video":
                result["preview_note"] = ("Preview only. Nothing was exported or delivered. "
                                          "Run prepared to export, then use its finish_args.")
            elif any(k in result for k in ("draft", "out", "job")) and result.get("would") != "cached":
                result["preview_note"] = ("No edit ran. Output paths and job ids are planned. "
                                          "Use the prepared call to create them before inspection.")
            if name in ("edit_region", "place_reference") and result.get("limbs") and "limbs" not in inputs:
                result["check_cost"] = ("Default anatomy detection scans every frame of parent and edit. "
                                        "Keep it for people. For a prop clear of bodies, override prepared.args "
                                        "with {\"limbs\":[]}.")
        if not full:
            result = self._brief(name, result)
            if isinstance(result.get("submit"), dict):
                result = dict(result, submit=self._brief(name, result["submit"]))
        return result
