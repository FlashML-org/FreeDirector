# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Early checks on the video->text attention of the first denoising steps: per shot, how
focused each character's or prop's attention is, where it sits (left/right), how many separate
regions it covers and whose region it overlaps. Compared with the story's continuity table,
this flags a wrong take before it is finished or decoded."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from freedirector.control import script


def regions(mask, min_share=0.25, min_size=3):
    """Sizes of the 4-connected regions of a [h, w] bool mask that have at least `min_size`
    tokens and `min_share` of the largest region."""
    h, w = mask.shape
    m = mask.tolist()
    seen = [[False] * w for _ in range(h)]
    sizes = []
    for i in range(h):
        for j in range(w):
            if not m[i][j] or seen[i][j]:
                continue
            seen[i][j] = True
            stack, n = [(i, j)], 0
            while stack:
                a, b = stack.pop()
                n += 1
                for c, d in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                    if 0 <= c < h and 0 <= d < w and m[c][d] and not seen[c][d]:
                        seen[c][d] = True
                        stack.append((c, d))
            sizes.append(n)
    if not sizes:
        return []
    top = max(sizes)
    return sorted((s for s in sizes if s >= min_size and s >= min_share * top), reverse=True)


def heat_masks(heat, frac=0.5):
    """Per-frame mask of the smoothed heat [n, h, w] above `frac` of the frame's robust peak
    (98th percentile, so single outlier tokens do not set the scale)."""
    smooth = F.avg_pool2d(heat[:, None].float(), 3, stride=1, padding=1)[:, 0]
    peak = smooth.flatten(1).quantile(0.98, dim=1).clamp_min(1e-12)[:, None, None]
    return smooth >= frac * peak


def shares(maps, mode="share"):
    """Contrastive maps, after scaling every name's map to mean 1 per frame.
    share:  each token's share of the attention among the names;
    excess: how much more a token reads this name than the most-read other name (>= 0), so
            background tokens, which read every name about equally, drop out."""
    norm = {n: m.float().clamp_min(0) / m.float().clamp_min(0).flatten(1).mean(1).clamp_min(1e-12)[:, None, None]
            for n, m in maps.items()}
    if mode == "excess":
        return {n: (v - torch.stack([norm[o] for o in norm if o != n]).amax(0)).clamp_min(0)
                for n, v in norm.items()}
    total = sum(norm.values()).clamp_min(1e-12)
    return {n: v / total for n, v in norm.items()}


def shot_stats(maps, step, encoded, cv, frac=0.5, contrast=False):
    """maps: {name: [F, h, w]} at one step. Per shot and name: focus (attention mass in the top
    10% of tokens, 0.1 = uniform), centre x/y of the masked heat (0..1), area, median number of
    regions per frame, and the overlap of its mask with every other name's mask. With
    `contrast` ("share" / "excess", True = "share"), the heat is a contrastive map (`shares`)."""
    if contrast:
        maps = shares(maps, "share" if contrast is True else contrast)
    out = []
    for shot in script.shots(encoded, cv.frames / 24):
        sel = script.shot_frames(shot, cv)
        if len(sel) == 0:
            continue
        row = dict(shot=shot.index, start=shot.start, end=round(shot.end, 2), step=step)
        masks = {}
        for name, m in maps.items():
            heat = m[sel].float().clamp_min(0)
            p = heat / heat.flatten(1).sum(1).clamp_min(1e-12)[:, None, None]
            flat = p.flatten(1)
            focus = flat.topk(max(1, flat.shape[1] // 10), 1).values.sum(1).mean()
            mask = heat_masks(heat, frac)
            wgt = p * mask
            wsum = wgt.flatten(1).sum(1).clamp_min(1e-12)
            xs, ys = torch.linspace(0, 1, heat.shape[2]), torch.linspace(0, 1, heat.shape[1])
            cx = ((wgt.sum(1) * xs).sum(1) / wsum).mean()
            cy = ((wgt.sum(2) * ys).sum(1) / wsum).mean()
            counts = [len(regions(mk)) for mk in mask]
            masks[name] = mask
            row[name] = dict(focus=round(float(focus), 3), x=round(float(cx), 3), y=round(float(cy), 3),
                             area=round(float(mask.float().mean()), 3), regions=float(np.median(counts)))
        for a in maps:
            row[a]["overlap"] = {b: round(float((masks[a] & masks[b]).float().sum()
                                                / masks[a].float().sum().clamp_min(1)), 3)
                                 for b in maps if b != a}
        out.append(row)
    return out


def check(stats, expect, margin=0.05, min_focus=0.2, max_overlap=0.5):
    """Compare per-shot stats with the continuity table. expect: list of
    {"shot": k, "order": [left .. right], "present": [..], "max_regions": {name: n},
     "not_on": {prop: person}}. Returns readable flags (empty = pass)."""
    by = {r["shot"]: r for r in stats}
    flags = []
    for e in expect:
        r = by.get(e["shot"])
        if r is None:
            continue
        k = e["shot"]
        order = e.get("order", [])
        for a, b in zip(order, order[1:]):
            if r[a]["x"] > r[b]["x"] - margin:
                flags.append(f"shot {k}: {a} should be left of {b} (x {r[a]['x']:.2f} vs {r[b]['x']:.2f})")
        for name in e.get("present", []):
            if r[name]["focus"] < e.get("min_focus", min_focus):
                flags.append(f"shot {k}: {name} barely attended (focus {r[name]['focus']:.2f})")
        for name, n in e.get("max_regions", {}).items():
            if r[name]["regions"] > n:
                flags.append(f"shot {k}: {name} in {r[name]['regions']:g} regions (max {n})")
        for prop, person in e.get("not_on", {}).items():
            if r[prop]["overlap"][person] > e.get("max_overlap", max_overlap):
                flags.append(f"shot {k}: {prop} overlaps {person} ({r[prop]['overlap'][person]:.2f})")
    return flags


def shot_previews(preview, encoded, cv, stem, scale=2):
    """Save the middle frame of each shot of a preview [F, 8h, 8w, 3]; {shot: path}."""
    paths = {}
    for shot in script.shots(encoded, cv.frames / 24):
        sel = script.shot_frames(shot, cv)
        if len(sel) == 0:
            continue
        im = Image.fromarray(preview[int(sel[len(sel) // 2])].numpy())
        paths[shot.index] = f"{stem}_shot{shot.index}.png"
        im.resize((im.width * scale, im.height * scale), Image.BICUBIC).save(paths[shot.index])
    return paths


def sheet(preview, maps, encoded, cv, colors, path, scale=2):
    """The middle frame of each shot from a preview [F, 8h, 8w, 3] with each name's heat tinted
    in its colour (alpha from the per-frame normalised heat)."""
    tiles = []
    for shot in script.shots(encoded, cv.frames / 24):
        sel = script.shot_frames(shot, cv)
        if len(sel) == 0:
            continue
        t = int(sel[len(sel) // 2])
        base = preview[t].float()
        for name, rgb in colors.items():
            if name not in maps:
                continue
            h = maps[name][t].float()
            h = ((h - h.min()) / (h.max() - h.min()).clamp_min(1e-12)) ** 1.5
            a = h.repeat_interleave(8, 0).repeat_interleave(8, 1)[..., None] * 0.55
            base = base * (1 - a) + torch.tensor(rgb, dtype=torch.float32) * a
        im = Image.fromarray(base.round().clamp(0, 255).to(torch.uint8).numpy())
        im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
        ImageDraw.Draw(im).text((4, 4), f"shot {shot.index} @ {shot.start:.1f}s", fill=(255, 255, 255))
        tiles.append(im)
    out = Image.new("RGB", (sum(t.width for t in tiles), tiles[0].height + 16), "white")
    x = 0
    for t in tiles:
        out.paste(t, (x, 16))
        x += t.width
    ImageDraw.Draw(out).text((4, 2), "  ".join(f"{n}: {tuple(c)}" for n, c in colors.items()), fill=(0, 0, 0))
    out.save(path)
    return path
