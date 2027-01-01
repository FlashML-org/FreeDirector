# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The worker's untyped job fields (the harness passes them through `extra`), called by freedirector.worker at
the points where they always ran and in the same order: flip_time and init_stage on a branch's state,
a repair's pull and guide, then after the typed steering shot_route, reframe_at, defocus, color and
stage (with hold_stage and its phrase biases), the early readout, and latent_edit's relayout op."""
import json
import os

import torch

from freedirector.inference import attention, edits
from freedirector import prompts
from freedirector.inference import sampler
from freedirector.control import latent_tools as lt
from freedirector.codecs import media
from freedirector.control import direct, early, script

EARLY_COLORS = [(255, 220, 0), (0, 140, 255), (0, 255, 90), (255, 0, 200), (255, 100, 0)]


def stage_latent(w, sg):
    """The stage's VAE latent (CPU), cached next to the stage file."""
    if "target_from" in sg:                                    # stage geometry with a real draft's look
        return w.traj(sg["target_from"])["video"]
    zpath = sg["path"][:-3] + "_z.pt"
    if os.path.exists(zpath) and os.path.getmtime(zpath) > os.path.getmtime(sg["path"]):
        return torch.load(zpath, weights_only=True)
    z = media.encode_video(w.gen, torch.load(sg["path"], weights_only=True)["rgb"]).cpu()
    torch.save(z, zpath)
    return z


def flip_time(job, x, cv, record):
    """Mirror only the latent frames of one shot (`flip_time`: [t0, t1] s)."""
    t0, t1 = job["flip_time"]
    secs = torch.linspace(0, cv.frames / 24, x.shape[1])
    sel = ((secs >= t0) & (secs <= t1)).nonzero().squeeze(1)
    x = x.clone()
    x[:, sel] = x[:, sel].flip(-1)
    record["flipped_latent_frames"] = sel.tolist()
    return x


def init_stage(w, job, x, sigma):
    """Start from the target itself: the stage latent noised to `sigma` with fresh noise of the seed."""
    g = torch.Generator(w.dev).manual_seed(job["init_stage"]["seed"])
    eps = torch.randn(x.shape, generator=g, device=w.dev, dtype=torch.float32)
    return sampler.noised(stage_latent(w, job["stage"]).to(w.dev).float(), eps, sigma)


def repair_guides(w, job, src, cv, z, hook, record):
    """A repair's `pull` (keep the early steps near the edited latent's layout: one pull or a list, each
    with its weights, a blur `sigma` or a `band`, and optionally a `mask`) and `guide` (closed-loop
    colour) around its hook: (the hook, the colour guide or None)."""
    color_guide = None
    pulls = job.get("pull", [])
    guides = [direct.LayoutGuide(z, p["weights"], p.get("sigma", 2.0),
                                 w.lat_mask(p["mask"], job["source"], src, cv) if "mask" in p else None,
                                 band=p.get("band"))
              for p in (pulls if isinstance(pulls, list) else [pulls])]
    if guides:
        hook = edits.Chain(*guides, hook)
    if "guide" in job:
        from freedirector.control import analysis
        g = job["guide"]
        probe_src = w.traj(g["probe_from"]) if "probe_from" in g else src
        zp = probe_src["video"].to(w.dev).float()
        a, b, r2 = analysis.fit_latent_rgb(zp, w.preview.frames(zp))
        gm = w.lat_mask(g["mask"], job["source"], src, cv).to(w.dev)
        color_guide = ColorGuide(a, b, gm, g["target_rgb"], g.get("strength", 1.0), g.get("steps"))
        hook = edits.Chain(color_guide, hook)
        record["guide_probe_r2"] = r2.tolist()
    return hook, color_guide


def steer(w, job, src, cv, enc, hook, moved_eps, color_guide, record):
    """shot_route, reframe_at, defocus, color and stage, in that order, after the typed steering:
    (the hook, the colour guide, the stage guide or None)."""
    f, gh, gw = cv.grid
    stage_guide = None
    if "shot_route" in job:
        sr = job["shot_route"]
        exempt = {r for phrase in sr.get("exempt", []) for r in prompts.token_rows(enc, phrase)}
        for shot in script.shots(enc, cv.frames / 24):
            inside = torch.zeros(f, gh, gw, dtype=torch.bool)
            inside[script.shot_frames(shot, cv)] = True
            attention.CONTROL.edits.append(edits.region_bias(
                [r for r in shot.rows if r not in exempt], inside, sr.get("inside", 1.0),
                sr.get("outside", -1.0), steps=sr.get("steps")))
    if "reframe_at" in job:                                    # camera reframe at a later step, in the loop
        ra = job["reframe_at"]
        eps_now = moved_eps if moved_eps is not None else (src["eps"] if src is not None else None)
        hook = edits.Chain(hook, direct.ReframeAt(ra["at"], eps_now, ra.get("start_scale", 1.0), ra["end_scale"],
                                                  tuple(ra.get("center", (0.5, 0.5)))))
    if "defocus" in job:                                       # shallow depth of field on the background
        df = job["defocus"]
        hook = edits.Chain(direct.DefocusGuide(w.lat_mask(df["mask"], job.get("source"), src, cv),
                                               df["weights"], df.get("sigma", 1.5)), hook)
    if "color" in job:                                         # pull a region's colour toward a target
        from freedirector.control import analysis
        cg = job["color"]
        zp = w.traj(cg["probe_from"])["video"].to(w.dev).float()
        a, b, r2 = analysis.fit_latent_rgb(zp, w.preview.frames(zp))
        w.traj_cache = {}
        gm = w.lat_mask(cg["mask"], job.get("source"), src, cv).to(w.dev)
        color_guide = ColorGuide(a, b, gm, cg["target_rgb"], cg.get("strength", 1.0), cg.get("steps"))
        hook = edits.Chain(color_guide, hook)
        record["color_probe_r2"] = r2.tolist()
    if "stage" in job:                                         # direct the video with a 3D stage
        sg = job["stage"]
        st = torch.load(sg["path"], weights_only=True)
        z_stage = stage_latent(w, sg)
        mask = (direct.latent_mask(st["ids"], st["names"], cv, sg["objects"], sg.get("dilate", 2))
                if "objects" in sg else None)
        if "exclude" in sg:                                    # cells touching these (e.g. "hole") stay free
            free = direct.latent_mask(st["ids"], st["names"], cv, sg["exclude"], sg.get("exclude_dilate", 1),
                                      share=0.02)
            mask = (1 - free) if mask is None else mask * (1 - free)
            record["stage_free_cells"] = float(free.mean())
        if sg.get("mode") == "color":                          # guide the colour field only
            from freedirector.control import analysis
            zp = w.traj(sg["probe_from"])["video"].to(w.dev).float()
            a, b, r2 = analysis.fit_latent_rgb(zp, w.preview.frames(zp))
            record["stage_probe_r2"] = r2.tolist()
            guide = direct.ColorLayoutGuide(direct.stage_rgb(st["rgb"], cv), a, b, sg.get("weights", {}),
                                            sg.get("sigma", 2.0))
        else:
            basis = None
            if "pcs" in sg:                                    # top principal directions of a real draft
                from flashlib import flash_pca
                px = lt.pixels(w.traj(sg["probe_from"])["video"].to(w.dev))
                _, basis = flash_pca(px - px.mean(0, keepdim=True), sg["pcs"])
                basis = torch.linalg.qr(basis.float())[0]
            guide = direct.LayoutGuide(z_stage.to(w.dev), sg.get("weights", {}), sg.get("sigma", 2.0), mask,
                                       basis)
        hook = edits.Chain(guide, hook)
        stage_guide = guide
        if "hold_stage" in job:                                # hard-hold some objects on the target
            hs = job["hold_stage"]
            region = direct.latent_mask(st["ids"], st["names"], cv, hs["objects"], hs.get("dilate", 0))
            g = torch.Generator(w.dev).manual_seed(job["init_stage"]["seed"])
            eps_t = torch.randn(z_stage.shape, generator=g, device=w.dev, dtype=torch.float32)
            hook = edits.Chain(hook, HoldTarget(z_stage.to(w.dev).float(), eps_t, region.to(w.dev),
                                                hs.get("until", 6)))
            record["held_target_cells"] = float(region.float().mean())
        masks = direct.token_masks(st["ids"], st["names"], cv)
        for b in sg.get("bias", []):
            attention.CONTROL.edits.append(edits.region_bias(
                prompts.token_rows(enc, b["phrase"]), masks[b["object"]], b.get("inside", 2.0),
                b.get("outside", -1.0), steps=b.get("steps")))
    return hook, color_guide, stage_guide


def relayout(w, op, src, cv, z):
    """latent_edit's relayout op: move the draft's people to where a 3D stage puts them. (z, the noise
    moved with the content, the moves)."""
    from freedirector.control import analysis
    st = torch.load(op["stage"], weights_only=True)
    draft, staged = {}, {}
    for name, rec_name in op["objects"].items():
        heat = src["maps"][rec_name][src["map_steps"][rec_name].index(op.get("maps_step", 7))].float()
        tok = direct.largest_region(early.heat_masks(heat, op.get("frac", 0.5)))
        draft[name] = tok.repeat_interleave(2, 1).repeat_interleave(2, 2).to(w.dev)
        staged[name] = direct.latent_mask(st["ids"], st["names"], cv, [name], dilate=0,
                                          share=0.3).bool().to(w.dev)
    return direct.relayout(
        z, src["eps"].to(w.dev).float(), draft, staged,
        lambda zz, hole: analysis.knn_fill(zz, hole, None, row_weight=op.get("row_weight", 0.5)))


def early_readout(w, spec, maps, map_steps, states, enc, cv, out):
    """Per-shot attention stats and continuity flags at each listed step (default: every
    recorded step), with the step's predicted clean video as the preview under the tints."""
    names = spec.get("names", list(maps))                  # a list, or {alias: recorded name}
    names = names if isinstance(names, dict) else {n: n for n in names}
    x0s = {s["step"]: s["x0"] for s in states}
    first = next(iter(names.values()))
    res = {}
    for step in spec.get("steps", map_steps[first]):
        if step not in map_steps[first] or step not in x0s:
            continue
        at = {a: maps[n][map_steps[n].index(step)] for a, n in names.items()}
        contrast = spec.get("contrast", False)
        stats = early.shot_stats(at, step, enc, cv, contrast=contrast)
        flags = early.check(stats, spec.get("expect", []))
        colors = spec.get("colors") or {n: EARLY_COLORS[i % len(EARLY_COLORS)] for i, n in enumerate(at)}
        tag = spec.get("tag", "")
        preview = w.preview.frames(x0s[step].float().to(w.dev))
        shown = early.shares(at, "share" if contrast is True else contrast) if contrast else at
        early.sheet(preview, shown, enc, cv, colors,
                    os.path.join(out, f"early{tag}_s{step}.png"))
        answers = []
        if spec.get("ask"):                                   # the VLM on each shot's preview frame
            shots = early.shot_previews(preview, enc, cv, os.path.join(out, f"early_s{step}"))
            for q in spec["ask"]:
                p = prompts.judge([shots[q["shot"]]], q["q"])["p_yes"]
                answers.append(dict(q, p_yes=round(p, 3)))
                if (p >= 0.5) != (q.get("want", "yes") == "yes"):
                    flags.append(f"shot {q['shot']}: VLM {q['q']!r} p_yes={p:.2f}")
        with open(os.path.join(out, f"early{tag}_s{step}.json"), "w") as fh:
            json.dump(dict(stats=stats, answers=answers, flags=flags), fh, indent=1)
        res[f"early{tag}_flags_s{step}"] = flags
    return res


class HoldTarget:
    """Before step `until`, keep `region` [F, H, W] on a target latent z re-noised with eps to each
    step's level (applied after any earlier hook's update); the later steps are free, so the model
    adds detail on top of the target's layout."""

    def __init__(self, z, eps, region, until):
        self.z, self.eps, self.m, self.until = z, eps, region[None].float(), until

    def __call__(self, ctx):
        if ctx.step >= self.until:
            return
        r = ctx.sigma_next / ctx.sigma
        x_next = ctx.x_next if ctx.x_next is not None else r * ctx.x + (1 - r) * ctx.x0
        keep = sampler.noised(self.z, self.eps, ctx.sigma_next) if ctx.sigma_next > 0 else self.z
        ctx.x_next = (1 - self.m) * x_next + self.m * keep


class ColorGuide:
    """Closed-loop colour control inside the denoising loop: at each listed step, measure the
    masked region's mean colour in the predicted clean video with a linear (FlashLib ridge)
    probe and move x0 along pinv(A) toward the target, before the Euler update."""

    def __init__(self, a, b, mask_lat, target, strength=1.0, steps=None):
        self.a, self.b, self.m = a, b, mask_lat.float()
        self.pinv = torch.linalg.pinv(a)
        self.target = torch.tensor(target, device=a.device, dtype=torch.float32)
        self.strength, self.steps = strength, None if steps is None else set(steps)
        self.log = []

    def __call__(self, ctx):
        if self.steps is not None and ctx.step not in self.steps:
            return
        m = self.m.to(ctx.x0.device)
        sel = m.flatten() > 0.5
        pix = ctx.x0.permute(1, 2, 3, 0).reshape(-1, ctx.x0.shape[0])
        mean_rgb = (pix[sel] @ self.a.t() + self.b).mean(0)
        dz = self.pinv @ (self.strength * (self.target - mean_rgb))
        ctx.x0 = ctx.x0 + dz[:, None, None, None] * m[None]
        self.log.append(dict(step=ctx.step, rgb=mean_rgb.tolist()))
