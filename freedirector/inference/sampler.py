# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""VDN's t2va sampler (src/inference/render.generate_latents), opened up for editing.

State is kept as video latents x [C, F, H, W] (fp32) and packed audio rows. Each step:

    x0  = x + sigma * v                      the model's clean prediction (data-ward velocity)
    hook(step, ctx)                          an edit may rewrite ctx.x0 / ctx.x0a / ctx.x_next
    x'  = r * x + (1 - r) * x0,  r = sigma_next / sigma          (MiniMaxH3Scheduler.step)

The Euler update keeps the initial noise exactly: x_t = (1 - sigma) * m_t + sigma * eps, so
any state on the trajectory splits into a signal part m_t and the seed's noise eps. The
prompt may change per step (`prompt_at`), and a run may start at any step from a stored
state, which is how a trajectory is branched.

The same loop is MiniMax-H3's own sampler (one forward per step, its guidance distilled in) with
the generator's steps: 8 for VDN-H3, 50 for the released model. Jobs name their steps on VDN's
8-step grid; model_step maps them to the step of the model's grid at the nearest noise level.
"""
from dataclasses import dataclass, field
from typing import Callable

import torch

from freedirector.runtime import paths  # noqa: F401  (first: it puts VDN-H3's src on sys.path)
from freedirector.inference.attention import CONTROL

PATCH = (1, 2, 2)
CHANNELS = 24
VIDEO_SHIFT, AUDIO_SHIFT = 12.0, 3.0
VDN_STEPS = 8          # the grid jobs name their steps on (start, until, stop: 0-8, 8 the finished take)
HELD_T = 0.999         # the level H3 holds its conditioning keyframes at in every step, just short of clean (fl2va)


@dataclass(frozen=True)
class Canvas:
    width: int
    height: int
    frames: int

    @property
    def latent_frames(self):
        chunks, extra = divmod(self.frames - 5, 17)
        if extra or chunks < 0:
            raise ValueError("Expected a 17n + 5 frame canvas")
        return 5 * chunks + 2

    @property
    def audio_latents(self):
        from diffusers.modular_pipelines.minimax_h3.modular_pipeline import audio_latent_num_frames
        return audio_latent_num_frames(self.frames)

    @property
    def latent_hw(self):
        return self.height // 16, self.width // 16

    @property
    def grid(self):
        """(F, h, w): the token grid, one token per 2x2 latent patch."""
        lh, lw = self.latent_hw
        return self.latent_frames, lh // PATCH[1], lw // PATCH[2]


def canvas(width, height, frames):
    if width % 32 or height % 32:
        raise ValueError("width and height must be multiples of 32")
    # The first chunk has five frames. Each additional complete chunk adds 17.
    return Canvas(width, height, 5 + 17 * max(0, (frames - 5 + 16) // 17))


def to_rows(x):
    from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents
    return patchify_video_latents(x[None], PATCH)


def from_rows(rows, cv):
    f, h, w = cv.grid
    lh, lw = cv.latent_hw
    r = rows.reshape(1, f, h, w, CHANNELS, *PATCH).permute(0, 4, 1, 5, 2, 6, 3, 7)
    return r.reshape(CHANNELS, f, lh, lw)


def schedules(steps, device):
    from diffusers import MiniMaxH3Scheduler
    video, audio = MiniMaxH3Scheduler(shift=VIDEO_SHIFT), MiniMaxH3Scheduler(shift=AUDIO_SHIFT)
    video.set_timesteps(steps, device=device)
    audio.set_timesteps(steps, device=device)
    return video, audio


def model_step(k, steps):
    """The step of a `steps`-step trajectory whose video sigma is nearest VDN's 8-step sigma at step k (0-8,
    8 the end): VDN's steps 1, 2 and 5 are steps 6, 12 and 31 of 50."""
    if steps == VDN_STEPS:
        return k
    want = schedules(VDN_STEPS, "cpu")[0].sigmas[k]
    return int((schedules(steps, "cpu")[0].sigmas - want).abs().argmin())


def model_steps(ks, steps):
    """The steps of a `steps`-step trajectory that VDN steps `ks` (0-7) span: step k's from model_step(k) up to
    model_step(k + 1)."""
    return sorted({j for k in ks for j in range(model_step(k, steps), model_step(k + 1, steps))})


def seed_noise(cv, seed, device):
    """The seed's noise in VDN's draw order: video latents first, then audio rows."""
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MINIMAX_H3_AUDIO_CHANNELS as AUDIO_CHANNELS
    g = torch.Generator(device).manual_seed(seed)
    lh, lw = cv.latent_hw
    eps = torch.randn((1, CHANNELS, cv.latent_frames, lh, lw), generator=g, device=device,
                      dtype=torch.float32)[0]
    eps_audio = torch.randn((cv.audio_latents * AUDIO_CHANNELS, 32), generator=g, device=device,
                            dtype=torch.float32)
    return eps, eps_audio


def set_layout(transformer, sequence):
    """Resolve the engine only when a transformer is running."""
    from src.models.hybrid_transform import set_layout as apply_layout
    return apply_layout(transformer, sequence)


class Layouts:
    """Packed layouts per prompt length (the text length shifts every media row)."""

    def __init__(self, cv, device):
        self.cv, self.device, self.cache = cv, device, {}

    def get(self, tags):
        n = int(tags.shape[0])
        if n not in self.cache:
            f, h, w = self.cv.grid
            lh, lw = self.cv.latent_hw
            from src.models.sequence_layout import layout_from_indices
            from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep
            from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
                MINIMAX_H3_AUDIO_CHANNELS as AUDIO_CHANNELS, MINIMAX_H3_AUDIO_TAG as AUDIO_TAG,
                MINIMAX_H3_VIDEO_TAG as VIDEO_TAG)
            pos, token_tags, video_idx, audio_idx, text_idx, ncond, _ = (
                MiniMaxH3PrepareLayoutStep.build_packed_sequence(
                    tags, f, lh, lw, self.cv.audio_latents, PATCH, AUDIO_CHANNELS, AUDIO_TAG,
                    VIDEO_TAG))
            assert ncond == 0
            d = self.device
            seq = layout_from_indices(video_idx, f, h * w, seq_len=pos.shape[0], frame_size=(h, w),
                                      text_indices=text_idx)
            self.cache[n] = dict(position_ids=pos.to(d), token_tags=token_tags.to(d),
                                 video_indices=video_idx.to(d), audio_indices=audio_idx.to(d),
                                 text_indices=text_idx.to(d), seq=seq)
        return self.cache[n]


@dataclass
class StepContext:
    step: int
    sigma: float
    sigma_next: float
    x: torch.Tensor           # video state entering the step  [C, F, H, W]
    x0: torch.Tensor          # predicted clean video           [C, F, H, W]
    xa: torch.Tensor          # audio rows entering the step
    x0a: torch.Tensor         # predicted clean audio rows
    eps: torch.Tensor         # the seed's video noise
    prompt: dict
    x_next: torch.Tensor = None
    xa_next: torch.Tensor = None
    extra: dict = field(default_factory=dict)


@dataclass
class Result:
    video: torch.Tensor       # final latents [C, F, H, W]
    audio: torch.Tensor       # final audio rows
    states: list              # per step: dict(step, sigma, x, x0) on CPU (fp16)
    eps: torch.Tensor
    eps_audio: torch.Tensor
    seconds: list


@torch.no_grad()
def sample(gen, prompt_at, cv, seed, steps=None, start=0, stop=None, x=None, xa=None, hook=None, keep=True,
           held=None):
    """Denoise steps [start, stop) of the generator's `steps` (x, xa: the states entering `start`; None at
    start 0 means the seed's noise). `prompt_at(step)` returns an encoded prompt (freedirector.prompts.load).
    held = (clean video latents, token cells [F, h, w] bool): the model sees those cells as they are. Every row has
    its own timestep, so theirs enter each step at HELD_T, as H3 holds the keyframes it was trained to continue from,
    while the others are at the step's noise. A hook alone holds cells on the source's noised states, of which 1-5% is
    signal at steps 1-3: what is drawn beside them then cannot join them. What the held cells become is the hook's."""
    import time
    device = gen.device
    tf = gen.transformer
    steps = steps or gen.steps
    video_sched, audio_sched = schedules(steps, device)
    sig, asig = video_sched.sigmas.tolist(), audio_sched.sigmas.tolist()
    eps, eps_audio = seed_noise(cv, seed, device)
    x = eps.clone() if x is None else x.to(device, torch.float32)
    xa = eps_audio.clone() if xa is None else xa.to(device, torch.float32)
    layouts = Layouts(cv, device)
    states, seconds = [], []
    if held is not None:
        clean, cells = held[0].to(device, torch.float32), held[1].to(device)
        still, still_rows = cells.flatten(), to_rows(HELD_T * clean + (1 - HELD_T) * eps)
        cells = cells.repeat_interleave(PATCH[1], 1).repeat_interleave(PATCH[2], 2)[None]
    for i in range(start, steps if stop is None else stop):
        started = time.perf_counter()
        prompt = prompt_at(i)
        lay = layouts.get(prompt["text_token_tags"])
        set_layout(tf, lay["seq"])
        CONTROL.layout = lay["seq"]
        CONTROL.step = i
        seq_len = lay["position_ids"].shape[0]
        row_t = torch.full((seq_len,), float(video_sched.timesteps[i]), dtype=torch.float32, device=device)
        row_t[lay["audio_indices"]] = float(audio_sched.timesteps[i])
        rows = to_rows(x)
        if held is not None:
            rows = torch.where(still[:, None], still_rows, rows)
            row_t[lay["video_indices"][still]] = HELD_T
        timestep, timestep_indices = torch.unique(row_t, sorted=True, return_inverse=True)
        v, va = tf(hidden_states=rows[None], audio_hidden_states=xa[None],
                   encoder_hidden_states=prompt["prompt_embeds"].to(device, torch.bfloat16)[None],
                   timestep=timestep, timestep_indices=timestep_indices,
                   token_tags=lay["token_tags"], position_ids=lay["position_ids"],
                   video_indices=lay["video_indices"], audio_indices=lay["audio_indices"],
                   text_indices=lay["text_indices"], return_dict=False)
        x0 = x + sig[i] * from_rows(v[0].float(), cv)
        ctx = StepContext(step=i, sigma=sig[i], sigma_next=sig[i + 1], x=x,
                          x0=x0 if held is None else torch.where(cells, clean, x0), xa=xa,
                          x0a=xa + asig[i] * va[0].float(), eps=eps, prompt=prompt)
        if hook is not None:
            hook(ctx)
        if keep:
            states.append(dict(step=i, sigma=sig[i], x=ctx.x.half().cpu(), x0=ctx.x0.half().cpu(),
                               xa=ctx.xa.cpu(), x0a=ctx.x0a.cpu()))
        r, ra = sig[i + 1] / sig[i], asig[i + 1] / asig[i]
        x = ctx.x_next if ctx.x_next is not None else r * ctx.x + (1 - r) * ctx.x0
        xa = ctx.xa_next if ctx.xa_next is not None else ra * ctx.xa + (1 - ra) * ctx.x0a
        torch.cuda.synchronize(device)
        seconds.append(time.perf_counter() - started)
    return Result(video=x, audio=xa, states=states, eps=eps, eps_audio=eps_audio, seconds=seconds)


def prediction(gen, prompt, cv, x, xa, step):
    """The model's clean prediction of the video from the states x, xa entering `step`, under `prompt`."""
    got = {}
    sample(gen, lambda i: prompt, cv, 0, start=step, stop=step + 1, x=x, xa=xa, keep=False,
           hook=lambda ctx: got.update(x0=ctx.x0))
    return got["x0"]


@dataclass
class Redraw:
    """The replacement's redraw a FlowEdit blends in (flowedit's `redraw`): `strength`, its share of each step in the
    region (0..1); `x`, its state entering the first step (the region painted its new colour on the take's own noise,
    as a replacement enters); `step(i, x, xa)`, its state entering step i + 1 from x: one model call under the target
    prompt with the replacement's steering, the region updated and every other cell held on the source."""
    strength: float
    x: torch.Tensor
    step: Callable


@torch.no_grad()
def flowedit(gen, source, target, cv, z, audio_at, start, region, seed, steps=None, redraw=None):
    """FlowEdit (Kulikov et al. 2024): a change of look that keeps the object's shape, with no inversion and no new
    noise in the object. From step `start` on, the edit's displacement d from the source's clean latents z follows the
    model's velocity under the `target` prompt less its velocity under the `source` prompt, both at the same noise:
    with a fresh draw e each step, the source's state zs = (1 - sigma) z + sigma e and the edit's zs + d, so
    d += (sigma - sigma') (v_target - v_source), i.e. d moves 1 - sigma'/sigma of the way to the difference of the two
    clean predictions (all of it at the last step). Only `region` (latent weights [F, H, W]) moves; elsewhere d stays
    0, the source's. `audio_at(step)` gives the audio rows entering a step. Returns the edited clean latents z + d.

    With `redraw` (Redraw), its strength w blends the two ways of a new look: FlowEdit changes the object's look and
    keeps the object, the redraw changes the object itself. The region's state x goes to w times the redraw's next
    state plus 1 - w times FlowEdit's, the Euler step r x + (1 - r)(z + d) to its edited latents (r = sigma'/sigma;
    the source's state where region is 0, as the redraw holds it). Inside the region both are Euler steps from the same
    x, so x steps toward w x0 + (1 - w)(z + d), x0 the redraw's clean prediction; outside it the source stays. w = 0 is
    FlowEdit as it is (the redraw never called) and w = 1 the redraw as it is (no FlowEdit draw or call); with w above
    0 the result is the last state, the clean latents at sigma 0. Model calls a step: 2 at w = 0, 1 at w = 1, 3
    between."""
    steps = steps or gen.steps
    sig = schedules(steps, gen.device)[0].sigmas.tolist()
    g = torch.Generator(z.device).manual_seed(seed)
    w = region.to(z.device, torch.float32)[None]
    share = redraw.strength if redraw else 0.0
    d, x = torch.zeros_like(z), redraw.x if redraw else None
    for i in range(start, steps):
        xa = audio_at(i).to(z.device, torch.float32)
        r = sig[i + 1] / sig[i]
        if share < 1:
            zs = noised(z, torch.randn(z.shape, generator=g, device=z.device, dtype=z.dtype), sig[i])
            pull = prediction(gen, target, cv, zs + d, xa, i) - prediction(gen, source, cv, zs, xa, i)
            d = d + w * (1 - r) * (pull - d)
        if share > 0:
            nxt = redraw.step(i, x, xa)
            x = nxt if share == 1 else share * nxt + (1 - share) * torch.where(w > 0, r * x + (1 - r) * (z + d), nxt)
    return z + d if share == 0 else x


def signal(x, eps, sigma):
    """m in x = (1 - sigma) * m + sigma * eps. At sigma = 1 (the state entering step 0) x is its seed noise
    and holds no signal: refused, where the division would give inf and NaN."""
    if sigma >= 1:
        raise ValueError(f"no signal at sigma {sigma}: the state entering step 0 is pure noise")
    return (x - sigma * eps) / (1.0 - sigma)


def noised(m, eps, sigma):
    return (1.0 - sigma) * m + sigma * eps


def __getattr__(name):
    """Load VDN-specific constants only when needed by the runtime."""
    if name in {"AUDIO_CHANNELS", "VIDEO_TAG", "AUDIO_TAG"}:
        from diffusers.modular_pipelines.minimax_h3 import modular_pipeline
        return getattr(modular_pipeline, "MINIMAX_H3_" + name)
    raise AttributeError(name)
