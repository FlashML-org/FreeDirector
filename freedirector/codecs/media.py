# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Encode frames and decode latents (as VDN's decode_and_save does), write mp4s and contact sheets."""
import os

import numpy as np
import torch
from PIL import Image, ImageDraw

from freedirector.inference.model import to_decoders

FPS = 24
PIXEL_MEAN, PIXEL_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


@torch.no_grad()
def encode_video(gen, frames):
    """uint8 frames [T, H, W, 3] (T = 17n + 5) -> normalised video latents [C, 5n + 2, H/16, W/16],
    with the released keyframe recipe (sampled posterior, fp16 rounding)."""
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
    to_decoders(gen)
    px = frames.to(gen.vae_device).permute(3, 0, 1, 2)[None]
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        z = encode_vae_condition(gen.vae, px, PIXEL_MEAN, PIXEL_STD)
    return z[0]


@torch.no_grad()
def decode_video(gen, latents):
    """[C, F, H, W] latents -> uint8 frames [T, H, W, 3] (CPU)."""
    to_decoders(gen)
    vae, device = gen.vae, gen.vae_device
    z = latents.to(device, torch.float32)[None]
    mean = torch.tensor(vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=device).view(1, -1, 1, 1, 1)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        video = vae.decode(z * std + mean, return_dict=False)[0]
    pm = torch.tensor(PIXEL_MEAN, device=device).view(1, -1, 1, 1, 1)
    ps = torch.tensor(PIXEL_STD, device=device).view(1, -1, 1, 1, 1)
    video = (video.float() * ps + pm).clamp(0, 1)
    return (video[0].permute(1, 2, 3, 0) * 255).round().to(torch.uint8).cpu()


@torch.no_grad()
def decode_audio(gen, audio_rows, num_audio_latents):
    to_decoders(gen)
    avae, device = gen.audio_vae, gen.vae_device
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MINIMAX_H3_AUDIO_CHANNELS as AUDIO_CHANNELS
    latents = audio_rows.to(device).reshape(AUDIO_CHANNELS, num_audio_latents, 32).permute(0, 2, 1)
    mean = torch.tensor(avae.config.latents_mean, device=device).view(1, -1, 1)
    std = torch.tensor(avae.config.latents_std, device=device).view(1, -1, 1)
    audio = avae.decode(latents * std + mean, return_dict=False)[0]
    return audio.float().permute(1, 0, 2)[0].cpu(), avae.config.sampling_rate


def save_mp4(frames, path, audio=None, sample_rate=None, *, snapshot_limit=0):
    from diffusers.utils.export_utils import encode_video
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    stem, ext = os.path.splitext(path)
    partial = f"{stem}.partial{ext}"
    if audio is not None:
        encode_video(frames, fps=FPS, output_path=partial, audio=audio, audio_sample_rate=sample_rate)
    else:
        encode_video(frames, fps=FPS, output_path=partial)
    # Capture our own encoder output before publishing. Never read back another
    # job's mutable files or share inodes between jobs.
    snapshot = None
    if snapshot_limit and 0 < os.path.getsize(partial) <= snapshot_limit:
        with open(partial, "rb") as stream:
            snapshot = stream.read(snapshot_limit + 1)
    os.replace(partial, path)
    return snapshot


def mux_audio(video_path, audio_from, path):
    """video_path's video with audio_from's soundtrack, both streams copied as they are (no re-encoding)."""
    import av
    stem, ext = os.path.splitext(path)
    partial = f"{stem}.partial{ext}"
    with av.open(video_path) as v, av.open(audio_from) as a, av.open(partial, "w") as out:
        sources = [(v, v.streams.video[0])] + [(a, s) for s in a.streams.audio[:1]]
        streams = [out.add_stream_from_template(s) for _, s in sources]
        for (container, src), dst in zip(sources, streams):
            for packet in container.demux(src):
                if packet.dts is not None:
                    packet.stream = dst
                    out.mux(packet)
    os.replace(partial, path)


def contact_sheet(frames, path, count=6, width=320, title=None):
    """`count` evenly spaced frames in one row (plus an optional title strip)."""
    total = frames.shape[0]
    picks = np.linspace(0, total - 1, count).round().astype(int)
    tiles = []
    for i in picks:
        im = Image.fromarray(frames[i].numpy())
        h = round(im.height * width / im.width)
        tiles.append(im.resize((width, h), Image.BICUBIC))
    h = tiles[0].height
    strip = 22 if title else 0
    sheet = Image.new("RGB", (width * count, h + strip), "white")
    for j, tile in enumerate(tiles):
        sheet.paste(tile, (j * width, strip))
        ImageDraw.Draw(sheet).text((j * width + 4, strip + 4), f"{picks[j] / FPS:.1f}s", fill=(255, 255, 0))
    if title:
        ImageDraw.Draw(sheet).text((4, 4), title[:200], fill=(0, 0, 0))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    sheet.save(path)
    return path


def grid_sheet(rows, path, labels=None):
    """Stack contact sheets (PIL images or paths) vertically with labels."""
    images = [Image.open(r) if isinstance(r, str) else r for r in rows]
    width = max(im.width for im in images)
    strip = 18
    out = Image.new("RGB", (width, sum(im.height + strip for im in images)), "white")
    y = 0
    for k, im in enumerate(images):
        if labels:
            ImageDraw.Draw(out).text((4, y + 3), labels[k][:180], fill=(0, 0, 0))
        out.paste(im, (0, y + strip))
        y += im.height + strip
    out.save(path)
    return path


def heat_overlay(frames, heat, path, count=6, width=320, title=None):
    """Overlay a token-grid map heat [F, h, w] (latent time) on decoded frames."""
    total = frames.shape[0]
    f_lat = heat.shape[0]
    picks = np.linspace(0, total - 1, count).round().astype(int)
    tiles = []
    hmax = float(heat.max()) or 1.0
    for i in picks:
        im = Image.fromarray(frames[i].numpy())
        h = round(im.height * width / im.width)
        im = im.resize((width, h), Image.BICUBIC)
        lat = min(f_lat - 1, int(round(i / max(total - 1, 1) * (f_lat - 1))))
        m = (heat[lat] / hmax).clamp(0, 1).numpy()
        mask = Image.fromarray((m * 255).astype(np.uint8)).resize((width, h), Image.BILINEAR)
        red = Image.new("RGB", (width, h), (255, 0, 0))
        tiles.append(Image.composite(red, im, mask.point(lambda p: int(p * 0.6))))
    sheet = Image.new("RGB", (width * count, tiles[0].height + (22 if title else 0)), "white")
    for j, tile in enumerate(tiles):
        sheet.paste(tile, (j * width, 22 if title else 0))
    if title:
        ImageDraw.Draw(sheet).text((4, 4), title[:200], fill=(0, 0, 0))
    sheet.save(path)
    return path
