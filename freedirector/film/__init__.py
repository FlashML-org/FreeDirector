# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Native-speed film editing on an imported clip. This module plans the import on the worker's video and latent
grids and checks prompt phrases. The other modules prepare guides and masks on the CPU (guides), plan checked
actions (actions), local patches and hand-offs (patch), disjoint registered regions (regions) and clean plates
(plate), fit features to a take's signal (features), review a pass against its parent (review, motion, criteria),
keep continuity evidence (continuity), deliver with the source's verified sound (soundtrack) and hold static
animation on request (animation). The harness's film tools (freedirector/harness/rendering/film.py, cinema.py, placements.py and
freedirector/harness/verification/containment.py) call into this package."""
import math
from fractions import Fraction


def anchor_frames(first, end, anchors):
    from freedirector.harness.registry import ToolError
    times = [first, *(p["frame"] for p in anchors)]
    if any(a >= b for a, b in zip(times, times[1:])) or times[-1] != end-1:
        raise ToolError(f"box already sets frame {first}. Give increasing anchor frames after {first} "
                        f"ending at frame {end-1} (end={end} is exclusive). Received {times[1:]}.")
    return times


def windows(total, first_edit, start, end, cuts, fresh, width, height, radius, lengths, max_tokens):
    """Candidate windows on the 24 Hz presentation grid. End is exclusive. Rank by excess lead-in,
    missed fresh chunks, cut distance to group starts and deviation from the requested endpoints."""
    from freedirector.codecs import viz
    from freedirector.codecs.clip import FPS

    if width % 32 or height % 32:
        raise ValueError("width and height must be multiples of 32")
    if end <= start or not set(fresh) <= set(cuts):
        raise ValueError("end must follow start and cuts must include every fresh cut")
    base = round((end - start - 5) / 17)
    # H3 needs at least one complete VAE chunk. A five-frame tail alone yields no decoded chunks.
    for n in range(max(1, base - lengths), min((total - 5) // 17, base + lengths) + 1):
        frames, latent = 17 * n + 5, 5 * n + 2
        tokens = latent * (width // 32) * (height // 32)
        if max_tokens is not None and tokens > max_tokens:
            continue
        starts = [g[0] for g in viz.latent_frames(frames, latent)]
        for i in range(max(0, start - radius), min(total - frames, start + radius) + 1):
            if not i <= first_edit < i + frames or not all(i < c < i + frames for c in cuts):
                continue
            alignment = []
            for cut in cuts:
                x = cut - i
                group = min(range(latent), key=lambda j: abs(starts[j] - x))
                alignment.append(dict(cut=cut, frame=x, nearest_group=group, delta=starts[group] - x,
                                      fresh=x % 17 == 0))
            rank = [max(first_edit - i - 2 * FPS, 0), sum((c - i) % 17 != 0 for c in fresh),
                    sum(abs(a["delta"]) for a in alignment), abs(start - i) + abs(end - i - frames), first_edit - i]
            yield dict(first=i, end=i + frames, frames=frames, latent_frames=latent, tokens=tokens,
                       lead_s=(first_edit - i) / FPS, cuts=alignment, rank=rank)


def plan(path, *, cover=False, **options):
    """Return ranked windows and the winning window's exact import arguments and native frame map."""
    import av
    import numpy as np
    from freedirector.codecs import clip, viz

    with av.open(path) as c:
        stream = c.streams.video[0]
        tb = stream.time_base
        # Demux in decode order, then order by presentation time (including reordered B frames).
        pts = [p.pts for p in c.demux(stream) if p.size and not p.is_discard]
    if not pts or None in pts or len(set(pts)) != len(pts):
        raise ValueError("planning needs a distinct presentation timestamp per displayed video packet")
    pts.sort()
    times = np.asarray(pts) * float(tb)
    total = 1 + math.floor((times[-1] - times[0] + 1e-6) * clip.FPS)
    choices = windows(total, **options)
    if cover:
        # Padding belongs to the working take. A good cut alignment must never trim the delivery.
        choices = (w for w in choices if w["first"] <= options["start"] and w["end"] >= options["end"])
    ranked = sorted(choices, key=lambda w: w["rank"])
    if cover and not ranked and 0 <= options["start"] < options["end"] <= total:
        # Prefer real contextual frames. A whole clip may end inside its last H3 chunk.
        ranked = sorted((w for w in windows(total + clip.CHUNK - 1, **options)
                         if w["first"] <= options["start"] and w["end"] >= options["end"]),
                        key=lambda w: (w["end"] - total, w["rank"]))
    if not ranked:
        raise ValueError("no legal span within the clip, cut and token constraints (H3 needs at least 22 frames)")
    win = ranked[0]
    start_s = float(times[0]) + win["first"] / clip.FPS
    if start_s < 0:
        raise ValueError("choose a later window with non-negative import time")
    selected = clip.pick(times, start_s, win["frames"], canvas=cover).tolist()
    if win["end"] > total:
        win["tail_frames"] = win["end"] - total
    groups = viz.latent_frames(win["frames"], win["latent_frames"])
    args = dict(path=path, frames=win["frames"], start_s=start_s, width=options["width"], height=options["height"])
    manifest = dict(time_base=str(tb), first_pts=pts[0], native_index=selected, pts=[pts[i] for i in selected],
                    groups=groups, import_args=args, window=win)
    return ranked, manifest


def preview(manifest, output):
    """The import's actual cover crop at setup, first change and end."""
    import av
    from PIL import Image
    from freedirector.codecs import clip

    args, win = manifest["import_args"], manifest["window"]
    width, height = args["width"], args["height"]
    frames = [0, round(win["lead_s"] * clip.FPS), win["frames"] - 1]
    sheet = Image.new("RGB", (3 * width, height))
    with av.open(args["path"]) as c:
        stream = c.streams.video[0]
        for j, index in enumerate(frames):
            target = manifest["pts"][index]
            # Seek to a preceding keyframe, even when the planned clip starts hours into a film.
            c.seek(target, stream=stream)
            frame = next((f for f in c.decode(stream) if f.pts is not None and f.pts >= target), None)
            if frame is None or frame.pts != target:
                raise ValueError(f"no preview frame at planned video PTS {target}")
            px = clip.fit(frame.to_ndarray(format="rgb24")[None], width, height)[0]
            sheet.paste(Image.fromarray(px.numpy()), (width * j, 0))
    sheet.save(output)


def _decoded(path, canvas, fps=None):
    """Iterate a complete job decode in presentation order. Never compare only a prefix."""
    import av
    from freedirector.codecs.clip import FPS

    rate = fps if fps is not None else FPS
    width, height, frames = canvas
    count = 0
    with av.open(path) as c:
        stream = c.streams.video[0]
        for i, frame in enumerate(c.decode(stream)):
            if i >= frames:
                raise ValueError(f"{path}: decoded frame counts differ from the canvas (more than {frames})")
            if frame.pts is None or frame.pts * frame.time_base * rate != i:
                raise ValueError(f"{path}: unaligned presentation time at frame {i}")
            if (frame.width, frame.height) != (width, height):
                raise ValueError(f"{path}: decoded sizes differ from the canvas at frame {i}")
            count += 1
            yield frame
        if count != frames:
            raise ValueError(f"{path}: decoded frame counts differ from the canvas ({count} vs {frames})")
        # The last start alone cannot establish the end. MP4 edit lists can round to milliseconds.
        if stream.start_time is None or stream.duration is None:
            raise ValueError(f"{path}: missing video presentation end")
        end = (stream.start_time + stream.duration) * stream.time_base
        if abs(end - Fraction(frames, rate)) > Fraction(1, 1000):
            raise ValueError(f"{path}: video presentation end {end}s differs from {frames}/{rate}s")


def read_decode(path, canvas):
    """Read a checked film decode for compare."""
    import numpy as np
    return np.stack([f.to_ndarray(format="rgb24") for f in _decoded(path, canvas)])


def cut_changes(recon, edited, tokens, canvas, cuts, radius, threshold):
    """Decoded changes versus the import reconstruction. Use compare's 32 px footprint even on inactive
    frames. Report the largest luma jump near each expected cut and keep the worst leaks anywhere."""
    import numpy as np
    from freedirector.codecs import viz

    width, height, frames = canvas
    if tokens.shape[1:] != (height // 32, width // 32):
        raise ValueError("token grid does not match the canvas")
    if not cuts or any(not 0 < c < frames for c in cuts):
        raise ValueError("give cuts at the first frame of each new shot, strictly inside the video")
    rows, prev = [], None
    for i, (x, y) in enumerate(zip(_decoded(recon, canvas), _decoded(edited, canvas), strict=True)):
        t = viz.latent_index(i, frames, len(tokens))
        mask = tokens[t].repeat(32, 0).repeat(32, 1)
        delta = np.abs(x.to_ndarray(format="rgb24").astype(np.int16) - y.to_ndarray(format="rgb24"))
        changed = delta.sum(2) > 3 * threshold
        luma = [f.to_ndarray(format="gray").astype(np.int16) for f in (x, y)]
        jumps = [round(float(np.abs(u - v).mean()), 4) for u, v in zip(luma, prev)] if prev else [0, 0]
        prev = luma
        rows.append(dict(frame=i, latent=t, region=int(mask.sum()), inside=int((changed & mask).sum()),
                         outside=int((changed & ~mask).sum()), recon_jump=jumps[0], edited_jump=jumps[1]))
    windows = []
    for cut in cuts:
        window = rows[max(0, cut - radius):cut + radius + 1]
        peaks = [max(window, key=lambda r: r[key])["frame"] for key in ("recon_jump", "edited_jump")]
        windows.append(dict(cut=cut, recon_peak=peaks[0], edited_peak=peaks[1], frames=window))
    leaks = [r for r in rows if r["outside"]]
    return dict(threshold=threshold, cuts=windows, frames=frames, outside=sum(r["outside"] for r in leaks),
                inactive_outside=sum(r["outside"] for r in leaks if not r["region"]),
                worst=sorted(leaks, key=lambda r: -r["outside"])[:5])


def unique_phrase(prompt, phrase):
    """Use the same case-insensitive, potentially overlapping matches as prompts.token_rows."""
    text, needle = prompt.lower(), phrase.lower()
    pos = text.find(needle)
    return bool(needle.strip()) and pos >= 0 and text.find(needle, pos+1) < 0


def phrase_problem(prompt, phrase, part):
    """Point to the text the editor can copy. Never substitute a fuzzy match for a steering instruction."""
    import difflib

    text = prompt.lower()
    needle = phrase.lower()
    pos = text.find(needle)
    issue = "absent" if pos < 0 else "repeated" if needle.strip() else "blank"
    tip = f"{part} phrase is {issue}. Use a unique substring of the target or omit the phrase."
    if pos < 0:
        match = difflib.SequenceMatcher(a=text, b=needle[:256], autojunk=False).find_longest_match()
        if match.size < 4:
            return tip
        pos = match.a
    excerpt = prompt[max(0, pos-32):pos+80].strip()
    return f"{tip} Check this target excerpt: {excerpt!r}"


def _unique_phrases(prompt, phrases):
    for phrase in phrases:
        if not unique_phrase(prompt, phrase):
            raise ValueError(f"biased phrase {phrase!r} must occur exactly once")


def paired_prompts(shots, replacements, overall_soundscape, non_diegetic_music, phrases=(), source_phrases=()):
    """Describe each shot once. Render the same timeline and sound with only named clauses replaced."""
    if not shots or not overall_soundscape.strip() or not non_diegetic_music.strip():
        raise ValueError("give shots, soundscape and music (say None for silence)")
    if not all(isinstance(v, str) and v.strip() for v in replacements.values()):
        raise ValueError("each replacement must be nonempty text")
    seen, previous = set(), -1
    source, target = [], []
    for i, shot in enumerate(shots, 1):
        ms = round(shot["start_s"] * 1000)
        if ms <= previous or (i == 1 and ms != 0):
            raise ValueError("shot times must start at zero and increase at millisecond resolution")
        previous = ms
        label = f"[Shot {i}] At {ms // 60000:02d}:{ms // 1000 % 60:02d}.{ms % 1000:03d}, "
        before, after = [], []
        for clause in shot["clauses"]:
            name, text = clause["name"], clause["text"]
            if name in seen or not name.strip() or not text.strip():
                raise ValueError(f"expected a unique clause name and nonempty text for {name!r}")
            seen.add(name)
            before.append(text)
            after.append(replacements.get(name, text))
        if not before:
            raise ValueError(f"shot {i} has no clauses")
        source.append(label + " ".join(before))
        target.append(label + " ".join(after))
    unknown = replacements.keys() - seen
    if unknown:
        raise ValueError(f"unknown clause names: {sorted(unknown)}")

    def render(parts):
        return ("integrated_multimodal_description: " + "\n\n".join(parts)
                + f"\n\noverall_soundscape: {overall_soundscape}\nnon_diegetic_music: {non_diegetic_music}")

    original, edited = render(source), render(target)
    _unique_phrases(original, source_phrases)
    _unique_phrases(edited, phrases)
    return dict(source=original, target=edited)
