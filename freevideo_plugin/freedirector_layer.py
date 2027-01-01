"""From a FreeVideo clip to the project's edits and back.

FreeVideo gives a clip as `signal` (the picture) and `noise` (the seed's), numpy [time, height, width, channel], and draws
again what `video.generate` is told may change. The project edits a state x = (1 - sigma) m + sigma eps, [channel, time,
height, width], at a step of its 8. This file turns one into the other, asks the project's recipe what to do
(freedirector_original.py), and hands over what came of it. It decides nothing about an edit itself."""

import math
import os
import tempfile

import freedirector_original as original

BASE, WORDS, TWICE, EACH = 'base', 'words', 'was', 'each'

PULL = 2.0  # how firmly a phrase is drawn into the place: REMOVE_PULL and FRESH of harness/composition/chains.py


class Cannot(ValueError):
    """An edit that this selection or these words do not allow. `at`: the input it is about."""

    def __init__(self, code, at=None, **details):
        super().__init__(code)
        self.code, self.at, self.details = code, at, details


def level(step):
    """The noise level entering a step of the project's 8 (its scheduler with its shift): what FreeVideo calls start."""
    sampler = original.load().sampler
    s = 1 - step / sampler.VDN_STEPS
    return sampler.VIDEO_SHIFT * s / (1 + (sampler.VIDEO_SHIFT - 1) * s)


class Canvas:
    """The project's view of a clip's size."""

    def __init__(self, clip):
        frames, height, width = clip.signal.shape[:3]
        if height % 2 or width % 2:
            raise Cannot('odd_size', 'clip')
        # The model may draw in another size than the video has, and longer than a short one is: here it is what is drawn.
        self.shown, self.frames = clip.grid.frames, (frames - 2) // 5 * 17 + 5
        self.height, self.width = height * 16, width * 16
        self.latent_frames, self.latent_hw, self.grid = frames, (height, width), (frames, height // 2, width // 2)


def drawn(pictures, canvas):
    """One row for every frame that is drawn: the last one stays where the video is shorter."""
    import numpy as np

    more = canvas.frames - len(pictures)
    return pictures[: canvas.frames] if more <= 0 else np.concatenate([pictures, np.repeat(pictures[-1:], more, 0)])


def pictures(path, count, first=0, form='rgb24'):
    """`count` frames of a video at 24 a second from frame `first` on, as FreeVideo counts them."""
    import av
    import numpy as np

    want, out, kept = [(first + i + 0.01) / 24 for i in range(count)], [], None
    with av.open(str(path)) as file:
        stream = file.streams.video[0]
        begin, seen, gap = None, 0.0, 0.0
        for frame in file.decode(stream):
            now = float((frame.pts or 0) * stream.time_base)
            begin = now if begin is None else begin
            while len(out) < count and kept is not None and want[len(out)] < now - begin:
                out.append(kept.to_ndarray(format=form))
            if len(out) == count:
                break
            gap = now - seen if kept is not None else 0.0
            kept, seen = frame, now
    if kept is None or len(out) < count and want[-1] > seen - begin + gap + 0.05:
        raise Cannot('other_length', 'where', frames=len(out), clip=count)
    last = kept.to_ndarray(format=form)
    return np.stack(out + [last] * (count - len(out)))


def selection(path, canvas, first=0):
    """A mask video (white: selected) or an array as bool [frame, height, width], one for every frame of the clip."""
    import numpy as np

    mask = pictures(path, canvas.shown, first, 'gray') if isinstance(path, (str, os.PathLike)) else np.asarray(path)
    mask = mask if mask.dtype == bool else mask > 127
    mask = np.broadcast_to(mask, (canvas.shown,) + mask.shape) if mask.ndim == 2 else mask
    if mask.shape[0] != canvas.shown:
        raise Cannot('other_length', 'where', selected=int(mask.shape[0]), clip=canvas.shown)
    if mask.shape[1:] != (canvas.height, canvas.width):
        rows, columns = (
            (np.arange(n) * 2 + 1) * m // (2 * n)
            for n, m in ((canvas.height, mask.shape[1]), (canvas.width, mask.shape[2]))
        )
        mask = mask[:, rows][:, :, columns]
    mask = drawn(mask, canvas)
    if not mask.any():
        raise Cannot('nothing_selected', 'where')
    return mask


def aside(clip, mask, toward, first=0):
    """How far (dx, dy in pixels of what is shown) a thing goes that shall only stand further to one side; None without room for it."""
    import understand

    way = understand.aside(selection(mask, Canvas(clip), first), toward)
    return way and (way[0] * clip.grid.width, way[1] * clip.grid.height)


def emptied(prompt, clip, mask, behind, first=0):
    """(the prompt that says what the emptied place shows, the phrase for it), as the project words both."""
    words, canvas = original.load().rewording, Canvas(clip)
    across = selection(mask, canvas, first).any((0, 1)).nonzero()[0] / canvas.width
    place = words.empty_place(behind, [], []) or behind
    return words.placed(prompt, (across[0], 0, across[-1], 1), place), place


class Edit:
    """One edit of one clip. `kind` is the project's own name of it (its recipes, freedirector/harness/rendering/kinds.py)."""

    def __init__(self, clip, mask, kind, *, attempt=1, knobs=None, film=None, first=0, dy=0.0, **entry):
        import torch

        self.p, self.clip, self.kind, self.film, self.first = original.load(), clip, kind, film, first
        self.canvas = Canvas(clip)
        self.mask = selection(mask, self.canvas, first)
        seconds = self.canvas.frames / 24
        self.entry = dict(name='edit', kind=kind, time=[0.0, seconds], query='object', **entry)
        kinds = self.p.kinds
        if kind in kinds.KINDS:
            if 'at' in kinds.KINDS[kind].needs:
                self.entry['at'] = [
                    0.5,
                    0.5,
                    0.0,
                ]  # the object is selected already; the recipe only wants a point named
            self.edit, about = kinds.expand(dict(self.entry, attempt=attempt, knobs=dict(knobs or {})))
            self.settings = about['settings']
        elif kind in ('remove_by_layers', 'restyle_by_repair'):
            self.edit, self.settings = self._outside(kind), {}
        else:
            self.edit, self.settings = dict(mask=dict(kinds.look_region(self.entry), feather=1), start=1), {}
        if dy:  # its recipe names a sideways move only; its state op and its masks take both
            self.edit = self._down(self.edit, self.entry['dx'], dy)
        self.start = level(self.edit['start'])
        to = lambda a: torch.from_numpy(a.copy()).permute(3, 0, 1, 2).float()
        self.source = dict(video=to(clip.signal), eps=to(clip.noise))
        self.worker = self.p.Worker(preview=self)
        self.folder = tempfile.TemporaryDirectory(prefix='edit-')
        self.edit = self._found(self.edit)

    def close(self):
        self.folder.cleanup()

    def _outside(self, kind):
        """The project's two recipes for a clip it did not generate (freedirector/harness/composition/chains.py): the object's own
        cells, grown a cell, are drawn again. remove_by_layers, as it draws what no frame shows: from step 1, over a background
        put there first, the phrase for the empty place drawn in. restyle_by_repair: from noise, the phrase for the new object
        drawn in."""
        own = {k: v for k, v in self.entry.items() if k not in ('pull', 'phrase')} | dict(
            kind='remove', at=[0.5, 0.5, 0.0]
        )
        edit = self.p.kinds.expand(own)[0]
        removes = kind == 'remove_by_layers'
        phrases = self.entry.get('pull', []) if removes else [self.entry['phrase']]
        cells = {k: v for k, v in edit['mask'].items() if k != 'feather'}
        pull = [dict(phrase=p, region=cells, inside=PULL, outside=0.0) for p in phrases]
        return dict(edit, region_bias=pull) if removes else dict(mask=edit['mask'], start=0, region_bias=pull)

    def _down(self, value, dx, dy):
        if isinstance(value, dict):
            value = {k: self._down(v, dx, dy) for k, v in value.items()}
            if value.get('shift') == [0, dx]:
                value['shift'] = [dy, dx]
            if value.get('type') in ('move', 'duplicate'):
                value['dy'] = dy
            return value
        return [self._down(v, dx, dy) for v in value] if isinstance(value, list) else value

    def _found(self, value):
        """The recipe asks for the object by a detector: the selection answers, pooled to cells by the project's own rule."""
        if isinstance(value, list):
            return [self._found(v) for v in value]
        if not isinstance(value, dict):
            return value
        value = {k: self._found(v) for k, v in value.items() if k != 'detector'} | (
            {'latent_file': self._cells(value['detector'])} if 'detector' in value else {}
        )
        return value

    def _cells(self, leaf):
        import numpy as np

        regions, options = self.p.regions, {k: v for k, v in leaf.items() if k != 'query'}
        path = os.path.join(self.folder.name, 'cells-%d.npy' % len(os.listdir(self.folder.name)))
        before = regions.tracked
        regions.tracked = lambda per, frames, a, at=None: (
            self.mask[self._lo : self._lo + len(frames)],
            np.zeros(frames.shape[:3], bool),
        )
        self._lo = regions.frame_span(options.get('within'), self.canvas.frames)[0]
        self.p.sampler.canvas = lambda *size: self.canvas
        try:
            blank = np.broadcast_to(np.uint8(0), self.mask.shape + (3,))
            found, _ = regions.region_masks(None, blank, leaf['query'], **options)
        finally:
            regions.tracked = before
        if not found.any():
            raise Cannot('too_small', 'where')
        np.save(path, found.numpy())
        return path

    def frames(self, latent):
        """The clip's own frames at four pixels a cell, one for each of its time steps (the project uses a small decoder)."""
        import torch
        import torch.nn.functional as F

        if self.film is None:
            raise Cannot('needs_the_film')
        h, w = self.canvas.latent_hw
        film = drawn(
            pictures(self.film, self.canvas.shown, self.first)
            if isinstance(self.film, (str, os.PathLike))
            else self.film,
            self.canvas,
        )
        out = []
        for own in self.p.viz.latent_frames(self.canvas.frames, self.canvas.latent_frames):
            picture = torch.from_numpy(film[own[len(own) // 2]].copy()).permute(2, 0, 1).float()[None]
            out.append(F.interpolate(picture, size=(4 * h, 4 * w), mode='area')[0].permute(1, 2, 0))
        return torch.stack(out).round().to(torch.uint8)

    # ---- what the project's edit gives --------------------------------------------------------------------------------

    def prepare(self):
        """The project's edit of the state, written into the clip; returns what `video.generate` needs."""
        import torch

        sampler, worker = self.p.sampler, self.worker
        z, eps = self.source['video'], self.source['eps']
        weights = worker.edit_region(self.edit['mask'], 'clip', self.source, self.canvas).float()
        if not (weights > 0).any():
            raise Cannot('nothing_selected', 'where')
        redraw, notes = weights, []
        if self.edit.get('state_ops'):
            x, new, fills = worker.state_ops(
                dict(state_ops=self.edit['state_ops'], source='clip', mask=self.edit['mask']),
                self.source,
                self.canvas,
                sampler.noised(z, eps, self.start),
                self.start,
            )
            signal, notes = sampler.signal(x, new, self.start), fills['notes']
            if fills['plate'] is not None:  # the take's own background, held at every step: may change, is not drawn
                plate, _, held, _ = fills['plate']
                signal = torch.where(held[None], plate, signal)
                redraw = torch.where(held, torch.zeros_like(weights), weights)
            inside = (weights > 0)[None]
            back = lambda a: a.permute(1, 2, 3, 0).numpy()
            self.clip.signal[...] = back(torch.where(inside, signal, z))
            self.clip.noise[...] = back(torch.where(inside, new, eps))
        given = dict(area=(weights > 0).numpy(), start=self.start)
        if not torch.equal(redraw, (weights > 0).float()):
            given['redraw'] = redraw.numpy()
        self.notes = notes
        self.weights = weights
        return given

    def words(self):
        """The recipe's steering, by words: a bias b on an attention score is a weight of e^b."""
        said = []
        for bias in self.worker.steering(dict(source='clip', edits=[self.edit]), self.source, self.canvas, None):
            cells = bias.query_bias.reshape(self.canvas.grid)
            for value in cells.unique().tolist():
                if value:
                    area = (cells == value).repeat_interleave(2, 1).repeat_interleave(2, 2)
                    said.append(dict(text=bias.rows[0], strength=math.exp(value), area=area.numpy()))
        return said

    def lock(self):
        """The recipe's lock of the coarse colours, as a function FreeVideo calls after each step; None without one."""
        import torch

        lock = self.edit.get('lock')
        if not lock:
            return None
        held = self.p.edits.CoarseLock(lambda: self.weights, 0, lock.get('blur', 2))
        first, seen = level(lock['from'] + 1), [0]

        def each(step):
            if step.left > first + 1e-3:
                return
            picture = torch.from_numpy(step.picture.copy()).permute(3, 0, 1, 2).float()
            step.picture[...] = held(seen[0], picture).permute(1, 2, 3, 0).numpy()
            seen[0] += 1

        return each

    def run(self, video, prompt, was=None, can=()):
        """Draws the edit with FreeVideo; returns what it made. `can`: which of words, was, each this computer has."""
        given = self.prepare()
        for word in (w['phrase'] for w in self.edit.get('region_bias', [])):
            if word not in prompt:
                raise Cannot('word_not_in_prompt', 'phrase', word=word)
        if self.edit.get('region_bias'):
            if WORDS not in can:
                raise Cannot('needs_words')
            given['words'] = self.words()
        if was is not None:
            given['was'] = was
            given.pop('redraw', None)
        elif each := self.lock():
            given['each'] = each
        return video.generate(self.clip, prompt=prompt, **given)
