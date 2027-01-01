"""FreeVideo's side, without a graphics card: the frozen names of its interface, a made-up clip, and no drawing."""

import types

import numpy as np


class Clip:
    def __init__(self, frames=39, height=544, width=960, seed=1, still=True, shown=None):
        steps = (frames - 5) // 17 * 5 + 2
        rng = np.random.default_rng(seed)
        shape = (steps, height // 16, width // 16, 24)
        scene = rng.normal(size=(1,) + shape[1:]).astype(np.float32)
        self.seed = seed
        self.signal = np.repeat(scene, steps, 0) + (0 if still else rng.normal(size=shape).astype(np.float32))
        self.signal += 0.01 * rng.normal(size=shape).astype(np.float32)
        self.noise = np.random.default_rng(seed + 100).normal(size=shape).astype(np.float32)
        self.grid = types.SimpleNamespace(
            frames=(shown or (frames,))[0],
            height=(shown or (0, height))[1],
            width=(shown or (0, 0, width))[2],
            cell=16,
            block=32,
            channels=24,
        )

    def fresh_noise(self, number):
        return np.random.default_rng([self.seed, number]).normal(size=self.signal.shape).astype(np.float32)

    def cells(self, masks, grow=24, feather=16):
        steps, rows, columns = self.signal.shape[:3]
        out = np.zeros((steps, rows, columns), bool)
        assert len(masks) == self.grid.frames
        for frame, mask in enumerate(masks):
            ys, xs = np.nonzero(mask)
            small = np.zeros((rows // 2, columns // 2), bool)
            small[ys * rows // mask.shape[0] // 2, xs * columns // mask.shape[1] // 2] = True
            out[frame * steps // len(masks)] |= small.repeat(2, 0).repeat(2, 1)
        return out


class Step:
    def __init__(self, left, picture, noise, area):
        self.left, self.picture, self.noise, self.area = left, picture, noise, area


class Made:
    def __init__(self, clip, asked):
        self.signal, self.asked = clip.signal.copy(), asked

    def save(self, name):
        return name + '.mp4'


class Video:
    def __init__(self, clip=None, steps=8):
        self.clip, self.steps, self.made, self.opened, self.drawn = clip, steps, None, [], []

    def open(self, path=None, first=0, count=None, seed=1, frames=None):
        if frames is None:
            self.seed = seed
            return self.clip
        assert frames.dtype == np.uint8 and frames.ndim == 4 and len(frames) == self.clip.grid.frames
        self.opened.append(frames)
        return types.SimpleNamespace(signal=self.clip.signal.copy())

    def generate(self, clip, area, prompt, start=1.0, redraw=None, words=None, was=None, each=None):
        assert area.shape == clip.signal.shape[:3] and area.dtype == bool and area.any()
        assert np.isfinite(clip.signal).all() and np.isfinite(clip.noise).all() and 0 < start <= 1
        assert not (redraw is not None and was is not None)
        if redraw is not None:
            assert redraw.shape == area.shape and 0 <= redraw.min() and redraw.max() <= 1 and not redraw[~area].any()
        for word in words or ():
            assert word['text'] in prompt and word['strength'] >= 0 and word['area'].shape == area.shape
        self.drawn.append(start)
        self.made = Made(
            clip, dict(area=area, start=start, redraw=redraw, words=words, was=was, each=each, prompt=prompt)
        )
        levels = [12 * (1 - k / self.steps) / (1 + 11 * (1 - k / self.steps)) for k in range(self.steps + 1)]
        seen = []
        for here, after in zip(levels, levels[1:]):
            if each and here <= start + 1e-6 and after > 0:
                step = Step(
                    after,
                    np.random.default_rng(int(after * 1e6)).normal(size=clip.signal.shape).astype(np.float32),
                    clip.noise,
                    area,
                )
                before = step.picture.copy()
                each(step)
                seen.append(
                    (
                        after,
                        float(np.abs(step.picture - before)[area].max()),
                        float(np.abs(step.picture - before)[~area].max(initial=0)),
                    )
                )
        self.made.seen = seen
        return self.made


class Refusal(Exception):
    pass


class Context:
    def __init__(self, video):
        self.video = video

    def refuse(self, words, at=None):
        return Refusal(words['en'], at)


class Api:
    def __init__(self):
        self.nodes = {}

    def node(self, name, **about):
        self.nodes[name] = about
