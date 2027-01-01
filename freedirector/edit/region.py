# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""A region of a video's frames as a value: an object's tracked cells or a box, combined with | (either), & (both)
and - (the first less the second), grown, boxed, shifted or kept to some seconds, and compiled to the harness's mask
spec (freedirector/vision/maskspec.py). The edits build their regions from their recipes; a Region is for what a recipe leaves to
the code, the place a fix or a redraw re-renders: the sword's cells less the robe's, a band round an old place."""
from dataclasses import dataclass

from freedirector.edit.values import Box, corners, job_of, span
from freedirector.harness.rendering import kinds


@dataclass(frozen=True)
class Region:
    """A region; `spec` is its mask spec. Build one with Region.box or Region.object, then combine."""
    spec: dict

    @staticmethod
    def box(box, when=None):
        """A box (a Box or [x0, y0, x1, y1]) over `when` (a Shot or [t0, t1]; default the whole video)."""
        spec = {"box": corners(box)}
        return Region({**spec, "time": span(when)} if when is not None else spec)

    @staticmethod
    def object(query, when, at=None, every=False, grow=0, protect=(), video=None):
        """An object's cells tracked through one shot (`when`) by the detector and SAM: the box at `at` (a Box or
        [x, y, t]), else the one box found, or every box with every=True; grown by `grow` cells (32 px each), the
        `protect` objects left out; found in `video`'s frames (a Run or job id: what a render drew) instead of the
        take's."""
        near = at.point if isinstance(at, Box) else at
        spec = kinds.detector(query, span(when), {"min_share": 0.02, "dilate": grow}, near, every, list(protect))
        if video is not None:
            spec["detector"]["video"] = job_of(video)
        return Region(spec)

    def __or__(self, other):
        """One flat union (a | b | c, not (a | b) | c): one object's points share their guards only as one union's
        parts (freedirector.harness.tools._resolve)."""
        parts = lambda spec: spec["union"] if list(spec) == ["union"] else [spec]
        return Region({"union": parts(self.spec) + parts(other.spec)})

    def __and__(self, other):
        return Region({"intersect": [self.spec, other.spec]})

    def __sub__(self, other):
        return Region({"minus": [self.spec, other.spec]})

    def _with(self, key, value):
        """The region with one more modifier, over the whole of it (a modifier it has already wraps it first)."""
        spec = {"union": [self.spec]} if key in self.spec else self.spec
        return Region({**spec, key: value})

    def grow(self, cells):
        """Grown by `cells` latent cells (32 px each) in every direction."""
        return self._with("dilate", cells)

    def bbox(self):
        """Each frame's bounding box of the region."""
        return self._with("bbox", True)

    def shift(self, dx=0.0, dy=0.0):
        """Moved by dx and dy (fractions of the frame; + is right and down)."""
        return self._with("shift", [dy, dx])

    def during(self, when):
        """Kept to `when` (a Shot or [t0, t1])."""
        return self._with("time", span(when))

    def flip(self):
        """Mirrored left-right about the frame's centre."""
        return self._with("flip", True)
