# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""JSON-schema pieces the tools share. Their descriptions are what an agent reads about the job
format of freedirector/worker.py: masks, attention records, state operations and latent operations."""
from freedirector.runtime.env import ENV
from freedirector.harness.rendering.kinds import KINDS as KIND_DEFAULTS, KNOBS, LOOKS
from freedirector.harness.registry import shared

# the detector masks' segmenter and its video tracker, as the descriptions name them (FREEDIRECTOR_SEGMENTER)
SAM, TRACKER = {"sam2.1": ("SAM 2.1", "SAM 2.1's"), "sam3": ("SAM 3.1", "SAM 3.1's")}[ENV.SEGMENTER.value]

JOB = {"type": "string", "description": "id of a finished job (its files are in runs/jobs/<id>/)"}
VIDEO = {"type": "string", "description": "a job id (its video.mp4) or a path to an .mp4"}
STEP = {"type": "integer", "minimum": 0, "maximum": 7}
STEPS = {"type": "array", "items": STEP, "description": "denoising steps (0-7; 0 is the noisiest)"}
PAIR = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
RGB_HUE = {**PAIR, "description": "HSV hue [lo, hi] in degrees 0..360. A descending pair crosses zero."}
RGB_CHROMA = {"type": "number", "description": "With hue, minimum max(RGB) - min(RGB) in 0..1 (default 0.1)."}
QUERIES = {"type": "array", "items": {"type": "string"}}
MASKS = {"type": "array", "items": {"type": "object", "description": "a mask"}}

DETECTOR = shared("detector", {
    "type": "object",
    "description": f"""Grounding DINO + {SAM} masks of a text query on the take's frames (freedirector.vision.regions),
pooled to the grid; each boundary cell goes to the object covering more of it. The file is cached by its
options, so the same request is free the second time.""",
    "properties": {
        "query": {"type": "string", "description": "what to mask, e.g. \"croissant\" or \"golden retriever\""},
        "grid": {"type": "string", "enum": ["token", "latent"],
                 "description": "token (32 px cells, default) or latent (16 px, follows edges more closely)"},
        "all": {"type": "boolean", "description": "every instance (default: the best box only)"},
        "pick": {"type": "string", "enum": ["leftmost", "rightmost", "largest"],
                 "description": "one instance by position or size (with track, in the one frame where the detector "
                                "is surest, which may not show the one you mean: near names it)"},
        "near": {"type": "array", "items": {"type": "number", "minimum": 0}, "minItems": 3, "maxItems": 3,
                 "description": "[x, y, t], with track: the one instance whose box holds (or is nearest) the point "
                                "(x, y), fractions of the frame, at t seconds, followed by the tracker from there; "
                                "how to name one of several that look alike (read x, y off the frame at t)"},
        "exclude": {**QUERIES, "description": "drop instances overlapping these objects' best box (e.g. the "
                                              "people to keep)"},
        "protect": {**QUERIES, "description": "objects whose cells are never in the mask (hands, a held cup); "
                                              "their cells are also written to <file>_guard.pt"},
        "minus": {**QUERIES, "description": "small objects (under 10% of the frame) kept out of the mask"},
        "hue": {**PAIR, "description": "CIE Lab hue [lo, hi] in degrees 0..360. A descending pair crosses zero."},
        "min_chroma": {"type": "number", "description": "With hue, minimum CIE Lab chroma (default 10)."},
        "track": {"type": "boolean",
                  "description": f"follow the objects through every frame with {TRACKER} video tracker, started from "
                                 "the detector's surest boxes, each latent frame the union of the video frames it "
                                 "spans (default false: the detector on one frame per latent frame); for anything "
                                 "that moves; also writes its pixels in every frame to <file>_px.npz"},
        "fill": {"type": "boolean",
                 "description": "with track (not near), the detector also looks at each latent frame's middle frame "
                                "and adds what the tracker lost there (a limb moving fast or blurred for a few "
                                "frames; one detection per latent frame, default false)"},
        "within": {**PAIR, "description": "[t0, t1] seconds: look only at the frames from t0 to just before t1, "
                   "every other frame left empty; one shot of a multi-shot take (find_shots gives its start and end), "
                   "which a tracked object needs, since the tracker loses it at a cut"},
        "window": {"type": "integer", "minimum": 0,
                   "description": "union over this many video frames on each side of a latent frame's time "
                                  "(default 0; with track, the frames the latent frame spans)"},
        "min_share": {"type": "number", "description": "share of a cell the object must cover (default 0.2)"},
        "dilate": {"type": "integer", "minimum": 0, "description": "grow by cells (default 1)"},
        "temporal": {"type": "integer", "minimum": 0, "description": "grow by latent frames (default 0)"},
        "video": {"type": "string", "description": "detect on this job's or file's video instead of the source's"},
    },
    "required": ["query"],
    "additionalProperties": False,
})

MASK = shared("mask", {
    "type": "object",
    "description": """A region of the take on its token grid [F, h, w]: one cell per 32x32 px and latent frame
(F latent frames, about 0.14 s apart; 960x544 gives 30x17 cells), or on the 16 px latent grid [F, H, W] when
a latent_file is in it. One base: {"attention": {"names": [recorded map names], "steps": [1, 2, 3], "frac":
0.5, "from": job}} - cells where the video reads those phrases above frac of the frame's peak (no detector
needed); {"kmeans": {"k": 6, "clusters": [ids]}} or {"kmeans": {"k": 6, "overlap": mask, "min_overlap":
0.3}} - FlashLib k-means clusters of the finished latent (ids from analyze_latent's label image); {"box":
[x0, y0, x1, y1]} in 0..1 of the frame; {"shape": {"kind": "ellipse", "box": [x0,y0,x1,y1]}}
for a 16 px grid primitive; {"file": token-grid .pt} or {"latent_file": latent-grid .pt, 16 px
cells}; {"detector": {"query": "croissant", ...}} - Grounding DINO + """ + SAM + """ silhouettes of a text query,
turned into a file; or a composition {"union": [masks]}, {"intersect": [masks]}, {"minus": [a, b]}, on the
finest grid of its parts. Put mask modifiers beside the base, e.g. {"detector": {"query": "hat"}, "bbox": true}.
"shift": [dy, dx] (fractions of the frame), "scale": positive size factor (resample at 16 px about the box centre,
with the shift), "trail": n (joined to its path behind it, n latent frames' steps of its own motion: smoke or flame behind
a moving or swinging object), "flip": true (mirror left-right), "retime": true (replayed backwards over the frames
that show it, each frame's part turned round in place: where state op retime puts the subject), "bbox": true (each
latent frame's cells filled out to their bounding rectangle, before dilate: the room a new object takes its own shape
in), "dilate": 32 px cells, "temporal": latent frames, "time": [t0, t1] seconds, "invert": true. On a
region to re-render, at the top of its spec only, also "feather" (latent px, default 1) and "protect": mask (cells always held; a detector's protect and minus objects are added to
it). A mask with another key, no base or two bases is refused.""",
    "properties": {
        "attention": {"type": "object", "description": "recorded attention maps", "properties": {
            "names": {"type": "array", "items": {"type": "string"}, "minItems": 1,
                      "description": "map names recorded by the job (its record)"},
            "steps": {**STEPS, "description": "the steps whose maps are averaged (default every recorded step)"},
            "frac": {"type": "number", "minimum": 0, "maximum": 1,
                     "description": "cells above this share of each frame's peak (default 0.5)"},
            "from": {**JOB, "description": "the job that recorded the maps (default the source)"}},
            "required": ["names"], "additionalProperties": False},
        "kmeans": {"type": "object", "description": "k-means clusters of the finished latent", "properties": {
            "k": {"type": "integer", "minimum": 2, "maximum": 32, "description": "number of clusters (default 6)"},
            "clusters": {"type": "array", "items": {"type": "integer", "minimum": 0},
                         "description": "cluster ids from analyze_latent's label image"},
            "overlap": {"type": "object", "description": "a mask: the clusters it overlaps, instead of clusters"},
            "min_overlap": {"type": "number", "description": "with overlap: a cluster joins when this share of it is "
                            "inside the mask (default 0.3)"},
            "min_share": {"type": "number", "description": "with overlap: or when it covers this share of the mask "
                          "(default 0.1)"},
            "within": {"type": "integer", "minimum": 0, "description": "with overlap: the result kept within this many "
                       "cells of the mask (default 2)"},
            "from": {**JOB, "description": "the job whose latent is clustered (default the source)"}},
            "additionalProperties": False},
        "box": {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1}, "minItems": 4, "maxItems": 4,
                "description": "[x0, y0, x1, y1] in 0..1"},
        "shape": {"type": "object", "required": ["kind", "box"], "additionalProperties": False,
                  "description": "Latent cell centres inside an ellipse or rectangle. Clipped to the canvas.",
                  "properties": {
                      "kind": {"enum": ["ellipse", "rectangle"]},
                      "box": {"type": "array", "minItems": 4, "maxItems": 4,
                              "items": {"type": "number", "minimum": 0, "maximum": 1},
                              "description": "normalized [left,top,right,bottom] before rotation"},
                      "degrees": {"type": "number", "minimum": -360, "maximum": 360,
                                  "description": "clockwise around the centre, default zero"},
                      "inner": {"type": "number", "minimum": 0, "exclusiveMaximum": 1,
                                "description": "inner size fraction for an outline, default 0 for solid"}}},
        "file": {"type": "string", "description": "a token-grid .pt"},
        "latent_file": {"type": "string", "description": "a latent-grid .pt (16 px)"},
        "detector": DETECTOR,
        "union": {**MASKS, "minItems": 1, "description": "masks: the cells in any of them"},
        "intersect": {**MASKS, "minItems": 1, "description": "masks: the cells in all of them"},
        "minus": {**MASKS, "minItems": 2, "maxItems": 2, "description": "[a, b]: a less b"},
        "shift": {**PAIR, "description": "[dy, dx] in fractions of the frame"},
        "scale": {"type": "number", "exclusiveMinimum": 0,
                  "description": "size factor about the per-frame mask box centre. Resample on the latent grid "
                                 "together with shift or shift_path, as in the move operation."},
        "shift_path": {"type": "array", "minItems": 1, "items": {"type": "array", "items": {"type": "number"},
                       "minItems": 3, "maxItems": 3}, "description": "Instead of shift, increasing [seconds,dy,dx] "
                       "keys in job time and screen fractions. Interpolate on the move clock and hold endpoints."},
        "trail": {"type": "integer", "minimum": 1, "maximum": 8, "description": "joined to its path behind it: in "
                  "each latent frame, every cell it covers shifted back by up to this many times its own step from "
                  "the frame before"},
        "flip": {"type": "boolean", "description": "mirror left-right"},
        "retime": {"type": "boolean", "description": "replayed backwards over the frames that show it, each frame's "
                   "part turned round in place: where state op retime puts the subject"},
        "invert": {"type": "boolean", "description": "every cell not in the mask"},
        "bbox": {"type": "boolean", "description": "each latent frame's cells become their bounding rectangle "
                 "(applied before dilate)"},
        "dilate": {"type": "integer", "minimum": 0, "description": "grow by 32 px cells"},
        "temporal": {"type": "integer", "minimum": 0, "description": "grow by latent frames"},
        "time": {**PAIR, "description": "[t0, t1] seconds"},
        "feather": {"type": "integer", "minimum": 0, "description": "a region's soft border, latent px (default 1)"},
        "protect": {"type": "object", "description": "a mask of cells a region always holds"},
    },
    "additionalProperties": False,
})

MARGIN = shared("margin", {
    "type": "object",
    "description": """A band around the region to re-render that is blended instead of held: `mask`'s cells (or
the region grown by `grow` 32 px cells), less the region and its protect cells, take weight * the edit + (1 -
weight) * the take at each step. weight is one number for every step (1: re-rendered with the region, 0.5: the edit
and the take averaged, 0: held), or per step, e.g. {"5": 1, "6": 1, "7": 1}, the steps not listed held. Without a
margin every cell beyond the region's one-cell feather is held at every step, so a new subject larger than the old
one, or placed differently, is cut at the region's edge, and its light cannot follow it; but the model re-draws a
band wherever it has one, and its background comes back changed. So do not guess one: run the edit without a margin,
and pass the `margin` check_seams returns (exactly the cells where the edit left a seam, in those frames); a band
all round (`grow`) re-draws far more than an edit needs. One of mask or grow.""",
    "properties": {
        "grow": {"type": "integer", "minimum": 1, "maximum": 6, "description": "the band's width in 32 px cells"},
        "mask": {"type": "object", "description": "the band as a mask spec (see make_mask), instead of grow; the "
                 "region and its protect cells are left out of it"},
        "weight": {"anyOf": [{"type": "number", "minimum": 0, "maximum": 1},
                             {"type": "object", "additionalProperties": {"type": "number", "minimum": 0,
                                                                         "maximum": 1}}],
                   "description": "the edit's weight in the band: one number, or {step: weight} (default 1)"},
        "ramp": {"type": "boolean", "description": "with grow: the weight falls linearly from the region's edge to 0 "
                 "at the band's outer edge, so the band has no edge of its own (default false: full weight across "
                 "the band, a one-cell feather at its outer edge)"},
    },
    "additionalProperties": False,
})

RECORD = shared("record", {
    "type": "array",
    "description": """Phrases whose video-to-text attention is recorded at every step while the job denoises: a
phrase of the prompt, or {"phrase": ..., "name": map name (default the phrase), "layers": [lo, hi]
(transformer blocks 0-49; default all)}. read_attention reads the maps; attention masks use their names.""",
    "items": {"anyOf": [
        {"type": "string"},
        {"type": "object", "properties": {
            "phrase": {"type": "string"}, "name": {"type": "string"},
            "layers": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 49},
                       "minItems": 2, "maxItems": 2}},
         "required": ["phrase"], "additionalProperties": False}]},
})

LAYER_GROUPS = {
    "type": "array",
    "description": "also record each phrase per layer range as <name>_L<lo>. For example, [[40, 49]] "
                   "isolates the last ten blocks. Use five ranges of ten to cover all blocks.",
    "items": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 49},
              "minItems": 2, "maxItems": 2},
}

KEYED = {"anyOf": [{"type": "number"}, {"type": "array", "items": PAIR}],
         "description": "a number, or keyframes [[t_seconds, value], ...] interpolated per latent frame"}

STATE_OP = shared("state op", {
    "type": "object",
    "description": """An edit of the noisy state entering the start step - its signal and its seed noise together -
before the remaining steps run. renoise: fresh noise of `seed` in mask, so the model re-draws what is there
(a count, an object); where the new object does not fill the mask (an old part that stood in front of the
background), the model fills the fresh noise seed by seed and can draw a new object there, with or without
a region_bias, so look at that part and try another seed. Fresh noise also redraws a moving subject's motion:
where it moves fast, the new one lags or thins into the background; keep_low keeps the take's coarse noise
(its place, size and timing) and redraws only the detail. remove: kNN background signal and fresh noise
under the subject; for one of several instances, mask the detector's silhouette (all instances)
intersected with a box around that one, or a tracked detector near a point on it: a box alone left part of a
lamp. mirror:
only the subject moves to the mirrored side of the frame, its old spot gets kNN background and fresh noise (a
subject that runs the other way through an unchanged scene); retime: the subject replays its own path backwards
instead: frame f gets the subject of the frame as far from the other end of its span, in that frame's place and
size, turned round, and its old spot gets the take's background under the op's noise. It is for a path with depth (a
car on a road that recedes), where a mirrored subject keeps each frame's size on the other side, the model redraws
it smaller and it is gone before the edge; its region is the subject's mask joined with the same mask with
"retime": true; move: the subject's whole noisy latent shifts by dx, dy (and scale), fresh noise where it was. For remove, mirror and move, fill "plate" gives the old
spot the take's own background instead (each location's mean over the frames the subject leaves it
uncovered) and holds it there at every step, so only the subject's new place (a removed subject's border),
the cells the take never shows and a one-cell seam are re-rendered, and nothing is invented where the
subject was; "auto" takes the plate when the camera is still and the take shows at least half of the old
spot. transform: its signal and noise are warped by dx, dy,
scale, its old spot kNN-filled; duplicate: as transform but the original stays; zoom: camera
magnification 1 -> end_scale about center (keep_noise); reframe: camera warp of the whole state,
start_scale -> end_scale. recolor: each pixel of mask (of `hue`, if given) moves to target_rgb at its own
luminance in the state's signal, its noise kept, so the shape and folds stay and the colour class changes (a colour
the fresh-noise route redraws with extra hands, or steering alone leaves half done). mask is the subject (all but
zoom and reframe need one); dx, dy are fractions of the frame. At step 0 the state is pure noise (no signal yet): only renoise (its fresh noise replaces
the state in mask) and reframe apply there. reference: import_video a donor, then place its clean signal under
the destination noise within mask and the enclosing region. One pair of latent frame indices per placement,
or count consecutive pairs. For a rigid feature full_state also moves noise at the same sigma.
cross_cut: carry one motif into the slice straddling a cut. Add (1 - sigma) * gain times the source
edit's clean difference from its import at src_frame to mask at dst_frame. Repeat for other motifs.""",
    "properties": {
        "type": {"type": "string",
                 "enum": ["renoise", "remove", "mirror", "retime", "move", "transform", "duplicate", "zoom",
                          "reframe", "recolor", "reference", "cross_cut"]},
        "donor": {**JOB, "description": "reference: the donor take"},
        "donor_mask": {**MASK, "description": "reference: support on the donor grid (default whole frame)"},
        "src_frame": {"type": "integer", "minimum": 0, "description": "source latent frame, zero based"},
        "dst_frame": {"type": "integer", "minimum": 0, "description": "destination latent frame, zero based"},
        "count": {"type": "integer", "minimum": 1, "description": "reference: consecutive latent frames (default 1)"},
        "affine": {"type": "array", "items": {"type": "number"}, "minItems": 6, "maxItems": 6,
                   "description": "reference: row-major 2x3 target-to-donor transform, coordinates -1..1 at frame "
                                  "edges, default identity [1,0,0,0,1,0]"},
        "gain": {"type": "number", "minimum": 0, "maximum": 1, "description": "placement weight (default 1)"},
        "full_state": {"type": "boolean", "description": "reference: nearest noisy state and noise (default false)"},
        "target_rgb": {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1}, "minItems": 3,
                       "maxItems": 3, "description": "recolor: the new colour, rgb in 0..1, taken at each pixel's own "
                       "luminance"},
        "hue": RGB_HUE, "min_chroma": RGB_CHROMA,
        "blur_signal": {"type": "integer", "minimum": 1, "maximum": 8,
                        "description": "renoise: the state's signal under blur_mask (default the op's mask) is "
                        "replaced by its (2n + 1)^2 latent-cell mean: an object replaced by another keeps its place "
                        "and size while allowing a different outline"},
        "blur_mask": {**MASK, "description": "renoise with blur_signal, blur_scale or fill_rgb: the old object's cells, "
                      "where the signal is changed (default the op's mask)"},
        "exclude": {**MASK, "description": "remove with the kNN fill: cells it never copies from (the new object beside "
                    "the hole and what is left of the old one), so the hole takes the background only"},
        "seam": {"type": "integer", "minimum": 0, "maximum": 4,
                 "description": "remove with fill plate: the hole's border re-rendered, in cells (default 1); 0 holds "
                 "every cell the take shows (a thin gap beside a new object was all border and the plate held "
                 "nothing of it)"},
        "subject": {**MASK, "description": "fill plate: the cells counted as covered when each location's background "
                    "is taken from the frames that leave it uncovered (default the op's mask; the whole old object "
                    "when a new one keeps part of its place, so the plate never takes it in)"},
        "fill_rgb": {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1}, "minItems": 3,
                     "maxItems": 3, "description": "renoise: the signal under blur_mask becomes this one flat colour "
                     "(rgb in 0..1, the new object's), so the new object takes the old one's outline, pose and size "
                     "with a clean surface. A blur alone can retain the original colours."},
        "blur_scale": {"type": "number", "minimum": 0.05, "maximum": 1,
                       "description": "renoise: blur the signal under blur_mask by a radius of this fraction of the "
                       "object's width in each frame (at least blur_signal, default 1), so its shape goes in a close-up "
                       "as in a wide shot"},
        "mask": MASK,
        "seed": {"anyOf": [{"type": "integer"}, {"enum": ["take"]}],
                 "description": "the noise of the cells the op re-renders: \"take\", the take's own (its origin noise, "
                                "the kinds' first try), or a seed's draw (default 0)"},
        "keep_low": {"type": "number", "minimum": 0, "maximum": 1,
                     "description": "renoise: keep the take's own noise below this spatial frequency, a fraction "
                                    "of the latent grid's Nyquist (0.25 keeps structures of 8 latent cells, 128 px, "
                                    "and larger), fresh noise above it: the subject keeps its place, size and "
                                    "motion and its detail is redrawn (a kind change on a moving subject); default "
                                    "none, all fresh"},
        "dx": KEYED, "dy": KEYED,
        "scale": {**KEYED, "description": "subject scale factor: a number or keyframes [[t, value], ...]"},
        "end_scale": {"type": "number", "description": "zoom, reframe: the magnification at the last frame, ramped "
                      "linearly from start_scale (above 1 closer; below 1 wider, the model draws the new borders)"},
        "start_scale": {"type": "number", "description": "zoom, reframe: the magnification at the first frame "
                        "(default 1)"},
        "center": {**PAIR, "description": "zoom / reframe centre (x, y) in 0..1"},
        "keep_noise": {"type": "boolean", "description": "zoom: keep the seed noise in place (default true)"},
        "from_visible": {"type": "boolean", "description": "move: initialize the enclosing mask from the parent's "
                         "final signal and move that signal under the destination noise. Use first, especially after "
                         "restoring a rejected edit. Requires an enclosing mask. Omit seed."},
        "fill": {"type": "string", "enum": ["knn", "plate", "auto", "knn_hold"],
                 "description": "remove, mirror, move: the subject's old spot gets kNN background and fresh noise "
                                "(knn, the default), the take's own background held there (plate), or the plate "
                                "when the camera is still (auto); the job's record says which. remove: knn_hold "
                                "copies the take's own background in by kNN (from outside exclude) and holds it at "
                                "every step, its border (seam cells) re-rendered: a moving camera's plate"},
    },
    "required": ["type"],
    "additionalProperties": False,
})

LATENT_OP = shared("latent op", {
    "type": "object",
    "description": """An edit of the finished latent, with no denoising (follow it with repair to harmonise the
seams). move: the masked subject shifts by shift [dy, dx] (fractions of the frame), its old spot gets a
background estimate; fill: the mask is in-painted - method knn (default) is FlashLib exemplar fill, each
cell copying the best-matching background cell (never from exclude), or harmonic; recolor: the region's
mean colour moves to target_rgb [r, g, b] in 0..1 along a FlashLib ridge probe of the latent (keep_luma);
flip (alias mirror): the whole latent mirrored left-right (to mirror only a subject, use branch's state op
mirror); paste: frames of an .mp4 of the same size, VAE-encoded, inside the mask; zoom (end_scale, center,
ease) and pan (scale, dx_end, dy_end): camera moves on the latent.""",
    "properties": {
        "type": {"type": "string", "enum": ["move", "fill", "recolor", "flip", "mirror", "paste", "zoom", "pan",
                                            "insert"]},
        "job": {"type": "string", "description": "insert: a job on a clip of this take (see clip) whose final latent "
                "frames replace the take's from `at` on"},
        "at": {"type": "integer", "minimum": 0, "description": "insert: the take's latent frame the clip starts at"},
        "mask": MASK,
        "shift": {**PAIR, "description": "move: [dy, dx] in fractions of the frame (negative dx = left)"},
        "method": {"type": "string", "enum": ["knn", "harmonic"],
                   "description": "fill: knn (default, each cell copies its best-matching background cell) or "
                   "harmonic (smooth interpolation from the border)"},
        "exclude": {**MASK, "description": "fill: cells never copied from (e.g. the moved subject)"},
        "row_weight": {"type": "number", "description": "fill knn: preference for donors in the same row (0.5)"},
        "iters": {"type": "integer", "description": "fill harmonic: iterations (300)"},
        "target_rgb": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3,
                       "description": "recolor: the region's new mean colour, rgb in 0..1"},
        "strength": {"type": "number", "description": "recolor: how far toward target_rgb, 0..1 (default 1)"},
        "keep_luma": {"type": "boolean", "description": "recolor: target_rgb rescaled to the region's mean "
                      "luminance, so only the hue changes (default true)"},
        "video": {"type": "string", "description": "paste: a job id or an .mp4 path"},
        "end_scale": {"type": "number", "description": "zoom: the magnification at the last frame (default 1.15)"},
        "center": {**PAIR, "description": "zoom: its centre (x, y) in 0..1 (default the frame's centre)"},
        "ease": {"type": "number", "description": "zoom: the ramp's exponent, magnification 1 + (end_scale - 1) "
                 "t^ease over time t in 0..1 (default 1, linear)"},
        "scale": {"type": "number", "description": "pan: the magnification held through the pan, so no border "
                  "shows (default 1.1)"},
        "dx_end": {"type": "number", "description": "pan: the camera's shift by the last frame, a fraction of the "
                   "frame (default 0.08; positive pans right, the picture moves left)"},
        "dy_end": {"type": "number", "description": "pan: the same, vertical (default 0; positive pans down)"},
    },
    "required": ["type"],
    "additionalProperties": False,
})

PHRASE = {"type": "string", "description": "words of the prompt (else the job is refused)"}
INSIDE = {"type": "number", "description": "added to the phrase's logits inside the region (default 2.0): +2 to +4 "
          "draws the phrase in, -3 to -4 pushes it out"}
OUTSIDE = {"type": "number", "description": "added everywhere else (default 0.0; negative: the phrase pushed out of "
           "the rest of the frame)"}

REGION_BIAS = shared("region bias", {
    "type": "object",
    "description": "steer where a phrase is read: its text logits get +inside for video queries in region and "
                   "outside elsewhere (defaults 2.0 / 0.0; a negative outside also pushes the phrase out of the "
                   "rest of the frame), at the listed steps (default all)",
    "properties": {"phrase": PHRASE, "region": MASK, "inside": INSIDE, "outside": OUTSIDE, "steps": STEPS,
                   "layers": LAYER_GROUPS["items"]},
    "required": ["phrase", "region"],
    "additionalProperties": False,
})

REWEIGHT = shared("reweight", {
    "type": "object",
    "description": "scale the attention to a phrase by weight (inside region only, if given) at the listed steps",
    "properties": {"phrase": PHRASE,
                   "weight": {"type": "number", "minimum": 0.001,
                              "description": "the phrase's attention times this (its log added to the logits)"},
                   "steps": STEPS, "region": {**MASK, "description": "only inside this mask (default everywhere)"}},
    "required": ["phrase", "weight"],
    "additionalProperties": False,
})


REFINE = {"type": "object", "description": "cut the region down to the edit's result while it runs: at step `at`, SAM "
          "finds `query` (the new object) in that step's prediction, and the region becomes it and `with` (what it "
          "replaces: its cells must be redrawn, the original latents there hold the old object), grown by `dilate` "
          "latent cells of 16 px (default 1), inside the region so far, with a ramped margin of `margin` cells "
          "(default 1) outside protected cells; the region's other cells (the room a large region gave the object to "
          "take its shape) follow the original latents from then on, so no ring of redrawn background is left",
          "properties": {"at": STEP, "query": {"type": "string"}, "with": MASK,
                         "dilate": {"type": "integer", "minimum": 0, "maximum": 8},
                         "margin": {"type": "integer", "minimum": 0, "maximum": 8}},
          "required": ["at", "query"], "additionalProperties": False}

POINT = {"type": "array", "items": {"type": "number", "minimum": 0}, "minItems": 3, "maxItems": 3}
SECONDS = {"type": "array", "items": {"type": "number", "minimum": 0}, "minItems": 2, "maxItems": 2}
RGB = {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1}, "minItems": 3, "maxItems": 3}
WORDS = {"type": "array", "items": {"type": "string"}}

EDIT = shared("edit", {
    "type": "object",
    "description": """One edit of branch's edit list, given whole or by its kind. Given whole: its region (mask, with
feather and protect as a branch's mask) is held on the source until its entry step `start`; there its state ops
change the state, and from then on the region is re-rendered under the branch's prompt with the edit's own steering
(each region_bias and reweight runs from the entry step on unless it lists steps; a region_bias without a region
steers the edit's mask). By its kind: `kind`, `time`, `query` and the kind's fields (any kind: shots, at or which,
protect, of; remove: push; mirror: group; move: dx, group, phrase, push; count: protect the instances kept; duplicate:
dx, phrase; replace: phrase, rgb; replace_shape: phrase), the kind's defaults building the rest, `attempt` k its try k - 1 (one knob
changed) and `knobs` any knobs set by name over it. A new look of the same object (a colour, a material, an effect on
it) is flowedit's, not a kind of branch. time
[t0, t1] limits the edit (its region, ops and steering) to those seconds. All edits of the list run in one pass. A
replayed edit (replay) gives only its name.""",
    "properties": {
        "name": {"type": "string", "description": "the edit's name in the record and the previews"},
        "kind": {"type": "string", "enum": list(KIND_DEFAULTS), "description": "build the edit from this kind's "
                 "defaults (a new look of the same object, look or effect, is flowedit's)"},
        "attempt": {"type": "integer", "minimum": 1, "description": "a kind's try: 1 (default) its defaults, k its "
                    "try k - 1 (one knob changed)"},
        "knobs": {"type": "object", "description": "a kind's knobs set by name, over its attempt (each kind takes "
                  "some: the kinds' table)",
                  "properties": {name: {**k.schema, "description": k.does} for name, k in KNOBS.items()},
                  "additionalProperties": False},
        "query": {"type": "string", "description": "a kind's object as the detector finds it (the old one, for a "
                  "replace or a recolour)"},
        "shots": {"type": "array", "items": SECONDS, "description": "a kind's [t0, t1] of each shot its object is "
                  "in (default [time]): one tracked mask each, since the tracker loses an object at a cut"},
        "at": {"anyOf": [POINT, {"type": "array", "items": POINT, "minItems": 1}],
               "description": "[x, y, t]: a point on the object (fractions of the frame) at t seconds, the one of "
                              "several meant; or several, one after each gap where the tracker lost it"},
        "which": {"type": "string", "description": "the instance meant, in words, when the query finds several (the "
                  "leftmost of the two cars, the woman holding the umbrella): in each shot Qwen3-VL picks it among the "
                  "detector's boxes, and its box's centre becomes the point (in place of at; the kinds' record shows "
                  "the pick)"},
        "group": {"type": "boolean", "description": "the object is every box of the query (a couple: \"man. woman.\")"},
        "dx": {"type": "number", "description": "move: the shift, a fraction of the frame's width; duplicate: the "
               "copy's place from its instance's, so too"},
        "phrase": {"type": "string", "description": "the prompt's words drawn into the region (the new object; for a "
                   "move, where the subject now is)"},
        "expect": {"type": "string", "description": "visible features to check for a look or replacement "
                   "when the prompt contains additional details (default phrase)"},
        "push": {**WORDS, "description": "the prompt's words of what leaves, pushed out of its old place"},
        "rgb": {**RGB, "description": "replace: the new object's main colour, painted over the old outline first"},
        "of": {"type": "string", "description": "limit the edit to cells on or within 8 latent cells of "
               "another object, for example the engine of a particular aircraft"},
        "protect": {**WORDS, "description": "objects held outside the redraw, such as a nearby vehicle"},
        "start": {**STEP, "description": "the edit's entry step: 1 when it changes what is in a region, 2 when it "
                  "moves or mirrors a subject already there"},
        "mask": MASK,
        "margin": MARGIN,
        "time": {"type": "array", "items": {"type": "number", "minimum": 0}, "minItems": 2, "maxItems": 2,
                 "description": "[t0, t1] seconds: the edit (its region, ops and steering) only there"},
        "state_ops": {"type": "array", "items": STATE_OP, "description": "edits of the state entering its start step"},
        "region_bias": {"type": "array", "items": {
            "type": "object", "properties": {
                "phrase": PHRASE, "region": {**MASK, "description": "where inside applies (default the edit's mask)"},
                "inside": INSIDE, "outside": OUTSIDE, "layers": LAYER_GROUPS["items"],
                "steps": {**STEPS, "description": "the steps it acts at (default the entry step on)"}},
            "required": ["phrase"], "additionalProperties": False},
            "description": "the edit's steering: phrases drawn into its region or pushed out of it"},
        "reweight": {"type": "array", "items": REWEIGHT,
                     "description": "the edit's phrases scaled, from the entry step on unless steps are given"},
        "color": {"type": "object", "description": "a colour guide: at the listed steps (default every step from the "
                  "entry), the predicted clean video's pixels in the edit's region (of hue [lo, hi] degrees, if given, "
                  "with at least min_chroma) moved to target_rgb at their own luminance, strength of the way (default "
                  "1). A colour changed only in the state (recolor) comes back: the state's own noise leads to the "
                  "take's colour, so hold the prediction to it",
                  "properties": {"target_rgb": {"type": "array", "items": {"type": "number", "minimum": 0,
                                                                            "maximum": 1},
                                                "minItems": 3, "maxItems": 3},
                                 "hue": RGB_HUE, "min_chroma": RGB_CHROMA,
                                 "strength": {"type": "number", "minimum": 0, "maximum": 1},
                                 "steps": STEPS},
                  "required": ["target_rgb"], "additionalProperties": False},
        "refine": {"anyOf": [REFINE, {"type": "array", "items": REFINE, "minItems": 1}],
                   "description": "one refine or several at later and later steps (each fits the sharper object "
                   "closer)"},
        "lock": {"type": "object", "description": "from step `from` on, the prediction's coarse picture (a "
                 "(2 blur + 1)^2 latent-cell mean, default blur 2) inside the region stays what it was at that step, "
                 "only its detail is drawn on: an object a middle step shows as meant cannot turn back into what "
                 "the take's other shots show",
                 "properties": {"from": STEP, "blur": {"type": "integer", "minimum": 1, "maximum": 4}},
                 "required": ["from"], "additionalProperties": False},
        "replay": {"type": "boolean", "description": "with resume_from: the edit (same name in that finished run) as "
                   "that run made it, not re-rendered and its state ops not run (its cells follow that run's states "
                   "from the job's start on, where no re-rendered edit takes them): a resume that fixes one edit, "
                   "even from step 1, leaves the others exactly as they were. Give only its name and \"replay\": "
                   "true; its fields come from that run's record"},
    },
    "required": ["name"],
    "additionalProperties": False,
})

LOOK_EDIT = shared("look_edit", {
    "type": "object",
    "description": """One new look of flowedit's list: its object located as a kind of branch locates it (query,
time, shots, at or which, group, protect, of), its region the object's own cells (look) or its cells grown a cell and
joined to its trail (effect); `phrase` is the prompt's words of the new look, and its check asks about `expect`, the
call's own words, else `phrase`.""",
    "properties": {
        **{k: EDIT["properties"][k] for k in ("name", "time", "query", "shots", "at", "which", "group", "protect",
                                              "of", "expect")},
        "kind": {"type": "string", "enum": list(LOOKS), "description": "look: a colour, a material or a surface; "
                 "effect: fire, smoke or light on the object, moving with it"},
        "phrase": {"type": "string", "description": "the prompt's words of the new look (\"bright red t-shirt\", "
                   "\"engine on fire\")"},
        "trail": {"anyOf": [{"type": "integer", "minimum": 1, "maximum": 8}, {"type": "array", "items": PAIR}],
                  "description": "effect: the region joined to the object's path behind it, this many latent frames "
                  "of its own motion (2: smoke behind a train, flames along a swinging sword); or fixed [dy, dx] "
                  "shifts of the object (a jet flying right: [[0, -0.07], [0, -0.14]])"},
        "rgb": {**RGB, "description": "look, with flowedit's strength above 0: the new look's main colour, painted "
                "over the object's cells first"},
    },
    "required": ["name", "kind", "time", "query", "phrase"],
    "additionalProperties": False,
})


def queue_params(timeout=1800):
    """The parameters of every tool that queues a job."""
    return {
        "id": {"type": "string", "description": "id of the new job (letters, digits, _ . -). Default: derived "
               "from the job's content, so the same request returns the finished job instead of running it "
               "again. An id that exists with another spec is refused: outputs are never overwritten."},
        "worker": {"type": "string", "description": "worker queue (default $FREEDIRECTOR_WORKER, else A)"},
        "wait": {"type": "boolean", "description": "wait for the job and return its record (default true); "
                 "false returns once it is queued"},
        "timeout": {"type": "number", "description": f"seconds to wait (default {timeout})"},
    }
