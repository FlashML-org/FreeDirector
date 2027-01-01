# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Layer operations on a clip's pixels: what an edit can know without the model.

A region edit re-renders everything in its region, so it invents what the clip already shows somewhere else:
the part of a truck a walker hides is in the frames before and after, the wall behind both is in the frames
where neither stands, and a recolour changes a surface's paint and not its shape. These functions work on the
frames (uint8 [N, H, W, 3] RGB) and on tracked pixel masks (bool [N, H, W]) and leave to the model only what no
frame shows:

    matte      a letterboxed clip's bars, which are no picture
    motion     how a rigid object, or the background under a moving camera, moves from frame to frame
    plate      the background without what covers it: a median over the frames that show each place
    seen       under a camera that pans or travels, each frame's hole from the frames that show what is behind it,
               brought on by dense flow
    track      the same, the background's motion first completed through the hole, each hidden place followed
               along it to the frames that show it, set in in the gradient domain in this frame's light
    keyed      the same, each frame's hole a slowly changing blend of the same few key frames, brought on by the
               camera's path fitted to points of the background followed across the whole clip
    lamp       the light that goes with the camera (a lamp on it, a vignette), over the picture
    moving_with  what moves with an object though its outline leaves it out (a bag, a racket, its shadow)
    mover      a rigid object gathered from the frames that show each part of it (its sprite)
    remove     an object taken out: movers' hidden parts from the nearest frame that shows them, the rest
               from the plate, set in at the frame's tone round the hole
    paste      one frame's pixels set into another in the gradient domain: their texture, the frame's tone
    tint       a subject's surface in a new colour with its own shading (the draft of a recolour or restyle)
    taken      where an edit is set into the original: on the subject's pixels and off the occluders'
    blend      the edit there and the original everywhere else, a soft edge between them and a clean one at an
               occluder (despill)
    subject_flow  how a subject moves in an edit against the clip: the dense flow inside its outline in each,
               frame to frame

Modules: masks (shared pixel helpers and compositing), paint (tint), plates (camera motion, plates, seen and
light), flow (track), keys (keyed), tracks (mask repair), movers (moving_with, remove, paste), casts (shadows and
reflections) and retouching (steady fills, plate patches, retouch). Each module's public functions are this package's.
They need OpenCV (pip install freedirector[layers]). The harness's layer tools call them (freedirector/harness/composition/layertools.py).
"""
from .masks import behind, blend, changed, despill, down, filled, grow, identity, matte, soft, spread, taken
from .paint import body_weights, source_hues, tint, tint_cast, tint_hue
from .plates import exposure, in_frame, lamp, motion, plate, seen, travel
from .flow import completed_flows, donor_exclusion, flows, settled, track
from .keys import key_frames, keyed, local_paths, path, path_at, path_flow, path_flows, sparse_tracks
from .tracks import box_iou, box_of, bridge, closed, held, lapses, mended, predicted, riding, scraps, thin, touching
from .movers import anchor_mover, distinct_mover, mover, moving_with, paste, remove
from .casts import (cast, joined, lift, one_way, own_shade, soft_plate, stays, steady_cast, still_cast, theirs,
                    voted_cast)
from .retouching import drawing, plate_done, plate_patch, retouch, steady, subject_flow
