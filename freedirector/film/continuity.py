# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Keep latent, pre-encode, file, display and packet evidence separate."""
import hashlib

import av
import numpy as np

from freedirector import film
from freedirector.film import soundtrack
from freedirector.film.guides import _groups
from freedirector.film.plate import digest, native
from freedirector.film.review import _decode, _evidence, _save_report, _spans
from freedirector.harness import client
from freedirector.harness.registry import ToolError
from freedirector.harness.tools import _finished


def video_hash(path):
    """A remux may have a different time base. Hash exact times in seconds and packet payloads."""
    h = hashlib.sha256()
    with av.open(str(path)) as c:
        track = soundtrack._track(c, "video")
        for p in soundtrack._packets(c, track):
            h.update(str(soundtrack._stamp(p)).encode())
    return h.hexdigest()


def _audio(path):
    with av.open(str(path)) as c:
        if not c.streams.audio:
            return None
        return [soundtrack._stamp(p) for p in soundtrack._packets(c, soundtrack._track(c, "audio"))]


def _diff(rows, label, left, right, canvas, first, end):
    streams = [film._decoded(p, canvas) for p in (left, right)]
    for i, (a, b) in enumerate(zip(*streams, strict=True)):
        if a.format.name != b.format.name:
            raise ToolError("compare decoded files in the same native format")
        if first <= i < end:
            rows[i][label] = int(np.count_nonzero(a.to_ndarray() != b.to_ndarray()))


def check(edited, parent, first, end, rgb, display):
    canvas = w, h, n = _finished(edited)["canvas"]
    if native(edited)[0]["id"] != native(parent)[0]["id"] or not 0 <= first < end <= n:
        raise ToolError("give two jobs on one import and a valid interval")
    a, b = client.trajectory(parent), client.trajectory(edited)
    # Check each link, including any declared noise transfer. Endpoint equality alone
    # cannot distinguish a valid transfer from a change subsequently undone.
    noise_transfers = []
    rows = [dict(frame=i, issues=[]) for i in range(n)]
    groups = _groups(n)
    current, seen = edited, set()
    while current != parent:
        if current in seen:
            raise ToolError("cyclic job ancestry")
        seen.add(current)
        rec = _finished(current)
        if rec["job"]["kind"] == "import":
            raise ToolError("parent must be an ancestor")
        _, errors = _evidence(rec, None, continuity=True, noise_transfers=noise_transfers)
        for t, failures in enumerate(errors):
            if failures:
                for i in groups[t]:
                    rows[i].setdefault("held", {})[current] = failures
        current = rec["job"]["source"]
        source = _finished(current)["job"]
        if source["kind"] == "film_plate":
            current = source["source"]
    changed = (a["video"] != b["video"]).any(0).flatten(1).sum(1)
    for t, g in enumerate(groups):
        for i in g:
            if first <= i < end:
                rows[i]["latent"] = int(changed[t])
    _diff(rows, "file", _decode(parent), _decode(edited), canvas, first, end)
    if rgb:
        old, new = [np.load(p, mmap_mode="r", allow_pickle=False) for p in rgb]
        if any(x.shape != (n, h, w, 3) or x.dtype != np.uint8 for x in (old, new)):
            raise ToolError("need two aligned uint8 RGB arrays before encoding")
        for i in range(first, end):
            rows[i]["rgb"] = int(np.count_nonzero(old[i] != new[i]))
    if display:
        _diff(rows, "display", *display, canvas, first, end)
        if _audio(display[0]) != _audio(display[1]):
            raise ToolError("published audio timing or payload differs")
    advice = dict(held="Reject the pass with changed held states. Restore its parent.",
                  latent="Reserve every group touching the protected interval.",
                  rgb="Check decoder context at the cut and keep the existing master.",
                  file="Check VAE context and encoder drift separately. Keep a lossless master.",
                  display="Check the display maps, caption guards and export clock.")
    issues = []
    for label, message in advice.items():
        flagged = [r["frame"] for r in rows if r.get(label)]
        if flagged:
            for f in flagged:
                rows[f]["issues"].append(label)
            issues.append(dict(kind=label, frames=_spans(flagged), count=len(flagged), next_step=message))
    return dict(met=not issues, issues=issues, noise_transfers=noise_transfers, report=_save_report(rows, edited, parent), first=first, end=end,
                next_step=issues[0]["next_step"] if issues else "The requested stages match on the protected interval.",
                supplemental=[label for label, inputs in (("rgb", rgb), ("display", display)) if inputs],
                rgb_checked=bool(rgb), display_and_audio_checked=bool(display), parent_packets=video_hash(_decode(parent)),
                edited_packets=video_hash(_decode(edited)), supplemental_sha256=[digest(p) for p in (*rgb, *display)])
