"""A camera path fitted to points of the background followed across the clip, and each frame's hole a
slowly changing blend of a few registered key frames (keyed)."""
import numpy as np

from .masks import _apply, _cv, _threads, grow
from .plates import exposure, lamp


def _columns(x, y, one, z):
    return (one, z, x, y, z, z, x * x, x * y, z, one, z, z, x, y, x * y, y * y)


def _design(p, centre, scale):
    """The eight ways a homography near the identity moves the points p [K, 2] (px): [K, 2, 8] for the shift (2),
    the linear part (4) and the two perspective terms, in coordinates centred on `centre` and divided by `scale`."""
    x, y = ((np.asarray(p, np.float64) - centre) / scale).T
    return np.stack(_columns(x, y, np.ones_like(x), np.zeros_like(x)), 1).reshape(len(p), 2, 8)


def _increment(coeff, centre, scale):
    """The homography near the identity with the eight coefficients of _design."""
    a, b, c, d, e, f, g, k = coeff
    u = np.array([[scale, 0, centre[0]], [0, scale, centre[1]], [0, 0, 1.0]])
    return u @ (np.eye(3) + np.array([[c, d, a], [e, f, b], [-g, -k, 0]]) / scale) @ np.linalg.inv(u)


def _found(tr, t, s, guess=None, win=19, levels=3, agree=1.3):
    """The corners of frame t (sparse_tracks') found again in frame s by Lucas-Kanade, starting from where the
    homography `guess` (or a function of the points) puts them (default where they are): kept where the patch is
    found (error under 32), the point lands in the picture and off what is covered there, and the way back returns
    within `agree` px. Returns (p, q) [K, 2]."""
    cv2 = _cv()
    gray, dist, (h, w) = tr["gray"], tr["dist"], tr["size"]
    p = tr["points"][t]
    if guess is None or not len(p):
        q = p.copy()
    else:
        q = (guess(p) if callable(guess) else _apply(guess, p)).astype(np.float32)
    inside = lambda v: (v[:, 0] >= 0) & (v[:, 0] <= w - 1) & (v[:, 1] >= 0) & (v[:, 1] <= h - 1)
    ok = inside(q)
    p, q = p[ok], q[ok]
    if len(p) < 4:
        return p[:0], q[:0]
    args = dict(winSize=(win, win), maxLevel=levels, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    q, st, err = cv2.calcOpticalFlowPyrLK(gray[t], gray[s], p, q.copy(), **args)
    ok = (st.ravel() > 0) & inside(q) & (err.ravel() < 32)
    p, q = p[ok], q[ok]
    ok = dist[s][q[:, 1].round().astype(int), q[:, 0].round().astype(int)] > tr["margin"] - 1
    p, q = p[ok], q[ok]
    if len(p) < 4:
        return p[:0], q[:0]
    back, st, _ = cv2.calcOpticalFlowPyrLK(gray[s], gray[t], q, p.copy(), **args)
    ok = (st.ravel() > 0) & (np.hypot(*(back - p).T) < agree)
    return p[ok], q[ok]


def sparse_tracks(frames, covered, spans=(3, 48, 4), most=2000, margin=6, limit=0.1, workers=None):
    """Points of the background followed between frames, near and far apart: corners of each frame off `covered`
    (more than `margin` px from it) found again in the next frame and in frames `spans` = (first, last, step)
    frames on by Lucas-Kanade (_found; spans None: the neighbours only). A far pair starts from where the chain of
    the neighbours' homographies puts each point and keeps those within `limit` of the frame's height of it (what
    is at another depth has slid by then, but not out of the picture). A dark clip (median under 50 of 255) is
    tracked on the root of its brightness, so the lit parts do not drown the rest. A dense flow measured on the
    frames as they are is pulled by the object and drifts when it is chained over many frames; a few hundred
    points far from the object, followed straight across thirty frames, say where the background is then.
    Returns {"near": per frame t the pairs (p, q) [K, 2] t -> t + 1, "far": a list of (t, s, p, q), "chain":
    [N, 3, 3] frame 0 -> frame t by RANSAC homographies of the neighbours, and what _found reads: "gray",
    "points" (each frame's corners), "dist" (each frame's distance from what is covered), "margin", "size"}."""
    cv2 = _cv()
    n, h, w = covered.shape
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames[:n]]
    seen_ = [g[~c] for g, c in zip(gray, covered) if not c.all()]
    if seen_ and np.median([np.median(v) for v in seen_]) < 50:
        lut = np.clip(np.sqrt(np.arange(256) * 255.0), 0, 255).astype(np.uint8)
        gray = [cv2.LUT(g, lut) for g in gray]
    dist = [cv2.distanceTransform((~c).astype(np.uint8), cv2.DIST_L2, 3) for c in covered]

    def corners(t):
        pts = cv2.goodFeaturesToTrack(gray[t], most, 0.0005, 9, mask=(dist[t] > margin).astype(np.uint8))
        return np.empty((0, 2), np.float32) if pts is None else pts.reshape(-1, 2)

    tr = {"gray": gray, "dist": dist, "margin": margin, "size": (h, w)}
    tr["points"] = _threads(corners, list(range(n)), workers)
    near = _threads(lambda t: _found(tr, t, t + 1, None, 21), list(range(n - 1)), workers)
    chain = [np.eye(3)]
    for p_, q_ in near:
        m = cv2.findHomography(p_, q_, cv2.RANSAC, 1.5)[0] if len(p_) >= 8 else None
        if m is None or not np.isfinite(m).all() or abs(np.linalg.det(m)) < 1e-7:
            m = np.eye(3)
        chain.append(m @ chain[-1])
    chain = np.array(chain)

    def far(ts):
        t, s_ = ts
        guess = chain[s_] @ np.linalg.inv(chain[t])
        p_, q_ = _found(tr, t, s_, guess, 17, 3, 1.5)
        ok = np.hypot(*(q_ - _apply(guess, p_)).T) < limit * h if len(p_) else np.zeros(0, bool)
        return (t, s_, p_[ok], q_[ok])

    pairs = []
    if spans:
        first, last, step = spans
        pairs = [(t, s_) for t in range(n) for s_ in range(t + first, min(n, t + last + 1), step)]
    tr.update(near=near, far=[f for f in _threads(far, pairs, workers) if len(f[2]) > 3], chain=chain)
    return tr


def _packed_pairs(pairs, weight):
    """Group pairs of similar length, padding only the tail of each with zero weight."""
    order = sorted(range(len(pairs)), key=lambda k: len(pairs[k][2]), reverse=True)
    first = 0
    while first < len(order):
        width = len(pairs[order[first]][2])
        if not width:
            break
        # Bound the temporary Jacobians. Even for a sparse corner set avoid
        # padding an arbitrarily long tail to the largest pair's width.
        size = max(1, min(96, 12288 // width))
        group = order[first:first+size]
        first += size
        p = np.zeros((len(group), width, 2))
        q = np.zeros_like(p)
        weights = np.zeros(p.shape[:2])
        for row, k in enumerate(group):
            t, _, x, y = pairs[k]
            p[row, :len(x)] = x
            q[row, :len(x)] = y
            weights[row, :len(x)] = 1.0 if weight is None else weight(t, x)
        yield group, p, q, weights


def _normal_blocks(m, p, q, weights, centre, scale, radius):
    """One 16 x 16 normal equation per pair, in independent rows."""
    m = m[:, None]
    ph = _apply(m, p)
    jac = np.stack([_apply(m, p + [1.0, 0]) - ph, _apply(m, p + [0, 1.0]) - ph], -1)
    r = q - ph
    wt = (1.0 / (1.0 + (r * r).sum(-1) / radius ** 2)) * weights
    left = np.einsum("kij,kjl->kil", jac.reshape(-1, 2, 2), _design(p.reshape(-1, 2), centre, scale))
    right = _design(q.reshape(-1, 2), centre, scale)
    a = np.concatenate([-left, right], 2).reshape(len(p), -1, 2, 16)
    b = (a * wt[..., None, None]).reshape(len(p), -1, 16)
    d = np.einsum("bki,bkj->bij", b, a.reshape(len(p), -1, 16))
    v = np.einsum("bki,bk->bi", b, r.reshape(len(p), -1))
    return d, v


def _pairs(tracks):
    return [(t, t + 1, p, q) for t, (p, q) in enumerate(tracks["near"]) if len(p) > 3] + list(tracks["far"])


def _penalty(n, stiff=1.0, affine=False):
    delta = np.diff(np.eye(n), axis=0)
    pen = np.kron(delta.T @ delta, np.diag(np.array([18, 18, 28, 35, 28, 28, 46, 60.0]) * stiff)) \
        + np.kron(np.eye(n), np.diag([.025, .025, .1, .2, .1, .2, .35, .5]))
    if affine:
        pen += np.kron(np.eye(n), np.diag([0] * 6 + [1000] * 2))
    return pen


def path(tracks, start=None, weight=None, rounds=5, stiff=1.0, affine=False):
    """The background's motion over the whole clip, one homography per frame (frame 0 -> frame t), fitted to all
    the tracks at once (sparse_tracks'). It starts from `start` (default the chain of the neighbours' homographies)
    and every frame's matrix is moved a little, the moves changing slowly from frame to frame (`stiff` scales how
    slowly), so that each track, near or far, lands where it was found: the tracks between frames far apart close
    the loop that a chain of thirty neighbour steps leaves open by several px. Tracks that do not fit count less
    and less (a Cauchy weight, 6 px down to 2 over the `rounds`): what moves on its own, or lies at another depth
    than most, does not pull the fit. weight: a function (t, p) -> a weight in 0..1 per point of frame t (p
    [K, 2]): with it the path is that of the part of the scene the weight is high on (a facade, the ground: each
    has its own homography under a camera that travels), the rest counting only where it has no tracks. With
    affine, suppress perspective changes on a small moving layer. Returns [N, 3, 3]."""
    h, w = tracks["size"]
    out = np.array(tracks["chain"] if start is None else start, np.float64)
    n = len(out)
    centre, scale = np.array([w, h]) * 0.5, 0.55 * h
    pairs = _pairs(tracks)
    groups = list(_packed_pairs(pairs, weight))
    # Restore the original accumulation order after the length-sorted fits.
    left, right = np.array([(t, s) for t, s, _, _ in pairs], int).reshape(-1, 2).T
    used = np.unique(left)
    blocks = np.zeros((len(pairs), 16, 16))
    vectors = np.zeros((len(pairs), 16))
    pen = _penalty(n, stiff, affine)
    for it in range(rounds):
        mat, rhs = pen.copy(), np.zeros((n, 8))
        inverses = np.empty_like(out)
        inverses[used] = np.linalg.inv(out[used])
        motion = out[right] @ inverses[left]
        for idx, p, q, g in groups:
            blocks[idx], vectors[idx] = _normal_blocks(motion[idx], p, q, g, centre, scale, max(2.0, 6.0 - it))
        for t, s_, d, v in zip(left, right, blocks, vectors):
            i, j = slice(t * 8, t * 8 + 8), slice(s_ * 8, s_ * 8 + 8)
            rhs[t] += v[:8]
            rhs[s_] += v[8:]
            mat[i, i] += d[:8, :8]
            mat[j, j] += d[8:, 8:]
            mat[i, j] += d[:8, 8:]
            mat[j, i] += d[8:, :8]
        c = np.linalg.solve(mat, rhs.ravel()).reshape(-1, 8)
        out = np.array([_increment(k, centre, scale) @ m for k, m in zip(c, out)])
    return out @ np.linalg.inv(out[0])                               # frame 0 is where the path starts


def local_paths(frames, covered, hole=None, cell=0.22, near=0.14, floor=0.003, tracks=None, workers=None):
    """The background's motion where the object stands, part by part: the path of the whole background (path')
    and, on a grid of places `cell` of the frame's height apart, laid over the scene as the middle frame sees it
    and carried into every frame by that path, the path of what lies round each place: the same fit with each
    track weighted by how near the place it is (1 / (1 + (d / (`near` * height))^2)^2, never under `floor`, so
    a place with nothing tracked beside it falls back on the whole). A camera that travels moves a facade, the
    road before it and the far side of the street each by its own homography; one motion for all of them, or the
    flow round the hole spread smoothly across it, brings the wall behind a standing figure in a few px off, and
    more with every frame it is carried. Only the places some frame's `hole` (default `covered`) comes near are
    fitted. Returns {"whole": [N, 3, 3], "ref": the middle frame, "origin": (x, y), "cell": px, "grid": int
    [rows, cols] (the index of each place's path, -1 for none), "paths": [K, N, 3, 3]}."""
    n, h, w = covered.shape
    hole = covered if hole is None else hole
    tracks = sparse_tracks(frames, covered, workers=workers) if tracks is None else tracks
    whole = path(tracks)
    ref = n // 2
    to_ref = [np.linalg.inv(m @ np.linalg.inv(whole[ref])) for m in whole]      # frame t -> the middle frame
    step = cell * h
    spots = []
    for t in range(n):
        ys, xs = np.nonzero(hole[t][::8, ::8])
        if len(ys):
            m = _apply(to_ref[t], np.stack([xs * 8.0, ys * 8.0], 1))
            spots.append(m[np.isfinite(m).all(1) & (np.abs(m) < 20 * max(h, w)).all(1)])
    if not spots or not len(np.concatenate(spots)):
        return {"whole": whole, "ref": ref, "origin": (0.0, 0.0), "cell": step, "grid": -np.ones((1, 1), int),
                "paths": np.zeros((0, n, 3, 3))}
    spots = np.concatenate(spots)
    lo = np.floor(spots.min(0) / step).astype(int)
    hi = np.floor(spots.max(0) / step).astype(int) + 1
    grid = -np.ones((hi[1] - lo[1] + 1, hi[0] - lo[0] + 1), int)
    cells = np.floor(spots / step).astype(int) - lo
    for dy in (0, 1):
        for dx in (0, 1):
            grid[cells[:, 1] + dy, cells[:, 0] + dx] = 0
    nodes = np.argwhere(grid == 0)
    grid[nodes[:, 0], nodes[:, 1]] = np.arange(len(nodes))
    sigma = near * h

    def one(k):
        at = (nodes[k][::-1] + lo) * step                             # the place, in the middle frame
        here = [_apply(np.linalg.inv(m), at[None])[0] for m in to_ref]     # and in each frame
        by = lambda t, p: 1.0 / (1.0 + ((p - here[t]) ** 2).sum(1) / sigma ** 2) ** 2
        # of the points far from the place (the many: they only hold the fit where nothing is near) one in
        # eight is read, counted eight times
        def wt(t, p):
            v = by(t, p)
            return np.where(v > 0.02, v, 8 * np.maximum(v, floor))

        def thin(t, p, q):
            keep = (by(t, p) > 0.02) | (np.arange(len(p)) % 8 == 0) if len(p) else np.zeros(0, bool)
            return p[keep], q[keep]

        sub = dict(tracks, near=[thin(t, p, q) for t, (p, q) in enumerate(tracks["near"])],
                   far=[(t, s_) + thin(t, p, q) for t, s_, p, q in tracks["far"]])
        return path(sub, whole, wt)

    # The global fit and the grid stay identical. Only the many independent local fits can move.
    from ..runtime.env import ENV
    paths = None
    if ENV.CAMERA_CUDA.value == 1 and (cell, near, floor) == (0.22, 0.14, 0.003):
        from . import _camera_cuda
        paths = _camera_cuda.local_fits(tracks, whole, to_ref, (nodes[:, ::-1] + lo) * step, sigma, floor)
    if paths is None:
        paths = _threads(one, list(range(len(nodes))), workers)
    return {"whole": whole, "ref": ref, "origin": (float(lo[0] * step), float(lo[1] * step)), "cell": step,
            "grid": grid, "paths": np.asarray(paths)}


def path_at(local, i, j, pts):
    """Where local_paths' motion takes the points pts [K, 2] of frame i in frame j, as displacements [K, 2]: per
    point the paths of the four places round it (found through the whole background's path, so a place of the
    scene keeps its paths from frame to frame), blended by how near each is; the whole background's path where
    no place was fitted."""
    return _path_sampler(local, i, pts)(j)


def _path_sampler(local, i, pts):
    """Prepare interpolation once for the same source points and many destination frames."""
    pts = np.asarray(pts, np.float64)
    whole, grid = local["whole"], local["grid"]
    back = np.linalg.inv(whole[i])
    if not len(local["paths"]) or not len(pts):
        return lambda j: _apply(whole[j] @ back, pts) - pts
    m = _apply(whole[local["ref"]] @ back, pts)
    g = (m - np.array(local["origin"])) / local["cell"]
    g = np.where(np.isfinite(g), g, -10.0)
    gx, gy = np.floor(g[:, 0]).astype(int), np.floor(g[:, 1]).astype(int)
    fx, fy = g[:, 0] - gx, g[:, 1] - gy
    rows, cols = grid.shape
    # Nearby pixels use the same four paths. Sort once and accumulate on
    # contiguous views, restoring the caller's order once per destination.
    ok = (gx >= -1) & (gx < cols) & (gy >= -1) & (gy < rows)
    key = np.where(ok, (gy + 1) * (cols + 1) + (gx + 1), -1)
    order = np.argsort(key, kind="stable")
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(key[order]))]
    spans = [slice(a, b) for a, b in zip(starts, np.r_[starts[1:], len(pts)])]
    p, fx, fy = pts[order], fx[order], fy[order]
    gx, gy = gx[order[starts]], gy[order[starts]]
    cells, total, inverse = [], np.zeros(len(p)), {}
    for dy in (0, 1):
        for dx in (0, 1):
            wt = (fx if dx else 1 - fx) * (fy if dy else 1 - fy)
            for sel, x, y in zip(spans, gx + dx, gy + dy):
                if 0 <= x < cols and 0 <= y < rows and (c := grid[y, x]) >= 0:
                    if c not in inverse:
                        inverse[c] = np.linalg.inv(local["paths"][c][i])
                    cells.append((c, sel, wt[sel, None]))
                    total[sel] += wt[sel]
    rest = (1 - total)[:, None]

    def at(j):
        out = np.zeros_like(p)
        moves = {c: local["paths"][c][j] @ inv for c, inv in inverse.items()}
        for c, sel, weights in cells:
            out[sel] += weights * (_apply(moves[c], p[sel]) - p[sel])
        result = np.empty_like(p)
        result[order] = out + rest * (_apply(whole[j] @ back, p) - p)
        return result

    return at


def path_flow(local, i, j, box):
    """path_at' as a flow [bh, bw, 2] on the box (x, y, bw, bh) of frame i."""
    x0, y0, bw, bh = box
    xs, ys = np.meshgrid(np.arange(x0, x0 + bw, dtype=np.float64), np.arange(y0, y0 + bh, dtype=np.float64))
    return path_at(local, i, j, np.stack([xs.ravel(), ys.ravel()], 1)).reshape(bh, bw, 2).astype(np.float32)


def path_flows(camera, size):
    """The flow between neighbouring frames that a camera's path alone gives (camera: [N, 3, 3], frame 0 ->
    frame t; size: (h, w)), forward, [N - 1, H, W, 2]: what exposure' and lamp' read the frames' light along
    when no dense flow was measured."""
    h, w = size
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    pts = np.stack([xs.ravel(), ys.ravel()], 1)
    return np.stack([(_apply(camera[i + 1] @ np.linalg.inv(camera[i]), pts) - pts).reshape(h, w, 2).astype(np.float32)
                     for i in range(len(camera) - 1)])


def key_frames(chain, covered, spacing=8.0):
    """The frames a fill takes its pixels from, the same ones for every frame of the clip: spread evenly along how
    much the picture changes, about one per `spacing` of it, a frame counting 1, plus a tenth of the px its
    background moves (chain: sparse_tracks', at most 2), plus a twentieth of the px the covered area's outline
    shifts (at most 1); never fewer than six, the first and the last frame among them. With the sources fixed,
    the fill of neighbouring frames comes from the same pictures and changes only by their weights."""
    n, h, w = covered.shape
    if n < 2:
        return list(range(n))
    ys, xs = np.mgrid[0:h:20, 0:w:20]
    p = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float64)
    step = []
    for t in range(n - 1):
        moved = float(np.median(np.hypot(*(_apply(chain[t + 1] @ np.linalg.inv(chain[t]), p) - p).T)))
        edge = max(1, int((grow(covered[t], 1) & ~covered[t]).sum()))
        step.append(1 + min(moved / 10, 2) + min((covered[t] != covered[t + 1]).sum() / edge / 20, 1))
    along = np.cumsum([0.0] + step)
    count = min(n, 1 + max(5, int(round(along[-1] / spacing))))
    at = np.interp(np.linspace(0, along[-1], count), along, np.arange(n))
    return sorted(set(at.round().astype(int).tolist()))


def _mesh(p, r, nodes, limit, scale):
    """What the points p [K, 2] are off by (r [K, 2], px), read at the `nodes` [M, 2]: per node a plane fitted to
    the points' r, each weighted by how near the node it lies (1 / (1 + (d / scale)^2)^2) and by how small its r is
    against `limit`, held towards zero where few points are near, and fitted once more with the points that do
    not agree with the first fit counted down (a Cauchy weight at 0.23 of `limit`): what stands at another depth
    than the node's surroundings does not pull it. Returns the planes' values at the nodes [M, 2]."""
    nodes = np.asarray(nodes, np.float64)
    if len(p) < 6:
        return np.zeros_like(nodes)
    p, r = np.asarray(p, np.float64), np.asarray(r, np.float64)
    small = np.exp(-((r / limit) ** 2).sum(1) * 0.35)
    hold = np.diag([0.45, 3.0, 3.0])
    out = []
    for j in range(0, len(nodes), 128):
        d = (p[None] - nodes[j:j + 128, None]) / scale                     # [m, K, 2]
        wt = small[None] / (1 + (d * d).sum(2)) ** 2
        u = np.concatenate([np.ones_like(d[..., :1]), d], 2)                # [m, K, 3]: 1, dx, dy

        def fit(wgt):
            b = u * wgt[..., None]
            return np.linalg.solve(np.einsum("mki,mkj->mij", b, u) + hold, np.einsum("mki,kj->mij", b, r))   # [m, 3, 2]

        rest = np.einsum("mki,mij->mkj", u, fit(wt)) - r
        out.append(fit(wt / (1 + (rest ** 2).sum(2) / (limit * 0.23) ** 2))[:, 0, :])
    return np.concatenate(out)


def keyed(frames, hole, covered=None, tracks=None, out_frames=None, spacing=8.0, decay=6.0, cell=40, clear=(3.5, 18.0),
          light=(0.077, 0.024), cap=20.0, crisp=0.18, least=0.004, loop=True, parts=False, exposed=True, lit=True,
          workers=None):
    """Each frame's hole filled from the same few key frames of the clip (key_frames'), every one of them brought
    onto the frame on its own and all of them blended. A key frame comes on by the camera's path (path': one
    homography per frame fitted to points of the background followed across the whole clip, off what is covered;
    `loop` False: the chain of the neighbours' homographies alone; `parts`: local_paths', the path of each part
    of the scene round the hole, for a camera that travels past a facade and the ground before it), and then by
    a mesh: the frame's corners are looked for in the key frame itself, starting from where the path puts them,
    and what they are off by (depth: a facade, the road before it, each slides its own way) is read at nodes `cell`
    px apart round the hole (_mesh) and added between them (`cell` 0: no mesh). No motion is measured inside the
    hole and none is chained through it frame by frame: the two things that bring a wall in a few px off. The key
    frames are blended with weights that change slowly: e^(-frames apart / `decay`) (measured from the nearest key
    frame that shows the place), times how clear of what is covered the place lies in the key frame (`clear`: from
    0 at 3.5 px to 1 at 18 px more, squared), times a taper towards the key frame's border. No frame picks a winner, so nothing switches from one frame to the
    next. Each key frame is set to this frame's light before it is blended: its exposure (`exposed`: exposure')
    and the light the camera carries over the picture (`lit`: lamp'; a lamp pool makes a piece of ground three
    times as bright where it lies under it), both read along the path. The blend is then matched to the frame
    round the hole: what the frame differs by from the blend there (capped at `cap` grey levels) is carried into
    it, smoothed over `light` of the frame's height, wide then narrow; and what the blending softened is given
    back (`crisp` of the detail under 1.2 px). A place is known
    where the weights reach `least`. covered: what is not background, in every frame it is read from (default the
    hole). tracks: sparse_tracks', if made already. Returns (fill float32 [n, H, W, 3], known bool [n, H, W],
    apart int16 [n, H, W]: how many frames off the nearest key frame that shows each place is, -1 for none: a
    place under an object the camera follows is shown only by a key frame far off, and the path is least sure
    there), n = out_frames."""
    cv2 = _cv()
    n_all, h, w = hole.shape
    n = n_all if out_frames is None else out_frames
    covered = hole if covered is None else covered | hole
    tr = sparse_tracks(frames, covered, spans=(3, 48, 4) if loop else None, workers=workers) if tracks is None else tracks
    local = None
    if parts:
        local = parts if isinstance(parts, dict) else local_paths(frames, covered, hole, tracks=tr, workers=workers)
        cam = local["whole"]
    else:
        cam = path(tr) if loop else tr["chain"]
    keys = key_frames(tr["chain"], covered, spacing)
    dist = tr["dist"]
    gain = pool = None
    if exposed or lit:
        along = path_flows(cam, (h, w))
        gain = exposure(frames, along, covered) if exposed else None
        pool = lamp(frames, along, covered, light=gain) if lit else None
        del along
    fill, known = frames[:n].astype(np.float32), np.zeros((n, h, w), bool)
    apart = np.full((n, h, w), -1, np.int16)
    ramp = lambda v: np.clip(v, 0.0, 1.0)
    pad = int(round(0.075 * h))

    def blur(a, sigma):
        return cv2.GaussianBlur(a, (0, 0), sigma)

    def one(t):
        x, y, bw, bh = cv2.boundingRect(hole[t].astype(np.uint8))
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)
        bw, bh = x1 - x0, y1 - y0
        xs, ys = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
        grid = np.stack([xs, ys], -1)
        nodes = cv2.resize(grid, (max(3, bw // max(cell, 1)), max(3, bh // max(cell, 1))), interpolation=cv2.INTER_AREA)
        flat = grid.reshape(-1, 2)
        acc, lead = np.zeros((bh, bw), np.float32), np.full((bh, bw), -1.0, np.float32)
        col = np.zeros((bh, bw, 3), np.float32)
        sample = _path_sampler(local, t, flat) if local is not None else None
        for s in sorted(keys, key=lambda j: abs(j - t)):
            if s == t:
                continue
            m = cam[s] @ np.linalg.inv(cam[t])
            at = _apply(m, nodes.reshape(-1, 2))
            if np.minimum.reduce([at[:, 0], at[:, 1], w - 1 - at[:, 0], h - 1 - at[:, 1]]).max() < -0.1 * h:
                continue                                             # the key frame does not show this part at all
            to = (lambda v: _apply(m, v)) if local is None else (lambda v: v + path_at(local, t, s, v))
            q = (flat + sample(s) if sample is not None else to(flat)).reshape(bh, bw, 2).astype(np.float32)
            p_, q_ = _found(tr, t, s, to, 19, 2) if cell else (flat[:0], flat[:0])
            if len(p_) >= 6:
                r = q_ - to(p_)
                limit = min(0.045 * h, 3 + abs(s - t) * 0.6)
                ok = np.hypot(*r.T) < limit
                if ok.any() and np.median(np.hypot(*r[ok].T)) >= 0.6:   # under that the path alone is as good
                    off = _mesh(p_[ok], r[ok], nodes.reshape(-1, 2), limit, 0.14 * h).reshape(nodes.shape)
                    q += cv2.resize(off.astype(np.float32), (bw, bh), interpolation=cv2.INTER_CUBIC)
            edge = np.minimum.reduce([q[..., 0], q[..., 1], w - 1 - q[..., 0], h - 1 - q[..., 1]])
            d = cv2.remap(dist[s], q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            c = ramp((d - clear[0]) / clear[1]) ** 2 * ramp((edge + 0.2) / (0.11 * h)) ** 2 * (edge >= 0)
            lead = np.where((lead < 0) & (c > 0), abs(s - t), lead)       # the nearest key frame that shows it
            wt = c * np.exp(-np.maximum(abs(s - t) - lead, 0) / decay)
            if not wt.any():
                continue
            b = cv2.remap(frames[s], q[..., 0], q[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            b = b.astype(np.float32)
            if gain is not None:
                b *= np.exp(gain[t] - gain[s]).astype(np.float32)
            if pool is not None:
                there = cv2.remap(pool, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                b *= np.exp(pool[y0:y1, x0:x1] - there)[..., None]
            col += b * wt[..., None]
            acc += wt
        have = acc >= least
        col = col / np.maximum(acc, 1e-9)[..., None]
        own = frames[t][y0:y1, x0:x1].astype(np.float32)
        ring = ramp((dist[t][y0:y1, x0:x1] - 1) * 0.4) * have         # this frame's background, where the blend has it
        if ring.sum() > 16:
            for share in light:
                e = np.clip(own - col, -cap, cap) * ring[..., None]
                col = col + blur(e, share * h) / (blur(ring, share * h)[..., None] + 0.025)
        if crisp:
            col = col + crisp * (col - blur(col, 1.2))
        inside = hole[t][y0:y1, x0:x1]
        got = inside & have
        fill[t][y0:y1, x0:x1][got] = np.clip(col, 0, 255)[got]
        known[t][y0:y1, x0:x1] = got
        apart[t][y0:y1, x0:x1][got] = lead[got]

    _threads(one, [t for t in range(n) if hole[t].any()], workers)
    return fill, known, apart
