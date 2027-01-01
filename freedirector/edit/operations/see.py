# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Looking at videos before and after an edit: open a take or a clip from outside, find an object or ground one named
in words, show frames, ask about frames, compare two videos, check a run's seams. None of these renders. Each goes
through the harness's tool for the work (checked against its schema, and recorded in the session's program when one is
traced)."""
from freedirector.edit.execution import session
from freedirector.edit.execution.session import EditError
from freedirector.edit.values import Box, Found, Grounded, Run, Shot, Take, Video, corners, job_of, span
from freedirector.edit.execution.calls import call
from freedirector.harness import client

FPS = 24


def open_take(take_id):
    """Open a take (or an imported clip) to edit.

    Args:
        take_id: its job id, as the session names it.

    Returns:
        Take: its id, prompt, shots (each a Shot: number, start, end and the prompt's text for it, from the cuts
        found on its frames matched to the prompt's shot list), seconds, width, height and fps.

    Example:
        >>> take = open_take("source_take")
        >>> take.shot(2)
        Shot(number=2, start=0.667, end=1.583, text='...')
    """
    rec = client.record(take_id)
    if rec is None:
        raise EditError(f"no job {take_id}: give the id of a take or a run of this session")
    width, height, frames = rec["canvas"]
    outside = rec["job"].get("kind") == "import"
    if outside:
        print(f"Imported clip {take_id}. In words, a removal uses remove_by_layers, which draws only what no frame "
              "shows (route=\"repair\" redraws the whole place), a replacement and a restyle restyle_by_repair, drawn in "
              "the object's own place (route=\"draft\" for the draft, shape=\"new\" for an outline of its own), and a "
              "recolour restyle_by_draft. Each take is looked at beside the original (with automatic retries only when "
              "tries > 1); watch the video for its motion.")
    found = call("find_shots", {"job": take_id})
    for warning in found.get("warnings", []):
        print(f"open_take: {warning}")
    shots = tuple(Shot(s["shot"], s["start"], s["end"], s.get("text") or "") for s in found["shots"])
    return Take(take_id, client.prompt_of(take_id), shots, round(frames / FPS, 3), width, height, FPS, outside)


def open_video(path, prompt, frames=141, width=960, height=544, start=0.0, noise_from=None):
    """Bring a clip from outside in as a take to edit (the model's latents of its frames).

    Args:
        path: the video file (in the home's takes or web folder, or a clip of yours: write_video), or a take or a
            run, whose own video it brings in (a few shots clip() cut out, with noise_from that clip).
        prompt: the clip written out as a generation prompt: each person's clothes, pose and gaze, each object's
            state, the camera and the light (the model renders what the words say).
        frames: video frames to take (17n + 5: 141 is 5.9 s), width and height (multiples of 32).
        start: the second of the file it starts at.
        noise_from: a take whose noise it shares (an edited version of the same clip).

    Returns:
        Take of the imported clip.
    """
    path = client.video(path.id) if isinstance(path, Video) else path
    res = call("import_video", {"path": path, "prompt": prompt, "frames": frames, "width": width, "height": height,
                                "start_s": start, "noise_from": job_of(noise_from) if noise_from else None},
               dry_run=session.current().dry_run)
    if res.get("dry_run"):
        return Take(res["job"], prompt, (Shot(1, 0.0, round(frames / FPS, 3)),), round(frames / FPS, 3), width,
                    height, FPS, True)
    return open_take(res["job"])


def find(video, query, when=None, every=4, threshold=0.3):
    """Find an object in a take or a run: the detector's boxes at sampled seconds.

    Args:
        video: a Take, a Run or a job id.
        query: the object in the detector's words ("person"; several at once: "man. woman."). A narrow query
            ("hooded person") can box someone else: show the crop.
        when: a Shot or [t0, t1] to look in (default the whole video).
        every: one sample every this many frames (default 4); a `when` between two samples gives its middle frame.
        threshold: the least score a box keeps (default 0.3).

    Returns:
        Found: found.boxes {second: [Box, ...]} best first; found.shown (the share of samples with a box),
        found.span ([first, last] second seen); found.at(t, tol), found.leftmost(t), found.rightmost(t),
        found.largest(t), found.best(t), found.nearest(x, y, t) and found.count() pick from them. A Box has x0, y0,
        x1, y1 (fractions of the frame), score, t, center, point ([x, y, t]: an action's `at`), grown(by) and
        region(when).

    Example:
        >>> people = find(take, "person", take.shot(2))
        >>> runner = people.nearest(0.146, 0.555, 0.71)     # the box nearest that point, at the sample nearest 0.71 s
        >>> runner.point                                    # [x, y, t]: an action's `at`
    """
    res = call("detect", {"video": job_of(video), "query": query, "every": every, "threshold": threshold,
                          "time": span(when)})
    return Found(query, {s["t"]: [Box(*b[:5], s["t"]) for b in s["boxes"]] for s in res["samples"]})


def ground(video, words, when=None, query=None, group=None, judge=None):
    """Find an object named in words in a take or a run, shot by shot, and check the find before anything is edited:
    the detector's boxes (of Qwen3-VL's word for the thing), each asked about by Qwen3-VL; the words' place in the
    frame ("on the left", "the second from the right", "nearest the camera") or one numbered question picks among
    several; then the object, followed through its shot, is asked about again at two other times. With
    judge="agent" you pick and check it yourself, Qwen3-VL asked nothing: each shot's boxes at three times are shown
    numbered, a sheet per frame, and the Grounded's pending says what is yours to decide (pick, then confirm or reject).

    Args:
        video: a Take, a Run or a job id.
        words: the object as a person names it ("the hooded runner on the left, in front of the parked car";
            several: "the running couple").
        when: a Shot, [t0, t1] or a list of them to look in (default every shot).
        query: the detector's word, when Qwen3-VL's (with judge="agent", the words' head) misses it.
        group: the words name several (default from the words).
        judge: who picks the object and checks it along its track: "qwen3-vl", or "agent" (you, by looking) where
            Qwen3-VL is weak: several similar objects, a small or occluded object, a part of a person (a garment, a
            headband). Default the session's: "agent" where a model writes the code, else "qwen3-vl".

    Returns:
        Grounded: .at (its points: an action's `at`), .when (the shots it is in), .verified (confirmed in each),
        .ambiguous (the words fit two and nothing settled it), .warnings, .shots (per shot what was found and how),
        .show(), and with judge="agent" .pending, .pick(), .confirm() and .reject(). An action takes it as what, in
        place of words=: remove(take, g).

    Example:
        >>> runner = ground(take, "the hooded runner on the left, in front of the parked car", judge="qwen3-vl")
        >>> runner.verified, runner.at
        >>> cone = ground(take, "the orange traffic cone", judge="agent")    # its sheets, shown after this code
        >>> cone = cone.pick(1, shot=1)                                     # then: its track's frames, shown
        >>> run = remove(take, cone.confirm(shot=1))                        # then, once they show the cone
    """
    judge = judge or session.current().judge or "qwen3-vl"
    if judge not in ("qwen3-vl", "agent"):
        raise EditError(f"ground: judge is \"qwen3-vl\" or \"agent\", not {judge!r}")
    one = isinstance(when, Shot) or (isinstance(when, (list, tuple)) and len(when) == 2
                                     and all(isinstance(v, (int, float)) for v in when))
    shots = None if when is None else [span(w) for w in ([when] if one else when)]
    args = {"video": job_of(video), "words": words, "query": query, "shots": shots, "group": group,
            "judge": "agent" if judge == "agent" else None}
    res = call("ground", {k: v for k, v in args.items() if v is not None})
    records = tuple(res["shots"])
    if judge == "agent":                 # each shot by its number, as pick, confirm and reject take it
        video = video if isinstance(video, Video) else open_take(video)
        records = tuple({**s, "number": video.shot_at((s["shot"][0] + s["shot"][1]) / 2).number} for s in records)
    g = Grounded(words, res["query"], res["group"], records, tuple(res.get("warnings", ())), res.get("context"),
                 job_of(video))
    if judge == "agent":
        g.show()
    return g


def followed(video, words, query, window, points):
    """The ground tool's record of the boxes at `points` the agent picked in the shot `window`, each followed through
    it and drawn there and at two other times (judge "agent"): Grounded.pick's call."""
    return call("ground", {"video": video, "words": words, "query": query, "shots": [window], "judge": "agent",
                           "pick": points})["shots"][0]


def show(video, times=None, ref=None, crop=None, scale=None):
    """Show frames of a take or a run (you see them after this code runs): one row, with ref a row of the
    reference (the take) above it at the same seconds.

    Args:
        video: a Take, a Run or a job id.
        times: up to 12 seconds (default six spread over it).
        ref: the reference row above (a Take, a Run or an id).
        crop: a Box or [x0, y0, x1, y1] cut out of every frame, at full size unless scale is given.
        scale: each tile's size against the frame (default 1 with a crop, else 0.5).

    Returns:
        The sheet's path.

    Example:
        >>> show(run, [0.8, 1.2], ref=take, crop=left.grown(0.1))
    """
    res = call("frames", {"video": job_of(video), "ref": job_of(ref) if ref else None, "times": times,
                          "crop": corners(crop) if crop is not None else None, "scale": scale})
    session.current().show(res["sheet"])
    return res["sheet"]


def ask(video, question, times=None, against=None, yes_no=False, crop=None):
    """Ask Qwen3-VL about frames of a take or a run.

    Args:
        video: a Take, a Run or a job id.
        question: the question; with against, say which image is which ("The first image is the original, the
            second the edit.").
        times: seconds to ask at (default three spread over it).
        against: another video (the take) whose frame at each time goes first.
        yes_no: ask for the probability of yes instead of a sentence.
        crop: optional Box or [left, top, right, bottom] in fractions of each frame.

    Returns:
        A list, one per time: {"t", "p_yes"} with yes_no, else {"t", "answer", "number"} (the first number in the
        answer, or None).

    Example:
        >>> ask(run, "Is there a person in front of the parked car?", times=[0.8, 1.2], yes_no=True)
        [{'t': 0.8, 'p_yes': 0.02}, {'t': 1.2, 'p_yes': 0.01}]
    """
    res = call("ask", {"video": job_of(video), "question": question, "times": times,
                       "crop": corners(crop) if crop is not None else None,
                       "mode": "yes_no" if yes_no else "text", "against": job_of(against) if against else None})
    return res["answers"]


def compare(original, edited):
    """How much an edit changed: the share of pixels changed overall and in each second, and the PSNR.

    Args:
        original: the take (a Take, a Run or a job id).
        edited: the run.

    Returns:
        {"changed", "changed_per_second", "psnr_db"}: a change outside the edit's seconds is one the request did
        not ask for.

    Example:
        >>> compare(take, run)["changed_per_second"]
        [0.0, 0.035, 0.001]
    """
    res = call("compare", {"original": job_of(original), "edited": job_of(edited), "mask": "none", "video": False})
    return res["edited_vs_original"]


def seams(edited, original=None):
    """The seams an edit left at its region's border (cells whose colour jumps against the original's).

    Args:
        edited: the run (a layer chain's, its id the mp4 it finished, is checked on the repair under it: take_job).
        original: the take (default the run's source).

    Returns:
        The check's numbers: seam_excess, the largest cut's colour difference, the cut cells, and a margin to
        re-render if a seam shows (fix's `margin`).
    """
    under = edited.checks.get("take_job") if isinstance(edited, Run) else None
    return call("check_seams", {"edited": under or job_of(edited), "original": job_of(original) if original else None})
