# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Fresh, stateless decision turns. Keep the edit workspace and its proof, not the chat history."""
import base64
import io
import json
import os

from freedirector.harness import ToolError


def _view(session, target):
    """Resolve only session artifacts. Previews do not grant delivery rights."""
    state = session._review_state()
    if target in session.jobs:
        if target in state["job_exports"]:
            return state["job_exports"][target][0], None
        _, path, _, error = session._confined_job_video(target, need_sha=False)
        if error:
            return None, None
        return path, session._expected_render_span(target)
    takes = getattr(session.video, "takes", None)
    if takes and target in takes.names():
        target = takes.file(target)
    if target not in session.made or os.path.realpath(target) != target:
        return None, None
    if target in session.exported:
        return target, None
    # Never show a working grid's replicated tail as the end of the edit.
    handle = getattr(session.video, "layer_exports", {}).get(target)
    if handle:
        bound = session.video.handles.read(handle)["value"]
        if bound.get("layer_video") == target:
            return target, (bound["start"], bound["frames"])
    return target, None


def _strip(path, interval=None):
    """One small filmstrip for a video file, including the last two real frames. No new export or render."""
    import av
    from PIL import Image, ImageOps
    from freedirector.video_agent.session.takes import review_frames

    try:
        if not path or os.path.realpath(path) != path or not os.path.isfile(path):
            return None
        with av.open(path) as movie:
            first, count = interval or (0, movie.streams.video[0].frames)
            if not count:
                return None
            indices = [first + i for i in review_frames(count)]
            strip = Image.new("RGB", (288 * len(indices), 162))
            copied = 0
            for i, frame in enumerate(movie.decode(video=0)):
                if i == indices[copied]:
                    strip.paste(ImageOps.pad(frame.to_image(), (288, 162)), (288 * copied, 0))
                    copied += 1
                    if copied == len(indices):
                        break
            if copied != len(indices):
                return None
        buf = io.BytesIO()
        strip.save(buf, format="JPEG", quality=90)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except (OSError, ValueError, TypeError, IndexError, KeyError, ToolError, av.error.FFmpegError):
        # A missing preview is not a failed edit. Finish checks the actual bytes.
        return None


def _preview(session, target):
    """One small filmstrip per option, including the last two real frames. No new export or render."""
    try:
        path, interval = _view(session, target)
    except (OSError, ValueError, TypeError, IndexError, KeyError, ToolError):
        return None
    return _strip(path, interval)


def _source_preview(session):
    """One small filmstrip for a generated take's confined original video, or None."""
    a = getattr(session, "a", None)
    take = getattr(a, "take", None)
    box = getattr(session, "video", None)
    if (getattr(a, "video", None) or not isinstance(take, str) or not take
            or getattr(a, "code", False) or getattr(a, "plan_only", False) or getattr(a, "tools", None)
            or getattr(box, "direct", False)
            or getattr(getattr(box, "planner", None), "origin", None) != "generated"):
        return None
    try:
        _, path, _, error = session._confined_job_video(take, need_sha=False)
    except (AttributeError, OSError, ValueError, TypeError, ToolError):
        return None
    if error:
        return None
    return _strip(path)


def with_source_overview(messages, session):
    """Attach a confined source filmstrip to a generated take's opening user turn."""
    from freedirector.agent import append_user, pictured

    a = getattr(session, "a", None)
    if (not getattr(a, "finish_edit", False)
            or getattr(a, "keep_images", None) == 0
            or getattr(a, "dry_run_only", False)
            or any(pictured(m) for m in messages)):
        return messages
    source_url = _source_preview(session)
    if not source_url:
        return messages
    out = list(messages)
    append_user(out, dict(role="user", content=[
        dict(type="text", text="Original source (reference only, not an option):"),
        dict(type="image_url", image_url={"url": source_url}),
    ]))
    return out


def fresh(opening, session, checks, reason):
    """Only the initial system, brief and source overview survive a rollover."""
    from freedirector.agent import append_user, pictured

    messages = list(opening)
    if not checks.candidates:
        append_user(messages, dict(role="user", content=(
            "Fresh editing session. There is no deliverable edit yet. Start the edit again from the "
            "original request. Do not finish without an edited result.")))
        return messages
    parts = [dict(type="text", text=(
        f"Selection only ({reason}). No more editing. Compare the options below with the original request "
        "and source, including motion, background continuity, edges, contacts and the ending. "
        "Checks are local evidence only. Even if all options have defects, call finish with the best "
        "listed final_run exactly as given (one finish per reply), and confirm after an export comparison "
        "if asked. Report remaining defects. Do not invent another path."))]
    images_enabled = getattr(getattr(session, "a", None), "keep_images", None) != 0
    if images_enabled and not any(pictured(m) for m in opening):
        source_url = _source_preview(session)
        if source_url:
            parts.append(dict(type="text", text="Original source (reference only, not an option):"))
            parts.append(dict(type="image_url", image_url={"url": source_url}))
    for target in checks.candidates:
        met, score = checks.evidence.get(target, (None, None))
        url = _preview(session, target) if images_enabled else None
        info = dict(final_run=target, local_check=met, preview=bool(url))
        if score is not None:
            info["local_score"] = score
        parts.append(dict(type="text", text=json.dumps(info)))
        if url:
            parts.append(dict(type="image_url", image_url={"url": url}))
    append_user(messages, dict(role="user", content=parts))
    return messages
