# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The bottom level: `job`, one worker job of any kind the worker runs, written in the worker's own format
(freedirector/worker.py's header gives every kind and field), for what no other tool's parameters reach. The job goes to
the worker as written, with the harness's guards round it: its kind one the worker runs, the job ids it names
finished jobs, the files it names data files that exist (absolute paths, their digests in the job so a changed file
is a new job), a region that holds a latent cell, phrases that are words of its prompt, no field that reads a file
made outside the sandbox (the external stage). The worker reads each file as data, never as code."""
import hashlib
import json
import os

from freedirector.vision import maskspec
from freedirector.harness import client
from freedirector.harness import schema as S
from freedirector.harness import tools as T
from freedirector.harness.registry import ToolError, tool, validate

KINDS = ("generate", "explore", "branch", "harmonize", "recanvas", "repair", "maskview", "latent_edit", "analyze",
         "early_check", "decode_steps", "import", "clip")                  # freedirector.worker.KINDS
RENDER_KINDS = ("generate", "explore", "branch", "harmonize", "recanvas", "repair", "latent_edit")   # they denoise
SOURCED = ("harmonize", "recanvas", "repair", "maskview", "latent_edit", "analyze", "early_check", "decode_steps",
           "clip")                                                         # the kinds that need a source
STATED = ("generate", "explore", "branch", "repair")                       # freedirector.worker.STATED
JOB_IDS = ("donor", "source", "resume_from", "noise_from", "from", "probe_from", "target_from", "job")   # fields naming a job
ARRAYS = ("file", "latent_file")                                           # fields naming an array file
FILES = (*ARRAYS, "path", "video")                                         # and a video's (import, insert)
TEXTS = ("prompt", "source_prompt", "phrase")                              # fields holding words
LISTS = ("record", "edits", "region_bias", "reweight")                     # fields holding a list
MASKED = ("donor_mask", "mask", "region", "exclude", "subject", "blur_mask", "with")     # fields holding a worker mask
STAGED = ("stage", "init_stage", "hold_stage")
MAX_FILE = 2 ** 30                                                         # freedirector.worker.MAX_FILE
SPEC = {"type": "object", "required": ["kind"], "properties": {
    "kind": {"type": "string", "enum": list(KINDS)},
    "id": {"type": "string", "description": "the job's id (or the id parameter); default derived from its content"}},
    "description": "the job in the worker's format (freedirector/worker.py's header: each kind's fields, the mask form, "
                   "state); every field the worker reads is passed on as written"}


def rendering(name, args):
    """Whether a call of tool `name` on `args` renders, for a session's cap: a render or a chain of them (jobs.RENDERS,
    chains.CHAINS), or a job of a kind that denoises (a spec that is not a job's yet counts until refused)."""
    from freedirector.harness.jobs import RENDERS, queues_job     # not at the top: jobs registers status and wait, listed after job
    from freedirector.harness.composition.chains import CHAINS, renders_needed
    if name != "job":
        return (name in RENDERS and queues_job(name, args)) or (name in CHAINS and renders_needed(name, args) > 0)
    spec = spec_of(args)
    return spec is None or spec.get("kind") in RENDER_KINDS


def spec_of(args):
    """A job call's spec as a dict (some models send it as JSON text), or None."""
    spec = args.get("spec")
    if isinstance(spec, str):
        try:
            spec = json.loads(spec)
        except ValueError:
            return None
    return spec if isinstance(spec, dict) else None


def _fields(value, parent=None):
    """Walk fields of the spec, skipping mask names. A lock's from is a step, unlike a mask's source id."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield ("lock.from" if parent == "lock" and k == "from" else k), v
            yield from _fields(list(v.values()) if k == "masks" and isinstance(v, dict) else v, k)
    elif isinstance(value, list):
        for v in value:
            yield from _fields(v)


def no_stage(value):
    """Reject external stage files at any depth, in raw jobs and in typed tool extras."""
    staged = sorted({k for k, _ in _fields(value) if k in STAGED})
    if staged:
        raise ToolError(f"{staged}: the stage reads a file made outside the sandbox and cannot be used here")


def _mask_types(mask, where):
    """The mask schema's errors of a worker mask of a sound form and of every mask in it (the schema types a
    composition's parts only as objects)."""
    yield from validate(mask, S.MASK, where)
    if not isinstance(mask, dict):
        return
    parts = [(f"{where}.{k}[{i}]", m) for k in ("union", "intersect", "minus")
             if isinstance(mask.get(k), list) for i, m in enumerate(mask[k])]
    if "protect" in mask:
        parts.append((f"{where}.protect", mask["protect"]))
    if isinstance(mask.get("kmeans"), dict) and "overlap" in mask["kmeans"]:
        parts.append((f"{where}.kmeans.overlap", mask["kmeans"]["overlap"]))
    for path, part in parts:
        yield from _mask_types(part, path)


def _typed(fields):
    """Raise ToolError on the first invalid job field before dispatch.
    Check text and identifiers, phrase records, lists of edits and steering objects,
    worker mask types and the mapping from mask names to specs in maskview."""
    for k, v in fields:
        if k in JOB_IDS + FILES + TEXTS and not isinstance(v, str):
            raise ToolError(f"{k}: text (a job id, a path or words), not {v!r}")
        if k in JOB_IDS and not client.ID.match(v):
            raise ToolError(f"{k} {v!r} is not a job id (letters, digits, _ . -)")
    for k, v in fields:
        errors = []
        if k == "record":
            errors = validate(v, S.RECORD, k)
        elif k == "lock":
            errors = validate(v, S.EDIT["properties"]["lock"], k)
        elif k in LISTS and not (isinstance(v, list) and all(isinstance(x, dict) for x in v)):
            errors = [f"{k}: a list of objects, not {v!r}"]
        elif k in MASKED:
            errors = list(_mask_types(v, k)) or maskspec.problems(v, where=k)
        elif k == "masks":
            if not isinstance(v, dict) or not v:
                errors = ["masks: maskview's masks by name, {name: mask, ...}"]
            else:
                errors = [f"masks: {n!r} is not a name (letters, digits, _ . -)" for n in v
                          if not (isinstance(n, str) and client.ID.match(n))]
                errors = errors or [e for n, m in v.items()
                                    for e in (list(_mask_types(m, f"masks.{n}")) or maskspec.problems(m, where=f"masks.{n}"))]
        if errors:
            raise ToolError("; ".join(errors))


def absolute(value, key=None):
    """A spec with every file it names (FILES) absolute from here, as the worker (working in the code's tree) and a
    resident server (in the home) need it."""
    if isinstance(value, dict):
        return {k: absolute(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [absolute(v, key) for v in value]
    return os.path.abspath(value) if key in FILES and isinstance(value, str) else value


def _digest(path):
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:12]


def _phrases(spec):
    """The phrases a job reads (record, region_bias, reweight; its edits' too), which must be words of its prompt."""
    out = [r if isinstance(r, str) else r.get("phrase") for r in spec.get("record") or () if isinstance(r, (str, dict))]
    for owner in (spec, *(e for e in spec.get("edits") or () if isinstance(e, dict))):
        out += [b.get("phrase") for k in ("region_bias", "reweight") for b in owner.get(k) or () if isinstance(b, dict)]
    return [p for p in out if isinstance(p, str)]


def checked(spec, id=None, dry_run=False):
    """The job the worker gets for `spec`, and the notes on it; a ToolError says what to change."""
    if not isinstance(spec, dict) or spec.get("kind") not in KINDS:
        kind = spec.get("kind") if isinstance(spec, dict) else spec
        raise ToolError(f"kind {kind!r}: the worker runs {', '.join(KINDS)} (freedirector/worker.py's header gives each "
                        "kind's fields)")
    kind, notes = spec["kind"], []
    if id and spec.get("id") not in (None, id):
        raise ToolError(f"the spec's id {spec['id']!r} and the id parameter {id!r} differ: give one")
    no_stage(spec)
    fields = list(_fields(spec))
    if any(k == "detector" for k, _ in fields):
        raise ToolError("a {\"detector\": ...} mask is the harness's, not the worker's: make it first, "
                        "tool(\"make_mask\", {\"source\": ..., \"mask\": ...})[\"file_spec\"] (or a Region's), and name "
                        "its file here")
    _typed(fields)
    if kind in SOURCED and not isinstance(spec.get("source"), str):
        raise ToolError(f"a {kind} job needs a source: the id of a finished take")
    if kind == "repair" and not isinstance(spec.get("mask"), dict):
        raise ToolError("a repair job needs a mask: the region it re-renders")
    if kind == "import" and spec.get("audio_from") is not None:
        parent = spec["audio_from"]
        if not isinstance(parent, str):
            raise ToolError(f"audio_from: text (a job id, a path or words), not {parent!r}")
        if not client.ID.fullmatch(parent):
            raise ToolError(f"audio_from {parent!r} is not a job id (letters, digits, _ . -)")
        if not dry_run and client.record(parent) is None:
            raise ToolError(f"audio_from {parent} is {client.status(parent)}, not a finished job")
    for k, v in fields:
        if k in JOB_IDS and not dry_run and client.record(v) is None:
            raise ToolError(f"{k} {v} is {client.status(v)}, not a finished job")
    job = absolute({k: v for k, v in spec.items() if k != "id"})
    inputs = {}
    for k, path in _fields(job):
        if k not in FILES or not isinstance(path, str):
            continue
        if not os.path.isfile(path):
            raise ToolError(f"{k} {path}: no such file (a relative path is from your folder)")
        if k in ARRAYS and os.path.getsize(path) > MAX_FILE:
            raise ToolError(f"{k} {path}: {os.path.getsize(path) >> 20} MiB, more than any array of a take")
        inputs[path] = _digest(path)
    if "state" in job:
        if not isinstance(job["state"], dict) or set(job["state"]) != {"file"} \
                or not job["state"]["file"].endswith((".npy", ".pt")):
            raise ToolError("state is {\"file\": a .npy or .pt of the video state entering the job's start} "
                            "(state_file writes one)")
        if kind not in STATED or kind != "repair" and ("source" not in job or "flowedit" in job):
            raise ToolError("state is the state a job starts from: a repair's, or a branch's, explore's or "
                            "generate's from a source (not a flowedit)")
    if inputs:
        job["inputs"] = inputs           # a file changed under the same name is another job, never the cached one
    phrases = _phrases(job)
    if phrases and not job.get("prompt") and "source" not in job:
        raise ToolError(f"{phrases}: record, region_bias and reweight phrases are words of the job's prompt, and it "
                        "has none: give its prompt")
    T._check_phrases(job.get("prompt") or client.prompt_of(job.get("source")), phrases)
    job_id = id or spec.get("id") or f"{kind}_{T._digest([kind, job])}"
    if not isinstance(job_id, str) or not client.ID.match(job_id):
        raise ToolError(f"job id {job_id!r}: use letters, digits, _ . - (at most 128 characters)")
    job = {"id": job_id, "kind": kind, **job}
    if dry_run or "source" not in job:
        return job, notes
    empty = T._empty_region({**job, "kind": "branch"}) if kind == "explore" else None
    if empty:
        raise ToolError(f"explore: {empty} holds no latent cell, so nothing would re-render: a latent frame is 4 "
                        "frames (about 0.17 s at 24 fps); widen its time or region")
    if kind == "repair":
        spread = T._stretches(job["mask"], job["source"])
        if spread == []:
            raise ToolError("the repair's region holds no latent cell, so nothing would re-render: a latent frame is "
                            "4 frames (about 0.17 s at 24 fps); widen its time or region")
        if spread and len(spread) > 1:
            notes.append(f"the repair's region covers {spread} s, stretches apart in time: it re-renders its whole "
                         "region from its start step")
    return job, notes


@tool("job", "act", """
The bottom level: one worker job of any kind the worker runs, written in the worker's own format (freedirector/worker.py's
header gives every kind and field: generate, explore, branch, harmonize, recanvas, repair, maskview, latent_edit,
analyze, early_check, decode_steps, import, clip), for what no other tool's parameters reach: a repair's region_bias
with its own steps and inside value, a margin's grow and weight, a state handed back as a file (`state`: {"file":
...}, a repair's or a branch's from a source). Masks are the worker's: {"latent_file": a mask file, "feather": 1},
{"box": [...]}, unions; a detector's object is make_mask's file_spec. Files by absolute path (a relative one is from
your folder); the worker reads every array file as data (a .npy with no pickled objects, a .pt holding one tensor).
The guards stay: a job of a kind that denoises counts against a session's renders, a region that holds no latent cell
is refused, the job ids it names must be finished jobs, its phrases words of its prompt. External stage
fields are not open here. Each file's digest is written into the job (`inputs`), so a file changed under its name
makes a new job. Returns the job's id, files and record, as branch does.""", dict(
    spec=SPEC, **S.queue_params()), required=["spec"])
def job(spec, id=None, worker=None, wait=True, timeout=1800, dry_run=False):
    built, notes = checked(spec, id, dry_run)
    return T._with_notes(T._submit(built, worker, wait, timeout, dry_run), notes)
