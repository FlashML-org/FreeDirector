# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""`freedirector selftest`.

selftest checks a running setup end to end (`freedirector up` first): a short low-resolution take, a branch from
its step 4 that re-renders the left half with fresh noise and holds the rest, the preview decoder on the
take's steps, the detector and the segmenter on the take, compare on the branch and, with an encoder
running, one question to the VLM. It passes when every step runs and the held half comes back near
identical (the worker's kept-region PSNR and compare's PSNR outside the region both at least 30 dB).
It prints JSON, keeps the report in runs/selftest/ and exits with status 0 if it passes.

"""
import argparse
import json
import os
import sys
import time

MIN_PSNR_DB = 30.0
TEST_PROMPT = ("integrated_multimodal_description: [Shot 1] A golden retriever walks along a stone path. "
               "The camera is still. Daylight, medium shot.\n"
               "overall_soundscape: Quiet footsteps.\nnon_diegetic_music: None.")
TAKE = dict(width=448, height=256, frames=39, seed=7)          # 17n+5 frames: 1.6 s at 24 fps
LEFT_HALF = {"box": [0.0, 0.0, 0.5, 1.0]}
BRANCH = dict(start=4, start_reason="the selftest only checks that a branch runs and holds the rest: four steps do",
              mask=LEFT_HALF, state_ops=[{"type": "renoise", "seed": 1, "mask": LEFT_HALF}])


def _step(steps, name, fn, check=None, show=None):
    """Run one step: its result, with the step's outcome, seconds and key numbers (`show`) added to `steps`."""
    from freedirector.harness import ToolError
    started = time.time()
    entry = {"step": name}
    steps.append(entry)
    try:
        result = fn()
    except (ToolError, RuntimeError, ValueError, OSError, TimeoutError) as e:
        entry.update(ok=False, s=round(time.time() - started, 1), error=f"{type(e).__name__}: {e}")
        return None
    problem = check(result) if check else None
    entry.update(ok=problem is None, s=round(time.time() - started, 1), **(show(result) if show else {}))
    if problem:
        entry["error"] = problem
    return result


def _record(*keys):
    return lambda r: {k: r["record"].get(k) for k in keys}


def selftest(worker=None, timeout=900):
    from freedirector.runtime import servers
    from freedirector.harness import call, client
    from freedirector.runtime.paths import RUNS
    worker = worker or client.default_worker()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    steps = []
    if not servers.workers(worker):
        steps.append({"step": "servers", "ok": False, "error": f"no worker serves queue {worker}: freedirector up first "
                      "(freedirector status shows what runs)"})
        return {"ok": False, "steps": steps}
    has_encoder = bool(servers.encoders())
    steps.append({"step": "servers", "ok": True, "encoder": has_encoder,
                  "workers": [s["name"] for s in servers.workers()]})
    take = _step(steps, "generate", lambda: call("generate", dict(
        TAKE, prompt=TEST_PROMPT, record=["golden retriever"], id=f"selftest_{stamp}_take", worker=worker,
        timeout=timeout)), lambda r: None if os.path.exists(os.path.join(r["dir"], "video.mp4")) else "no video.mp4",
        _record("denoise_s", "decode_s", "gpu_peak_gib"))
    if take is None:
        return {"ok": False, "steps": steps}
    job = take["job"]
    branch = _step(steps, "branch", lambda: call("branch", dict(
        BRANCH, source=job, id=f"selftest_{stamp}_branch", worker=worker, timeout=timeout)),
        lambda r: None if (r["record"].get("kept_region_psnr") or 0) >= MIN_PSNR_DB
        else f"kept_region_psnr {r['record'].get('kept_region_psnr')} dB < {MIN_PSNR_DB}",
        _record("kept_region_psnr", "editable_fraction", "denoise_s"))
    _step(steps, "preview_steps", lambda: call("preview_steps", dict(job=job, steps=[0, 4, 7], method="preview")),
          lambda r: None if os.path.exists(r["video"]) else "no preview video", lambda r: {"video": r["video"]})
    _step(steps, "detect", lambda: call("detect", dict(video=job, query="dog", every=8)),
          lambda r: None if os.path.exists(r["frames"]) else "no frames image",
          lambda r: {"median_count": r["summary"]["median_count"], "frames": r["frames"]})
    _step(steps, "make_mask", lambda: call("make_mask", dict(source=job, mask={"detector": {
        "query": "dog", "grid": "latent", "dilate": 1}})),
        show=lambda r: {"coverage": r["coverage"]["mean"], "re_rendered": r.get("re_rendered")})
    if branch is not None:
        _step(steps, "compare", lambda: call("compare", dict(original=job, edited=branch["job"])),
              lambda r: None if r["edited_vs_original"].get("psnr_outside_db", 0) >= MIN_PSNR_DB
              else f"psnr_outside_db {r['edited_vs_original'].get('psnr_outside_db')} dB < {MIN_PSNR_DB}",
              lambda r: {k: r["edited_vs_original"].get(k) for k in ("psnr_outside_db", "changed_outside")})
    if has_encoder:
        _step(steps, "ask", lambda: call("ask", dict(video=job, question="What animal is this? Answer in one word.",
                                                     times=[0.8], max_new_tokens=8)),
              lambda r: None if r["answers"][0]["answer"] else "an empty answer",
              lambda r: {"answer": r["answers"][0]["answer"]})
    report = {"ok": all(s["ok"] for s in steps), "seconds": round(sum(s.get("s", 0) for s in steps), 1),
              "steps": steps}
    path = os.path.join(RUNS, "selftest", f"{stamp}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(report, f, indent=1)
    return dict(report, report=path)


def main(argv=None):
    from freedirector.cli import _json_out
    p = argparse.ArgumentParser(prog="freedirector selftest", description=__doc__.split("\n\n")[1])
    p.add_argument("--worker", help="the worker queue to use (default $FREEDIRECTOR_WORKER)")
    p.add_argument("--timeout", type=float, default=900, help="seconds to wait for each job")
    a = p.parse_args(argv)
    result = {}

    def run():
        result.update(selftest(a.worker, a.timeout))
        return result
    status = _json_out(run)
    return status or (0 if result.get("ok") else 1)
