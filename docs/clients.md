# Editing clients

Choose a trusted local home and follow [installation](installation.md) before rendering. A session can contain source frames, prompts, derived assets, traces and provider responses. Give each edit its own directory and keep it private.

## Python

For a local structured edit, supply your own shot and a subject description. Preview first. A preview can inspect video or compute a mask. It does not queue the render.

```python
import freedirector as fd

editor = fd.Editor.from_pretrained("vdn-h3")
change = dict(action="recolor", query="coat", target="blue coat")
plan = editor.direct(video="coat.mp4", request=change, dry_run=True)
print(plan)
```

When the preview matches the intended subject and the model servers are ready, run the edit in a fresh session.

```python
result = editor.direct(video="coat.mp4", request=change, session="blue-coat")
print(result.path, result.session)
result.save("blue.mp4")
```

Use a new MP4 destination on a filesystem that supports hard links.
`save` verifies the export digest before publishing the file. Inspect
`result.outcome` and play the output to check visual quality.

For natural-language requests, provider configuration and session controls,
see the [Agent guide](AGENTS.md). For direct tool selection see
[Choosing an editing tool](tools.md).

## Ordered CPU finishing

Use a local, constant-rate shot with a zero start, even dimensions and either silence or a single original AAC track. Supply a new MP4 path on a filesystem that supports hard links. The following example darkens the red channel in the RGB frames of `coat.mp4`. It requires NumPy and PyAV with H.264 encoding. It runs without a worker, model or chat endpoint.

```python
import freedirector as fd

def grade(i, rgb):
    rgb[:, :, 0] //= 2
    return rgb

editor = fd.Editor.from_pretrained("vdn-h3")
path = editor.postprocess(video="coat.mp4", output="graded.mp4",
                          transform=grade, workers=2)
print(path)
```

Run the same example from the checkout with `python examples/finish.py coat.mp4 graded.mp4` using a fresh output path.

The callback receives a zero-based frame index and a writable `uint8` RGB array. Return RGB of the same size and type. For additional registered views, pass `references=[...]`. Each adds an RGB argument on the same frame grid. Only the primary input supplies sound. The encoder writes in presentation order at the original frame rate. The file becomes visible after the complete video decodes and the audio checks pass.

The default `workers=1` runs callbacks sequentially. Use 2–4 only for trusted, independent frame operations. For a reference update at frame `k`, set `serial_frames=[k]`. Previous frames finish first, the update runs alone on the calling thread, and later work starts after it returns. Keep operations that depend on every prior frame serial. A failure cancels pending work and waits for running callbacks to return, so callbacks must terminate on their own.

### Reuse a registered layer

You can vary the finish without rebuilding a costly set of aligned masks. This small example uses a brightness mask. Replace `build` with a deterministic layer operation and update the registration string whenever its parameters, alignment or implementation change.

```python
from freedirector.film.processing import LayerReplay, postprocess

def build(i, rgb):
    mask = rgb[:, :, 1] > 140
    return rgb, mask

def warm(i, rgb, mask):
    rgb[mask, 0] = 210
    return rgb

def cool(i, rgb, mask):
    rgb[mask, 2] = 210
    return rgb

with LayerReplay(build, max_bytes=128 << 20) as layers:
    for name, finish in [("warm.mp4", warm), ("cool.mp4", cool)]:
        postprocess("coat.mp4", name, finish, layers=layers,
                    registration="green-over-140-v1", workers=2)
```

The builder returns a tuple of numeric image or mask arrays and must be free of side effects. On a hit it is skipped. Each finish gets its own writable pixels. A session retains one set in memory, keyed by the contents of the input and references, frame grid, serial frames and registration. Only a completed delivery commits the set. If it exceeds the byte limit, the edit still runs and the next pass rebuilds it. The default limit is 128 MiB, the maximum 512 MiB. Exiting the context releases the cache. No cache file is loaded or saved.

For whole native imports, `export_video` preserves the complete original AAC track, including its own end time. The final audio sample can fall slightly before or after the last picture. The exporter checks packet payloads, timestamps, durations and decoded samples before publication. Interval edits, preroll, crops, generated audio and caller-selected soundtracks retain their existing interval rules. Silent sources stay silent.

## Discovery, previews and replay

Use the harness directly when you want to choose each operation. This example works without a worker. Use a new trace path each time unless you want to append.

```python
from freedirector.harness import call, replay, specs, trace, ToolError
from freedirector.video_agent.recipes import browse

print(len(specs("mcp")))
print(browse("remove circle", origin="generated")["recipes"]["latent_remove"])
with trace("program.json"):
    print(call("guide", {"topic": "move"}))
print(replay("program.json", dry_run=True))
try:
    print(call("generate", dict(prompt="A red kite floats over grass.", frames=39), dry_run=True))
except ToolError as error:
    print(error)
```

A trace records calls and job references. Replay can submit new jobs and read files. Review the program and keep its inputs accessible. Try `freedirector replay program.json --dry-run` before executing. Inspect returned errors, allowed arguments and suggested fixes before retrying. A queued job can be followed separately.

```bash
freedirector call generate '{"prompt":"A red kite floats over grass.","frames":39}' --no-wait
freedirector call wait job="$JOB_ID"
```

Use the returned job ID for `JOB_ID`. The default wait runs applicable checks. If you choose `verify=false`, request them later with `freedirector call wait job="$JOB_ID" verify=true`.

For a client that speaks MCP, see [Codex and MCP](AGENTS.md#codex-and-mcp).

## HTTP

Use a trusted loopback service with a private `FREEDIRECTOR_HOME`. Set `FREEDIRECTOR_API_KEY` independently of the chat provider before starting the server and client. Without a key the service is unauthenticated. Never expose it to untrusted clients. The service operates on files visible to the server.

```bash
freedirector serve --lazy --confine
```

In another terminal with the same settings, request a preview.

```bash
freedirector call generate '{"prompt":"A red kite floats over grass.","frames":39}' --dry-run --server http://127.0.0.1:1920
```

`GET /health` is public. Use a bearer token when configured for `GET /status`, `GET /tools?format=mcp` and `POST /call`. For HTTP, put `dry_run` alongside `tool` and `arguments` in the JSON body. Errors include a message and may include recovery information. The confined server refuses paths outside its home and all `POST /replay` requests. A trusted unconfined server also accepts a `program` path and optional `dry_run` on that route. Path checks do not isolate untrusted code. Stop the foreground server in its own terminal.
