# Architecture and operation

## Follow a shot

A generated job has a source prompt, noise and saved trajectory. Branch at the step where the change should start. A late branch can retain more detail. A larger change in shape or position may need an earlier step and a wider editable region.

An imported video has no saved model trajectory. The importer samples on the 24 fps job clock, encodes the source once and uses the same noise draw to construct the reference at each noise level. Keep the import, shot boundaries and seed fixed to compare alternatives. A re-encoded source is a useful control when evaluating the effect of the edit.

Use natural cuts as shot boundaries. Keep continuous motion together. A native H3 canvas with `17n + 5` video frames has `5n + 2` latent frames. A partial final chunk can use a held tail on the working canvas. Several decoded frames can share a latent cell across a boundary. Inspect cuts at frame resolution and check the delivered duration, especially with variable frame rate footage.

```text
video or saved job
   |  inspect, locate and track
   v
shot + reference states + mask
   |  branch, transform, composite or repair
   v
candidate takes  --->  compare, refine or reuse
   |  select a take, export and check timing
   v
delivered MP4
```

For a move, the edit must cover both the old footprint and the new one. Include connected objects such as an umbrella, and preserve foreground occluders separately. Use other frames to recover background before asking for completion. A surface change can often reuse the subject's shading. An outline change needs space outside the original silhouette. See [operator examples](operators.md).

During a regional denoising edit, the worker restores held cells from the reference at the matching step. The decoder's receptive field, mask edges and video encoding can affect nearby pixels. Neither exact pixel equality nor perfect tracking is guaranteed. A layer-only operation may work entirely in image space. FlowEdit is an optional route for changing appearance.

## Where the code lives

Paths below are relative to [the package](../freedirector).

| Responsibility | Modules |
| --- | --- |
| CLI and single edits | `cli.py`, `editor.py`, `video_agent/direct.py` |
| Agent session, budgets, selection and review | `agent.py`, `video_agent/`, `orchestration/selection.py`, `orchestration/check_limit.py` |
| Topic lookup, availability, binding and reuse | `video_agent/recipes/`, `video_agent/recipes/topics/edit/` |
| Schemas and dispatch | `harness/registry.py`, `harness/schema.py`, `harness/tools/{observations,masks,actions}.py` |
| Queues and render requests | `harness/jobs.py`, `harness/rendering/` |
| Subject descriptions, layers and evidence | `harness/targeting/`, `harness/composition/`, `harness/verification/` |
| File sessions and review workflows | `video_agent/session/`, `video_agent/workflow/` |
| Tracing, replay and external clients | `harness/program.py`, `clients/serve.py`, `clients/mcp.py`, `clients/launch.py` |
| Python editing interface and sandbox | `edit/planning/`, `edit/operations/`, `edit/execution/`, `edit/sandbox.py` |
| Inference and control | `inference/model.py`, `inference/sampler.py`, `inference/attention.py`, `control/`, `inference/edits.py`, `control/latent_tools.py` |
| [Experimental single-request parallelism](single-request.md), off by default | `worker.py`, `inference/parallel.py` |
| Grounding, tracking, motion and pose | `vision/measure.py`, `vision/regions.py`, `vision/tracker_features.py`, `layers/flow.py`, `vision/pose.py` |
| Reusable masks, cutouts, plates and composites | `vision/maskspec.py`, `layers/cutouts.py`, `layers/`, `harness/composition/compositing.py` |
| Film operations and media | `film/`, `codecs/shots.py`, `codecs/clip.py`, `codecs/media.py`, `codecs/views.py` |
| Processes, configuration and queues | `runtime/up.py`, `runtime/servers.py`, `worker.py`, `prompts.py`, `runtime/env.py`, `runtime/paths.py`, `harness/client.py` |

The registry validates arguments before dispatch. Recipes offer a filtered subset of methods based on origin, enabled tools, inputs and selected take. They can bind saved handles and suggest a next step. A client can also choose individual tools and combine them. The guided agent includes planning and review guidance. The autonomous agent decides when those steps help. Explicit checks, budgets, the code sandbox and output validation still apply. See [client examples](clients.md).

## State, memory and recovery

- Give every deployment a private `FREEDIRECTOR_HOME`. The workers, prompt encoder and clients must see the same files. Set the environment before starting any of them. Keep checkpoints and code in trusted locations. Model directories can supply executable code.
- `runs/` contains queues, job records, trajectories, masks, prompt cache and server state. `run/` records lifecycle state for `freedirector up`. Treat session files and traces as sensitive. Preserve original inputs and job directories for replay. A handle from a different session may not resolve.
- Reuse a running encoder and workers for related edits. When changing model revisions, separate the homes and caches. Stop only processes belonging to that installation, after outstanding jobs finish. Archive wanted outputs and their dependencies before reclaiming space.
- If a job stalls, inspect `freedirector status` and the corresponding worker log. Match the queue name, visible devices and home. A failed job can contain recovery data. Correct its inputs before retrying. An interrupted session may have candidates without a selected delivery.
- For memory pressure, inspect `freedirector up --dry-run`, lower spatial resolution or use [streamed weights](installation.md#single-device-placement). Host memory, device memory and disk are separate limits. Do not cut through a continuous action just to fit a batch.
- If grounding selects the wrong subject, inspect frames near occlusions and specify a box, point or saved mask where supported. Check the editable area and protected regions before rendering. Compare the edited region, held surroundings and first and last affected frames.
- For filmed inputs, use the verified export for delivery. A working render may include a padded tail or lack the source audio. Check the expected audio stream, timing, trim and sync on playback. A silent input can legitimately produce a silent video. Keep generated job audio when the chosen tool supports it. Packet checks alone cannot assess sync by ear or the quality of the visual edit.
