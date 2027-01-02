# Relight a generated shot

Start with a generated H3 take or a native branch that still has its denoising trajectory. Pass the job ID. An exported MP4 has no saved trajectory, even if H3 made the original. Imported clips and pixel reimports are outside the supported scope. The examples below keep its audio and return another job on the same timeline. A request for a new time of day changes the whole shot. For an individual lamp, give the light source and the surface it illuminates their own regions.

| Agent recipe | Mode | What to supply | Default NFE |
| --- | --- | --- | ---: |
| `scene_light` | `scene` | Target shot description, optionally the original description | 14 |
| `local_light` | `local` | Target description and a mask or named regions | 7 |
| `fixed_spot` | `fixed` | Target description, optional floor center | 2 |
| `follow_spot` | `follow` | Target description, optional floor height | 2 |
| `light_fade` | `fade` | Original take, its lighting branch and a time interval | 2 more |

Each execution queues one branch. On an edited take, local lighting and spotlights default to a state that already contains the prior edit. The preview reports the effective start and NFE. Costs assume the eight-step VDN-H3 schedule and exclude generation of the original. The two spotlight modes estimate foreground motion on the CPU. The worker records preparation time as `relight_s` on guided branches. Use `dry_run=True` to inspect a plan without submitting a render. For a resolved local mask, the preview overlays the planned writes on a few source frames. An unresolved detector mask can still need a separate measurement.

## Agent workflow

Use `edit_recipe(query="lighting")` for the five options and their costs. Look up the chosen key for its inputs and checks.

Choose the smallest change that covers the request. If an object has moved, work on the accepted take and locate its new contact surface and reflections. For a single object, use `local_light` with those regions. For a pool of light on a stationary stage, choose `fixed_spot` or `follow_spot` according to whether the light travels. Reserve `scene_light` for a change in illumination throughout the shot.

For a take with a detailed saved prompt, the agent can replace just the lighting clause. This shorthand belongs to the recipe interface. It expands to a full prompt before calling the operator.

```json
{"recipe":"scene_light","args":{"source":"street_take","before":"Flat daylight","phrase":"Low evening sun casting long shadows"}}
```

The old words must occur exactly once. Supply a full `prompt` instead when changing several passages. For a fade, reuse the donor's prompt.

The recipe returns a plan by default. Check its cost and any write preview, then pass `prepared` to `tool_call` to apply it. Compare the same moment in the parent and result, including a moving edge and a nearby detail that must stay fixed. If the result changes the subject, retain the parent and report the defect. A changed mask, a corrected light path or a better aligned donor can justify another edit. Repeating the same render cannot resolve a misplaced light.

## A spotlight on a stationary stage

For a locked camera and a single moving subject, first decide whether the subject walks through a light or the light travels with the subject. Use screen fractions from the top left. Adjust the floor height at the point where the feet meet the ground.

```python
from freedirector.harness import call

base = "A runner crosses a wooden stage from left to right in a single wide shot. "
fixed = call("relight", {
    "source": "stage_take", "mode": "fixed",
    "prompt": base + "A pool of warm light stays in the center of the floor.",
    "center": [0.50, 0.80], "radius": [0.22, 0.11],
})
tracking = call("relight", {
    "source": "stage_take", "mode": "follow",
    "prompt": base + "A warm spotlight follows the runner across the stage.",
    "floor": 0.80,
})
```

Both examples branch directly from the original. Neither needs a separate lighting render. The worker samples the source at latent frame times and estimates the moving foreground against the temporal median. A small linear fit maps the requested brightness and color change into the saved state. The last two denoising steps integrate the change with the shot. Compare the subject before, during and after crossing the light. Reduce `strength` from its default of 2.5 if highlights clip.

The floor is an approximation. The follow mode tracks one horizontal center. With a moving camera or multiple subjects, use an explicit region path. Inspect contact shadows and check for spill on bystanders.

## A lamp with a moving reflection

Give each phrase exactly as it appears in the target prompt. Without an explicit mask the tool writes the union of the regions, feathered by one latent cell. Motion keys are `[seconds, dy, dx]` with offsets in screen fractions. For an explicit mask, include every wanted reflection and leave protected markings outside it.

```python
path = [[0, 0, 0], [2, 0, 0.12]]
lit = call("relight", {
    "source": "car_take", "mode": "local",
    "prompt": "A car drives past. One bright headlight casts a reflection on the wet street.",
    "region_bias": [
        {"phrase": "bright headlight", "region": {"box": [.30, .4, .40, .5], "shift_path": path}},
        {"phrase": "reflection", "region": {"box": [.29, .7, .50, .99], "shift_path": path}},
    ],
})
```

With `dry_run=True`, inspect `write_preview.sheet` when available. Check both ends of the motion and the midpoint. If a light or its reflection is outside the shaded cells, correct the region or track before rendering. This check reuses the measured mask and costs no denoising steps.

## Reuse the lit version to change timing

Pass the original as `source` and the completed child branch as `donor`. Here the lamp comes up between 0.6 and 1.8 seconds, then stays lit. To move the cue, change only `time` and reuse the same pair. The model blends aligned intermediate states at each latent time, then denoises the result. Check the midpoint for doubled edges and verify the visible onset in the decoded frames.

```python
fade = call("relight", {
    "source": "car_take", "mode": "fade",
    "donor": lit["job"], "time": [0.6, 1.8],
})
```

If a small marking changes in the lighting branch, pass its tracked mask as `protect` to `fade` and reuse the same donor. For example, add `"protect": {"latent_file": "marking.npy"}` with a mask on the source latent grid. This holds the marked cells on the original trajectory during the two remaining steps. The fade keeps any protections already on the donor. For a single scene edit you can also pass `protect` directly to `scene`.

Keep the mask tight so nearby surfaces can catch the new light. Check the marking and its edges in the decoded frames at the beginning, middle and end. The decoder can blend across the mask boundary.

## Change the time of day

Run `python examples/operators.py relight` to preview a scene relight. In the target prompt, retain the original action, camera and identifying details. Change the direction of the light, its shadows and the reflections expected on visible surfaces. Use `source_prompt` only to clarify the saved description of the parent.

Scene mode is experimental. It uses FlowEdit on the whole frame. It evaluates the source and target at the same noise level, twice per step. Fine markings or the background can drift. Compare the action at a motion peak and inspect text, plates and faces. Increase `start` from 1 for a gentler change. If only the lamp needs to change, use local mode.
