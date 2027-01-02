# Choose an operator for a shot

A **take** is a video job with saved state. An **operator** changes that state or a layer derived from it. A **tool** accepts a validated request such as a list of edits for `branch`. A **recipe** helps you choose and bind tools. You can also call the tools directly.

Run these examples from a checkout after [installation](installation.md). They use the same [tool registry](../freedirector/harness/registry.py) as the CLI and need no chat provider. The scenes in [operators.py](../examples/operators.py) are short, editable descriptions. No footage is bundled.

## Preview an edit

```sh
python examples/operators.py move
```

This prints the source job and the expanded worker request without submitting either. Read `edit.submit.source`, `edit.submit.start` and `edit.submit.edits[0].state_ops`. For Move, look for the horizontal displacement and the fill policy. Inspect `edit.kinds.move.object` to see which objects the tracker will follow. An unknown mask means its coverage has yet to be measured. A dry run cannot establish that the subject exists or the edit succeeds.

## Where it is

| Example | Try it | What to inspect |
| --- | --- | --- |
| Remove | `python examples/operators.py remove` | Select a backpack with a point. Check for a remnant and for missing detail in the wall behind it. |
| Mirror | `python examples/operators.py mirror` | Reflect a sailboat across the center of the frame. Check that its direction changes and the shoreline stays in place. |
| Move | `python examples/operators.py move` | Shift the woman and umbrella left by 18% of the frame width. Check both silhouettes and the street they uncover. |
| Count | `python examples/operators.py count` | Redraw the apple regions with the target count of four. Count at several times, especially when outlines overlap. |
| Duplicate | `python examples/operators.py duplicate` | Copy the kite to its right. Check that the original stays put and the two paths remain distinct. |

**Move with an umbrella.** The query `woman. umbrella.` and `group=True` ask for both subjects. Inspect the selection through the shot, including the narrow handle. A scene with several people or umbrellas needs a more specific selection. The move shifts the selected cells together with their noise. The fill policy can use frames that reveal the street, or borrow nearby background where coverage is poor. The editable region covers both positions. At each remaining step the hold restores the surrounding latent cells from the source trajectory. Decoding, feathering and compression can still change nearby pixels.

## Turn a subject

On an original generated take, use [Repose](repose.md) to turn one tracked subject under a fixed camera. Inspect the projected outline and newly exposed regions before requesting a 4 NFE branch.

## How it looks

| Example | Try it | What to inspect |
| --- | --- | --- |
| Look | `python examples/operators.py look` | Change the cyclist's coat from yellow to red. Check the fabric, folds and motion of the arms. |
| Effect | `python examples/operators.py effect` | Add white steam above a model train. Check whether the plume stays attached to the moving chimney. |
| [Relight](relight.md) | `python examples/operators.py relight` | Generated take only. Turn overcast daylight into a sunset. Check the gait, rim light and reflections on the sand. |

Look and Effect use `flowedit` to compare source and target predictions at matching noise levels. Effect extends the editable region along the subject's path. For a simple recolor on a filmed shot, try reusing the source pixels first. The `draft_tint` tool returns a painted layer and masks suitable for `composite`. FlowEdit is optional.

## What it is

| Example | Try it | What to inspect |
| --- | --- | --- |
| Replace | `python examples/operators.py replace` | Draw a blue glass in place of a cup. The old outline provides a color guide. Check the rim and reflections. |
| Replace shape | `python examples/operators.py replace_shape` | Replace a lighthouse with a windmill. Leave room for blades to turn outside the old silhouette. |

**Turn a dinosaur into a toy.** Suppose your shot shows a dinosaur passing behind a car. Track the dinosaur, check the occlusion and protect the car. For a green toy, use a colored silhouette to guide the redraw and leave space around it for a rounded head and feet. A replacement can keep that coarse color while the later steps draw highlights and facial details. Compare the outline before and after the car crosses it. If the new shape is too constrained, try `replace_shape` without the old color guide.

You can preview the first approach directly with the registry. Here `take` is a placeholder for the ID of a completed, two-second shot. The target prompt should match the description of the source except for the intended change.

```python
from freedirector.harness import call

toy = dict(name="toy", kind="replace", time=[0, 2], query="dinosaur",
           phrase="green toy dinosaur", protect=["car"], rgb=[0.4, 0.75, 0.15])
prompt = ("integrated_multimodal_description: [Shot 1] A green toy dinosaur walks behind a parked car.\n"
          "overall_soundscape: Quiet street.\nnon_diegetic_music: None")
preview = call("branch", dict(source="take", edits=[toy], prompt=prompt, keep_audio=True), dry_run=True)
print(preview["kinds"]["toy"]["object"])
```

## Run on generated or filmed input

For a real run, configure the weights and vision tools, start the worker and encoder as described in the [setup guide](installation.md), and use `--execute`. Calls wait for their jobs. The source step can run on its own so you can inspect the take and adjust a point before editing.

```sh
python examples/operators.py remove --source-only --execute
python examples/operators.py remove --at 0.42 0.58 0.5 --execute
```

Use coordinates from your actual result. The first two values are fractions of the job canvas measured from the upper left. The last value is seconds from the start of the take. Keep the seed and source description unchanged to reuse the same generated job and its denoising trajectory. Inspect `video.mp4` in `edit.dir`, then read `edit.checks` and any warnings. If a check did not run, its result remains unknown.

For filmed input, supply a short, continuous shot you have permission to edit. For example, record a cyclist in a yellow coat. Adapt the `look` scene in the script to describe that shot.

```sh
python examples/operators.py look --video coat.mp4
python examples/operators.py look --video coat.mp4 --execute
```

The first command reads the clip locally to plan a 24 fps import and checks its identity. The second encodes the source and uses fixed seed noise for the imported trajectory. Keep the original file available through export. The working canvas may include edge padding and a repeated final frame for alignment. Open `export.views.edited.path` for the delivered interval with the source soundtrack when present. Compare with the original and reconstruction views. For a sequence with cuts, use the shot planner to describe each shot separately. Keep the entire continuous action together during denoising.

## Reuse one cutout and its background

Choose one moving subject against a static background with free space on both sides. For instance, film one cyclist passing a wall with a locked camera.

```sh
python examples/operators.py look --video coat.mp4 --source-only --execute
python examples/reuse.py TAKE_ID --query cyclist
python examples/reuse.py TAKE_ID --query cyclist --execute
```

Replace `TAKE_ID` with `take.job` from the first command. [reuse.py](../examples/reuse.py) calls `layer_remove` once and supplies its draft and full mask archive to two `composite` calls. The dry run marks the mask path as pending because tracking has yet to run. Both placements use the same cutout, foreground protection and background. The horizontal shift is expressed as a fraction of the canvas width.

Inspect `layer.warnings` and `layer.unknown_share` for gaps that the source could not fill. Check for clipping under `left.composite.placement` and `right.composite.placement`. Each variant has its own `export.views.edited.path`. Compare both against the source before choosing one. If the plate needs work, repair only the unseen area and reuse the masks on that corrected plate.

## Run the CPU checks

```sh
python -m unittest discover -s tests -p test_examples.py -v
```

The tests expand every generated example through the registry and plan a padded import from a tiny synthetic video. With OpenCV installed, an additional test supplies the synthetic object's exact track, creates the background and cutout, composites two variants, exports them and checks their decoded positions.
