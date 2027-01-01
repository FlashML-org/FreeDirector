# Editing a take with FreeDirector

VDN-H3 takes eight denoising steps, numbered 0 through 7. A generated take stores the state
entering each step. A regional branch re-enters one of those states, changes the selected
cells and holds the surrounding latent cells on their source trajectory. Feathering and
decoding can still change nearby pixels. Preview requests with `dry_run` before rendering.
A dry run queues no render. Where mask checks are available it may compute a mask. Treat
unknown coverage as unchecked.

## The three levels of an edit

1. **Where it is.** Use a state operation in `branch` for remove, mirror, move, count or duplicate.
2. **How it looks.** A look or effect can use `flowedit` in the selected region. A filmed
   colour change can also use a tracked pixel tint.
3. **What it is.** Use replace or replace_shape in `branch` to draw a new subject. Allow room
   for the new outline and steer the target words into it.

Ask `guide` for an index or supply a topic for a kind, tool or situation. Cards describe
the inputs, a starting point, how to check the result and possible retries.

## The order of an edit

Plan the requested changes and the evidence needed for each. Keep the plan current.
Choose the relevant steps for the take, preserving any explicit budget or required checks.

1. **Shots.** Inspect `find_shots` and `other_cuts`. Use `frames` just before and after each
   possible cut to distinguish a new view from a flash. Keep each continuous shot together.
2. **Objects.** Use `detect` with the shot's `time`. Read the boxes at the first and last
   samples. Give a point [x, y, t] using frame fractions and seconds to select an instance.
   Include carried items in the `query`, for example "woman. umbrella." with `group` true.
   Use `protect` for neighbours and foreground occluders.
3. **Prompt.** Start with `job.prompt`. Update only the relevant clauses, including repeated
   descriptions. Check counts and positions against the actual frames. Describe the new
   location and the old space. Remove conflicting traits of a replaced object while retaining
   shared scale, position and motion. Use `prompt_file` for a longer description.
4. **Choose.** Consult the relevant card. If two methods fit, compare a branch probe or a
   short `clip` covering a complete shot. Use `ask` and matched previews where useful.
5. **Edits.** Group compatible changes in one `branch` list. Start at attempt 1 or specify
   a full edit when no kind fits. Review each dry-run mask, coverage and warning.
6. **Probe.** To inspect an early prediction, use `stop` 4 with `preview_at` [2, 3].
7. **Pass.** To finish an accepted probe, repeat the edits with `resume_from` set to the
   probe ID and `start` set to its stop step.
8. **Check.** Review each edit's `checks` and any warnings. Compare the subject and its
   neighbours against the source using `detect`, `compare` and `check_seams`. Record the evidence.
9. **Adjust.** Use the next suggested attempt when it addresses the visible failure.
   With `resume_from` set to the pass, replay successful edits using
   `{"name": "<its name>", "replay": true}`. Set the top-level `start` to the failed
   edit's entry step. Report unresolved issues when no suitable retry remains.
10. **Looks.** If using `flowedit`, apply compatible looks to the pass or original take
    before late repairs. A `latent_edit` or `repair` result can lack early source states.
    Change only the appearance words, inspect the masks and check motion as well as appearance.
11. **Report.** State the kind, attempt and method used, what was checked and what remains
    incomplete. A missing check supplies no verdict.

## Rules

- Inspect and measure the editable region before rendering.
- Keep the take's soundtrack with `keep_audio` unless the request changes it.
- Replay successful edits when retrying another part of the same branch.
- Cover the whole subject and carried items with the state operation's mask. Use `protect`
  to hold neighbours. Check for clipped edges before subtracting any region.
- Limit the edit to the object's visible interval within the confirmed shot boundaries.
- Measure margins, counts and colours. Report uncertainty.

## Imported clips and long takes

- On imported clips consider `place_reference` or `edit_region`. Review `check_pass` and deliver
  with `export_video`. Preserve the original for comparison and sound.
- For selected shots of a long take use `clip` and reinsert the edited clip. See the long card.

## Kinds

{kinds}

Use one interval in `shots` per shot. Give `at` for a specific instance and a further
point after a tracking gap. For a custom mask, specify a full edit with intersection,
subtraction and dilation as needed.

## Looks

{looks}

Use the exact target words in `phrase`. For an effect, set `trail` in latent frames or
provide shifts along the desired path.

## Examples

These entries illustrate independent choices. Adapt the positions and times to your take.

- Change the target count to four apples.
  `{"name": "apples", "kind": "count", "time": [0, 5.9], "query": "apple"}`
- Remove the second lamp, keep the counter and update the description to "two pendant lamps".
  `{"name": "lamp", "kind": "remove", "time": [2.1, 4.0], "query": "pendant lamp", "at": [0.48, 0.21, 3.0],
  "push": ["pendant lamps"], "protect": ["counter"]}`
- Specify a full edit for the umbrella, entering at step 1 and steering the colour phrase.
  `{"name": "umbrella", "start": 1, "mask": {"detector": {"query": "umbrella", "track": true, "grid": "latent",
  "dilate": 1}, "feather": 1}, "region_bias": [{"phrase": "bright red umbrella", "inside": 3}]}`

For a station scene, remove a lamp and turn a stone statue into bronze. Use RGB values in 0..1.
Run the probe, then resume from its stop.
`branch {"source": "my_take", "prompt_file": "prompt.txt", "keep_audio": true, "stop": 4, "preview_at": [2, 3],
"id": "my_probe", "edits": [{"name": "lamp", "kind": "remove", "time": [2.1, 4.0], "query": "pendant lamp", "at":
[0.48, 0.21, 3.0], "push": ["pendant lamps"]}, {"name": "statue", "kind": "replace", "time": [1.0, 6.0], "query":
"stone statue", "phrase": "bronze statue", "rgb": [0.55, 0.35, 0.15]}]}`
`branch {"source": "my_take", "prompt_file": "prompt.txt", "keep_audio": true, "resume_from": "my_probe", "start": 4,
"id": "my_pass", "edits": [{"name": "lamp", "kind": "remove", "time": [2.1, 4.0], "query": "pendant lamp", "at":
[0.48, 0.21, 3.0], "push": ["pendant lamps"]}, {"name": "statue", "kind": "replace", "time": [1.0, 6.0], "query":
"stone statue", "phrase": "bronze statue", "rgb": [0.55, 0.35, 0.15]}]}`
Replay the lamp when retrying the statue. Set `start` to the replacement entry step.
`branch {"source": "my_take", "prompt_file": "prompt.txt", "keep_audio": true, "resume_from": "my_pass", "start": 1,
"id": "my_pass2", "edits": [{"name": "lamp", "replay": true}, {"name": "statue", "kind": "replace", "attempt": 2,
"time": [1.0, 6.0], "query": "stone statue", "phrase": "bronze statue", "rgb": [0.55, 0.35, 0.15]}]}`
Add smoke behind the train and colour the conductor's coat red on the resulting pass.
`flowedit {"source": "my_pass2", "prompt_file": "looks.txt", "id": "my_looks", "edits": [{"name": "smoke", "kind":
"effect", "time": [0, 3.5], "query": "funnel", "of": "locomotive", "phrase": "thick black smoke", "trail": 2},
{"name": "coat", "kind": "look", "time": [1.0, 3.5], "query": "coat", "which": "the conductor's", "phrase":
"red coat"}]}`

`finish_edit`, when offered, sets the edit back into the take's pixels after the last latent edit. Omit it to keep the latent edit alone.
