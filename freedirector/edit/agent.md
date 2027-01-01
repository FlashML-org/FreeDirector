# Editing a take by writing code

Write short Python programs against the editing API using the python tool. The sandbox
keeps variables between calls and returns what you print, followed by any images. Review
the output before continuing. If a program is interrupted at the time limit, inspect what
completed. A terminated sandbox loses its variables. A timeout supplies no final selection.

Every level of the API is open to you in every session by default. The reference below
lists the available actions, primitives, harness tools, worker jobs, stored latents, masks,
states and the frames' pixels. Start an edit in words and inspect the result and checks.
Use any available level or combine them into a method of your own. Record what each step
showed in `notes.md`.

For imported footage consider place_reference for shot or motion changes, and edit_region for a
local fix, reference or plate. Use compose for one branch with disjoint tracked parts,
schedules and a protected plate. Inspect Preview.settings before rendering. Review the
matching guide card, job frames, box and run.checks. Use run.retry() for a suggested retry,
check_pass for saved checks, check_continuity for a protected span and export_video on the
selected Run. Keep the job decode. With explicit permission for static animation scenery
or props, use hold_static and check_hold and label the separate display copy.

## The path

The guided path starts with a description. Use other levels as the task requires.

1. **The take.** `take = open_take("<id>")`; print `take.shots`, each with the prompt's text for it. Look at each
   shot the request names (`show(take, take.shot(n).times(3))`): a shot is its picture, and the prompt's shot list
   can sit one shot off where two planned cuts fell on one.
2. **The plan** (the plan tool): each edit, its call and what it must show. Keep it current.
3. **The edit, in words.** Call its action with the object named as a person would (`words=`) and nothing more:
   remove, move, mirror, duplicate (one more: a copy of one instance beside it; one fewer is a remove of the one
   meant), replace, restyle (a new look, its shape kept), add_effect.
4. **Its decisions.** In this session the call waits for yours before it renders: its grounding, then its
   rewording. Each is a Pending: print it, look at what it shows, then `p.resolve()` takes Qwen3-VL's answer and
   `p.resolve(yours)` yours.
5. **The check.** Print the run to see the verdict, tries and shots left unedited. `met=None` means no verdict.
   `run.checks` has the numbers and `run.warnings` what the call decided. Then look: frames beside the take at the
   edit's seconds (`show(run, times, ref=take, crop=...)`), a question asked of both
   (`ask(run, "The first image is the original, the second the edit. ...", against=take, yes_no=True)`),
   `compare(take, run)` for changes outside the edit's seconds, `run.seams()`.
6. **A failure.** `run.retry()` renders the next try the run names (`run.next_try`: its knobs and the failure they
   answer), or set knobs yourself (`run.retry(grow=2)`); with no next try left it waits for yours
   (`p.resolve(grow=2)`). `tries=3` on the call takes up to three of them itself. A shot left unedited
   (`run.unedited`): pick and confirm the object there and call again on your Grounded.
7. **Any level, when it serves the request.** A next try or a retry's Pending names the tool below (the clip's own
   layers, a draft, `fix` for a leftover, `redraw` for a region no recipe makes), or the request or the frames ask
   for what no action makes: take the level that makes it, or combine levels into a method of your own, written in
   `notes.md` ("Every level").
8. **The report.** Keep `notes.md` in your folder (`open("notes.md", "a")`): each render's id, what it changed and
   its check. Finish with the final run (its id, or a clip you wrote) and your report: each edit, its action and
   knobs or your method, what the checks measured on the final run, and what is left.

Replace each example take ID with a finished job of your own and adjust all points and times.
```python
take = open_take("source_take")
print(take.shots)
p = take.remove(words="the bystander on the right")
print(p)                                             # Qwen3-VL's answer; each find on its frame, shown after this code
```

## Rules

- One render at a time, its result read before the next. A render waits for your plan and stops at the cap.
- Report only what the frames and numbers show; name what is left.
- Seconds are a Shot or [t0, t1]; a point is a Box or [x, y, t]; positions are fractions of the frame.

## The call in words

Name the object as a person would ("the bystander on the right", "the second runner from the left", "the running
couple"); the action's first argument, `what`, takes the detector's words ("white robe") or a Grounded instead. The
call does the rest and says what it decided in `run.warnings`: it grounds the object (finds it in each shot, picks
the one the words mean, checks the pick along its track: for your decision first, below), rewords the prompt for the
edit (for your decision too: below), holds what the scene names that touches it (`protect=[...]` your own list,
`protect=()` none; what the object carries or wears goes with it: a removal or a move takes it along, a replacement
is drawn over it) and finds a place said in words (`to=`). It edits the shots the object is confirmed in: a shot
where it was found but not confirmed, or whose pick you rejected, is left unedited and the run is not met, whatever
its check says (`run.unedited` names it). It renders once: a failed check comes back with its next try named
(`run.next_try`, yours to take: `run.retry()`); `tries=3` lets the call take up to three tries itself, each said in
`run.warnings` and kept in `run.tries`, within the session's renders. A latent replacement with refill takes two
renders. The first redraws the box around the old object. The refill from step 4 keeps the new object and fills
the remaining cells with background (`refill(run, edit=...)` for a batch). Use `dry_run=True` to preview the call.
Latent branches show a mask. Layer chains build their masks when they run.

Override inferred fields when needed. Use `kind=` for a specific detector query such as
`kind="jacket"`, `expect=` for the appearance to check, `recolour=` for a plain colour
change on an imported clip and `protect=` for objects to hold.

For a verified replacement or look, check motion as well as appearance. Inspect the outline
or the new shape's box and, where available, body joints in `run.checks["motion"]`. Look at
the worst times. If a look is weak, try an earlier entry, then a stronger redraw or a
replacement of the same shape. With `tries=`, the call can make these attempts within
its budget. If `run.checks["look_met"]` is true but `run.checks["motion"]["met"]` is false,
try a later entry at the same strength, step 2 then 3. For a draft consider step 5.
Compare both checks after `run.retry(entry=2)` or `run.retry(start=5)`. A later start may
preserve more of the motion while weakening the new look.

### Imported clips

On an imported clip, every action in words grounds the object with Qwen3-VL and rewords the prompt. Short calls
such as `take.replace("bag", "a wicker basket")` use the first phrase as `words=`. Supply a Grounded to reuse your
picks. If you supply a rewritten prompt, give `into` in its exact words. The detector can use a shorter name for the
new subject.

`take.replace(words="the man", into=...)` draws the new object from noise in the old one's own place, everything round it shown
to the model as it is (`restyle_by_repair`, 8 NFE). `take.restyle("wooden chair", "brushed steel")` paints the surface in the
new look's colour and draws it over (7 NFE). `take.recolor("white robe", "red")` and a restyle to a plain colour paint the
tracked surface from its own shading (`restyle_by_draft`, finish tint, no render). `route=` names another way:

- `"cells"` draws from noise in the original region. `"box"` allows a different outline with `shape="new"`.
- `"over"` paints and then redraws to guide the pose. `"draft"` composites a pixel draft.

Qwen3-VL looks at the take beside the original (`run.checks["look"]`). One with a defect is made again the way the defect calls
for, three takes at most, and the best is kept (`run.tries`, `run.next_try`). A route of yours is made alone unless `tries=`
asks for more. The look sees no motion and misses small faults: watch the video. Then change what is wrong:
`run.retry(route="over")` for a lost pose, `start=5` with it for more of the form, `seed=2` for a take that is only
garbled, `protect=["face"]` for a part to hold, `select="all"` on a recolour that left parts in the old colour. `verify=True` checks a
draft's motion too. Calling `restyle_by_draft` directly has it on.

`take.remove(words="the man on the left")` takes the man out by the clip's own layers (`remove_by_layers`, camera
chosen per shot): it keeps look-alikes by point, holds only what stands in front of him, takes his shadow or
reflection with him, and fills the hole from the frames that show what is behind it. Where those show less than 97% of
his place, the model draws the rest beside it (7 NFE), told what the place shows once empty, and Qwen3-VL looks at it:
when something new stands there, one more is drawn and the better kept (`run.checks["drawings"]`). `draw=False`
stops before the model (0 NFE): `run.checks["unresolved"]` gives the share of the hole no frame shows and the masks'
unknown pixels. For a flaw left, `layer_retouch` copies polygon patches from a frame that
shows the place clean (0 NFE), `remove_by_layers` with your own `prompt` and `place` words changes what is drawn, and
`route="repair"` (`remove_by_repair`) redraws his whole place on the clip's own latent, then goes on to the layers where
he was drawn back.

Detector queries with explicit locations keep their branch or FlowEdit path. Use `entry`, `seed`, `strength` or
`source_prompt` for FlowEdit.

## Its grounding

In this session the grounding is yours to judge: the call grounds with Qwen3-VL and waits there, nothing rendered.
It returns a Pending (print it; your code's answer lists it under `waiting`) with Qwen3-VL's answer shot by shot
(found or not, confirmed along its track or not, or two objects equally likely; its points and warnings), each find
drawn on its frame and shown after the code. If the frames show the object meant in every shot it should be in,
`p.resolve()` takes that answer (`p.value`, a Grounded) and goes on: its rewording waits next (below). If not, say
the object more closely, give the detector's words for it (`kind=`, when its word, shown with the answer, is
another thing), or pick and check it yourself and give your Grounded: `p.resolve(g)`.

```python
p = p.resolve()                                      # that answer taken: the prompt's rewording waits next
print(p)
```

Qwen3-VL may miss the intended instance where the object is one of several alike (which cone, which dancer), small or hidden along its
track (a far cone behind the rider's arm, a thin headband), or a part of a person (the jacket, not the person in
it). Where its answer shows another object or misses a shot, pick and check it yourself: in this session
`take.ground(words)` asks Qwen3-VL nothing; it shows each shot's detector boxes at three times, numbered from the
left on a sheet per frame, and `g.pending` lists what is yours to decide in each shot, with its question and images.
Pick the box (`g.pick(2, shot=1)`; a list for words naming several; a Box find saw in that shot also does): its
track through the shot is shown next, the box drawn where you picked it and at two other times. Then
`g.confirm(shot=1)` if every frame shows the object, or `g.reject(shot=1)` if no box is it or its track became
something else (the shot is left unedited and the run not met; if the object is not in that shot, ground with
`when=` the shots it is in). Give the decided Grounded to the call that waits (`p.resolve(g)`), or to an action as
`what`, in place of `words=` (`take.remove(g)`, `take.replace(g, into)`): it aims at your picks and still rewords the
prompt (for your decision), holds what touches it and names its next try; it refuses a Grounded with decisions open.
No box on the object: `query=` gives the detector other words.

```python
g = take.ground("the orange traffic cone")          # each shot's boxes, numbered on sheets shown after this code
print(g.pending)
```

```python
g = g.pick(1, shot=1)                                # its track's frames, shown after this code
```

```python
g = g.confirm(shot=1)                                # every frame shows the cone
p = take.remove(g)                                   # its rewording waits for your decision (next)
print(p)
```

## Its rewording

The call rewords the prompt with Qwen3-VL, which misses clauses it does not connect to the edit: what a replaced
person wore, a count said a second time, the old place of a move. So in this session it waits before it renders (a
Pending, nothing rendered) with the rewording for you to decide: the prompt's sentences that name the object or
what it wears or carries, each as the take says it and as Qwen3-VL's pairs reword it (`->`), the pairs [old, new]
(each old phrase words of the prompt, changed wherever it occurs), the pairs it refused, and the prompt they make.
Read each sentence as reworded: one that still says what the object was needs a pair of yours. Then `p.resolve()`
takes the pairs as they are, `p.resolve({old: new})` your pairs (it prints them as a dict to copy; changed or added
to, `""` cuts words), or `p.resolve("...")` your own prompt. Step by step, `take.reword_edit(change, about=g)` gives
the same rewording as a Reworded: print it, then `.accept()` or `.change({old: new})`, and the action takes it as
`prompt=`.

```python
run = p.resolve({"Three runners": "Two runners"})
print(run, run.checks, run.warnings)
```

```python
w = take.reword_edit("the chef in the white apron becomes a giant teddy bear", about="the chef in the white apron")
print(w)        # e.g. "A bearded chef wears a white apron and a tall hat" -> "A giant teddy bear wears a white apron ..."
```

```python
w = w.change({"wears a white apron and a tall hat": "has soft brown fur and a round belly"})
run = take.replace(words="the chef in the white apron", into="a giant teddy bear", shape="new", prompt=w)
```

## Every level

The API has levels, each holding the one above it: actions (the calls in words and their recipes, checked, with
their next tries), edits (Edit, batch, Region, redraw and the latent operations), harness (`tool(name, args)`: any
harness tool by its JSON arguments), raw (`job(spec)`: one worker job as the worker reads it, any kind and field;
`trajectory`, `latent` and `attention_map`: a take's stored latents and attention maps as arrays; `mask_file` and
`state_file`: a mask or a latent state of yours handed back as a file a job reads) and pixels (`read_frames`: a
take's or a run's frames as arrays; `write_video`: frames of yours as a clip in your folder, which `open_video` brings
in to edit and finish takes as the final run). Consult the session reference if the caller has limited
the API level. Combine methods as needed. For example, choose a point yourself and rewrite the prompt
with your own words (the same actions, step by step,
next), one choice of a recipe (`compose`), a tool's field no action has (`tool`), a field of the worker's job no tool
has (a repair's `region_bias` with its own steps and `inside`, its `margin`), a region or a state you compute from the
latents or the attention (`job` with `mask_file` or `state_file`), a cut, a held frame or a pixel fix of your own
(`read_frames`, `write_video`). Below the actions nothing checks a render and no next try comes: look at its frames
beside the take's, ask, and write in `notes.md` what each job changed and the method it is a step of. The rules stay:
a render counts against the cap once it is queued, failed or not; a job is refused before it renders when its region
holds no latent cell, a job it names is not finished, a file it names is missing, or a phrase it reads is not words
of its prompt; the worker reads a file you hand back as one array, never as code.

### The actions step by step

The call in words is made of steps you can take yourself, each with its own arguments:

- **The object.** `found = find(take, "<detector words>", take.shot(n))`; print its boxes at a few seconds,
  `found.shown` and `found.span`; pick the one meant (`found.leftmost(t)`, `found.nearest(x, y, t)`). Find what it
  carries and what stands beside it. Compare the detector boxes against a crop with
  `show(take, times, crop=box.grown(0.1))`. If a specific query misses the target, try a
  broader query such as "person" and inspect `found.nearest(x, y, t)`. Include carried items
  with `group=True`, even for one person ("man. guitar case."). Put neighbours in `protect`.
- **The prompt.** `prompt = take.reword({old: new}, shot=n)` changes only the edited words: a removal its number, a
  move or a mirror the places (and that the old place is empty), a replacement the object and its look (what it
  wore too). Describe the vacated space positively to reduce the chance of a returning subject.
- **The action** on the detector's words at that point, with what it holds (`protect`) and the prompt's words for it
  pushed out (`push`); count changes how many there are. A probe (`probe=True`) stops at a middle step and shows the
  previews; `run.finish()` makes the pass. batch renders several edits in one pass. On imported clips
  (`open_video`), `restyle_by_draft` and `remove_by_layers` work on the clip's pixels. Use `restyle_by_repair`
  or `remove_by_repair` to redraw on its latent. A take's last
  edit: `finish_edit`. A few shots of a long take: `clip(take, shot, prompt)`, edit the clip, `insert(take, run)`.
- **A leftover, or a region no recipe makes.** One leftover: `fix(run, box, when)`. A region no recipe makes:
  `redraw(take, region, when, ...)` with a Region (`Region.object(...)`, `Region.box(...)`, `|`, `&`, `-`,
  `.grow()`). A recipe to change in one place: its latent operations (next).

Remove one of several people:

```python
take = open_take("source_take")
sprint = take.shot(2)
people = find(take, "person", sprint)
t = sprint.times(3)[1]
print(people.count(), people.shown, [b.corners for b in people.at(t)])
runner = [0.25, 0.52, t]                             # choose a point from the measured boxes
box = people.nearest(*runner)
show(take, sprint.times(3), crop=box.grown(0.1))     # is it the runner?
prompt = take.prompt
for n in (1, 2):                                     # each shot whose text counts them
    prompt = reword(prompt, {"Three runners": "Two runners"}, shot=n)
run = take.remove("person", at=runner, protect=["bicycle", "bench"],
                  push=["runners in blue jackets"], prompt=prompt)
print(run)
if run.next_try:
    run = run.retry()                                # the recipe's next try: its knobs and the failure they answer
    print(run)
show(run, sprint.times(3), ref=take, crop=box.grown(0.1))
```

Move a couple to the right of the road, their shadows with them, after a probe:

```python
take = open_take("source_take")
shot = take.shot(2)
couple = find(take, "man. woman.", shot)
dx = round(0.65 - couple.best(shot.times(3)[1]).center[0], 3)
prompt = take.reword({"along the middle of the lane": "on the right side of the lane, leaving the middle clear"},
                     shot=2)
probe = take.move("man. woman. shadow.", dx, shot, phrase="on the right side of the lane", push=["the couple"],
                  group=True, prompt=prompt, probe=True)
run = probe.finish()
print(run, run.checks)
if run.next_try:
    run = run.retry()
```

Turn an object into another, only its own cells redrawn:

```python
take = open_take("source_take")
toy = "green toy dinosaur"
prompt = take.reword({"large dinosaur": toy, "scaly skin": "smooth plastic",
                      "sharp teeth": "rounded teeth"})
prompt = reword(prompt, {"the dinosaur walks": "the toy walks"}, shot=2)
prompt = reword(prompt, {"the dinosaur turns": "the toy turns"}, shot=3)
shots = [take.shot(2), take.shot(3)]
run = take.replace("dinosaur", toy, [shots[0].start, shots[-1].end], rgb=[0.45, 0.7, 0.2],
                   shots=shots, protect=["car"], prompt=prompt, room="object")
print(run)
show(run, [1.0, 2.0, 3.0], ref=take)
```

Two edits in one render (two of the three runners), a failed one tried again while the other stays as it was:

```python
take = open_take("source_take")
prompt = take.prompt
for n in (1, 2):
    prompt = reword(prompt, {"Three runners in blue jackets": "One runner in a blue jacket"}, shot=n)
gone = ["blue jacket"]
run = batch(take, [Edit.remove("person", at=[0.25, 0.52, 1.0], push=gone, name="left"),
                   Edit.remove("person", at=[0.75, 0.52, 1.0], push=gone, name="right")], prompt=prompt)
print(run.checks)
if not run.met:
    run = run.retry()
```

Select complete shots from a longer take and preserve their noise through an import.
Here `ending` describes the selected shots starting at zero and `toy_prompt` describes the target.

```python
part = clip(take, [take.shot(2).start, take.seconds], prompt=ending)
web = open_video(part, ending, frames=round(part.seconds * part.fps), width=part.width, height=part.height,
                 noise_from=part)
toy = restyle_by_repair(web, "dinosaur", "a green toy dinosaur", toy_prompt, shots=list(web.shots))
whole = insert(take, toy)
```

### The latent operations

Each action is a recipe of latent operations on its object's region: `Fill` (the background in its place: fill auto,
plate, knn or hold), `Shift` (moved dx), `Flip` (mirrored), `Renoise` (fresh noise, its outline painted first with
paint), and the prompt's words steered in (`pull`) or out (`push`), from an entry step, in one `Pass`.
`Edit.<kind>(...).latent(take)` shows an action's Pass. To change one choice of a recipe, change the pass and render
it with `compose`; nothing checks a composed pass, so look at the frames and ask. Here the first example's removal,
its fill knn at seed 2 (runner, box and sprint as there):

```python
prompt = take.prompt
for n in (1, 2):
    prompt = reword(prompt, {"Three runners": "Two runners"}, shot=n)
p = Edit.remove("person", at=runner, push=["runners in blue jackets"]).latent(take)
print(p.ops, p.steer, p.entry)
run = compose(take, p.changed(ops=(Fill(p.region, "knn", seed=2),)), prompt=prompt)
show(run, sprint.times(3), ref=take, crop=box.grown(0.1))
```

### The harness and the raw level

A tool's field no action has, by its JSON arguments; a worker job's field no tool has; a region or a state of your
own from a take's latents and attention:

```python
t = trajectory(take)                                 # its steps, each kept state's sigma, the latent's shape, its maps
print(t["states"], t["latent"], t["tokens"], t["maps"])
man = tool("make_mask", {"source": take.id, "mask": {"detector": {"query": "man", "track": True, "grid": "latent",
                                                                  "dilate": 1}}})["file_spec"]
robot = "towering chrome robot"                      # words of the prompt it renders under
run = job({"kind": "repair", "source": take.id, "start": 4, "prompt": prompt, "mask": {**man, "feather": 1},
           "margin": {"grow": 2, "weight": 1}, "record": [robot],
           "region_bias": [{"phrase": robot, "region": man, "inside": 5, "outside": 0.0, "steps": [4, 5, 6, 7]}]})
print(run["job"], run["record"])
show(run["job"], [1.0, 3.0], ref=take)
heat = attention_map(run["job"], robot, 7)          # where the run read the phrase at its last step: [frames, h, w]
x = latent(take, 3)                                  # the state entering step 3: a state of your own from it
x[:, :8] = latent(take, 2, frames=[0, 8])            # its first 8 latent frames as they stood a step earlier
early = job({"kind": "repair", "source": take.id, "start": 3, "prompt": prompt, "mask": mask_file(take, heat > 0.5),
             "state": state_file(take, x)})
```

Give two people separate expressions using one tracked face mask and one `region_bias`
entry per person. Confirm the left and right identities in each shot. The target prompt
`laughing` must contain both phrases.

```python
couple = [web.shot(1).span, web.shot(2).span]       # use only shots showing both faces
she, he = (tool("make_mask", {"source": web.id, "mask": {"union": [
    {"detector": {"query": "face", "track": True, "grid": "latent", "dilate": 1, "within": w, "pick": pick}}
    for w in couple]}})["file_spec"] for pick in ("leftmost", "rightmost"))
SHE, HE = "smiling gently", "laughing with his eyes closed"
bias = [{"phrase": words, "region": face, "inside": 4, "outside": 0.0, "steps": [3, 4, 5, 6, 7]}
        for words, face in ((SHE, she), (HE, he))]
run = job({"kind": "repair", "source": web.id, "start": 3, "prompt": laughing, "region_bias": bias,
           "mask": {"union": [she, he], "feather": 1}, "margin": {"grow": 1, "weight": 1}})
show(run["job"], [0.5, 4.5], ref=web)                # then a pass from step 5 at 7 on it, as restyle_by_repair does
```

### Pixels

Read a frame, time interval, Shot or whole video using `read_frames`. It returns uint8
arrays shaped [frames, height, width, 3]. The time of frame i is i / 24 seconds. Write a clip
with `write_video` in the sandbox. Use `open_video` to edit it, optionally with `noise_from=`
a take of matching dimensions. Inspect it before submitting it as a final result.

For a transition between two aligned runs, freeze a frame, zoom in and out and reveal the
changed pixels from the top. Continue with the edited run.

```python
import numpy as np
a, b = read_frames(take), read_frames(run)           # one canvas: frame i at i / 24 s
k, n = round(3.125 * 24), 48                         # frozen at 3.125 s for 2 s
h, w = a.shape[1:3]
differ = (np.abs(a[k].astype(int) - b[k]).sum(-1) > 60)[..., None]      # where the run changed the frame
held = []
for i in range(n):
    z = 1 + 0.6 * i * (n - 1 - i) / (n - 1) ** 2     # the camera's zoom: 1, 1.15 halfway, 1
    ys = ((np.arange(h) - h / 2) / z + h / 2).astype(int)
    xs = ((np.arange(w) - w / 2) / z + w / 2).astype(int)
    wiped = (np.arange(h) < h * i / (n - 12))[:, None, None]            # the wipe's edge, moving down
    held.append(np.where(differ & wiped, b[k], a[k])[ys][:, xs])
cut = write_video(np.concatenate([a[:k], np.stack(held), b[k + 1:]]), "cut")
show(cut, [3.0, 4.0, 5.0])
```
