# Editing guide

Call `guide` without a topic for the index. Request one card with `guide {"topic": "move"}`.
Cards describe starting settings, checks and possible retries. Match them to the source,
the requested change and the available budget. A suggested retry is a choice, never a verdict.

## choose

Choose the smallest change that can satisfy the request.

- **The level.** For location or presence, consider `remove`, `mirror`, `move`, `count` or
  `duplicate` in a `branch`. For appearance or an effect, consider `look` or `effect` in
  `flowedit`. For a different object, use `replace` for a similar shape or `replace_shape`
  for a different outline. On filmed input, see `imported` for ways to reuse pixels first.
- **Read the card** for the selected operation. Use its input fields to build your request.
- **When two methods fit.** A branch can preview multiple edits in one probe with `stop` 4 and
  `preview_at` [2, 3]. Check a weak appearance change against a replacement. FlowEdit runs
  to completion, so compare methods on a `clip` covering a complete shot where practical.
  If a latent move fails, compare a cutout placement. For removals on filmed input, compare
  `remove_by_layers` and `remove_by_repair`. Independent renders cannot all be replayed as
  edits of one pass.
- **How to compare two tries.** Check the requested change first. Use the kind's check, `ask` at three
  times or `detect` with `score` and `shown`. Inspect the hold through `kept_region_psnr`,
  `compare` and its `changed_outside`, and `check_seams`. Use `frames` with `crop` at matched
  times. Record remaining defects even if one candidate compares favourably.
- **Budget.** Preview requests before committing render time. Dry runs do not queue a render.
  They can compute masks on a GPU when a source exists. An unavailable mask remains unchecked.
  A probe runs only the selected steps. FlowEdit from step 1 at zero strength uses two predictions
  per step on the eight-step grid. Account for the configured render limits on clips as well.
- **Order.** When combining methods, branch first, then apply any looks that require early
  states. Leave `latent_edit` and `repair` until later as they may lack the early states.

## observe

Inspect the shot, object and mask, then check the edit at the same times.

- **Shots.** Compare `find_shots` and its `other_cuts` with `frames` on both sides of a
  possible cut. Distinguish a change of view from a flash. Check the picture against the text
  when planned cuts coincide or a latent frame straddles a cut.
- **Objects.** Use `detect` with the shot's `time` and `every` 2 or 4. Read the boxes at the
  first and last detections. For one instance give `at` as [x, y, t], using fractions of the
  frame and seconds. Another point after a gap can help the tracker recover.
- **What goes with it.** Find carried objects separately. Use a combined `query` such as
  "man. guitar case." with `group` true to take both. Use `protect` for neighbours to preserve.
- **Masks.** Check an available dry-run overlay at the beginning, middle and end of the shot.
  Inspect coverage in each latent frame. A gap in the magenta region can leave part of the
  object behind. Add `at` where tracking fails, split `shots` at a cut or compare a separate
  `make_mask` for carried items.
- **What the edit became.** Compare branch previews from `preview_at` [2, 3] with the source. Watch for
  a returning subject, an unchanged replacement or a missed shift. Use `preview_steps` for
  a take's predictions.
- **Where the prompt's words are.** Use `read_attention` to locate a recorded phrase. Diffuse attention can
  cover too much background. Compare the area with a detector mask.

## prompt

Rewrite the edited clauses and keep the rest of the source description.

- For a removal, count, move or mirror, check what the frames show before changing numbers
  and positions. Describe the vacated space and where the subject now belongs.
- When replacing a subject, revise recurring descriptions and any character list. Keep
  shared traits such as scale and position. Describe the new material, silhouette and parts
  during the edited interval. Check that held shots remain consistent with the original.
- For a look, edit only the appearance words in the current pass. For filmed input, give
  `source_prompt` a detailed description of clothes, pose, gaze, object state, camera and
  lighting. Use that description as the starting point for the target.
- Inspect `old_words` warnings. A remaining reference can pull the old object back.
- `reword_edit` with `about` returns `clauses` showing the relevant source and target sentences.
  Read them before accepting the proposed `prompt`. Check repeated counts, clothing and
  old positions. Correct any missed text and verify the exact phrases used for steering.

## remove

Remove a specific subject and fill the space it leaves.

- **For** a selected instance. Use `count` for a new total or `move` to keep the object elsewhere.
- **Acts on** the object's latent cells. The default fill can reuse background from other
  frames. The take supplies the noise and `push` steers the object's words away.
- **Entry** step 1. A later start can retain too much of the original layout.
- **First try** Give the old object's `query`, its `time` and optional `shots`.
  Use `at` in each shot or identify the instance with `which`. Give `push` words present
  in the target prompt and list neighbouring subjects in `protect`.
- **Observe** the span with `detect` and check the mask throughout that span.
- **Check** `seen_share` should be at most 25%. A `changed_around` warning above 0.2 can
  indicate a redrawn neighbour. Compare the boxes before and after, verify the new count
  and inspect the old location close up.
- **If it fails** For repeated or smeared background, attempt 2 changes the noise. For a faint
  remnant, attempt 3 widens the mask. For a returning object, attempts 4 and 5 increase
  the negative bias to -4 and -6.
- **Also try** `remove_by_layers` or `remove_by_repair` on an imported clip.
- **Traps** A missed edge can survive the hold. Check the full shot for added objects too.

## mirror

Reflect a subject or group horizontally while keeping the scene in place.

- **For** a subject or group that should face the opposite way. Use the mirror operation
  in `latent_edit` to flip the whole scene. To reverse motion along a path with significant
  depth, consider the `retime` state operation instead.
- **Acts on** the current and reflected locations. The state operation moves the subject
  and its noise, fills the old location and can refine the region from the prediction at
  step 3 with a one-cell margin.
- **Entry** step 2 by default, once the initial layout has formed.
- **First try** Name the subjects and what they carry in `query`, set `group` true for
  several detections and give the shot's `time`.
- **Observe** the whole mask, its reflection and all carried objects through the shot.
- **Check** `mirrored_share` expects at least 60% of sampled frames to match the source
  count with partners at reflected centres, x becoming 1 − x. Inspect the frames named by
  `warn` for extra or missing subjects. Run `check_seams` and inspect each old location.
- **If it fails** Try attempt 2 for ghosts or smudges. Use attempt 3 to disable refinement
  if it cuts through the subject. Include any item left behind in the query.
- **Traps** Horizontal reflection preserves size even when perspective calls for a change.

## move

A subject or a group shifted sideways inside its shot.

- **For** a horizontal displacement measured as a fraction of the frame width.
- **Acts on** signal and noise at the source. Fill the old position, pull `phrase` into
  the new one and steer `push` words out of the old one.
- **Entry** step 2 by default. A later entry can help a small or distant subject keep its pose.
- **First try** Measure `dx` as the target x minus the box centre from `detect`. Positive
  values move right. Include what the subject carries and any shadow or reflection that
  should move in `query`, using `group` for multiple detections. Give `time`, `phrase` and
  relevant `push` words. Describe the vacated area in the prompt.
- **Observe** both positions in the mask. In a probe, inspect the predicted location at step 3.
- **Check** `shift` should reach at least half of the requested displacement in the right
  direction. `left_at_old` should be at most 25%. Compare box sizes and inspect the
  first and last kept frames.
- **If it fails** For a subject pulled back, attempt 2 raises the phrase bias to 3,
  attempt 3 enters at step 3 and attempt 4 at step 4. For a ghost, attempt 5 sets the
  push bias to -4. Each changes its own setting relative to attempt 1. Replay unaffected
  edits when adjusting one entry.
- **Also try** Move the finished latent with `latent_edit`, repair seams from step 5
  and consider `region_bias` at the new location. Do this after any early-state edits.
- **Traps** Check for a second subject at the old position and a detached shadow.

## count

Change how many instances appear in a shot.

- **For** a target number of objects. Use `remove` to specify exactly which one leaves.
- **Acts on** every instance of the query, using the take's noise under the new count.
- **Entry** step 1.
- **First try** Give `query`, `time` and any `protect` subjects. Omit `at`. State the new
  number in the prompt wherever the old count appeared.
- **Observe** the boxes over time and check for occlusions.
- **Check** Compare `detect` and `ask` at two times or from two views.
- **If it fails** Try attempts 2 and 3 for different noise seeds. Check the count again.
- **Traps** Stacked objects can confuse both detectors and visual questions.

## duplicate

Copy one selected instance beside the original.

- **For** adding a copy with a specified offset. Use `count` for a different total or
  `remove` to take an instance out.
- **Acts on** signal and noise from the source. Only the copy's location is redrawn,
  with `phrase` steering the description there.
- **Entry** step 2.
- **First try** Give `query`, `time`, a point `at` on the intended instance and `dx`
  measured from the boxes. Allow at least one subject width of free space where practical.
  Update the prompt's count and supply `phrase` for the copy or its location.
- **Observe** the proposed destination throughout the shot.
- **Check** Look for one extra box near the shifted centre in at least 60% of eligible
  samples. The check excludes destinations outside the frame. Compare pose and motion.
- **If it fails** For a fading copy, attempt 2 enters at step 3 and attempt 3 at step 4.
  A larger subject or closer view may help if the mask contains few cells.
- **Traps** A destination overlapping another object can redraw it too.

## replace

Replace a subject with another of similar shape and size.

- **For** a new object in the old position. Use `look` for a surface change or
  `replace_shape` for a different silhouette.
- **Acts on** the box around each tracked outline and adjacent latent frames. By default,
  the region grows one cell, the old outline gets an `rgb` guide, the new `phrase` is
  pulled in and a coarse lock begins at step 3. The box also redraws exposed background.
- **Entry** step 1 on the take's noise.
- **First try** Give `query`, `phrase` exactly as it appears in the target, `rgb` in 0..1,
  `time` and any `shots`. Protect foreground objects and visible neighbours with `protect`.
  Check that old descriptions are gone from every relevant clause.
- **Observe** the colour and shape in a step 3 preview.
- **Check** Compare `p_yes` on the edited frame with `p_pair` beside the source. Both
  should support the change. At other times use `ask`, `detect` and close-up `frames`.
  Inspect texture, location, scale, the box edges and motion as described in `check`.
- **If it fails** Correct the prompt first. For a persistent old appearance, attempt 2 drops
  the lock and attempt 3 also drops paint. For a weak replacement, attempt 4 raises the
  bias to 4. For a smear, attempt 5 changes the noise. If `look_met` is true and motion
  fails, compare `entry` 2 and 3. A later entry can weaken the new appearance.
- **Also try** A look on a short complete shot or `restyle_by_repair` for filmed input.
  A tint or `route="draft"` can help with a simple colour change.
- **Traps** Protect what shows through gaps in the subject as well as objects in front.
  A missing tip or limb can leave a strip of the original.

## replace_shape

Draw a different silhouette inside the replacement box.

- **For** a shape change such as a lighthouse becoming a windmill. For a similar outline
  consider `replace`. For a costume that should follow the same body, compare a look.
- **Acts on** the same region as `replace` without the painted outline or coarse lock.
- **Entry** step 1 with the new `phrase` steered into the region.
- **First try** Give `query`, `phrase`, `time`, `shots` where needed and `protect`.
  Allow room for extended parts with an explicit mask or a wider box.
- **Observe** whether the new silhouette fits through the shot.
- **Check** As for `replace`, with motion measured on the box. Use `check_seams` where
  the new shape approaches the edges.
- **If it fails** For clipping, attempt 2 expands the box. If the shape is faint, attempt 3 raises
  the bias to 4. For a smear, attempt 4 changes the noise.
- **Traps** Space for a new shape can also allow the pose to change.

## look

Change a surface or colour while following the existing subject.

- **For** a new appearance with similar geometry. For identity changes consider `replace`.
- **Acts on** the object's cells. FlowEdit evaluates the source and target at matching
  noise levels and uses the difference between their predictions.
- **Entry** step 1 by default, on the source or a completed branch with early states.
- **First try** Give `query`, `phrase`, `time` and optionally `which`. Change just the
  relevant words in the target prompt. For a filmed clip supply `source_prompt`. Use
  `expect` to describe what should be visible, including the whole object for a part.
- **Observe** all material layers, shadows and the boundary beside other people.
- **Check** Compare the appearance alone and beside the source, then check motion.
  Ask about the look at further times and inspect the edges at full resolution.
- **If it fails** For a weak look, use an earlier `start`, one step at a time down to 1,
  keeping strength fixed. Then try `strength` 0.5, then 1 with `rgb` for each look.
  Half strength mixes in a redraw. At 1 the redraw supplies the update. If needed, try
  a replace of the same shape. If the look holds but motion fails, use a later `start`, the noise level
  corresponding to step 2 and then 3, keeping strength fixed. Compare appearance and
  motion after each attempt. Check `run.next_try` and respect the retry budget.
- **Also try** Compare `replace` on a complete shot. For a plain colour on imported
  input, try `draft_tint` or `restyle_by_draft`. See `choose` for comparisons. On generated input, preserve the original
  trajectory where possible. Reimporting a draft changes the reconstruction and requires
  separate handling of the soundtrack.
- **Traps** A colour can reach a neighbour if the selection is too broad. Review
  `motion.worst` and report trade-offs between appearance and pose.

## effect

Add a local moving effect such as light or steam.

- **For** an effect attached to an object or one of its parts.
- **Acts on** the FlowEdit region grown one cell, with an optional `trail` specified
  in latent frames of motion or as [dy, dx] shifts in frame fractions.
- **Entry** step 1 by default.
- **First try** Give `query`, `of` for the containing object, `phrase`, `time` and a
  suitable `trail`. Add a point `at` after a tracking gap.
- **Observe** the part and its path, especially near the edge of the frame.
- **Check** Ask at three times and inspect the frames for continuity and shape.
- **If it fails** Review the frames to decide. Options include a longer `trail` for a
  clipped effect, no `trail` for spill, or the part named with `of` to narrow the region.
- **Traps** The automatic check may miss an effect that drifts away from its source.

## check

Check the requested change, motion and surrounding scene separately.

- **The request** is evaluated in `checks`. Inspect `seen_share` and `changed_around` for removal, `shift` and
  `left_at_old` for a move, `mirrored_share` for a mirror, `p_yes` and `p_pair` for a look.
  Use observable words for `expect` or `phrase`. Follow up on each `warn`. Use `ask` at
  three times, including paired questions with `against`. Compare `detect` boxes, scores
  and `shown` across the same times.
- **The motion** check is reported in `motion`. Inspect the object or its wearer along the track. The outline check allows
  distances of 1.5% of subject size on the source side and 15% on the edited side for bulk.
  More than 2% of the source outline's area beyond those tolerances flags a frame. The motion
  check seeks at least 90% of frames within tolerance. For a new shape, compare box centres
  and sizes instead, with displacement and size thresholds of 20% and 30%. A replacement
  whose target words no longer name the query can use this test, as can a redrawn look.
  With the pose extra, `pose` can compare 13 body joints in matched boxes. A frame can fail
  if fewer than half of the source joints are visible or the second largest displacement
  exceeds 12% of subject size. Read `motion.joints`, `motion.worst` and `adjust`.
  For a checked appearance edit, `met` requires both the look and motion. `look_met`
  records the appearance verdict separately.
- **After each pass** check the subject's previous and current positions, then match
  neighbours by position and size. Record the measurements.
- **The hold** can be checked through the recorded metrics. Read `kept_region_psnr` and the editable fraction. Use `compare` to
  examine `changed_outside` and `check_seams` to look for new boundary artefacts. If needed
  compare a retry with the suggested margin. A latent hold does not guarantee identical pixels.
- **The frames** can reveal additional defects. Compare the first and last kept frames and inspect the edges with `crop`.
  Record visible defects even when a numeric check passes.
- **The final** result needs its own evidence. Review `check_final` when available. The agent can record the verdict
  in `outcome.json`. A kind uses its own checks. A redraw, composition, local fix, raw job or
  chain can use the expected words and motion if the subject is known. Without a usable
  description or completed check, report the result as unchecked.

## pixels

Use the finished take for local repairs and pixel finishing.

- `latent_edit` can move selected cells, mirror the full scene or insert a clip into a longer
  trajectory. Use `repair` on seams.
- For a late repair, step 5 retains more of the original signal than step 3. Steer the
  new words with `region_bias` if the subject returns to its old appearance.
- When available, `finish_edit` sets the result back into the source pixels. Compare the
  result with the earlier attempt.
- If combining these operations with FlowEdit, complete the early-state edits first.
  The late jobs can lack the step 1 state.

## layers
Choose by what the source actually shows. Start with an imported job and keep it for comparison.

- For a background visible elsewhere in the shot, use `layer_remove`. Choose `at` for a specific
  instance. Use `cast` for a shadow or reflection. Reuse the same selection for the subject and cast.
  Consider `camera=keys` for a reliable camera path and `camera=track` for local background motion.
  Choose these explicitly. Inspect the draft and any warnings.
- Both `layer_remove` and `remove_by_layers` accept `pick=surest` or `pick=all` for individual tracks.
  Use `also` for riders and leave `others` enabled to protect bystanders. Inspect `subject` for gaps.
  With `cast=shadow`, `reflection` or `all`, the chain shares this selection with the cast step.
  For custom shadow settings, call `cast` separately and pass its masks. Shadow `reach` is in pixels.
  Camera `keys` takes `parts` and `reach` in frames for the fallback to flow. With `track`, try `aligned`
  for registration drift. Flow defaults to CPU DIS. RAFT requires GPU memory and weights.
- For a small leftover edge, `layer_retouch` copies pixels into keyed polygons. Give it the source
  job, the draft path and patches in job frames and pixel coordinates. Choose the donor in the same
  shot. Inspect the patch through motion. No denoising is needed.
- If no frame contains the background, `remove_by_layers` draws the missing part (a render). With `draw` false it
  stops at the layers and returns that part in `unresolved`. By hand, `repair` the returned `unknown_region` on the
  imported draft (`hold` clean, `start` 1) and set it in with `composite` and `unknown_masks`. `plate_complete` puts a
  repaired plate patch into the plate instead.
- Preview paint with `draft_tint`. A raw draft is an intermediate. Use its saved masks in
  `composite` or use `restyle_by_draft` for the full operation. A layer mp4 has no latent trajectory.

## imported

Import a filmed clip as a take and reuse its visible pixels where possible.

- **Import** with `import_video` and a caption of the original shot. Each step pairs the encoded
  latent with fixed seed noise. Use `noise_from` for a matching take's noise. Change steering
  gradually and inspect for flat colour or smears. Keep the original file. The working take
  follows a 24 fps grid, may have padding and holds to the VAE reconstruction. Use `export_video`
  for the visible interval and original soundtrack when available.
- **First tries** by requested change
  - For a plain colour, `restyle_by_draft` with `finish=tint`. Select the old hue if specified
    and protect the wearer's face.
  - For a new surface or material, `restyle_by_repair` painted and drawn over with route `over`.
  - For another object, animal, character, costume or garment in its place, `restyle_by_repair`
    from noise in the selected cells with route `cells`.
  - For a light look or an effect, `flowedit`. See `look` and `effect`.
  - For a removal, `remove_by_layers`. Start with the background visible in other frames.
- **Then look** beside the original at four moments and through motion. Treat `check_edit`
  as evidence and inspect any remaining defects. Use the following suggestions with
  `edit_subject` settings in `how` or Python actions, trying one change at a time.
{fixes replace restyle recolor}
- **In words** review the configured `tries` and render budget. A call may make further
  takes on its own. Agents can inspect one attempt before choosing the next.
- **A look** with FlowEdit benefits from a full `source_prompt` covering pose, clothing,
  object state, lighting and camera. Change the target words in that description.
- **A new look by a draft** uses `restyle_by_draft` or the `draft` route. A tint reuses
  the tracked shading. A repair can `refine` the painted area, `redraw` the outline or replace
  the old instance. With `freedirector agent --finish-edit`, use `composite`. Otherwise combine
  `draft_tint`, `import_video` with `noise_from` where appropriate and `repair`.
  Prefer seed noise when an inverted import would restore the old subject.
- **A removal** can start with `remove_by_layers`, `camera=auto`, protection for foreground
  objects and a matching shadow or reflection. When less than 97% of the area is visible
  elsewhere, a drawing can fill the rest from step 1. Use `draw=false` to retain the draft
  and review `unresolved`. If the drawing fails, revise `prompt`, `place` and `push`
  before changing the seed. Try `layer_retouch` with a clean donor for a small defect.
- **A removal by a latent redraw** uses `remove_by_repair` or `route="repair"`. Pull in
  background phrases and push out competing words. Check for other objects appearing at
  the vacated position. Without pixel finishing, build a `make_mask` region and `repair` it.
- **The clip's layers by hand** start with a `layer_remove` draft. For unseen areas,
  import the draft, `repair` its `unknown_region` from step 1 with a clean hold and use
  `composite` with `unknown_masks`. Give rigid moving objects in `movers` and use
  `camera=track` for a moving background. Compare `flow` or `keys` explicitly. Use
  `carried` for details moving with the subject and `protect` for crossing foreground.
- **Edits set back at once** can share a single call. Use `composite` with a `subjects` list and shot limits.
- **A shadow or a reflection** can extend past the tracked object. Use `cast` with `kind`
  shadow, reflection or all. Inspect `overlay` and share `masks` with `layer_remove`,
  `draft_tint` or `composite`. If the silhouette changes, check the edited cast as well.
- **Also try** comparing a regional latent edit with a layer edit of the same shot.

## restyle_by_repair

Draw a new subject or material on the selected region with clean surroundings.

- **When** a filmed object changes identity, costume or surface. For a plain colour start
  with a draft. For a light effect consider FlowEdit.
- **Three ways** correspond to the `route` of an edit in words.
  - `cells` uses `start` 0 without `rgb`. Draw from noise inside the old cells in one pass.
  - `box` uses `room` true without `rgb`. A box grown one cell allows a new outline.
  - `over` paints a natural `rgb` from `colour` under the scene's lighting. Start with `flatten` 0.7,
    then draw from step 2 for a replacement or 4 for a new surface or colour. A finishing
    pass from step 5 can refine the result.
- **First try** Give `query`, `change`, an accurate target `prompt` and a matching `phrase`.
  Describe distinguishing parts with `fuller_words`. Use `reword_edit` with `anew` to
  remove old terms. Supply `expect` for a shorter visual check, `words` for the original
  subject, `at` for instance points, `shots` for separate shots and optionally an `id`.
  Use `leave` for occluders and `protect` for parts that should stay, such as a face.
- **Check** Read `look` for `is_there`, `old_left`, `added` and `changed_beside`.
  Inspect `take_job` against the source at four moments and review movement separately.
- **If it fails** See the defect suggestions in `imported`. Protect affected parts or
  try one different `seed` for a malformed object drawn from noise.
- **Traps** A box can include a neighbour. Painting can retain old colours or over-saturate
  the result. A garment mask can include its wearer. Inspect the mask and the extra held
  cells around protected parts. Inversion noise can draw back the original appearance.

## restyle_by_draft

Tint a measured surface or use the painted layer as the starting point for a repair.

- **When** a filmed surface needs a plain colour or another method retains too much of
  its old appearance. Try `restyle_by_repair` for a new material or outline. On generated
  takes consider a branch before reimporting a draft. To choose a draft explicitly in
  words use `route="draft"`.
- **Tint** with `finish=tint` to place the measured paint mask over the original.
  No repair runs and `take_job` is null. Inspect `take` and the protected pixels.
- **Refine** with `finish=refine` to repair inside the painted area. Both fixed-outline
  finishes take `source_rgb` for a specific old hue. Use `select` for a surface class.
  The raw tool does not infer a specific hue from `query` or `source_hues`.
- **Redraw** with the raw default `finish=redraw` and supply `new_query` to track a
  changed silhouette.
- **Replace** with `finish=replace` to cover the old instance, any `also` objects and
  the new outline, excluding `protect` and `leave`. Here `select` limits the paint.
- **First try** Give the original `query`, `rgb`, rewritten `prompt`, matching `phrase`,
  optional `expect`, `shots` and `id`. For one material try `select` all. Try `flatten`
  0.2 on folds or 0.5 on a smooth replacement over a pattern. Inspect the outline before
  naming exclusions in `leave`. Use `protect` for objects in front. Start with `guard`
  wide for separated foreground, touch for clothing against skin and tight for an item
  on the subject. For a repair, start at step 4 with dilation 1, inside 2 and seed 0.
- **Check** Inspect each try's `check`, `shown`, score and `overlap`. For a repair compare
  the new look and motion with the source, including the `worst` times. Inspect `take`
  at several times, zooming in on faces, hands and occlusions.
- **If it fails** For a changed pose, try `start` 5. For a weak appearance or a clipped
  outline use `start` 3 and check the wider dilation. Try a later start for lost detail.
  Use a wide guard for double edges or a tight one for unchanged rims. Review `leave`
  at collars, hair and skin. Compare `seeds` [0, 1, 2] only for a generative repair.
  Options include an `rgb` nearer the target and `cast`, the cast tool's masks of kind reflection.
- **Traps** Dominant or bright selection can miss shaded folds. Broad exclusion masks
  can leave old colours behind. Include attachments in `also` when using a flexible
  outline. Limit tracking to individual shots. Use `export_video` to restore sound.

## remove_by_repair

Redraw the vacated area on the imported latent and finish on the source pixels.

- **When** a layer fill cannot recover enough background and you choose `route="repair"`.
  For a generated trajectory consider the `remove` kind.
- **First try** Supply `query`, `at` for instance points, `shots` and a target `prompt`
  with the subject removed. Use `reword_edit` with fewer and `hole_phrases` to find
  `pull` words for the background and `push` words for competing objects. Protect
  neighbours with `protect`. Enable `shadow` when relevant and optionally set `id`.
  Start at step 1 with a tracked mask grown one cell, feather 1, a one-cell margin,
  pull +4 and push -4. Use seed noise for an inverted import, then `finish_edit`.
- **Check** The `gone` verdict allows detections in at most 25% of samples. Review
  `cast_left` for shadows and `behind_seen` when the subject returns. Inspect the
  vacated area, including a close crop for small details, and compare nearby objects.
- **If it fails** For a returning object with at least 90% background coverage, try
  `route="layers"` with drawing disabled. For a shadow with more than 50% outside
  the redraw, use `cast` "shadow" (or the cast tool's masks). If a neighbour changed,
  name it in `protect`. Options for missing background include a repair of that part, never a draft's blur.
  For a local ghost, consider a repair of that stretch from step 2 with fresh noise.
  For seams, try the margin band, then a late-step repair of the band. For hallucinated
  replacements try the layers when other frames show its place. For layout drift try
  `start` 2, watching for a returning outline.
- **Traps** A passed disappearance check can coexist with a different unwanted object.
  Inspect the edge of the finished region for doubled outlines.

## remove_by_layers

Use background visible in other frames and draw only what the source cannot supply.

- **When** removing a subject on filmed input. Use `behind_seen` to estimate coverage.
- **First try** Give `query`, `box` or `at` for the instance, rigid `movers`, and
  `camera=auto` to select per shot. Use `protect` for foreground occluders. Holding
  background can block useful donors. Match `cast` to the shadow or reflection.
  Try `feet` 28 below a standing subject or 0 below a hat, and `grow` 12. Give
  `shots`, optional extended `context` from the same shot and optionally `id`.
- **What is drawn follows the words** in `prompt`. Describe the bare surface and its surroundings. Pull the exact `place` phrase in and `push` competing objects out.
  `hole_phrases` can suggest these. Supply `words` for visual checks and use `seeds`
  for subsequent drawings where needed.
- Use `pick`, `at`, `also` and `others` for individual tracks. The built-in cast shares
  this selection. Check `subject` for tracking gaps. Choose `camera=keys` explicitly
  for stable registration. Auto can select `track` where one plate is insufficient.
- **Check** Review `camera`, `travel_px`, `misfit_share`, the cast overlay, the `look`
  of each entry in `drawings` and any `unresolved` pixels. A hole under the drawing threshold or
  `draw=false` can leave gaps. Inspect `take` for rims, smears, detached shadows and
  disrupted background motion.
- **If it fails** Match the defect to the following options for a removal in words.
{fixes remove}
  See `layers` for additional controls. For raw calls, widen `grow` for a rim, increase `feet` for a shadow below or use
  `cast` for one beside the subject. Use `carried` for attached details and `protect`
  for foreground. Add damaged moving objects to `movers`. Try `camera` flow for
  smears or moving for a gentle camera shift. Increase `steady` for unstable tone or
  use `shadow` fill for a residual dark rim. Revise `place` and `push` before another
  seed. Use `layer_retouch` for a small defect with a clean donor.
- **Traps** A flexible moving subject may violate the rigid mover assumption. Flow can
  be expensive. A cast near a body can include skin. Verify `shots` and use `export_video`
  for a final delivery with audio.

## composite

Set edited subjects back into a source or previously accepted layer.

- **When** finishing a repair, branch or draft on imported input. The latent hold follows
  the reconstruction. A pixel composite can reuse more of the original. Combine subjects
  from one pass in a single call and export audio separately.
- **First try** Give `original` and `edited`. For each subject give `take` for its old
  query and `take_edit` for its new one. Use `keep` for foreground, `leave` for excluded
  parts, `select` all for a whole garment and `shots` for separate views. Reuse a saved
  mask or tracked pixels where applicable.
- **A new object larger than the old** can benefit from gradient `paste`. Supply `fill`
  from the old subject's `layer_remove` draft or `remove_by_layers` take for newly exposed
  background.
- **Check** Review the shares taken, kept and filled and inspect each subject's overlap.
  Compare close-up frames at three times for lines, shimmer, remnants and foreground bleed.
- **If it fails** Try gradient `paste` for a visible edge and `fill` for a remaining rim.
  Exclude hair or skin with `leave`, add attachments to `take`, use `reach` for changes
  beyond the outline and supply `cast` masks for shadows or reflections. Check `shots`
  if a subject disappears after a cut.
- **Traps** Including surrounding texture can cause shimmer. Inspect the two-pixel edge
  cleanup around protected areas and overlaps between subjects. A region excluded by one
  subject may be taken by another.

## restyle

Change a subject's appearance in several local passes while monitoring motion.

- **For** a costume, material or close-up surface. For a small local change compare a
  look. For a different object compare a replacement.
- **Acts on** a selected region with `repair` and `region_bias` steering. For a painted
  two-pass option see `restyle_by_repair`.
- **First try** Compare a costume pass from step 3 at +4 followed by step 5 at +7.
  For a surface, possible step 5 passes are +2, +2, +8, then per-step +8/+8/+6, +7,
  then +7/+6/+7. For a close-up consider step 5 at +2 twice, then +4 up to three
  times. These are starting points subject to the budget.
- **Check** Use `detect` after each pass. Consider stopping when `score` drops more
  than 0.1 below the best so far or `shown` falls below 80%. Compare the leading
  candidate with the source before choosing.
- **Traps** Strong steering or an early start can change pose. Additional passes can
  also introduce noise.

## long

Edits inside a few shots of a long take.

- `clip` those shots (`latents` from a multiple of 5: 5n + 2 latent frames, with video frames 17c to 17c + 16 are latent
  frames 5c to 5c + 4). Edit the clip, then put it back with `latent_edit`'s insert op at the clip's first latent
  frame. Keep each shot together.
- A latent frame can span a cut. Inspect both sides for an original frame leaking into the edit.

## film
Plan an imported edit around shot boundaries, motion and visible reactions.

**First try** Use plan_span and paired_prompts. Keep import_video at native speed. Use reference_shot for a
whole shot aligned to latent groups. For a tracked feature, give reference_path one absolute displacement per
slice. Use those operations in branch or fit small structures on the same take with feature_entry. Refill the
old support from the same moving background first.

For a local warp, use sweep_mask or guarded_region with visibility and optional recorded attention.
Give warp_entry a center and a donor center per active slice. For a smaller retry use parent and
restore across the previous support. Pass the resulting arguments to branch with the new prompt.
Keep the margin clear of protected edges.

**Check** Use audit_latents on supported chains, compare, check_cuts and check_relative_motion. Review the
largest relative velocity changes, new reversals and every frame near contact and cuts. For a fixed duration
use export_video on the edit to align all three views with the original soundtrack.

## place_reference
One checked branch on a continuous imported take. The same action is in the editing API.

**When** Use carry to move a reference detail, shot to replace an aligned interval or warp
to bend a tracked region. For scenario-specific settings consult the recipe library.

**First try** Give first and optionally end in job frames, end exclusive. Give box as normalized
[left,top,right,bottom] at first. For shot omit box and supply reference. For warp give
warp={"lift":0.1,"radius":0.5} for a bend of one tenth of the patch height at half its width.
The sign of lift sets direction. Set mix to sample a reference and ramp to fade in over several
latent groups. For a linear placement give carry a shift and final scale.

**Check** Read met, issues, the next step and the report. Issues give inclusive job frame ranges.
Each row covers a decoded frame. Held cells are compared to the immediate parent at every saved
step. Check the parent separately. A missing check is inconclusive. Report the evidence for each candidate and label any missing checks.

**If it fails** With a retry variant call again on the same parent. In code use run.retry() when
a retry is suggested. For drift or poor tracking supply anchors, measured frame and box pairs
after first through end minus one. A new cut needs a corrected span. For diagnosis on an existing
branch use check_pass. For a verified native-length window use export_video.

**Traps** A detector count is a warning about possible extra anatomy. Appearance correlation is
sensitive to lighting and pose. Avoid an unobserved reference, mixed shots or a clipped crop.

## edit_region
One checked local repair, guide or exact transfer on an imported film. For a whole new angle use place_reference.

**When** Fix a local defect, carry a performance or restore a shot without a splice.

**First try** Give the approved source, mode, resulting prompt and first job frame. End is exclusive. Use a
normalized [left,top,right,bottom] box and follow for motion. Narrow with region, veto with protect.
Use make_mask for a detector region. Partial groups stay with the parent unless you request patch.
Exact transfers refuse partial groups by default. Read settings for the actual interval.

**Choose**
- fix a cuff or extra hand at step 3. For a whole person use replace with two extra cells on every side.
  Give phrase once in the prompt. Check both versions for extra limbs. Keep the successful parent.
- restore an approved donor span. Use merge to add only a sibling's changes from base. For an overlap
  mark priority where the donor is in front. Keep a redraw area clear of the donor and guards.
- refill a surface with visible observations. Mark hidden across all frames. Supply camera offsets per
  group in pixels, optionally strip for a same-row offset in cells. Unknown areas denoise at step 6.
- transfer at step 4 takes a donor or up to three references with job and box. Use attenuate and attenuation
  to soften the transfer in a subregion. Use light for a glow or texture for material. Use transition with two poses in time order.
  Use residual with donor and base to move only their difference. For two attachments give contacts
  and a forbidden foreground box. Give donor frames per group to override the moving residual.
  Use retain with named reference boxes for both mounts and the foreground after a merge.
- compose one branch from disjoint regions. Start with a named guide per visible part. Supply a box
  or boxes along its path and guides with job, donor crop and weights per group. Add a plate with
  donor for the held set or median with hidden areas. Protect passing people. Add biases per part.
  Use warp with pixel offsets for moving texture. Use reset on the superseded border of a smaller retry.
  Preview first. Check the group counts and effective weights, then render once. A named seam or weak
  region needs a new boundary or guide. An unverified worker cannot confirm all requested controls.

**Check** Read met and issues in inclusive frame ranges. Missing checks need evidence.

**If it fails** For a seam move the boundary. For surplus
anatomy narrow the region. For weak change try strong. Retry on the same parent as suggested when appropriate.
For a failed hold or cut stop and fix the span. Use check_pass to recheck a job, check_continuity for
a protected interval and export_video to keep the job decode with sound.

**Traps** Only with explicit approval on a static animation set or rigid prop use hold_static.
Use background on a locked shot, pan with two separated scenery boxes, prop for one drawing, exposure
with the first frame of each pose. Exclude captions and moving foreground throughout. Split at cuts.
Keep the worker file. Verify the separate display and donor map with check_hold using the receipt.
Split exposed poses on uncovered samples. Give finish the verified edited path only on success. Never apply this to people or live action.
