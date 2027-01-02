# Choosing an editing tool

Install the [FreeDirector runtime](installation.md#1-install-freedirector)
so OpenCV methods such as `mouth_reaction` are included in discovery.
Start with the source you have. A file needs an import before a latent edit.
An imported take has a reconstructed trajectory. A generated take already
has saved model states. Look up a recipe for that source, then inspect the
schema of the tool it recommends.

```sh
freedirector recipes --origin file --finish-edit edit/remove
freedirector recipes --origin imported mouth_reaction
freedirector tools place_reference
freedirector tools edit_region
freedirector recipes --origin generated relight
freedirector recipes --origin generated edit/repose
```

Lookup does not render. The [registry](../freedirector/harness/registry.py)
defines callable operations. The [recipe library](../freedirector/video_agent/recipes/topics)
supplies methods and defaults on demand. Python, CLI, HTTP, MCP and the
built-in agent share the tool schemas. A session can offer a subset based
on its source and permissions.

For lighting on generated takes with saved states, see [Relight](relight.md). The lighting and subject rotation recipes are unavailable for imports.
To turn one subject in an original generated shot, use [Repose](repose.md) to inspect which surfaces are visible before rendering.

## Place a reference or edit a region

| Goal | Operation | Inputs to check |
| --- | --- | --- |
| Move or resize a detail | `place_reference` with `mode="carry"` | Starting `box`, displacement `shift` in screen fractions and final `scale` |
| Replace an aligned interval | `place_reference` with `mode="shot"` | A `reference` job and its starting frame |
| Bend a tracked patch | `place_reference` with `mode="warp"` | A box, optional anchors and a `warp` with `lift` and `radius` |
| Redraw a local feature | `edit_region` with `mode="fix"` | A box or measured region and the desired prompt |
| Transfer a detail or change poses | `edit_region` with `transfer` or `transition` | Aligned donor regions for transfer, two ordered references for a transition |
| Make several changes together | `edit_region` with `mode="compose"` | Named regions, their timing and protection masks |

For a mouth cue on an imported take, use the `mouth_reaction` recipe. It
sets up a tracked warp and can blend a matching donor. For custom work,
`sweep_mask` and `warp_entry` prepare masks and branch inputs separately.
Use `reference_path` for a sequence of placements.

Here is a dry run for an illustrative take. `first` is inclusive and `end`
is exclusive, in job frames including preroll. The coordinates are fractions
of the canvas. Without a job named `pending`, the preview reports
`resolved=false`. You can inspect the request before measuring the track.

```sh
freedirector call place_reference '{"source":"pending","mode":"carry","prompt":"A flag moves to the right.","first":0,"end":22,"box":[0.2,0.2,0.5,0.6],"shift":[0.1,0]}' --dry-run
```

For selective reference blending, pass a mask as `attenuate` and a fraction
as `attenuation`. A value of 0.9 leaves 10% of the change. Use `protect` to
exclude entire cells. Reuse a track's `mask_ref` on its original source.

## Review and deliver

- Use `check_pass` to revisit saved criteria, `check_continuity` to compare
  against a parent and `audit_latents` to inspect held states.
- Use `hold_static` only with explicit permission for a static animation
  layer. It changes display pixels. Keep its receipt for `check_hold`.
- Use `export_video` for synchronized views or `export_audio` for a single
  view. Check the final timing and listen to the soundtrack when present.

See [client examples](clients.md) for calls and replay, the [Agent guide](AGENTS.md)
for session controls, and [operator examples](operators.md) for complete edits
on generated and imported shots.
