## Pixel layers

Pixel operations cost 0 NFE; tracking and flow take time; hybrid calls can render.
For `layer_remove` see `edit_recipe("edit/remove")`; for colour see `edit_recipe("tint_preview")`; for all layer routes see `edit_recipe("layers")` (or add `raw=true` for raw tools). Layer recipes accept a job shot or `first`/`end` in frames; raw `shots` uses seconds.
For a draft, inspect it and reuse `composite_call` with its saved masks. For isolation from a render, inspect the new outline on `edited` and the old one on `original`, then use `pixel_finish` keeping foreground in front and stacking on the accepted full-grid `base_video`. See `edit_recipe("delivery")` for export.
