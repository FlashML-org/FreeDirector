from freedirector.video_agent.workflow import review
from ...card import Group, Recipe, patch


_GUIDE = ("Use a shot or [first,end) in 24 fps job frames within one shot. Only whole groups change. "
          "Give normalized boxes and a unique phrase from prompt. Start defaults to 5. Use protect for a "
          "fixed box or guard from foreground_guard covering this interval on the same parent.")


COLOUR = Group(
    path="edit/appearance/colour",
    purpose="Tint existing pixels, refine a tint or guide a new shape with colour.",
    constraint="Use rgb in 0..1. Check for colour spill at moving edges.",
    cards=(
        Recipe(
            "tint_preview", "draft_tint",
            "recolor|recolour|color change|change color|change colour|change the color|change the colour|"
            "tint|new hue|change hue|change its color|color spill|colour spill|染色|换色|变色|改色|颜色|试色",
            "For colour alone, tint the tracked surface at 0 NFE. For a small coloured part, track its owner and "
            "isolate the old hue with source_rgb.",
            "Give source=job ID (e.g. files.source, not an mp4 path), query, rgb in 0..1. Pin at=[[x,y,seconds]] "
            "with measured coordinates only to choose between instances (omit on a single clear subject). select is "
            "dominant|bright|neutral|all (never a colour name; use source_rgb in 0..1 for an old hue). "
            "fixed_outline=true stays inside the tracked outline (omit extend_px). leave=[subject parts], "
            "protect=[foreground in front]. Inspect draft, then run composite_call; after inspecting the composite "
            "either pass finish_args directly or run export_call.",
            "For spill refine source_rgb from source_hues (omit select), or narrow query with distinctive visible "
            "attributes and check extent vs part/owner on the draft before generating (add leave/protect rather than "
            "denoising an oversized mask). Select by source, not target: bright for white or silver; neutral for "
            "dark grey or black, even when turning it white. Start with fixed_outline=true, flatten=0 to retain "
            "texture and coloured accents. If highlights clip, leave headroom in rgb before redrawing. "
            "Keep match_value off unless "
            "brightness changes (requires source_rgb from a midtone in source_hues). A pure tint does not satisfy a "
            "material change; switch to hybrid_restyle or tracked_restyle.",
            origin="imported"),

        Recipe(
            "hybrid_restyle", "restyle_by_draft",
            "restyle by draft|tint and refine|recolor fabric|change material|refine tint|material|surface|"
            "试色后细化|材质改色|换材质|改色重绘|材质",
            "For a local material change or refined colour with a known rgb, tint then redraw and composite the surface.",
            "Give source=job ID, query, rgb in 0..1, prompt and a verbatim phrase from it. Pin with at=[[x,y,seconds]] "
            "per shot. select is dominant|bright|neutral|all (use source_rgb for an old hue). protect=[foreground in "
            "front], leave=[subject parts/trim]. Keep guard=wide for separate foreground.",
            "Compare draft and composite take to source, including articulated contacts (hands/limbs). Keep a clean "
            "earlier draft/layer over a damaged refinement when it meets the request. From start=4 try 5 for drift or "
            "3 for a weak change. Use new_query for the object name without style words. For pure colour use "
            "tint_preview; to replace the object or redraw from noise use tracked_restyle. Continue model work from "
            "take_job.",
            origin="imported"),

        Recipe(
            "tint_reference", "branch",
            "recolor|recolour|color change|colour change|change color|change colour|change the color|"
            "change the colour|tint|change hue|换色|改色|颜色|染色",
            "On a generated take, guide a branch with a tint while retaining source motion and noise.",
            "Run draft_tint with source, query, rgb and at=[[x,y,seconds]] per shot for one instance. "
            "Use source_rgb for an old hue or select for a surface class. With protect or leave the guard "
            "defaults to touch. Inspect the draft, transfer.share and transfer.overlay. Preview with paint_ref "
            "and either prompt or exact before and replacement phrase. Use run_call for the donor and branch.",
            "Stored start defaults to 7. For brightness sample source_rgb from a midtone in source_hues and "
            "set match_value=true. Check guard coverage at crossings before changing guard.",
            origin="generated", requires=("draft_tint", "import_video"),
            inputs=("paint_ref from draft_tint", "before and phrase, or prompt", "optional start")),

        Recipe(
            "colour_layout", "branch",
            "colour layout|color layout|shape guide|geometric|luminous|glowing shape|projection|hologram|"
            "add a light|floating object|glowing orb|insert a shape|发光物体|全息|形状引导|颜色布局|几何图形",
            "For a new object with a clear outline, guide its shape and colour inside a local redraw.",
            "Give a redraw box and layers=[{kind,box,rgb},...] back to front. Use ellipse or rectangle. "
            "Optional degrees rotates clockwise and inner sets the opening fraction. "
            "path=[[job_frame,dx,dy],...] moves the box and layers in screen fractions. " + _GUIDE,
            "Every unprotected cell in the box can change. Inspect 16 px coverage, timing and any "
            "write_preview before running prepared. For custom masks use raw branch.",
            inputs=("source", "shot or first/end", "box", "layers=[{kind,box,rgb}]", "phrase", "prompt if no target")),
    ),
)


STYLE = Group(
    path="edit/appearance/style",
    purpose="Redraw a tracked subject, transfer texture or change a look in motion.",
    constraint="Compare pose, silhouette and motion with the parent.",
    cards=(
        Recipe(
            "tracked_restyle", "restyle_by_repair",
            "replace|swap|restyle|change material|new material|new surface|change costume|replace a character|"
            "replace character|new outfit|new appearance|restyle subject|change clothing|replace a person|"
            "换装|换服装|换人物|替换人物|换造型|替换|换材质|材质|换成",
            "Redraw one tracked object in its place: replace it from noise or change its material/surface.",
            "Give source=job ID, query, prompt and a verbatim phrase from it. Pin with at=[[x,y,seconds]] per shot. "
            "Role mapping (opposite of draft_tint/restyle_by_draft): protect=[subject parts held], leave=[foreground "
            "in front, restored after render]. change='replace' (default) starts at 0 from noise (1 pass; room=true "
            "widens to a box; rgb needs start>=1, default 3 with rgb). change='restyle'|'recolor' defaults to "
            "start=4 (2 passes). Inspect take for delivery; continue model edits from take_job.",
            "For old outline showing through use change='replace' at start=0 (room=true for a larger outline; "
            "room=false if neighbours change). " + review.MATERIAL_CHECK_ADVICE + " If only a dark seam was lost "
            "on an aligned surface, try composite with original=source, edited=take_job, tracks=surface_tracks, "
            "grow=2 and relief_px the seam width. Reject if old markings return. For global style use look_and_style.",
            origin="imported"),

        patch(
            "surface_material", "texture",
            "donor texture|texture transfer|retexture|surface detail|cloth texture|petals|"
            "纹理迁移|织物|纹理替换|花瓣",
            "Guide local texture from a matching donor while retaining folds and contact.",
            "Give a destination box and either donor or references=[{job,box,window}] for a specific crop "
            "and donor span [first,end). Align grain and anchor motion extrema. Set protect to a trim box "
            "or give guard from foreground_guard. Texture starts at step 5 by default.",
            "If detail swims, realign the crop or narrow the region. Try variant=gentle if folds disappear."),

        Recipe(
            "look_and_style", "flowedit",
            "style transfer|visual style|lighting style|repaint|day to night|change the look|style|effect|"
            "风格化|风格迁移|画风|昼转夜|整体风格|改变风格|光效|特效",
            "Use flowedit for a visual style, lighting look or effect that follows existing motion "
            "(for replacing one object or changing its material use tracked_restyle or hybrid_restyle).",
            "After structural edits, expand a sparse caption in source_prompt. Change only appearance in "
            "prompt. Each edits item needs a unique name, query, time=[t0,t1] in job seconds, phrase from "
            "prompt and kind=look for a surface or kind=effect for spill. Pin at=[[x,y,seconds]] per shot "
            "and list objects to protect on that edit. Add trail only for effects.",
            "For drift move start later than 1. Positive strength needs look and rgb in 0..1 on every edit. "
            "For a core moving independently of the subject use traveling_effect."),

        Recipe(
            "latent_appearance", "flowedit",
            "recolor|recolour|color|colour|texture|material|glow|relight|light up|"
            "改色|发光|点亮|颜色|材质|纹理|换色",
            "Change one look or effect on a generated take by replacing exact prompt words.",
            "Give source, query, time=[t0,t1] in job seconds, before (exact old words) and phrase "
            "(replacement). Use replace_all=true only if all matches should change. For shots=[[t0,t1],...] "
            "pin at=[[x,y,seconds]] inside each shot. List protect queries. Use kind=look for a surface or "
            "kind=effect with strength=0 for spill. Check the target words and selection before running prepared.",
            "For drift choose a later stored start. Positive strength requires kind=look and rgb in 0..1. "
            "For multiple edits or a whole prompt use raw flowedit.",
            origin="generated",
            inputs=("source", "query", "time in seconds", "before", "phrase")),
    ),
)


LIGHT = Group(
    path="edit/appearance/light",
    purpose="Relight a surface or move an effect along a path.",
    constraint="Separate the luminous core from spill and reflections.",
    cards=(
        patch(
            "emitter", "compose",
            "relight|glow|glowing|light up|emitter|illuminate|from within|shine|neon|lit sign|switch on the light|"
            "发光|点亮|灯光|亮起|内发光|霓虹|照亮",
            "Redraw an existing emitter alone or compose it with separate reflection regions.",
            "Describe hue and onset. For one surface give box and a unique light phrase. For several, "
            "give disjoint regions with separate boxes and phrases. Hold markings with protect or guard. "
            "For a donor ramp use raw edit_region mode=light with a box and one reference crop in references. "
            "Omit mirror and weight.",
            "Inspect a zoomed crop. If strokes melt or texture disappears, reduce support to the luminous "
            "surface. A new light source may require earlier entry.", entry=5, limbs=[]),

        Recipe(
            "traveling_effect", "branch",
            "pulse|pulses|flash|sparks|pulsing|traveling light|light travelling|light travels|ripple|"
            "脉冲|闪烁|火花|闪光|光沿|流光|光脉冲",
            "Move a small colour core along a measured path while holding the surrounding surface.",
            "Box the initial ellipse and give rgb in 0..1. Measure path=[[job_frame,dx,dy],...] at two "
            "or more increasing frames. Offsets from the box use screen fractions, positive right and down. "
            "The core holds outside the path keys until the interval ends. Source noise and audio stay. " + _GUIDE,
            "Check layout.visible_groups and any write_preview for travel across at least two groups. "
            "In staggered_edits use {name,reuse} with prepared.reuse on this parent. For a fixed flash use "
            "colour_layout. For custom time in seconds, mask and state_ops use raw branch.",
            inputs=("source", "shot or first/end", "box", "rgb", "path", "phrase", "prompt if no target")),
    ),
)
