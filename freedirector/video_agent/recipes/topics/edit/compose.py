from ...card import Group, Recipe, action, patch


COMPOSE = Group(
    path="edit/compose",
    purpose="Combine local edits, transfer a donor shot or place a cutout.",
    constraint="Check placement and timing separately on each side of a cut.",
    cards=(
        patch(
            "compose_edits", "compose",
            "multiple changes|multi region|simultaneous|one pass|combine edits|local changes|overlap|overlapping|"
            "video reference|reference video|donor window|guide timing|多处修改|多区域|一次去噪|同时修改|重叠|冲突|视频参考|参考视频",
            "Use place_reference for timed actions or whole donor shots. Use edit_region compose for disjoint "
            "changes sharing one entry.",
            "Give each region a distinct name, shot or first/end in job frames and a normalized box or "
            "resolved region mask. Use follow for stable features or anchors through turns. Optional phrase "
            "must occur once in prompt. Put guides=[{job,box,weight}] in the destination part. For donor "
            "timing use window=[first,end] within one shot. For fades use weights per destination group. "
            "Absolute guides can total at most one per group. For quarter turns use clockwise degrees and "
            "fit=bounds. Raw edit_region uses kind=redraw or guide and biases.",
            "Check write_preview and timing. For redraws adjust entry from 3 within stored steps 1–7. "
            "Without entry, strong/gentle shift the compiler default (6, or 4 with seed) by −1/+1. "
            "For conflicts use group_previews or part_previews "
            "and stage overlaps on the kept parent. For different starts use staggered_edits.", entry=3),

        Recipe(
            "staggered_edits", "branch",
            "different starts|different steps|staggered|multiple changes|multiple regions|combine edits|"
            "one pass|single continuous decode|one continuous decode|不同起始步|分区编辑|同时修改|一次解码",
            "Use one branch when structure needs an earlier start than detail.",
            "Give source, a shared prompt if no target is saved and named edits. For motion give envelope "
            "from motion_envelope on this parent. It supplies the mask, path and interval. Optional start "
            "(default 2), fill and from_visible adjust the move. For other regions give start, mask "
            "(e.g. {box:[left,top,right,bottom]} in canvas fractions or a saved mask_ref), "
            "shot or first/end in frames or time=[start,end] in seconds, and optional state_ops. "
            "Both use whole groups and accept "
            "a unique phrase or region_bias. Or give just name and reuse from a timed single branch preview "
            "with start and mask. The earliest start sets the cost. Source audio stays by default.",
            "Inspect render_regions and any shared_cells including feather. Narrow interfering masks. "
            "Repair a remaining local defect on the joint result.",
            inputs=("source", "prompt if no target", "named edits with envelope, reuse or a timed mask and start")),

        patch(
            "carry_across_shots", "compose",
            "across cuts|across shots|multi shot|cross shot consistency|next shots|later shots|keep consistent|continuity|reverse angle|"
            "reverse shot|cut ghost|across the cut|across a cut|跨镜头|后续镜头|切镜残影|反打镜头|连续性|保持一致",
            "Carry an accepted detail across a cut without copying its background.",
            "Use a separate box and interval per view. boundary=parent leaves cut-straddling groups held. "
            "Keep identity, direction and event state consistent in the prompt. For an accepted detail put "
            "guides=[{job,base,box,shot}] in the new region. Use the edited donor and unchanged base from "
            "the same import, the donor crop and saved donor shot number. Unseeded guides default to entry 6.",
            "Check both sides of the cut for ghosts. Verify registration, donor motion and attachment."),

        action(
            "replace_angle", "shot",
            "entire angle|whole angle|whole shot|replace a shot|replace the shot|reference shot|"
            "替换镜头|整段替换|整个镜头|参考镜头",
            "Transfer a complete matching donor angle on exact group boundaries.",
            "Give reference and the exact destination interval. Set reference_frame to a donor group start "
            "in job frames (default 0). Match resolution and ordered group lengths. Omit box and reference_box. "
            "Use protect for foreground. The action keeps source audio and starts at 4.",
            "For a cut ghost, inspect both sides and realign the shot. For just one detail use a local guide."),

        patch(
            "registered_delta", "residual",
            "residual transfer|transport a change|donor difference|difference signal|"
            "参考差分|迁移改动|差分迁移",
            "Transfer the registered donor change while retaining the destination's pose and illumination.",
            "Give a destination box and a donor with its clean base on the same grid. For a different crop "
            "or timing replace donor with references=[{job,box,window}]. Match group lengths. The aligned "
            "donor minus base enters at step 6. Use anchors for a moving target and protect faces and text.",
            "For a double contour, check the base and donor at the same phase and realign the crop. "
            "Use a single local redraw instead if no clean difference is available."),

        Recipe(
            "place_subject", "composite",
            "relocate|reposition|shrink|resize|enlarge|farther away|further away|into the distance|"
            "move closer|make smaller|move the subject|move the object|move the cutout|scale the subject|"
            "缩小|放大|移到远处|移远|移近|重定位",
            "Move or resize a visible cutout on a clean background without denoising.",
            "Use instance_removal to isolate the subject and protect foreground. Reuse its source and "
            "full masks. Set plate to the clean draft or repaired take (full video, never the plate PNG). "
            "In one removal shot give path=[[job_frame,dx,dy],...] in canvas fractions (right/down positive), "
            "positive scale or mirror=true to reflect across the frame. Keys interpolate and hold at the ends. Use pivot=[0.5,1] "
            "for feet (default box centre).",
            'Recorded foreground stays in front. Extra keep=["occluder"] tracks base_video when supplied '
            "unless keep_source=original. Check placement for gaps and clipping, then inspect contact and "
            "old shadows.", origin="imported", requires=("layer_remove",),
            inputs=("source", "plate", "masks", "path, scale or mirror", "shot or first/end for multiple shots")),
    ),
)
