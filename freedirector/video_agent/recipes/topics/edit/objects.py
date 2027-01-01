from ...card import Group, Recipe, patch


OBJECTS = Group(
    path="edit/objects",
    purpose="Compose attached parts, reveal a subject or replace a silhouette.",
    constraint="Track points of contact and exclude crossing foreground.",
    cards=(
        patch(
            "held_prop", "compose",
            "held object|held prop|in his hands|in her hands|in their hands|holding|gripping|bouquet|handheld|"
            "grasp|in one hand|offer flowers|offer a bouquet|手持|拿着|捧着|捧花|花束|握住|握着|手中的|手里",
            "Anchor the prop to the grip and trace crossing fingers as foreground.",
            "Give track from track_subject for the visible prop and its interval, or a box with anchors "
            "at grip changes. Add guard from foreground_guard covering that interval on this parent. "
            "For thin crossings use tracked_pixels as protect_pixels. Preview entry 3 and check the grip "
            "before changing the material.",
            "Check the exit edge and regrip. If the hand duplicates, restore the parent hand and restrict "
            "the next change to the object's visible interior.", entry=3),

        patch(
            "attached_prop", "compose",
            "hang|hanging|hung|dangle|dangling|pendant|pocket watch|swing on|sway|on a chain|hanging from|"
            "swinging chain|suspended from|tethered|attached to|mounted on|挂在|悬挂|挂上|吊坠|垂挂|摆动|挂件|吊着|怀表",
            "Keep a rigid mount fixed to its moving support, or anchor the mount while a free end swings below it.",
            "For a rigid mount follow the moving support or anchor its contact and body across motion; for a hanging "
            "prop anchor the connector and free end at swing reversals. Use entry 1 for new geometry. Steer with a "
            "unique phrase or biases=[{phrase,inside:3}]. Keep crossing foreground in guard. limbs=[] skips anatomy "
            "checks. Set limbs=['hand'] near hands.",
            "If cropped, widen only the clipped edge at the missed anchor. If detached, correct the hinge "
            "and connector on the kept job at entry 5–6 before refining its interior. If an angle keeps "
            "blurring an already added detail, try carry_across_shots with its measured difference.", entry=1, limbs=[]),

        patch(
            "hinged_link", "compose",
            "door chain|chain lock|jamb|doorjamb|door latch|sliding latch|hinge|sliding link|door swings|swinging door|"
            "合页|铰链|门链|防盗链|门闩|门缝",
            "Track the fixed hinge and moving slide independently. Keep the link on its supporting plane.",
            "Use disjoint regions for fittings and span. At entry 5 give the span a box with anchors or "
            "boxes per decoded frame. In guides give job and a fixed box or boxes per destination group. "
            "Use clockwise degrees and sag in pixels per group. Protect crossing hands and set limbs=['hand'].",
            "If the link crosses a person, revise endpoint motion and foreground order. For a lost thin "
            "segment, correct only the connector late on the accepted job.", entry=5, limbs=[]),

        patch(
            "occlusion_reveal", "compose",
            "reveal|reveals|revealing|uncover|unveils|emerges from|peeking|hidden until|opening under|"
            "behind a curtain|遮挡显露|露出|显露|揭开|掀开|探出|露面|遮挡后|逐渐出现",
            "Reveal the subject only where a moving edge opens a gap.",
            "Find the first real gap and widest opening. Start at the gap and anchor a redraw box to its "
            "visible extent. boundary=parent needs a whole group. Use guard or pass the full-job tracked_pixels "
            "path as protect_pixels to veto the foreground sweep across each group. For a new face "
            "use entry 1 and a unique phrase describing the face and gaze.",
            "Check onset and full visibility separately. For leakage, increase pad in pixels. For a pasted "
            "edge, repair the narrow foreground band on the accepted parent without reopening the face.", entry=1),

        patch(
            "replace_subject", "replace",
            "replace|swap|replace character|replace a character|replace the character|swap character|"
            "character replacement|replace the actor|replace the person|different person|new silhouette|"
            "change shape|swap the object|replace object|replace the object|替换人物|替换角色|更换角色|换人|替换物体|形状改变|替换|换成",
            "Use replace when the new silhouette needs more room than a local fix.",
            "Rewrite the subject clause in each affected shot. Box the old outline and allow space for the new "
            "one. This recipe follows the box and expands its sweep by two latent cells per side at step 3. "
            "Use follow=false for a fixed box or anchors for turns. A region or track clips the write "
            "to its measured cells. Protect crossing foreground. For a likeness from images use "
            "reference_identity or compose_edits with guides. Only compose takes entry and region biases. "
            "For a radical size change, clear the old footprint and plan the new outline separately.",
            "Inspect extremities and the old outline. Try variant=tight for spill or wide for clipping. If "
            "identity drifts, guide just the portrait from matched evidence.", follow=True),

        Recipe(
            "latent_object", "branch",
            "duplicate|mirror|count|replace|swap|move object|move subject|move item|reposition|object edit|mirror image|"
            "复制|镜像|数量|替换|换成|移动物体|挪动",
            "Branch on a generated job when the object or exposed background needs redrawing.",
            "Give source, target prompt and edits with distinct name, kind, query and time in seconds. "
            "mirror, move and duplicate start at 2. Give move and duplicate dx in frame widths. Use at "
            "to select one instance. count starts at 1, takes no at and redraws all matches except those "
            "held by protect. replace starts at 1 and needs a target phrase and rgb in 0..1.",
            "Check count and contact. If the old instance remains after a move, inspect the mask and fill. "
            "For clipping on replacement increase knobs.grow. latent_edit mirror flips the entire frame.",
            origin="generated", inputs=("source", "prompt", "edits")),
    ),
)
