from ...card import Group, Recipe, patch


PERFORMANCE = Group(
    path="edit/performance",
    purpose="Time a facial reaction, redraw a feature or guide a pose or likeness.",
    constraint="Track the pose through turns. Exclude crossing foreground.",
    cards=(
        Recipe(
            "mouth_reaction", "place_reference",
            "smile|smiles|smiling|grin|grins|laugh|laughs|lip corners|mouth expression|lower face|"
            "moving expression|facial expression|reaction expression|微笑|笑容|嘴角|笑起来|笑了|嘴部|露齿|表情变化",
            "Warp a tracked mouth region for a smile or reaction. Use edit_region fix for eyelids.",
            "Set first at the cue. Give box around the mouth with room for raised corners. Keep eyes and jaw "
            "clear. At step 6 ramp the lift over three groups. For a matching pose give reference on the same grid "
            "and frame count, reference_frame and reference_box. Use guard from foreground_guard for crossings.",
            "For sliding lips add measured anchors through end-1. For excess lift try variant=gentle. "
            "For custom alignment per latent slice, warp_entry prepares branch arguments without denoising.",
            defaults=dict(mode="warp", warp=dict(lift=.24, radius=.37, source_scale_x=.93,
                                                 donor_follow=.4, ramp=3)), origin="imported"),

        patch(
            "eye_performance", "fix",
            "open eyes|eyes open|opening eyes|open the eyes|opens his eyes|opens her eyes|open his eyes|open her eyes|closed eyes|open their eyes|"
            "eyelids|eyelid|blink|blinks|blinking|flutter|gaze|eyeline|winks|wink|睁眼|睁开|眨眼|眼神|眼皮|视线|眼睑",
            "Use fix for a change within the existing outline. Keep brows and mouth out of the box.",
            "Describe lid motion, gaze and final hold. Start at the cue with one narrow box for both eyes "
            "(follow at step 3) or give track for the measured region and interval. Use anchors with a box "
            "through turns. Optional phrase must occur once in prompt. Protect the bridge or use two regions.",
            "Compare closed, transition and settled crops. For face drift try variant=gentle (step 4). "
            "For a static lid, check whole-group timing and include room above it.", follow=True),

        patch(
            "pose_gesture", "transition",
            "gesture|two poses|arm pose|hand pose|head pose|turn the head|reach out|挥手|姿势|手势|伸手|转头",
            "Guide a local gesture between two registered poses.",
            "Give the destination box and references=[{job,box},{job,box}] in pose order. For each donor "
            "choose shot, window=[first,end] or frames per group. Omit weight on both for the step-6 "
            "transition across at least two whole groups. Two weights summing to one give a fixed blend. "
            "Align the joint and protect the resting body.",
            "Check the joint, occlusion and limb count at mid-motion. If donors disagree in angle, "
            "use a smaller moving patch from the original pose instead."),

        patch(
            "reference_identity", "transfer",
            "identity|likeness|portrait|face swap|replace the face|reference image|reference images|"
            "character reference|reference photos|reference still|looks like|换脸|身份|参考图|长相|肖像|相貌|人物参考",
            "Register a matching donor face to each angle while limiting changes to the speaking mouth.",
            "Give a destination box and donor job or one to three references with job, box and optional "
            "donor shot. Anchor through turns. Give attenuate as mask_ref from a mouth track on this source "
            "or a zero-feather mask overlapping the visible write. "
            "At step 4 only 10% of the guide change reaches those cells. Weights default to equal for "
            "two or 0.6/0.2/0.2 for three. To override, set every weight with a total of one.",
            "Check profile, speech and eye line across the turn. Fix alignment before increasing guidance. "
            "Report any missing identity evidence.", attenuation=.9),

        Recipe(
            "latent_performance", "branch",
            "expression|eyes|eyelids|blink|gaze|reaction|reveal|hang|hanging|pocket watch|"
            "表情|睁眼|眼神|露出|悬挂",
            "Track the visible feature on the native take and steer its core on a masked branch.",
            "Give source, revised prompt, time in seconds and a tracked mask with crossing foreground in "
            "protect. For fine detail try a stored start 4–6 with start_reason. For new geometry "
            "use start 1. To steer the core give region_bias=[{phrase,region}] with unique target words. "
            "Set keep_audio=true to preserve speech.",
            "For face drift restore the original pose and shrink the support. For early onset adjust "
            "both the interval and the target timing.", origin="generated",
            inputs=("source", "prompt", "time", "mask", "start")),
    ),
)
