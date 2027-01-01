from ...card import Group, Recipe, action


MOTION = Group(
    path="edit/motion",
    purpose="Choose a timed action, a tracked move or a sampled donor path.",
    constraint="Check contact and the background exposed along the path.",
    cards=(
        Recipe(
            "move_tracked", "branch",
            "move tracked|move subject|move a subject|move the subject|move imported|shift subject|translate subject|"
            "into the distance|to the distance|farther away|move closer|shrink object|resize object|"
            "抬升人物|整体平移|移动主体|追踪位移|移到远处|移近|缩小物体",
            "Move a tracked silhouette at measured times, including a return or rebound.",
            "Run track_subject then motion_envelope with path or scale and any foreground guard covering "
            "the track on the same parent. Pass envelope to move_tracked. Add prompt if no target is saved. "
            "Preview start 2 and fill=auto. After restoration use from_visible=true to move the final signal under existing "
            "noise. Set keep_audio=true to preserve sound. Both flags default on only for a size change.",
            "For a small rigid shift try a later stored start with start_reason. Compare contact and displacement "
            "with check_shift. For spill rebuild the envelope with local=true.",
            requires=("make_mask",),
            inputs=("envelope",)),

        Recipe(
            "lift_contact", "branch",
            "lift higher|lift off|catch earlier|catch in time|catch her|rescue from|break the fall|rebound|landing|land softly|clear the ground|"
            "falling body|prevent impact|stop the fall|physical contact|救援|接住|反弹|着地|落地|悬空|腾空|坠落|抬高",
            "Change the gap at contact while controlling the approach and rebound.",
            "Track the whole mover with track_subject. In motion_envelope key path=[[job_frame,dx,dy],...] "
            "at approach, closest contact and exit. Start with zero offsets. Negative dy lifts by a fraction "
            "of canvas height. Add a foreground_guard as guard for crossings. Pass envelope to lift_contact "
            "with prompt if no target is saved. Preview start=2 and fill=auto. Try stored start=1 to redraw "
            "the pose or 6 for a small shift. Override start_reason if needed.",
            "Inspect the gap, exposed surface and final descent with check_clearance. To change the path, "
            "rebuild the envelope. For a custom branch omit envelope and give source, mask, time and state_ops "
            "with dy=[[seconds,offset],...] on the move.",
            inputs=("envelope", "or source and custom branch state_ops")),

        action(
            "carry_detail", "carry",
            "carry detail|carry a detail|linear motion|straight path|move a detail|translate a prop|"
            "直线运动|搬移细节|直线移动",
            "Place a registered detail on a straight path with a measured total shift.",
            "Give the initial destination box and total shift (default [0,0]). Use reference at matching "
            "resolution, reference_frame in job frames and reference_box for a fixed donor crop. Defaults "
            "are source, first and box. At step 5 shift and scale ramp over two or more whole groups. "
            "Protect foreground and skip fully hidden intervals.",
            "For spill try variant=tight to remove padding. Check for the original detail left behind. "
            "For curvature, rotation or nonuniform speed use curved_path."),

        Recipe(
            "curved_path", "reference_path",
            "trajectory|curved path|rotate|rotation|waypoints|arc motion|move along|运动轨迹|曲线|弧线|旋转|轨迹",
            "Prepare one donor placement per destination latent slice without denoising.",
            "Give donor, resolved donor_mask and destination mask. Use latent slice indices for src_frame "
            "and strictly increasing dst_frame in path. Each dx,dy is an absolute canvas offset right and "
            "down. For rotation give aspect=width/height on matching aspects and clockwise degrees about "
            "a donor pivot. Pass returned state_ops to branch at a stored step above 0 with a separate "
            "mask limited to visible destinations.",
            "No interpolation. Each placement must overlap writable cells. Skip fully hidden slices. "
            "Lower gain from 1 for a softer transfer after alignment.", requires=("branch",)),
    ),
)
