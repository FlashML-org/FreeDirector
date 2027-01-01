from ..card import Group, Recipe


def pair(key, cues, tip, method, recovery, *, inputs):
    return Recipe(key, "frames", cues, tip, method, recovery, inputs=inputs)


VERIFY_MOTION = Group(
    path="verify/motion",
    purpose="Measure movement, position and clearance.",
    constraint="Use aligned 24 fps jobs and [first,end) job frames. Sheet crops are [left,top,right,bottom] fractions.",
    cards=(
        Recipe(
            "motion_check", "check_relative_motion",
            "relative motion|lip drift|face drift|sliding mouth|motion check|jitter|"
            "相对运动|嘴部漂移|面部漂移|抖动|运动检查",
            "Measure feature motion relative to a nearby stable part, removing shared head or camera travel.",
            "Give edited=descendant of an import and shot or first/end spanning at least two frames. "
            "Use canvas pixels [left,top,right,bottom] for initial reference_box, target_box and optional crop. "
            "Set travel=[dx,dy] for total linear travel in pixels (default zero). For curves use raw anchors per pair.",
            "For sparse probes choose texture or reduce step (4 px, min_probes=6). Inspect each flagged end "
            "and the preceding frame with check_story. "
            "Residuals compare to reconstruction in px/frame. The default threshold of 1 px/frame applies to "
            "both speeds for opposing motion.",
            origin="imported",
            inputs=("edited", "reference_box", "target_box", "shot or first/end")),

        Recipe(
            "check_position", "detect",
            "check position|verify movement|position check|subject displacement|位置检查|验证位移|位置变化",
            "Compare detected centers in a parent and edit at the same times.",
            "Give video=edit, ref=parent, query and shot or first/end. Detection defaults to every=4 frames "
            "and threshold=0.3. For brief motion use every=1. Rows give [frame,dx,dy] in screen fractions, "
            "right and down positive.",
            "Missing or multiple boxes are inconclusive. Use check_story at ambiguous frames before tracking again.",
            inputs=("video", "ref", "query", "shot or first/end")),

        pair(
            "check_shift", "check shift|measured shift|small translation|verify lift|feature displacement|验证抬升|小幅位移",
            "Compare the movement of tracked texture with nearby features at matching frames.",
            "Give video=edit and envelope to sample path keys. For other frames use at=[job frames] inside "
            "the track. A track or envelope supplies ref and tracked_pixels. Compare subject and nearby median "
            "[dx,dy] in full canvas pixels, right and down positive. Use crop for display only.",
            "For scale alone sample several frames with at. Treat requested_px as intent. Fewer than three "
            "matches or wide spread are inconclusive. Verify the contour visually.",
            inputs=("video", "envelope or track or (ref and tracked_pixels)",
                    "at, shot or first/end unless using envelope")),

        pair(
            "check_clearance", "lowest point|check clearance|contact check|locate contact|gap at|misses contact|最低点|触地|间隙|接触检查|接触定位",
            "Check visible separation or contact before, at and after each event.",
            "Give video=edit and envelope to check path keys against the measured parent. Override at=[job frames] "
            "for the closest pass and return. With track give at. Without measurements give ref=parent, at and "
            "shot or first/end. Include both contours in crop. Check each key and its neighbors inside the shot.",
            "Check actual contours through occlusion. For a crop use context_call to widen the first sheet. "
            "A detector box cannot establish clearance.",
            inputs=("video", "envelope, track with at, or ref with at and shot or first/end")),
    ),
)


RESULT = Group(
    path="verify/result",
    purpose="Review details, story timing, preservation and warnings.",
    constraint="Use aligned jobs at 24 fps, [first,end) and fractional crops. Judge only visible sampled frames.",
    cards=(
        pair(
            "check_attribute", "attribute check|check color|check colour|fine markings|tiny detail|小字|属性检查|核对颜色|检查细节",
            "Compare exact requested attributes on a close crop.",
            "Give video=edit, ref=parent and crop=[left,top,right,bottom]. Use at=[job frames] for brief details. "
            "A shot or first/end samples start, middle and last. Compare color, shape and markings with ref above.",
            "Use context_call to widen the first sheet. Verify the detail again after "
            "occlusion. Repair only a visible mismatch.",
            inputs=("video", "ref", "crop", "at or shot or first/end")),

        pair(
            "check_story", "check story|story check|across the cut|onset check|event order|故事检查|剧情检查|时序检查|跨镜头检查",
            "Compare cause, onset and response across shots on the selected job.",
            "Give video=edit and ref=parent. Use shot_ids for start, middle and last of each saved shot. "
            "Add at=[job frames] within those shots for the last unchanged frame, onset, peak and exit. "
            "Use at alone for exact samples. Compare identity, foreground and earlier changes across cuts.",
            "If timing is unclear, inspect adjacent frames. Use check_progress for ancestry. Name the failed "
            "interval and change one cause on the kept job.",
            inputs=("video", "ref", "shot_ids, at or shot or first/end")),

        Recipe(
            "check_preservation", "check_continuity",
            "check preservation|check held|verify background|untouched areas|保护区检查|未改区域|保留检查",
            "Check retained cells and decoded samples against a specified ancestor.",
            "Give edited, parent=ancestor on the same native-speed import and shot or first/end for a protected "
            "interval. This checks held states along the chain and whole-frame latent and decoded differences. "
            "Optional rgb (uint8 .npy) and display (published MP4) pairs each take parent then edit.",
            "For held failures return to the failing pass's parent. For decode-only changes inspect both sides "
            "of the cut with frames. Omitted supplemental stages remain unchecked.",
            origin="imported",
            inputs=("edited", "parent", "shot or first/end")),

        Recipe(
            "steering_check", "read_attention",
            "attention|phrase bias|phrase steering|weak change|barely changed|"
            "注意力|短语引导|引导强度|变化太弱",
            "Check where the model attended to a recorded phrase.",
            "Give job and set dry_run=false to read a map. If several exist, give name or phrase with its "
            "recorded layers range if any. Use inside=core mask for per-step shares. Set steps to limit only "
            "the frame average (default all recorded). Increase frac from 0.5 to isolate peaks.",
            "If no map exists, record a unique prompt substring on a future pass. If attention already "
            "covers the core, check entry and geometry before raising bias."),

        pair(
            "review_flags", "review flags|check seam|extra limb|cut warning|visual flags|异常检查|接缝检查|多余肢体|检查告警",
            "Review automatic place_reference or edit_region checks against the parent.",
            "Give video=edited job. The recorded edit supplies ref and issue frames. Filter with kind, "
            "shot or first/end and optionally crop. Inspect both ends of each intersecting warning and "
            "the preceding frame when inside the window. Drift and motion warnings mark pair ends.",
            "No matching flag leaves quality unverified. Compare explicit frames for missing context and "
            "confirm detector warnings visually before repair.",
            inputs=("video",)),
    ),
)
