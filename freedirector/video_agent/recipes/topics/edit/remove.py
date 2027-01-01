from ...card import Group, Recipe, removal


SELECTION = Group(
    path="edit/remove/selection",
    purpose="Isolate a target and decide which shadows or reflections belong to it.",
    constraint=("Match query, shot, at, keep, pick, also and others across cast and removal. "
                "Here at targets, keep subtracts a different instance of that query, also adds associated removal "
                "targets, and protect holds crossing foreground (distinct from edit_subject.keep target parts and "
                "composite.keep foreground queries)."),
    cards=(
        removal(
            "instance_removal", "auto",
            "one instance|single instance|look alike|lookalike|one of two|only one of|keep the others|remove attached|erase attached|"
            "passing in front|remove only|remove one|erase only|旁观者|骑手|路人|实例选择|只移除|只去掉|乘客|同行",
            "Pin one target with at=[[x,y,seconds]] per shot. Otherwise pick=surest takes the strongest track.",
            "Use fractional x,y and job seconds. at=[[x,y,job_seconds]] targets (overrides pick; pick=all takes "
            'every track). keep=[[x,y,job_seconds]] subtracts a different instance of that query (never repeat an '
            "at point; distinct from edit_subject.keep target parts and composite.keep foreground queries). "
            'also=["attached item"] adds associated removal targets moving with it; protect=["foreground"] holds '
            "crossing foreground. box filters detection centres; others=true spares bystanders.",
            "Check subject.taken and subject.uncovered. Use inspect_call at crossings. Default "
            "protect_mode=margin frees the target fringe. For a reliable foreground track try "
            "protect_mode=exact via exact_call when offered. Check for residue.",
            pick="surest", others=True),

        Recipe(
            "cast_shadow", "cast",
            "shadow|shadows|reflection|reflections|reflected|cast shadow|mirror image|"
            "阴影|倒影|影子|投影|反射|镜中",
            "Measure the shadow or reflection separately from the subject silhouette.",
            "Use kind=shadow (default), reflection or all. Without at or pick, cast takes the surest "
            "instance; at targets and keep subtracts a different instance of query so its shadow stays. "
            "Use all=true to match default layer_remove. Inspect overlay, then pass the masks "
            "file as cast to layer_remove or reflection masks to draft_tint.",
            "For a clipped shadow increase reach (default 64 pixels). Check the ground after the subject "
            "leaves. A custom reading replaces the defaults. For lost texture compare shadow=lift with "
            "shadow=auto in layer_remove.", dict(camera="auto"), "imported"),
    ),
)


BACKGROUND = Group(
    path="edit/remove/background",
    purpose="Reuse visible background, generate missing areas or redraw a generated take.",
    constraint="Separate observed detail from inferred background.",
    cards=(
        removal(
            "visible_background", "auto",
            "remove|erase|removal|delete|inpaint|clean plate|visible background|reuse the background|"
            "去掉|移除|擦除|删除|去除|干净背景|背景补全",
            "Reuse visible background at 0 NFE. Default layer_remove takes all matches in the shot.",
            "Set source to the imported job ID. Use a short object name for query, without actions or scenery. "
            "For one target give at=[[x,y,job_seconds]] inside it (x,y in 0..1); keep=[[x,y,job_seconds]] subtracts "
            'a different instance of that query, also=["attached item"] adds associated removal targets, and '
            'protect=["foreground"] holds crossing foreground. Use feet=0 without a shadow below (default 28 px). '
            "For leftovers check also and carried (48 px for flow, track or keys, "
            "0 for plates) before increasing grow (12 px). Omit prompt and strength.",
            "Inspect draft as the target clears: behind_seen is estimated coverage under this camera method, "
            "not visual correctness or proof a spot was never visible (ghosts can still appear at high behind_seen). "
            "For a seam or ghost where clean same-shot pixels exist, set "
            "retouch_call.args.patches=[{keys:[[f,x1,y1,x2,y2,x3,y3,...]],frame:donor}] in job frames and pixels, "
            "compare another camera mode via choose_camera, or use unknown_background for genuine missing background."),

        Recipe(
            "unknown_background", "remove_by_layers",
            "never seen|never visible|unseen|hidden background|invisible background|no donor|unknown region|"
            "missing background|never revealed|remove|erase|removal|delete|"
            "没有背景|不可见|未见区域|从未露出|背景缺失|没有供体|补洞|去掉|移除|擦除|删除|去除",
            "Hybrid removal: keep observed background at 0 NFE and denoise only unseen holes when needed.",
            "In prompt describe the scene without target or movers and say what the empty place shows: the surface it "
            "rested on, plain and empty, then what goes on behind it. Every phrase in place and push MUST be an exact "
            "verbatim substring of prompt (no paraphrases). Put the target's name in words so the drawing is checked "
            "(query is the detector term; at targets, keep subtracts a different instance of that query, also adds "
            "associated removal targets, protect=[foreground in front only]). Take its shadow or reflection with "
            "cast=shadow|reflection|all. Use repair_call.args when offered to reuse selection and camera.",
            "If prompt was missing, check partial.draft first: behind_seen and unknown_region are coverage estimates "
            "under this camera mode, not proof no frame shows the background (compare another camera mode or add "
            "patches to retouch_call where clean same-shot pixels exist). Read drawings[].look and inspect take. For "
            "something new drawn in the place, describe the empty background more clearly in prompt/place before "
            "adding a seed, or run draft_call (remove_by_layers with draw=false) then its export_video and finish to "
            "keep the 0-NFE draft. For a persistent silhouette or complex missing structure, "
            "inspect raw remove_by_repair via edit_recipe('remove_by_repair').", dict(camera="auto"), "imported"),

        Recipe(
            "latent_remove", "branch",
            "remove|erase|delete|removal|inpaint|knn|clean plate|hidden background|erase object|"
            "去掉|移除|擦除|删除|去除|补洞|近邻",
            "On a generated take, seed a masked branch with a remove operation.",
            "Give the full tracked silhouette as mask and describe the uncovered scene in prompt. Use "
            "keep_audio=true for video alone. Default start=1. fill=auto selects plate for a still view "
            "with at least half the hole observed, otherwise knn.",
            "For a rim check the swept outline and shadow. Widen only the missed edge. To exclude extra "
            "donors use raw branch with exclude on the knn remove operation.",
            origin="generated",
            inputs=("source", "mask")),
    ),
)


CAMERA = Group(
    path="edit/remove/camera",
    purpose="Choose a plate, registered key frames or dense flow for removal.",
    constraint=("Keep selection fixed. In protect name actual occluders in front. "
                "In movers name moving objects behind. Omit either list when empty."),
    cards=(
        removal(
            "choose_camera", "auto",
            "optical flow|choose camera|camera mode|compare flow|flow methods|static camera|locked camera|"
            "moving camera|background motion|raft|dis flow|"
            "光流|相机模式|运镜选择|帧间运动",
            "Auto chooses static, moving or track per shot. Select flow or keys explicitly.",
            "Use camera=static for a locked view or camera=moving for gentle motion. Both build plates. "
            "Use camera=flow for nearby donors, camera=keys for a coherent pan or camera=track for "
            "local motion. These three have no plate.",
            "Check travel_px and misfit_share when reported. behind_seen is method-dependent estimated coverage, "
            "not visual correctness or proof an area was never visible—motion modes can estimate very different "
            "shares on the same mask. Inspect depth edges, ghosts, flicker and foreground continuity, and use "
            "donor_retouch where clean same-shot pixels exist."),

        removal(
            "keyframe_fill", "keys",
            "keys|keyframes|key frames|camera pan|panning|smooth pan|stable registration|"
            "depth planes|keyframe blend|flicker after removal|移动镜头|平移镜头|摇镜|运镜|相机平移|关键帧填充|镜头平移",
            "For a stable camera path, blend a few registered key frames across the shot.",
            "Start with one path (parts=false). If distinct planes slide at different speeds, parts=true "
            "fits local paths. Check line alignment and softness against the surrounding background.",
            "Default reach=0 uses keys alone. Set reach to the reliable span in frames to send distant "
            "or missing samples to track. For a moving depth boundary compare camera=track."),

        removal(
            "flow_fill", "track",
            "camera track|optical flow|dense flow|flow tracking|track background|camera follows|camera tracking|"
            "parallax|depth boundary|duplicate foreground|moving background|光流|背景运动|视差|跟拍|深度边界|背景滑动",
            "For local motion, complete background flow through the hole and follow it to a visible donor.",
            "Start with flow=dis on CPU. For drift along a long track try aligned=true. Check lines "
            "crossing the hole as the target moves clear.",
            "For duplicate foreground after a tracking gap, set protect_frames to the gap length with "
            "protect and camera=track only. This excludes donors on either side (default 0). Inspect the draft "
            "(behind_seen is only estimated coverage, not visual correctness); where clean same-shot pixels exist, "
            "donor_retouch can patch local ghosts.", flow="dis"),

        removal(
            "local_flow", "flow",
            "camera flow|nearest visible|nearby frames|nearby donors|local flow|moving behind|passes behind|"
            "nearby background|局部光流|邻帧补全|相邻帧|后方经过",
            "Align nearby visible donors with camera motion and residual dense flow.",
            "Inspect warnings for mover tracks that switch to the target. If a mover duplicates, verify "
            "its track and omit unrelated movers.",
            "For smearing compare steady=0 to the default 3 frames each side. For donor jumps try "
            "camera=keys on a coherent path or camera=track for local motion."),
    ),
)
