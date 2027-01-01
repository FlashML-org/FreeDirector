from ..card import Group, Recipe, patch


DELIVER = Group(
    path="deliver",
    purpose="Merge versions, finish pixels, check holds or export.",
    constraint="Verify continuity, timing and scope before delivery.",
    cards=(
        patch(
            "merge_versions", "merge",
            "merge variants|merge branches|merge edits|combine branches|sibling branch|combine versions|"
            "合并分支|合并版本|合并编辑",
            "Merge the approved difference between a sibling and its shared base.",
            "Use source and donor descended from base on the same native-speed import. Cover every donor "
            "change in the interval and region. boundary=exact requires whole groups. Give a priority mask "
            "covering all shared changes only if the donor should win there.",
            "If some overlap belongs to source, separate the edits. Use a guided repair for different timing. "
            "Inspect the shared edge on both sides of cuts."),

        Recipe(
            "pixel_finish", "composite",
            "original pixels|composite|blend back|outside the mask|pixel exact|stack layers|another layer|"
            "pixel finish|full grid|approved layer|measured outlines|measured contours|layer handoff|"
            "cutout|segment the edit|generated subject|extract the subject|restore background|isolate the edit|"
            "pixel layers|previous layer|previous layers|base video|layer control|keep source|"
            "贴回|原始像素|合成回|像素级|区域外不变|叠加图层|上一层|图层控制",
            "When pixel finishing is allowed, isolate the wanted subject after rendering. Stack each approved "
            "result as base_video on the original grid.",
            "Give original=source job ID and edited=render job ID or draft mp4. When edit_subject returns "
            "files.job with a good new subject in damaged surroundings, reuse it at 0 extra NFE with "
            "original=files.source and edited=files.job (check both outlines; include interacting parts that "
            "moved at contact as one selection, and put only real foreground occluders in keep). Use tracks (session "
            "track IDs) for measured contours, or composite_call with saved masks for tint/removal (raw composite "
            "takes literal .npz paths in tracks.take or saved masks). For fresh queries pass JSON arrays of strings "
            "(never bare strings): take_edit=['new query'] and optional take=['old query'] to clear the old outline. "
            "Limit fresh tracking with shot or first/end. Pin with at=[[x,y,seconds]].",
            "Set keep=['foreground'] (array of strings) for crossing foreground (distinct from removal point keep "
            "and edit_subject.keep target parts). To exclude subject parts, pass "
            "subjects=[{'take':['old'],'take_edit':['new'],'leave':['part']}] (omit take when not clearing an old "
            "outline; one-subject take_edit with leave also works in this recipe). The recipe follows base_video if "
            "given. Raw composite follows original. "
            "If the old background is wrong, clear it first, use the clean base_video and take only the new "
            "outline. If a finished edit is already right except a small covered original detail/overlay, restore "
            "just that region on its active interval from source with donor_retouch (0 NFE). Check inspect_call, "
            "keep_coverage and base_overlap for double edges or spill.",
            origin="imported",
            inputs=("original", "edited", "tracks or masks or fresh subjects", "optional base_video")),

        Recipe(
            "hold_static", "hold_static",
            "static animation|perfectly still|hold background|hold the background|freeze background|animated background|"
            "hold still|静态背景|动画背景|背景静止|冻结背景",
            "Use a display hold only with explicit authorization on a genuinely static region.",
            "Give a finished animation edit as edited, authorized=true and disjoint layers. Each needs "
            "kind, normalized box and at least two job frames [first,end) within one shot. For kind=prop "
            "choose a clean anchor inside the interval outside caption_frames and omit donor. Measure camera "
            "on separate textured scenery boxes, at least two for pan.",
            "Use protect boxes throughout for captions and full-job protect_pixels for moving foreground. "
            "Check adjacent frames for frozen motion and keep the receipt.", origin="imported"),

        Recipe(
            "delivery", "export_video",
            "delivery|export|deliver|soundtrack|audio sync|trim|导出|原声|音画同步|交付|裁剪",
            "Deliver the requested interval with source audio when present.",
            "Give edited=edit job ID. For a finished pixel layer reuse export_call or give layer_video=full-grid "
            "file and its owning job as edited (original for composite, source for removal). Omit both start and "
            "frames to use the recorded delivery interval when available. For explicit bounds give job-relative "
            "start=first and frames=end-first. Raw export_video requires start for layers even at 0.",
            "Exclude preroll and padding. Inspect views.edited.path, then copy finish_args into finish (job ID for "
            "native renders). Verify frame count and import offset if a cut leaks through.", origin="imported"),
    ),
)
