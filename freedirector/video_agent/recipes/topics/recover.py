from freedirector.video_agent.workflow import review
from ..card import Group, Recipe, patch, removal


RECOVER = Group(
    path="recover",
    purpose="Correct alignment, patch a draft, refine detail or restore an earlier span.",
    constraint="Compare alternatives from one parent. Repair only the confirmed defect on the best version.",
    cards=(
        removal(
            "flow_drift", "track",
            "aligned|chained flow|flow drift|registration drift|double edge|sliding patch|"
            "drifting background|光流漂移|配准漂移|双重边缘|重影|背景漂移",
            "For long-range drift, remeasure the ring around the hole and correct the chained flow.",
            "Give source, query and shot or first/end. Keep the original selection and protection. "
            "Compare aligned=true (default) with aligned=false and check a stable "
            "edge entering and leaving the hole. Alignment costs CPU time. Compare drafts visually "
            "(behind_seen is estimated coverage, not visual quality). If crossing "
            "foreground disappears, correct its protection first.",
            "For a stable plane compare keyframe_fill. For residue in a few frames use donor_retouch.",
            flow="dis", aligned=True),

        Recipe(
            "complete_plate", "plate_complete",
            "complete plate|static plate|missing plate|plate repair|repair plate|补全底板|补全背景板|静态底板",
            "For a fixed unseen patch, complete the background plate once and reuse it.",
            "For each nonempty layer_remove patch, import patch.video on the source grid and repair with "
            "patch.mask, start=2 and a background prompt. Give plate_complete state=patch.state and "
            "drawn=repair job ID (0 NFE to assemble). Rerun layer_remove with the same selection and "
            "returned shots if present. With shots give one plate per shot, null for unchanged slots.",
            "This is for reusing one plate in several calls. For one removal use unknown_region on the imported draft "
            "for repair (start=1, hold=clean) and unknown_masks for composite, as remove_by_layers does.", origin="imported", requires=("layer_remove",)),

        Recipe(
            "donor_retouch", "layer_retouch",
            "retouch|ghost edge|leftover|ghosting|polygon patch|residual edge|donor patch|"
            "seam after removal|clone a patch|match tone|match exposure|残影|残留|修边|像素修补|多边形补丁|残边|匹配曝光",
            "Patch a ghost or seam from a clean same-shot donor without denoising.",
            "For a fixed rectangle on an active take with retouch_call, pass rectangle to tool_call. "
            "Otherwise add args.patches to retouch_call or give source, draft (destination layer), patches and "
            "optional masks to confine writes. Keys are increasing [frame,x1,y1,x2,y2,x3,y3,...] in job frames and "
            "pixels, last frame inclusive (keep vertex order; first three form a triangle). Patches read from source "
            "by default (set frame for a fixed donor frame, or draft=true for draft) with offset=[dx,dy] or points "
            "as a flat list of three or four pixel pairs.",
            review.DONOR_RECIPE_ADVICE + " "
            "Use match_tone=true with masks only if the polygon covers a clean rim outside the hole on the "
            "same surface. If warned, widen the polygon. If a shadow or passer-by crosses the rim, turn "
            "matching off. Check both ends and add keys for drift.", origin="imported"),

        patch(
            "fine_detail", "compose",
            "fine detail|small detail|tiny detail|thin line|rim|dial|watch hands|clock hands|clipped edge|"
            "small lettering|small text|局部细节|小细节|细线|表盘|指针|细节修复|细小|边缘裁切",
            "Refine the interior of an accepted shape while retaining its outline.",
            "Inspect a native crop at maximum size and at the exit. Give a small box with anchors or a "
            "track measured on the accepted parent. Use entry=6 and one unique detail phrase.",
            "For a clipped rim extend only that edge. For a thin detail available on the same job, "
            "feature_entry takes reference_path state_ops with count=1 and zero-feather masks.", entry=6, limbs=[]),

        patch(
            "surface_repair", "compose",
            "bowed|bent floor|straighten|warped floor|straight lines|straight planks|repair texture|knit edge|"
            "地板弯曲|拉直|纹理修复|扭曲|表面修复",
            "Repair a distorted line using the same surface at the same time.",
            "Give a narrow box or track and offsets=[[dx,dy],...] in pixels, one pair per selected group. "
            "Offsets select kind=warp. Use radius in pixels for horizontal falloff and guard for the mover. "
            "Sampling displacement is opposite apparent motion. entry=7 leaves one step.",
            "Check straight lines before and after contact. Reduce the warp or use a same-shot donor "
            "if the repair carries foreground across the boundary.", entry=7, limbs=[]),

        patch(
            "restore_span", "restore",
            "restore a shot|restore the shot|restore region|restore span|rollback|roll back|previous version|"
            "undo|revert|回退|恢复区域|重做最后|撤销|以前版本|上一版",
            "Resume from the approved version, or restore just an aligned span from it.",
            "For a complete rollback select the earlier job. For a partial restore give a donor from the "
            "same native-speed master with matching grid, padding and group phases. Give box, region or "
            "track to restrict the restore. Omitting all three restores the full span outside protection. "
            "Keep redraw clear of held and protected cells.",
            "Default boundary=exact rejects split groups. Use boundary=parent if edge groups can stay "
            "unchanged. Use patch only if adjacent frames may change, then inspect both sides."),
    ),
)
