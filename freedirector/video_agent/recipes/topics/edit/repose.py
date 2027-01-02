"""Depth-guided controls on native generated takes."""

from ...card import Group, Recipe

REPOSE = Group(
    path="edit/repose",
    purpose="Turn one tracked subject under a fixed camera.",
    constraint="Use an original generated H3 take and inverse depth. For the actual sheet set dry_run=false, "
    "mode=preview. Check the direction, silhouette and amber gaps. If they pass, submit the offered "
    "run_call once and inspect its video. Stop if the requested view depends on unseen identifying details.",
    cards=(
        Recipe(
            "object_pose",
            "rotate_subject",
            "turn object|rotate object|rotate the object|turn the object|object rotation|rotate subject|turn subject|"
            "turn product|turn toward the viewer|face viewer|subject pose|object pose|rotate an object|"
            "rotate product|rotate toward|turn toward|face the camera|object orientation|"
            "change orientation|turn the subject|转动物体|物体旋转|旋转物体|旋转主体|物体朝向|"
            "改变朝向|物体方向|主体朝向|转向镜头|正对镜头|往左转|往右转|向左转|向右转|转个方向",
            "Turn one isolated subject under a fixed camera. Check its track in preview before a 4 NFE branch.",
            'Use mask={"detector":{"query":"object name","track":true}} for one mover or mask={"file":"track.npz"} '
            "for saved tracked_pixels. Only for a static rectangular subject, use mask={box:[left,top,right,bottom]}. "
            "Measure on one frame. To turn toward the viewer use positive yaw for a subject facing right, "
            "negative for one facing left. Positive pitch tips it down. Leave pivot unset to follow the mask. "
            "If the direction, contact, outline and markings hold, use mode=branch.",
            "If background moves, isolate the subject with a track. If the outline pinches, markings split "
            "or the facing direction is ambiguous, stop before rendering. Report what the preview shows.",
            {"mode": "preview"},
            origin="generated",
            inputs=(
                "source",
                "mask",
                "yaw or pitch in degrees",
                "optional pivot=[x,y], depth .npy or configured depth model",
            ),
        ),
    ),
)


def after_projection(supplied, result):
    """Only offer the branch after a real preview."""
    if result.get("error") or result.get("dry_run") or not result.get("sheet"):
        return result
    if result.get("pose", {}).get("mode") != "preview" or not result.get("coverage"):
        return result
    return dict(
        result,
        next_step="Check direction, contact and identifying marks. Only if intact, use run_call for a 4 NFE branch.",
        run_call={"recipe": "object_pose", "args": {**supplied, "mode": "branch"}, "dry_run": False},
    )
