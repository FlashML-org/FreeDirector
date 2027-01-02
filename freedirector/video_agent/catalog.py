# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Discovery for file and take sessions. The harness registry owns arguments and implementations."""
import re
from textwrap import shorten

from freedirector.harness import TOOLS
from .recipes import LAYER_QUERIES, PARENT


# Each operation has one home. Related alternatives belong together, regardless of their implementation.
GROUPS = {
    "Source and timeline": ("import_video", "plan_span", "paired_prompts", "clip", "find_shots"),
    "Inspect": ("frames", "guide", "ask", "scene", "pose", "preview_steps", "read_attention", "analyze_latent"),
    "Locate and protect": ("ground", "detect", "locate", "make_mask", "guarded_region", "sweep_mask"),
    "Remove and restore": ("layer_remove", "layer_retouch", "cast", "plate_complete", "remove_by_layers",
                           "remove_by_repair", "hole_phrases"),
    "Repose": ("rotate_subject",),
    "Appearance": ("draft_tint", "restyle_by_draft", "restyle_by_repair", "relight", "flowedit", "colour",
                   "fuller_words"),
    "Placement and local edits": ("place_reference", "edit_region"),
    "Branch inputs": ("reference_shot", "reference_path", "warp_entry", "feature_entry"),
    "Model control": ("branch", "repair", "latent_edit", "generate", "reword_edit", "job"),
    "Composite and deliver": ("composite", "finish_edit", "hold_static", "export_video", "export_audio"),
    "Verify": ("compare", "check_seams", "audit_latents", "check_cuts", "check_relative_motion", "check_pass",
               "check_continuity", "check_hold", "check_final", "check_edit"),
    "Jobs": ("status", "wait"),
}


def groups(enabled):
    """Filter on actual session capabilities. New registry entries stay discoverable."""
    result = {title: [name for name in names if name in enabled] for title, names in GROUPS.items()}
    remaining = set(enabled).difference(*result.values())
    if remaining:
        result["Other"] = sorted(remaining)
    return {title: names for title, names in result.items() if names}


# Required arguments come from the registry. Keep mode-specific inputs, costs and effects here.
NOTES = {
    "rotate_subject": "Generated shot. Turn one tracked subject in place. Preview before a latent render.",
    "place_reference": "Place a detail (carry), bend a tracked patch (warp with lift and radius) or replace "
                 "an aligned shot. One render (8-start NFE) returns a job with saved checks.",
    "edit_region": "Local redraw (fix/replace) or refill needs a box or region. Guided transfer needs a box and "
                  "donor or references (two for transition, optional attenuate mask for transfer). Aligned restore/merge need donor. "
                  "Merge and residual need base. Mode compose takes named disjoint regions. "
                  "One render (8-entry NFE for compose) returns a job with saved checks.",
    "layer_remove": "0 NFE. Erase all matches or selected instances via background plate, flow, track or keys. "
                    "Returns draft video, masks, behind_seen and any unknown_region.",
    "cast": "0 NFE. Track shadows or reflections and return masks and an overlay.",
    "layer_retouch": "0 NFE. Copy keyed donor polygons into a draft. Returns the patched draft.",
    "plate_complete": "0 NFE. Insert a repaired patch into a background plate. Returns the plate file.",
    "remove_by_layers": "Hybrid removal. 0 NFE for visible background. Unseen holes require a prompt describing what "
                        "the empty place shows (place and push phrases must be exact substrings of prompt) and cost "
                        "7 NFE per drawing. Returns take (video), masks, drawings and look.",
    "remove_by_repair": "Hybrid removal. Redraw tracked objects as background and blend with original pixels. "
                        "One repair per stretch. Prefer remove_by_layers first when background is visible. "
                        "Returns take (video), take_job (repair), check and look.",
    "draft_tint": "0 NFE. Recolor tracked pixels with RGB in 0..1. select chooses dominant|bright|neutral|all "
                  "(not a color name); source_rgb ([r,g,b] in 0..1) isolates an old hue; fixed_outline=true "
                  "keeps paint inside a text-tracked outline. protect=foreground, leave=subject parts. "
                  "Returns draft video, masks and region.",
    "restyle_by_draft": "Composite a tint, refine the painted mask, redraw both outlines or replace the whole "
                        "object. protect=foreground, leave=subject parts. Returns draft, take (video), check and "
                        "take_job (null for tint).",
    "restyle_by_repair": "Redraw a tracked subject in its place under a prompt phrase: another object "
                         "(change='replace', default start=0 from noise, 1 pass; optional rgb needs start>=1) or "
                         "a new surface/material (change='restyle'/'recolor', default start=4, 2 passes). "
                         "protect=subject parts held, leave=foreground restored after render. Returns take_job and look.",
    "relight": "Generated takes only, with audio held. fixed/follow use a floor spotlight (2 NFE), local an emitter "
               "and spill (7), scene FlowEdit (14), fade a saved light branch (2). VDN defaults.",
    "flowedit": "Change a look or effect with prompt or prompt_file. Costs 1-3 NFE per step by strength. "
                "Returns a job, masks and checks when waiting.",
    "branch": "Denoise from stored state. Supports state_ops (remove, move, recolor), steering and multiple edits. "
              "Without a mask the whole frame can change. A full pass costs 8-start NFE and returns a job.",
    "repair": "Re-noise the final latent and denoise the masked area. Costs 8-start NFE. "
              "Returns a job with states from start onward.",
    "latent_edit": "0 NFE plus decode. Apply ordered ops to the final latent. The new job has no stored branch steps.",
    "reference_shot": "0 NFE. Prepare a whole donor shot as a mask and state_ops for branch.",
    "reference_path": "0 NFE. Prepare donor state_ops along a trajectory for branch.",
    "warp_entry": "0 NFE. Warp and mix registered patches and return branch arguments.",
    "feature_entry": "0 NFE. Fit thin details on CPU and return branch arguments.",
    "composite": "0 NFE. Place selected pixels over original or base_video. Returns a video file.",
    "finish_edit": "0 NFE. Blend a model edit into original pixels under its mask. Returns a video file.",
    "export_video": "0 NFE. Export an edited job or full-length layer_video with source audio. "
                   "Start and frames trim the output. Inspect views.edited.path and pass finish_args to finish.",
    "hold_static": "0 NFE. For static animation only. Freeze a display region with explicit user authorization. Returns a receipt.",
}

ALIASES = {
    "rotate_subject": "repose turn object rotation subject pose yaw pitch depth",
    "layer_remove": "layers removal erase delete deleting occlusion unwanted moving camera pan flow instance "
                    "select pick bystander rider aligned parts",
    "layer_retouch": "layers retouch cleanup fix ghost seam edge edges copy donor frame polygon residue artifact patch",
    "cast": "layers shadows reflections mirror",
    "composite": "layers overlay preserve combine blend keep original pixels unchanged outside mask",
    "export_video": "write_video deliver final mp4 soundtrack sound audio trim",
    "draft_tint": "layers tint recolor colour change color",
    "remove_by_layers": "inpaint unknown invisible missing background hidden occluded never unseen fill moving "
                        "camera flow instance select bystander rider",
    "restyle_by_draft": "color colour tint recolor change texture clothing material",
    "restyle_by_repair": "replace replacement costume character animal change texture clothing material restyle",
    "relight": "lighting relight spotlight follow spot headlight sunset day to night reflections fade",
    "flowedit": "style recolor colour color effects",
    "frames": "zoom crop inspect image closeup compare",
    "detect": "detection boxes instances object moving objects",
    "ground": "track object tracking instance locate identify",
    "make_mask": "track object tracking segmentation outline foreground",
    "place_reference": "motion path placement transfer track warp carry donor shot",
    "warp_entry": "deform bend align reference",
    "edit_region": "compose simultaneous multiple changes one pass multi region warp local video v2v "
                  "transfer identity reference relight transition light texture residual",
    "branch": "hidden state operations state_ops denoising steering generated trajectory knn",
    "latent_edit": "latents without denoising move fill recolor paste insert flip zoom pan",
}

# Unsegmented Chinese queries can mix tool names and task terms. Match concepts, never asset names.
ZH = {
    "rotate_subject": "物体旋转 转动物体 旋转主体 改变朝向",
    "frames": "放大 局部特写 看图 取帧 逐帧 画面 关键帧",
    "find_shots": "切镜 镜头切换 转场 分镜 切点",
    "layer_remove": "移除 去掉 去除 擦除 删除 实例 遮挡 路人 旁观者",
    "remove_by_layers": "移除 消除 去除 补全 隐藏 背景 不可见 遮挡",
    "layer_retouch": "修补 补丁 残影 残留 边缘 多边形 相邻帧 供体",
    "cast": "阴影 投影 影子 反射 倒影",
    "draft_tint": "改色 颜色 调色 换色 试色 染色",
    "restyle_by_draft": "改色 换色 材质 换装",
    "composite": "合成 贴回 叠加 混合 原片 像素",
    "relight": "打光 布光 光照 重打光 追光 聚光灯 车灯 日落 昼转夜 渐亮",
    "flowedit": "风格 光效 特效",
    "place_reference": "动作 形变 跟踪 搬移 替换镜头 参考镜头",
    "edit_region": "多处 多个区域 多区域 局部重绘 同时 替换 供体 合并",
    "reference_path": "路径 轨迹 搬移 运动路径",
    "reference_shot": "替换镜头 参考视频 整个镜头",
    "ground": "跟踪 跟随 定位 追踪",
    "make_mask": "蒙版 遮罩 掩码 分割",
    "branch": "内部状态 生成视频 自生成 潜变量 近邻 分支 局部去噪",
    "repair": "修复 补洞 重绘",
    "latent_edit": "潜变量 零去噪 平移 翻转",
    "preview_steps": "去噪过程 中间帧 中间步骤 预览",
    "check_seams": "接缝 拼缝 边界",
    "audit_latents": "核对 未编辑 一致性 未修改",
    "export_video": "导出 原声 裁剪 交付 音轨 音频",
}

STOP = set("a an and as at be by can do for from how i in is it of on or the this to tool tools with".split())


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOP


def summary(name):
    tool = TOOLS[name]
    note = NOTES.get(name) or shorten(tool.description.partition(". ")[0], width=120, placeholder="...")
    return f"({', '.join(tool.parameters['required'])}) {note}"


def search(planner, query=""):
    """Look up a contract by name or link matching tools to this session's recipes."""
    enabled = planner.enabled
    query = query.strip().lower()
    if query in TOOLS:
        return {query: summary(query)} if query in enabled else {}
    if query in PARENT and query not in planner.cards:
        return {}
    index = groups(enabled)
    if not query:
        return index
    if query in LAYER_QUERIES:
        # A complete cross-section of the task index, restricted to this session's tools.
        return {n: summary(n) for names in index.values() for n in names if n in TOOLS and
                (TOOLS[n].fn.__module__ in ("freedirector.harness.composition.layertools", "freedirector.harness.composition.chains") or n == "finish_edit")}
    # The planner owns intent matching, origin and file-only restrictions.
    links = {}
    for card in planner.match(query):
        if card.tool in enabled:
            links.setdefault(card.tool, []).append(card.key)

    terms = words(query)
    # A leading tool identifier often comes with a question about its arguments.
    requested = re.match(r"[a-z0-9_]+", query)
    requested = requested.group() if requested else None
    scores = {}
    for group, names in index.items():
        for name in names:
            keys = words(name)
            hits = terms & (keys | words(NOTES.get(name, "")) | words(ALIASES.get(name, "")))
            secondary = terms & words(TOOLS[name].description)
            score = 5 * len(hits) + 3 * len(terms & keys) + min(2, len(secondary)) + len(terms & words(group))
            score += 6 * sum(token in query for token in ZH.get(name, "").split())
            if name in links:
                score += 10
            if score or requested == name:
                scores[name] = (requested == name, score, len(terms & keys))
    found = {}
    for name in sorted(scores, key=scores.get, reverse=True)[:5]:
        hint = f" See edit_recipe('{','.join(links[name])}')." if name in links else ""
        found[name] = summary(name) + hint
    return found
