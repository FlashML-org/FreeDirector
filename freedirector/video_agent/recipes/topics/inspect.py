from ..card import Group, Recipe


INSPECT = Group(
    path="inspect",
    purpose="Survey the footage, map story beats or check job progress.",
    constraint="Distinguish source observations from executed edits.",
    cards=(
        Recipe(
            "shot_survey", "frames", "keyframes|shot survey|key frames|motion peak|镜头概览|关键帧",
            "Inspect source shot starts, middles, motion peaks and ends together.",
            "Give shots as a list of 1-based candidate IDs. For a reference video add its index in reference. "
            "Use source_frames on that clip's 24 fps clock. For contact add crop=[left,top,right,bottom] in fractions.",
            "Use frames with indices around the cut to rule out flashes. Mark entry, maximum overlap and "
            "exit separately. Use shot_subject for subject boxes. motion_box marks change only.",
            origin="imported", file_only=True,
            inputs=("shots",)),

        Recipe(
            "story_beats", "plan_span",
            "rewrite the story|change the ending|story edit|story beat|new ending|retime|earlier onset|later onset|"
            "delayed reaction|shot reverse shot|timing change|改剧情|剧情|分镜|改写结局|改结局|提前发生|推迟|反打|时序",
            "Locate cause, visible change and response. Fit each event to a shot and its occlusions.",
            "Map the interval on the source file at 24 fps, end exclusive. Mark the first actual change "
            "and the nearest cuts. Check which frames stay with their parent when a cut splits a latent "
            "group. Subtract the import offset for check_story at the last unchanged frame, onset and response.",
            "If the reaction arrives early, move the write interval and prompt beat together. If the required "
            "event cannot fit, report the missing span. Keep the requested delivery interval.",
            origin="imported", control="open_span"),

        Recipe(
            "check_progress", "status",
            "check progress|coverage|remaining edits|partial render|what changed|which pass|continue after repair|"
            "earlier edits|previous edits|lost changes|execution history|audit execution|what ran|which edits|"
            "completed writes|planned regions|selected path|任务进度|进度检查|执行记录|完成范围|遗漏|修复后续编|之前的修改",
            'Audit each candidate with tool_call(recipe="check_progress", args={"source":"<job ID>", '
            '"plan":"<same saved plan ID>"}).',
            "Copy prepared.reuse from the full staggered_edits or edit_region compose preview into args.plan. "
            "For split passes use write_scope.plan. Change only args.source between paths. Source alone gives history.",
            "Only on_selected_path confirms writes here. only_elsewhere matched on another path. "
            "no_confirmed_render has no completed match in the trace. Use review_call when available to "
            "check the picture before retrying.",
            inputs=("source", "plan")),
    ),
)
