from ..card import Group, Recipe


TRACK_INPUTS = ("source", "query", "shot or first/end")

LOCATE = Group(
    path="locate",
    purpose="Find a box, select an instance or track a mask.",
    constraint=("Use 1-based job shots or valid 24 fps job frames [first,end); raw shots uses seconds. "
                "Check the canvas, restart tracking at cuts, and never transfer points across shots, jobs or clocks."),
    cards=(
        Recipe(
            "shot_subject", "detect", "locate subject|subject position|where is|主体位置|目标定位",
            "Measure a named subject in a source candidate or job shot before choosing a box.",
            "Give query and shot with video=@source for a candidate or video=job for a saved shot. "
            "Source boxes precede canvas padding. GPU detection defaults to every=4 frames, threshold=0.3. "
            "Use every=1 for exact anchors. On the same job pass box_ref as box at a sampled first or anchor frame.",
            "For multiple boxes add 1-based rank to box_ref after checking that sample. Ranks can switch. "
            "Use full=true for all samples or locate_part to disambiguate.",
            origin="imported", file_only=True,
            inputs=("video", "shot", "query")),

        Recipe(
            "locate_part", "ground",
            "locate part|find instance|which one|wrong subject|look alike|select subject|部位定位|定位部件|选中目标|相似物体",
            "Pick a numbered candidate for a part or one of several similar objects.",
            "Give video=job, English words (intent) and a saved shot or valid first/end in job frames "
            "(or raw shots=[[start,end]] in seconds). Set query to the visible detector term when needed. "
            "Inspect numbered candidates, then repeat with that query and pick=[[x,y,seconds]] from one shot. "
            "Check the confirmation images.",
            "When using a confirmed point on the same job (as at/keep in removal or near in track_subject), "
            "copy its source (ground.video when an imported job), actual detector query and [x,y,job_seconds] "
            "together; words describes intent (deliberate new queries remain allowed without that anchor). "
            "Do not transfer across shots, jobs or clocks. Grounding uses a 0.25 score threshold and tracking "
            "uses 0.3; if tracking misses, re-anchor on a clearer frame.",
            dict(judge="agent"), inputs=("video", "words", "shot, first/end or shots in seconds")),

        Recipe(
            "cross_shot_identity", "ground",
            "same subject|across angles|cross shot identity|reverse view|同一人物|跨镜头定位|跨镜头身份",
            "Find the subject independently in each requested view.",
            "Give video=job, English words (intent) and shot_ids=[saved shot numbers] alone for timing. Without a plan "
            "use shots=[[start,end],...] in seconds. Compare distinctive features on the numbered sheets.",
            "Confirm pick=[[x,y,seconds]] separately per view using its detector query; when reusing a confirmed "
            "point on that imported job, copy ground.video, actual query and [x,y,job_seconds] together. "
            "If occluded, leave identity unresolved. Never transfer points across shots, jobs or clocks.",
            dict(judge="agent"), inputs=("video", "words", "shot_ids or shots in seconds")),

        Recipe(
            "track_subject", "make_mask",
            "track subject|track object|track person|subject mask|moving mask|object mask|track the|追踪主体|跟踪主体|人物追踪|目标遮罩|主体定位",
            "Track one measured subject through one shot and reuse its latent mask.",
            "Give source=job ID, query and shot or first/end in valid job frames. For a confirmed locate_part point "
            "on the same job, copy source (ground.video), its actual detector query and near=[x,y,job_seconds] "
            "together (fractional x,y; never across shots, jobs or clocks). Other choices are "
            "pick=leftmost/rightmost/largest or all=true. "
            "Filter by hue=[lo,hi] in CIE Lab degrees (descending crosses zero, default min_chroma=10). "
            "Use file_spec for grid cells and track for motion_envelope. For a pixel composite put track "
            "in tracks.take on original or tracks.take_edit on edited.",
            "For spill try dilate=0 (default 1 cell of 16 px). For thin parts lower min_share from 0.2. "
            "Detector fill=true may add other instances. near disables fill. Use protect=[queries] for held objects.",
            inputs=TRACK_INPUTS),

        Recipe(
            "foreground_guard", "make_mask",
            "occluder|occlusion|foreground|in front of|passes in front|keep in front|crossing hand|protect fingers|"
            "subtitles|letterbox|foreground order|前景|遮挡|遮住|手指|字幕|黑边|遮罩",
            "Protect the full sweep of the foreground separately from the moving target.",
            "Give source=job ID, query for the foreground and shot or first/end covering the target track. "
            "Use near=[x,y,job seconds] with fractional x,y for one instance or all=true for several. "
            "Pass guard to motion_envelope. For place_reference or edit_region set protect to mask_ref or "
            "the zero-feather file_spec. This excludes whole cells.",
            "Inspect entry, overlap and exit. If the guard closes the gap, try dilate=0 or a tighter query. "
            "For a pixel composite use tracks.keep=[guard]. Use tracked_pixels for protect_pixels.", inputs=TRACK_INPUTS),

        Recipe(
            "motion_envelope", "make_mask",
            "motion envelope|swept mask|sweep mask|movement mask|refill exposed|运动范围|运动包络|位移遮罩",
            "Cover the original silhouette and the path it sweeps, without diffusion.",
            "Give track from track_subject or a single tracked latent make_mask. Use path=[[job_frame,dx,dy],...] "
            "in increasing frames inside the track. Give total offsets in [-1,1] of width and height, right and down "
            "positive. Keys interpolate and hold at both ends. "
            "To resize about each mask box center give positive scale other than 1, with optional path. "
            "Translation defaults to the full sweep. For tight gaps use local=true (original and transformed "
            "masks at each time, default on resize).",
            "At crossings add a same-job guard spanning the track. Check re_rendered after feather and guard. "
            "Run with dry_run=false to get envelope for move_tracked, lift_contact or a staggered_edits region.",
            inputs=("track", "path or scale (or both)")),
    ),
)
