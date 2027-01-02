"""Agent guidance for lighting changes. Costs refer to the default VDN-H3 schedule."""

from ...card import Group, Recipe

_SPOT = (
    "Use a locked shot. In prompt replace the old lighting and keep the motion. Omit geometry and strength unless "
    "measured. The floor defaults to y=0.8, radius=[0.22,0.11] is a pair of screen fractions, strength=2.5."
)

_GUIDE = (
    "Use a generated job ID with its saved states. For a locked shot use fixed_spot if the pool stays put "
    "or follow_spot for one mover. Use local_light for specific emitters or a moving camera, scene_light "
    "only for a whole-scene lighting change, light_fade only with an aligned lighting donor. "
    "Except for fades, give the target prompt or replace a unique lighting clause with before and phrase. "
    "Check the plan and pass prepared to tool_call. Compare motion, shadows and markings. "
    "If the geometry changed, retain the parent. Revise only for a specific cause."
)

_LIGHTS = (
    Recipe(
        "scene_light",
        "relight",
        "relight the scene|scene lighting|golden hour|sunset|day to night|night lighting|change the lighting|"
        "backlight|rim light|time of day|dusk|dawn|sunrise|day into night|evening light|morning light|"
        "整场换光|重新打光|调整光照|光照|日落|夕阳|逆光|昼转夜|夜景|黄昏|清晨|晨光|傍晚|日出|整场照明",
        "Experimental whole-scene lighting (14 NFE). Fine details can drift. Use local_light for a single source.",
        "Start from the approved geometry. Preserve action, timing, markings and camera clauses verbatim. "
        "Change the direction of light, shadows and reflections together.",
        "Track markings that must stay legible and pass their mask as protect. Keep reflections outside it. "
        "Check those details at peak motion. Use local_light for a single emitter.",
        {"mode": "scene"},
        origin="generated",
        inputs=("source", "prompt", "optional source_prompt, protect"),
    ),
    Recipe(
        "local_light",
        "relight",
        "relight|headlights|headlight|turn on the headlights|switch on a lamp|turn on the lights|local light|lamp glow|light spill|"
        "car lights|turn on lamp|light the subject|match lighting|match light|relight subject|relight object|"
        "车灯|开灯|补光|局部打光|灯光倒影|匹配光线|光线匹配|光线|局部光照|匹配光照|打亮|打灯",
        "Switch on lamps, headlights or other individual lights and their reflections. Preserve the rest of the shot (7 NFE).",
        "For an emitter and reflection, supply region_bias=[{phrase: exact words in target prompt, "
        "region: {box: [left,top,right,bottom]}}, ...] with one entry per region in 0..1. "
        "Measure on the accepted branch after a move. For motion add shift_path=[[seconds,dy,dx],...] "
        "to each region. The union is feathered automatically. "
        "Use a mask object for a single region.",
        "Check write_preview at both ends for every light and reflection. Correct missed regions before rendering. "
        "For gradual onset, reuse the result with light_fade.",
        {"mode": "local"},
        origin="generated",
        inputs=("source", "prompt", "region_bias array or mask object"),
    ),
    Recipe(
        "fixed_spot",
        "relight",
        "fixed spotlight|stationary spotlight|through a spotlight|fixed beam|pool of light|cross the light|walk into the light|"
        "stationary light|fixed light|through light|固定光束|定点灯|固定聚光灯|固定光区|固定的光|"
        "光斑不动|穿过光区|穿过光束|聚光灯|走进光中",
        "Keep a warm pool of light on the floor as a subject passes through it (2 NFE).",
        _SPOT + " The default center=[0.5,0.8] is at foot level in the middle of the floor.",
        "Check exposure before, inside and after the pool. Reduce strength if highlights clip.",
        {"mode": "fixed"},
        origin="generated",
        inputs=("source", "prompt", "optional center=[x,y], radius=[rx,ry], strength"),
    ),
    Recipe(
        "follow_spot",
        "relight",
        "follow spot|followspot|spotlight follows|tracking spotlight|moving spotlight|"
        "spotlight follow|follow spotlight|tracking light|spotlight tracks|follow light|"
        "spotlight on|light follows|keep spotlight|追光|跟随人物的灯光|跟随光|灯光跟|光束跟|移动聚光灯|灯光追随",
        "Follow one moving subject horizontally in a locked shot (2 NFE).",
        _SPOT + " Tracking is automatic. To adjust the ground level, set floor to the y coordinate at the feet.",
        "Check the turn and the frame edge. If two subjects cross or the camera moves, choose local_light "
        "with a measured path before rendering.",
        {"mode": "follow"},
        origin="generated",
        inputs=("source", "prompt", "optional floor, radius=[rx,ry], strength"),
    ),
    Recipe(
        "light_fade",
        "relight",
        "fade in the light|lights fade|gradual lighting|gradually turn on|light transition|gradual sunset|fade the lights|"
        "lighting fade|fade light|light gradually|lights slowly|dim gradually|灯光渐变|渐亮|渐暗|逐渐亮起|"
        "逐渐变亮|逐渐变暗|慢慢亮|慢慢暗|光照过渡",
        "Fade from the source into an existing lighting edit (2 additional NFE).",
        "Give the original source, its completed light branch as donor, and time=[begin,end] in seconds. "
        "Reuse the donor when changing timing or adding a protect mask for drifting details. "
        "The new lighting stays on after end.",
        "Check the donor against the source at a motion peak before fading. Stop on shifted outlines. "
        "Afterward check the onset and midpoint for double edges.",
        {"mode": "fade"},
        origin="generated",
        inputs=("source", "donor", "time", "optional protect"),
    ),
)

LIGHTING = Group(
    path="edit/appearance/relight",
    purpose="Change lighting on a generated take or one of its native branches.",
    constraint=_GUIDE,
    cards=_LIGHTS,
)
