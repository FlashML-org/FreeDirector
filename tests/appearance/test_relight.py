"""Lighting tools use existing branch bookkeeping, with no model or filesystem writes in preview."""

import json
from unittest.mock import patch

import pytest
import torch

from freedirector.control import relight
from freedirector.harness import TOOLS, ToolError, call, client, jobs
from freedirector.video_agent.recipes import Planner, bind


def preview(mode, **kw):
    with patch.object(client, "submit", side_effect=AssertionError("preview queued a job")):
        return call("relight", {"mode": mode, "source": "take", **kw}, dry_run=True)


def test_light_recipes_discover_only_enabled_modes():
    queries = {
        "day to night": "scene_light",
        "开车灯": "local_light",
        "fixed spotlight": "fixed_spot",
        "跟随人物的灯光": "follow_spot",
        "spotlight follow dancer": "follow_spot",
        "a spotlight follows the runner": "follow_spot",
        "gradual lighting": "light_fade",
    }
    p = Planner(TOOLS, native=True)
    for query, key in queries.items():
        assert key in p.lookup(query)["recipes"]
    assert "follow_spot" not in p.lookup("follow the dancer").get("recipes", {})
    assert set(p.lookup("relight")["methods"]) == set(queries.values())
    assert set(p.lookup("灯光")["when"]) == set(queries.values())
    assert "14 NFE" in p.lookup("lighting")["when"]["scene_light"]
    for native in (False, None):
        p = Planner(TOOLS, native=native)
        assert not set(queries.values()).intersection(p.cards)
        assert not jobs.NATIVE_TRAJECTORY_TOOLS.intersection(p.enabled)
        assert "flowedit" in p.enabled and "layer_remove" in p.enabled
    assert not set(queries.values()).intersection(Planner({"branch"}).cards)
    assert "relight" in jobs.RENDERS


def test_recipe_shortcut_preserves_action_and_camera(tmp_path):
    cards = Planner(TOOLS, native=True).cards
    words = {"source": "take", "before": "Soft daylight", "phrase": "A warm spotlight"}
    with patch.object(client, "prompt_of", return_value="Locked shot. Soft daylight. A runner jumps."):
        args = bind.expand(cards["follow_spot"], words, tmp_path)
        assert args == {"source": "take", "mode": "follow", "prompt": "Locked shot. A warm spotlight. A runner jumps."}
        for override in ({"mode": "fixed"}, {"prompt": "Daylight"}, {"before": "Missing words"}):
            with pytest.raises(ToolError):
                bind.expand(cards["follow_spot"], {**words, **override}, tmp_path)
        with pytest.raises(ToolError):
            bind.expand(cards["light_fade"], words, tmp_path)


def test_scene_inherits_seed_from_generation_even_after_a_branch():
    with patch.object(client, "seed_of", return_value=0):
        assert preview("scene", prompt="Warm evening.")["submit"]["flowedit"]["seed"] == 0


def test_scene_one_flowedit_without_tracking():
    p = preview("scene", prompt="Warm evening.", source_prompt="Daylight.")
    job = p["submit"]
    assert job["kind"] == "branch" and job["keep_audio"]
    assert job["flowedit"]["source_prompt"] == "Daylight."
    assert job["mask"] == {"box": [0, 0, 1, 1]}
    assert p["relight"]["vdn_nfe"] == 14
    guard = {"box": [0.2, 0.3, 0.4, 0.5]}
    guarded = preview("scene", prompt="Warm evening.", protect=guard)["submit"]
    assert guarded["mask"] == {**job["mask"], "protect": guard}


def test_local_writes_only_emitter_and_spill():
    core = {"box": [0.1, 0.3, 0.3, 0.5], "shift_path": [[0, 0, 0], [1, 0, 0.05]]}
    spill = {"box": [0.3, 0.65, 0.6, 0.95]}
    cues = [{"region": core, "phrase": "lamp"}, {"region": spill, "phrase": "reflection"}]
    p = preview("local", prompt="A lamp and a reflection.", region_bias=cues)
    job = p["submit"]
    assert job["mask"] == {"union": [core, spill], "feather": 1}
    assert job["region_bias"] == cues
    assert p["relight"]["vdn_nfe"] == 7
    assert preview("local", prompt="A lamp and a reflection.", region_bias=cues)["job"] == p["job"]


def test_local_preview_uses_the_render_mask_once():
    from freedirector.harness import tools
    from freedirector.harness.verification import sheets

    measured = object()

    def size(spec, source, supports):
        supports.append(measured)
        return {"coverage": 0.1}

    with (
        patch.object(tools, "_mask_size", side_effect=size) as meter,
        patch.object(sheets, "branch_regions", return_value={"write_preview": {"sheet": "lamp.png"}}) as draw,
    ):
        result = preview("local", prompt="Lit lamp", mask={"box": [0.25, 0.25, 0.45, 0.5]})
    meter.assert_called_once()
    draw.assert_called_once_with("take", [{"name": "light", "start": 1}], [measured], None)
    assert result["write_preview"]["sheet"] == "lamp.png"


def test_guides_queue_without_intermediate_files():
    for mode in ("follow", "fixed"):
        p = preview(mode, prompt="Warm light.")
        assert p["relight"]["vdn_nfe"] == 2 and p["submit"]["start"] == 6
        assert p["submit"]["relight"]["mode"] == mode
        assert "state" not in p["submit"]
    assert preview("fixed", prompt="Warm.", strength=2)["job"] != preview("fixed", prompt="Warm.", strength=1)["job"]


@pytest.mark.parametrize(
    "mode,args",
    [
        ("scene", {}),
        ("scene", {"floor": 0.6}),
        ("fixed", {"radius": [0.5, 0]}),
        ("follow", {"center": [0.3, 0.8]}),
        ("local", {}),
        ("fade", {"time": [1, 0]}),
    ],
)
def test_invalid_modes_and_fields(mode, args):
    with pytest.raises(ToolError):
        preview(mode, **({} if mode == "scene" and not args else {"prompt": "lit"}), **args)


def test_fade_requires_an_aligned_child_and_keeps_the_light_mask(tmp_path, monkeypatch):
    monkeypatch.setattr(client, "JOBS", str(tmp_path))
    donor = tmp_path / "lit"
    donor.mkdir()
    record = donor / "record.json"
    job = {
        "id": "lit",
        "kind": "branch",
        "source": "other",
        "prompt": "Warm.",
        "start": 1,
        "mask": {"box": [0.2, 0.3, 0.8, 0.7], "feather": 1},
    }

    def save():
        record.write_text(json.dumps({"job": job, "canvas": [768, 448, 90]}))

    save()
    with pytest.raises(ToolError, match="directly"):
        preview("fade", donor="lit", time=[0.5, 2])
    job["source"] = "take"
    save()
    with pytest.raises(ToolError, match="outside"):
        preview("fade", donor="lit", time=[1, 4])
    out = preview("fade", donor="lit", time=[0.5, 2])["submit"]
    assert out["prompt"] == "Warm."
    assert out["mask"]["intersect"][0]["box"] == job["mask"]["box"]
    assert out["mask"]["intersect"][1]["time"] == [0.5, 3.75]
    assert out["relight"]["donor"] == "lit"
    assert out["mask"]["feather"] == 1
    initial = {"box": [0.3, 0.4, 0.4, 0.6]}
    added = {"box": [0.5, 0.5, 0.6, 0.6]}
    job["mask"]["protect"] = initial
    save()
    guarded = preview("fade", donor="lit", time=[0.5, 2], protect=added)
    assert guarded["submit"]["mask"] == {**out["mask"], "protect": {"union": [initial, added]}}
    assert guarded["relight"]["vdn_nfe"] == 2
    job["pose_guide"] = {"file": "projection.npz"}
    save()
    with pytest.raises(ToolError, match="aligned"):
        preview("fade", donor="lit", time=[0.5, 2])


def test_fade_monotone_and_endpoints():
    x = torch.zeros(3, 17, 4, 8)
    y = relight.fade(x, torch.ones_like(x), 56, [0.5, 1.6])
    assert y[:, 0].count_nonzero() == 0
    assert (y[:, -1] == 1).all()
    assert (y[:, 1:] >= y[:, :-1]).all()
    assert ((y > 0) & (y < 1)).any()


def test_spotlight_tracks_foreground_or_stays_fixed_without_changing_input():
    rgb = torch.full((9, 3, 32, 64), 0.5)
    for i in range(9):
        rgb[i, :, 8:22, 5 + 6 * i : 11 + 6 * i] = 0.9
    z = torch.randn(12, 9, 4, 8, generator=torch.Generator().manual_seed(1))
    x = torch.zeros_like(z)
    spec = {"mode": "follow", "floor": 0.8, "radius": [0.2, 0.1], "strength": 2.0}
    y, cx = relight.spotlight(x, z, 0.8, rgb, spec)
    assert cx[0] < 0.25 and cx[-1] > 0.75
    assert torch.isfinite(y).all() and y.abs().sum() > 0
    assert x.count_nonzero() == 0
    fixed, cx = relight.spotlight(x, z, 0.8, rgb, {**spec, "mode": "fixed", "center": [0.3, 0.7]})
    assert torch.allclose(cx, torch.full_like(cx, 0.3))
    assert not torch.equal(fixed, y)
    with pytest.raises(ValueError, match="no moving"):
        relight.spotlight(x, z, 0.8, torch.zeros_like(rgb), spec)


def test_light_recipe_reuses_the_planned_inputs_without_another_search(tmp_path):
    from types import SimpleNamespace

    from freedirector import agent
    from freedirector.video_agent import Toolbox

    calls = []

    def record(name, args):
        calls.append((name, args))
        return {"dry_run": True} if args.get("dry_run") else {"status": "queued"}

    session = SimpleNamespace(dir=tmp_path, a=SimpleNamespace(dry_run_only=False), run_tool=record)
    box = Toolbox(session, agent.harness_tools(), native=True)
    for key, mode, extra in [
        ("fixed_spot", "fixed", {"center": [0.4, 0.7]}),
        ("follow_spot", "follow", {"floor": 0.78}),
        ("local_light", "local", {"mask": {"box": [0.1, 0.1, 0.25, 0.3]}}),
        ("scene_light", "scene", {}),
        ("light_fade", "fade", {"donor": "lit", "time": [0.5, 1.4]}),
    ]:
        card = box.call("edit_recipe", {"query": key})
        assert "prepared" in card["guidance"]["edit/appearance/relight"]
        values = dict(source="shot", **extra)
        if mode != "fade":
            values["prompt"] = "A dancer crosses the stage in warm light."
        plan = box.call("tool_call", {"recipe": key, "args": values})
        assert calls[-1] == ("relight", dict(values, mode=mode, dry_run=True))
        box.call("tool_call", plan["prepared"])
        assert calls[-1] == ("relight", dict(values, mode=mode))
    assert len(calls) == 10


@pytest.mark.parametrize("dry_run", [True, False])
def test_imported_trajectory_rejected_before_render_or_tracking(dry_run):
    records = {
        "film": {"kind": "import"},
        "child": {"kind": "branch", "source": "film"},
        "parent": {"kind": "generate"},
        "mp4": {"kind": "import", "noise_from": "parent", "audio_from": "parent"},
        "again": {"kind": "clip", "source": "mp4"},
        "cycle": {"kind": "branch", "source": "cycle"},
        "broken": {"kind": "branch", "source": "unknown"},
    }

    def record(name):
        return {"job": {"id": name, **records[name]}} if name in records else None

    with patch.object(client, "record", side_effect=record), patch.object(client, "submit") as submit:
        for job in ("film", "child", "mp4", "again", "cycle", "broken"):
            with pytest.raises(ToolError, match="generated take"):
                call("relight", {"source": job, "mode": "follow", "prompt": "A pool of light."}, dry_run=dry_run)
        submit.assert_not_called()


def test_generated_pose_branch_can_be_relighted():
    records = {
        "base": {"job": {"kind": "generate", "id": "base", "seed": 22}, "canvas": [96, 64, 22]},
        "posed": {"job": {"kind": "branch", "id": "posed", "source": "base", "pose_guide": {}, "start": 4}},
    }
    with patch.object(client, "record", side_effect=records.get):
        plan = call("relight", {"source": "posed", "mode": "scene", "prompt": "Sunset."}, dry_run=True)
        assert plan["submit"]["source"] == "posed"
        assert plan["submit"]["flowedit"]["seed"] == 22
        assert plan["submit"]["start"] == 1  # FlowEdit reads the final video.
        local = call(
            "relight",
            {"source": "posed", "mode": "local", "prompt": "Bright light.", "mask": {"box": [0.2, 0.2, 0.6, 0.6]}},
            dry_run=True,
        )
        assert local["submit"]["start"] == 4  # Earlier states still show the old viewpoint.
        assert local["relight"]["vdn_nfe"] == 4


def test_file_and_imported_sessions_cannot_discover_or_bind_native_tools(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from freedirector import agent
    from freedirector.video_agent import Toolbox, recipes

    session = SimpleNamespace(dir=tmp_path, a=SimpleNamespace(dry_run_only=False), run_tool=Mock())
    box = Toolbox(session, agent.harness_tools(), native=False)
    for name in jobs.NATIVE_TRAJECTORY_TOOLS:
        for origin in ("file", "imported"):
            assert recipes.browse(name, origin=origin, raw=True) == {}
        assert name not in box.names
        with pytest.raises(ToolError, match="unavailable"):
            box.call("tool_call", {"name": name, "args": {"source": "film"}})
    with pytest.raises(ToolError, match="disabled"):
        box.call("tool_call", {"recipe": "scene_light", "args": {"source": "film"}})
    session.run_tool.assert_not_called()
