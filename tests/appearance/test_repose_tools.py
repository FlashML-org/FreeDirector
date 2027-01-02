"""Exercise the native pose controls without a depth model or GPU worker."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from freedirector import agent
from freedirector.codecs import viz
from freedirector.harness import TOOLS, ToolError, call, client, jobs, tools
from freedirector.harness.composition import layertools
from freedirector.harness.rendering import raw
from freedirector.video_agent.recipes import Planner, bind


@pytest.fixture
def shot(tmp_path, monkeypatch):
    pixels = np.zeros((5, 64, 96, 3), np.uint8)
    pixels[:, 16:48, 32:64] = [220, 40, 10]
    depth = np.ones((64, 96), np.float32)
    depth[16:48, 32:64] = 2
    path = tmp_path / "depth.npy"
    np.save(path, depth)
    video = str(tmp_path / "shot.mp4")
    viz.write_video(video, pixels)
    record = {"job": {"kind": "generate", "prompt": "A box on the floor."}, "canvas": [96, 64, 5]}
    monkeypatch.setattr(client, "OUT", str(tmp_path / "out"))
    monkeypatch.setattr(client, "video", lambda _: video)
    monkeypatch.setattr(client, "record", lambda job: record if job == "shot" else None)
    monkeypatch.setattr(layertools, "_frames", lambda _: (pixels, "key"))
    monkeypatch.setattr(tools, "_missing_server", lambda *_: None)
    return {"source": "shot", "depth": str(path)}


def test_discovery_on_generated_takes_only(tmp_path):
    generated, imported = Planner(TOOLS, native=True), Planner(TOOLS, native=False)
    assert generated.lookup("repose")["methods"] == {"object_pose": "rotate_subject"}
    assert not imported.lookup("repose").get("methods")
    for query in ("转动物体", "turn product"):
        assert "object_pose" in generated.lookup(query)["recipes"]
    assert "object_pose" not in imported.cards
    method = generated.cards["object_pose"]
    mask = {"detector": {"query": "suitcase", "track": True}}
    args = bind.expand(method, {"source": "shot", "pitch": 5, "mask": mask}, tmp_path)
    assert args["mode"] == "preview"
    assert not raw.rendering(method.tool, args)
    assert not jobs.queues_job(method.tool, args)
    with patch.object(layertools, "_frames", side_effect=AssertionError("dry run decoded video")):
        assert call(method.tool, args, dry_run=True)["pose"]["vdn_nfe"] == 0
        args["mode"] = "branch"
        assert raw.rendering(method.tool, args) and jobs.queues_job(method.tool, args)
        plan = call(method.tool, args, dry_run=True)["pose"]
        assert plan["vdn_nfe"] == plan["start"] == 4 and plan["keep_audio"]


@pytest.mark.parametrize(
    "extras",
    [
        {"mask": {}},
        {"mask": {"box": [0, 0.4, 0.3, 0.2]}},
        {"mask": {"file": "m.npy", "box": [0, 0, 1, 1]}},
        {"mask": {"detector": {"query": "object", "track": False}}},
        {"mode": "layer"},
        {"yaw": 90},
        {"depth": "depth.jpg"},
        {"prompt": "do not silently render"},
        {"wait": False},
    ],
)
def test_bad_pose_is_rejected_before_loading_a_model(extras):
    with pytest.raises(ToolError):
        call("rotate_subject", {"source": "shot", "yaw": 3, "mask": {"file": "track.npy"}, **extras}, dry_run=True)


def test_pose_rejects_an_import_before_projection():
    records = {"film": {"job": {"kind": "import"}}, "derived": {"job": {"kind": "generate", "source": "film"}}}
    with patch.object(client, "record", side_effect=records.get), patch.object(layertools, "_frames") as decode:
        for name in records:
            with pytest.raises(ToolError, match="original generated"):
                call("rotate_subject", {"source": name, "pitch": 4, "mask": {"file": "track.npy"}})
        decode.assert_not_called()


def test_latent_branch_reuses_identical_guides(shot):
    args = dict(shot, yaw=12, mode="branch", mask={"detector": {"query": "box"}}, wait=False)
    mask = np.zeros((5, 64, 96), bool)
    mask[:, 16:48, 32:64] = True
    with (
        patch.object(layertools, "_pixels", return_value=mask),
        patch.object(client, "submit", return_value="sent") as submit,
    ):
        one = call("rotate_subject", args)
        two = call("rotate_subject", args)
    job, _ = submit.call_args.args
    assert one["job"] == two["job"] == job["id"]
    assert job["kind"] == "branch" and job["start"] == 4 and job["keep_audio"]
    assert "mask" not in job and job["prompt"] == "A box on the floor."
    assert one["pose"]["vdn_nfe"] == 4
    assert not jobs.made_files("rotate_subject", one)
    with np.load(job["pose_guide"]["file"], allow_pickle=False) as f:
        assert f["frames"].shape == (5, 64, 96, 3)
        assert f["editable"].any()


def test_session_flags_apply_only_to_the_corresponding_output(tmp_path):
    session = object.__new__(agent.Session)
    session.a = SimpleNamespace(finish_edit=False)
    fixed = tmp_path / "fixed.txt"
    fixed.write_text("A new view")
    session.prompts = {"prompt": str(fixed)}
    args = {"pitch": 4, "mask": {"file": "track.npy"}}
    assert session.harness_refusal("rotate_subject", args, dry=False) is None
    assert "prompt" not in args
    args["mode"] = "branch"
    assert session.harness_refusal("rotate_subject", args, dry=True) is None
    assert args["prompt"] == fixed.read_text()


def test_recipe_offers_a_single_explicit_continuation(tmp_path, shot):
    """Real geometric preview. No model speaks or renders, the agent alone can choose to act."""
    from freedirector.video_agent import Toolbox

    sent = []

    def execute(name, args):
        sent.append((name, args))
        if args.get("mode") == "preview":
            return call(name, args)
        return {"status": "queued", "job": "next"}

    session = SimpleNamespace(dir=tmp_path, a=SimpleNamespace(dry_run_only=False, finish_edit=False), run_tool=execute)
    box = Toolbox(session, agent.harness_tools(), native=True)
    recipe = "object_pose"
    args = dict(shot, pitch=1, mask={"box": [0.3, 0.2, 0.7, 0.8]})
    card = box.call("edit_recipe", {"query": recipe})
    assert "run_call" in card["guidance"]["edit/repose"]
    first = box.call("tool_call", {"recipe": recipe, "args": args, "dry_run": False})
    assert len(sent) == 1
    assert first["run_call"] == {"recipe": recipe, "args": dict(args, mode="branch"), "dry_run": False}
    done = box.call("tool_call", first["run_call"])
    assert "run_call" not in done
    assert len(sent) == 2 and sent[1][1] == dict(args, mode="branch")
