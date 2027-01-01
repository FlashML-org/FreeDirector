# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The layer tools and chains in the harness (freedirector/harness/composition/layertools.py, chains.py): registered and checked like
the other tools and, with OpenCV, run on synthetic takes with a stand-in detector and tracker (no model needed).

    python -m unittest tests.composition.test_layertools
"""
import dataclasses
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from PIL import Image

from freedirector.codecs import viz
from freedirector.harness import TOOLS, ToolError, call
from freedirector.harness.composition import chains
from freedirector.harness import client
from freedirector.harness.composition import layertools
from freedirector.harness import replay, tools, trace
from freedirector.harness.verification import verify

CV2 = importlib.util.find_spec("cv2") is not None
H, W, N = 64, 128, 124                             # latent grid [37, 4, 8]: 16 px cells
LAYER_TOOLS = ["cast", "draft_tint", "layer_remove", "plate_complete", "composite", "layer_retouch", "restyle_by_draft",
               "restyle_by_repair", "remove_by_repair", "remove_by_layers"]


class Registered(unittest.TestCase):
    def test_the_layer_tools_act_and_list_before_status_and_wait(self):
        names = list(TOOLS)                                # other tests register theirs after these
        at = names.index("status")
        self.assertEqual(names[at - len(LAYER_TOOLS):at + 2], LAYER_TOOLS + ["status", "wait"])
        self.assertEqual({TOOLS[t].group for t in LAYER_TOOLS}, {"act"})

    def test_subjects_shots_and_plates_are_typed_and_a_chain_names_its_jobs_by_its_id(self):
        both = {"edited": "e", "original": "t"}
        with self.assertRaisesRegex(ToolError, r"\$\.subjects\[0\]: unknown parameter 'old'"):
            call("composite", {**both, "subjects": [{"old": ["robe"]}]})
        with self.assertRaisesRegex(ToolError, r"\$\.subjects\[0\]\.paste: 'poisson' is not one of"):
            call("composite", {**both, "subjects": [{"take": ["hat"], "paste": "poisson"}]})
        with self.assertRaisesRegex(ToolError, r"subjects\[1\]: give take, take_edit or both"):
            call("composite", {**both, "subjects": [{"take": ["robe"]}, {"leave": ["face"]}]}, dry_run=True)
        with self.assertRaisesRegex(ToolError, r"\$\.shots\[0\]: needs at least 2 items"):
            call("draft_tint", {"source": "t", "query": "hat", "rgb": [0, 0, 0], "shots": [[1.0]]})
        two = {"source": "t", "query": "person", "shots": [[0, 2.8], [4.4, 13.1]]}
        with self.assertRaisesRegex(ToolError, "plate: one per shot, 2"):
            call("layer_remove", {**two, "plate": ["p.png"]})
        for name in ("layer_remove", "remove_by_layers"):          # a dry run too
            with self.assertRaisesRegex(ToolError, "give shots or context, not both"):
                call(name, {**two, "context": {"path": "long.mp4", "frames": 200}}, dry_run=True)
        self.assertTrue(call("layer_remove", {**two, "plate": ["p.png", None]}, dry_run=True)["dry_run"])
        out = call("restyle_by_draft", {"source": "t", "query": "white robe", "rgb": [0.5, 0.03, 0.08], "prompt": "A red robe.",
                                        "phrase": "red robe", "seeds": [0, 3], "id": "rb"}, dry_run=True)
        self.assertEqual(out["jobs"], ["rb_draft", "rb_k4", "rb_k4_n3"])
        self.assertIn("<name>_t<k> for stretch k", out["stretches"])
        ninja = {"source": "t", "query": "man", "prompt": "A ninja.", "phrase": "a ninja", "id": "rn"}
        ways = {}, {"room": True}, {"start": 2}, {"start": 5}              # from noise one pass; from step 5 the first is the last
        self.assertEqual([call("restyle_by_repair", {**ninja, **knob}, dry_run=True)["jobs"] for knob in ways],
                         [["rn_p1"], ["rn_p1"], ["rn_p1", "rn_p2"], ["rn_p1"]])
        self.assertEqual([chains.renders_needed("restyle_by_repair", {**ninja, **knob}) for knob in ways], [1, 1, 2, 1])

    def test_both_restyle_chains_validate_the_bias_before_tracking_or_import(self):
        base = dict(source="t", query="coat", prompt="A coat of red wool.", phrase="red coat")
        with mock.patch.object(chains, "_step") as step:
            for name, kwargs in (("restyle_by_repair", {}), ("restyle_by_draft", dict(rgb=[1, .2, .1]))):
                for dry_run in (True, False):
                    with self.subTest(name=name, dry=dry_run), self.assertRaisesRegex(ToolError, "not in the prompt"):
                        call(name, dict(base, **kwargs), dry_run=dry_run)
            step.assert_not_called()

    def test_base_keep_needs_a_layer_and_queries_even_in_preview(self):
        args = dict(original="src", edited="next", take=["dog"], keep_source="base_video")
        for extra in (dict(keep=["hat"]), dict(base_video="prior.mp4"), dict(base_video="prior.mp4", keep=[])):
            with self.assertRaisesRegex(ToolError, "base_video and keep"):
                call("composite", dict(args, **extra), dry_run=True)
        with self.assertRaisesRegex(ToolError, "keep_source"):
            call("composite", dict(args, keep_source="edited"), dry_run=True)

    def test_colours_are_rgb_in_0_1_a_context_is_typed_and_a_hole_outgrows_the_paste_s_blend(self):
        with self.assertRaisesRegex(ToolError, r"\$\.rgb\[0\]: 200 is above the maximum 1"):
            call("draft_tint", {"source": "t", "query": "truck", "rgb": [200, 20, 20]})
        with self.assertRaisesRegex(ToolError, "unknown parameter 'colour'"):
            call("draft_tint", {"source": "t", "query": "truck", "colour": [200, 20, 20]})
        with self.assertRaisesRegex(ToolError, r"\$\.grow: 2 is below the minimum 6"):
            call("layer_remove", {"source": "t", "query": "person", "grow": 2})
        cut = {"path": "long.mp4", "frames": 200}
        with self.assertRaisesRegex(ToolError, r"\$\.context: unknown parameter 'fps'"):
            call("layer_remove", {"source": "t", "query": "person", "context": {**cut, "fps": 30}})
        with self.assertRaisesRegex(ToolError, r"\$\.context: missing 'frames'"):
            call("layer_remove", {"source": "t", "query": "person", "context": {"path": "long.mp4"}})
        out = call("layer_remove", {"source": "t", "query": "person", "context": cut}, dry_run=True)
        self.assertTrue(out["dry_run"] and out["out"].endswith(".mp4"))

    def test_the_harness_imports_no_opencv(self):
        code = "import sys, freedirector.harness; print('cv2' in sys.modules)"
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=300)
        self.assertEqual(out.stdout.strip(), "False")

    def test_a_draft_try_that_lost_its_subjects_motion_names_its_own_knob(self):

        lost = {"look": {"met": False, "look_met": True,
                         "motion": {"check": "motion", "met": False, "kept": 0.2, "adjust": verify.ADJUST}}}
        with mock.patch.object(tools, "_checks_of", return_value=lost) as checks_of, \
                mock.patch.object(tools, "_boxes"), mock.patch.object(tools, "_mask_cells"):
            check = chains._checked("t", "c.mp4", "rd_k4", "person", "a ninja", "region.npy", N)
        self.assertEqual(checks_of.call_args.args[3], client.video("rd_k4"))      # the motion read on the repair
        self.assertNotIn("entry", check["motion"]["adjust"])
        self.assertEqual((check["motion"]["adjust"], check["motion"]["kept"]), (chains.LATER_START, 0.2))

    def test_a_chains_look_check_asks_about_what_one_sees_when_given(self):
        """stage2/READING-look: the two chains' checks asked their pulled phrase, which may be an epithet ("legendary
        shadow ninja warrior" read no on clear ninjas); given `expect`, they ask about it (verify.question)."""
        with mock.patch.object(tools, "_checks_of", return_value={"look": {"met": True}}) as checks_of, \
                mock.patch.object(tools, "_boxes"), mock.patch.object(tools, "_mask_cells"):
            chains._checked("t", "c.mp4", "rr_p2", "person", "legendary shadow ninja warrior", "region.npy", N,
                                expect="a ninja in a black hood and mask")
        self.assertEqual(verify.question(checks_of.call_args.args[2]["look"]["entry"]),
                         "Does this frame show a ninja in a black hood and mask? Answer yes or no.")


class Stand_in:
    """Grounding DINO and the segmenter for flat synthetic frames: an object is the pixels of its levels in the red
    channel (a "dog" near 255, a "person" near 200, a "shadow" near 50, a "reflection" near 150; a "robe" white, with
    the skin it holds), its box their bounding box, its masks those pixels in each frame (the tracker follows the query
    the detector was last asked for; each run of it is counted in `tracked`)."""
    LEVELS = {"dog": [(230, 256)], "person": [(180, 220)], "hat": [(130, 150)], "helmet": [(40, 60)],
              "face": [(160, 175)], "robe": [(236, 256), (160, 175)], "trousers": [(160, 175)],
              "tracksuit": [(236, 256), (150, 175)], "shadow": [(40, 70)], "reflection": [(140, 160)]}

    def __init__(self):
        self.query, self.calls, self.tracked = None, 0, []

    def level(self, image, query):
        red = np.asarray(image)[..., 0]
        return np.any([(red >= lo) & (red < hi) for lo, hi in self.LEVELS.get(query, [(0, 0)])], 0)

    def boxes(self, image, query, threshold=0.35):
        self.query, self.calls = query, self.calls + 1
        a = self.level(image, query)
        if not a.any():
            return np.zeros((0, 4)), np.zeros(0)
        ys, xs = np.nonzero(a)
        return np.array([[xs.min() / W, ys.min() / H, (xs.max() + 1) / W, (ys.max() + 1) / H]]), np.ones(1)

    def masks(self, image, boxes):
        return np.stack([self.level(image, self.query)] * len(boxes))

    def video_masks(self, frames, start, boxes):
        self.tracked.append(len(frames))
        return np.stack([self.level(f, self.query) for f in frames])


class Wide_shot(Stand_in):

    DRIFT = 10

    def boxes(self, image, query, threshold=0.35):
        if query != "hands":
            return super().boxes(image, query, threshold)
        hand, person = super().boxes(image, "face", threshold)[0], super().boxes(image, "robe", threshold)[0]
        self.query = query
        return np.concatenate([hand, person]), np.ones(len(hand) + len(person))

    def video_masks(self, frames, start, boxes):
        if self.query != "hands":
            return super().video_masks(frames, start, boxes)
        self.tracked.append(len(frames))
        inside = np.zeros((H, W), bool)
        for x0, y0, x1, y1 in boxes:
            inside[round(y0 * H):round(y1 * H), round(x0 * W):round(x1 * W)] = True
        person = np.stack([self.level(f, "robe") for f in frames])
        out = person & inside
        out[:self.DRIFT] = person[:self.DRIFT]
        return out


class Two_walkers(Stand_in):
    """Two people of one level, one in each half of the frame: the detector boxes each on its own, and the tracker
    follows the one in the half of the box it is given."""

    def boxes(self, image, query, threshold=0.35):
        self.query, self.calls = query, self.calls + 1
        a, out = self.level(image, query), []
        for lo, hi in ((0, W // 2), (W // 2, W)):
            ys, xs = np.nonzero(a[:, lo:hi])
            if len(xs):
                out.append([(lo + xs.min()) / W, ys.min() / H, (lo + xs.max() + 1) / W, (ys.max() + 1) / H])
        return np.array(out).reshape(-1, 4), np.ones(len(out))

    @staticmethod
    def halves(boxes):
        half = np.zeros((H, W), bool)
        for x0, _, x1, _ in boxes:
            half[:, :W // 2] |= (x0 + x1) / 2 < 0.5
            half[:, W // 2:] |= (x0 + x1) / 2 >= 0.5
        return half

    def masks(self, image, boxes):
        return np.stack([self.level(image, self.query) & self.halves([b]) for b in boxes])

    def video_masks(self, frames, start, boxes):
        self.tracked.append(len(frames))
        return np.stack([self.level(f, self.query) & self.halves(boxes) for f in frames])


class Bleeding(Two_walkers):
    """Two_walkers whose tracker, started in the right half, runs onto the left half's look-alike as well."""

    def video_masks(self, frames, start, boxes):
        out = super().video_masks(frames, start, boxes)
        if all((x0 + x1) / 2 >= 0.5 for x0, _, x1, _ in boxes):
            out |= np.stack([self.level(f, self.query) for f in frames])
        return out


class Pieces(Stand_in):
    """The detector boxes each connected piece of a level on its own, the segmenter outlines that level inside each
    box it is given, and the tracker follows each box's piece forwards and backwards by its overlap with the frame
    before: each instance of a query is an object of its own."""

    def boxes(self, image, query, threshold=0.35):
        self.query, self.calls = query, self.calls + 1
        a = self.level(image, query)
        out = []
        for piece in self.pieces(a):
            ys, xs = np.nonzero(piece)
            out.append([xs.min() / W, ys.min() / H, (xs.max() + 1) / W, (ys.max() + 1) / H])
        return np.array(out).reshape(-1, 4), np.ones(len(out))

    @staticmethod
    def pieces(a):
        import cv2
        k, labels = cv2.connectedComponents(a.astype(np.uint8))
        return [labels == j for j in range(1, k)]

    @staticmethod
    def inside(a, box):
        x0, y0, x1, y1 = int(round(box[0] * W)), int(round(box[1] * H)), int(round(box[2] * W)), int(round(box[3] * H))
        out = np.zeros(a.shape, bool)
        out[y0:y1, x0:x1] = a[y0:y1, x0:x1]
        return out

    def masks(self, image, boxes):
        return np.stack([self.inside(self.level(image, self.query), b) for b in boxes])

    def video_masks(self, frames, start, boxes):
        self.tracked.append(len(frames))
        out = np.zeros(frames.shape[:3], bool)
        for b in boxes:
            out[start] |= self.inside(self.level(frames[start], self.query), b)
            for order in (range(start + 1, len(frames)), range(start - 1, -1, -1)):
                prev = out[start] & self.inside(self.level(frames[start], self.query), b)
                for i in order:
                    now = np.zeros(prev.shape, bool)
                    for piece in self.pieces(self.level(frames[i], self.query)):
                        if (piece & prev).any():
                            now |= piece
                    out[i] |= now
                    prev = now
        return out


def flat():
    return np.full((N, H, W, 3), 100, np.uint8)


def latent_frames_with_cells(spec):
    return torch.load(spec["latent_file"]).flatten(1).any(1).nonzero().flatten().tolist()


class Jobs:
    """Takes on disk, a stand-in detector and tracker, and a worker's import_video and repair."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.per = Stand_in()
        patches = [mock.patch.object(client, name, os.path.join(tmp.name, name.lower()))
                   for name in ("JOBS", "QUEUE", "OUT")]
        for patch in patches + [mock.patch.object(tools, "_perception", lambda: self.per)]:
            patch.start()
            self.addCleanup(patch.stop)

    def job(self, name, frames, kind="generate", **job):
        os.makedirs(client.job_dir(name))
        viz.write_video(client.video(name), frames, crf=0)
        with open(os.path.join(client.job_dir(name), "record.json"), "w") as f:
            json.dump({"job": {"id": name, "kind": kind, **job}, "canvas": [W, H, N]}, f)

    def worker(self, drawn=None):
        """import_video and repair answered as a worker would, under their own schemas: each writes its job (an
        import's video its clip; a repair's its source's, or `drawn`) and a job asked for again is cached. The calls
        are kept in self.asked."""
        self.asked = []

        def answer(tool, kind, video, args):
            self.asked.append((tool, args))
            if os.path.exists(client.job_dir(args["id"])):
                return {"job": args["id"], "status": "cached", "dir": client.job_dir(args["id"])}
            self.job(args["id"], video, kind=kind,
                     **{k: v for k, v in args.items() if k in ("path", "source", "mask", "noise_from", "audio_from")})
            return {"job": args["id"], "status": "done", "dir": client.job_dir(args["id"])}

        def import_video(dry_run=False, **args):
            return answer("import_video", "import", viz.read_video(args["path"]), args)

        def repair(dry_run=False, **args):
            return answer("repair", "repair", viz.read_video(client.video(args["source"])) if drawn is None else drawn,
                          args)

        fakes = {"import_video": import_video, "repair": repair}
        patch = mock.patch.dict(TOOLS, {k: dataclasses.replace(TOOLS[k], fn=fn) for k, fn in fakes.items()})
        patch.start()
        self.addCleanup(patch.stop)


@unittest.skipUnless(CV2, "the layer tools need OpenCV: pip install freedirector[layers]")
class Takes(Jobs, unittest.TestCase):
    def test_point_tracks_belong_to_the_shot_of_the_rounded_frame_only(self):
        from freedirector.vision import regions

        frames = flat()
        shots = [[0, 1], [1, 2]]
        point = [[.2, .3, .999]]
        expected = np.ones((24, H, W), bool)
        old_key = tools._digest(["source", "hat", False, None, N, shots, point])
        path = tools._writable(os.path.join(layertools._dir(), f"px_hat_{old_key}.npz"))
        regions.save_pixels(path, np.ones((N, H, W), bool))
        with mock.patch.object(regions, "track_masks", return_value=expected) as track:
            for t in (.999, 1.0):
                masks = layertools._pixels("source", frames, "hat", shots=shots, at=[[.2, .3, t]])
                self.assertFalse(masks[:24].any() or masks[48:].any())
                self.assertTrue(masks[24:48].all())
                self.assertEqual(track.call_args.kwargs["at"], 0)
                self.assertEqual(len(track.call_args.args[1]), 24)
            self.assertEqual(track.call_count, 2)
            for windows in ([[0, 1]], [[0, 2], [.75, 1.5]], [[0, .5], [2, 3]]):
                with self.assertRaisesRegex(ToolError, "inside exactly one"):
                    layertools._pixels("source", frames, "hat", shots=windows, at=point)
            self.assertEqual(track.call_count, 2)

    def test_draft_tint_paints_the_subject_keeps_what_is_in_front_and_pools_the_frames_each_latent_frame_decodes(self):
        frames = flat()
        frames[30:34, 0:32, 64:96] = 255               # the dog, in video frames 30-33: latent frame 9 decodes them
        frames[:, 16:48, 88:104] = 200                 # a person in front of it
        self.job("t", frames)
        res = call("draft_tint", {"source": "t", "query": "dog", "rgb": [0.9, 0.1, 0.1], "protect": ["person"]})
        draft = viz.read_video(res["draft"]).astype(int)
        self.assertEqual((res["frames"], len(draft)), (N, N))
        self.assertTrue(draft[31, 8, 72, 0] > 180 and draft[31, 8, 72, 1] < 60)      # red with the dog's shading
        for at in ((31, 28, 98), (31, 40, 96), (31, 50, 20), (0, 8, 72)):           # the person, the wall, other frames
            self.assertLess(np.abs(draft[at] - frames[at]).max(), 6, at)
        self.assertEqual(latent_frames_with_cells(res["region"]), [9])
        self.assertEqual(latent_frames_with_cells(res["guard"]), list(range(37)))

    def test_composite_measured_pixels_union_both_sides_and_clip_growth_behind_guards(self):
        from freedirector.vision.regions import save_pixels

        def track(name, pixels):
            path = tools._writable(os.path.join(client.OUT, "masks", name + ".npz"))
            save_pixels(path, pixels)
            return path

        self.job("src", flat())
        self.job("edit", flat() + 120)
        self.job("prior", flat() - 65)
        old, new, hand, text = np.zeros((4, N, H, W), bool)
        old[5:22, 10:52, 8:64] = True
        new[5:22, 10:52, 50:120] = True
        hand[5:22, :, 43:53] = True
        text[14:18, 33:45] = True
        tracks = dict(take=track("old", old), take_edit=track("new", new),
                      keep=[track("hand", hand), track("text", text)])
        args = dict(original="src", edited="edit", base_video=client.video("prior"), tracks=tracks)
        with mock.patch.object(tools, "_perception", side_effect=AssertionError):
            preview = call("composite", args, dry_run=True)
            with mock.patch.object(viz, "write_video") as write:
                result = call("composite", args)
                frames = write.call_args.args[1]
        self.assertEqual(result["video"], preview["out"])
        self.assertGreater(result["kept_share"], 0)
        self.assertEqual(result["keep_coverage"]["held_target_px"], int(((old | new) & (hand | text)).sum()))
        self.assertEqual(result["overlap"], .125)
        protected = ~(old | new) | hand | text
        self.assertTrue(np.array_equal(frames[protected], viz.read_video(args["base_video"])[protected]))
        self.assertGreater(frames[11, 24, 25, 0], 200)
        self.assertGreater(frames[11, 24, 95, 0], 200)
        for invalid in (dict(take=["coat"]), dict(shots=[[0, .5]]), dict(keep=["arm"]),
                        dict(tracks=dict(keep=tracks["keep"]))):
            with self.assertRaises(ToolError):
                call("composite", {**args, **invalid}, dry_run=True)
        for bad in (dict(take=track("empty", old & False)), dict(take=track("short", old[:-1])),
                    dict(take=tracks["take"], keep=[tracks["take"]])):
            with self.assertRaisesRegex(ToolError, "tracks.take|guard covers"):
                call("composite", dict(args, tracks=bad))

    def test_composite_continues_an_earlier_layer_on_the_original_grid(self):
        self.job("src", flat())
        previous = flat()
        previous[:10, :, :32] = [245, 20, 25]
        previous[30:60, 20:45, 40:109] = [245, 20, 25]
        self.job("earlier", previous)
        edit = flat()
        edit[:, :] = [15, 230, 50]
        self.job("later", edit)
        active = np.zeros((N, H, W), bool)
        active[30:60, 15:50, 40:109] = True
        keep = np.zeros_like(active)
        keep[:, :, 70:80] = True
        path = tools._writable(os.path.join(client.OUT, "measured.npz"))
        np.savez(path, hole=active, tint_source="src", tint_keep=keep)
        args = dict(original="src", edited=client.video("later"), masks=path, grow=0)
        base = client.video("earlier")
        layered = dict(args, base_video=base)
        with mock.patch.object(tools, "_perception", side_effect=AssertionError):
            preview = call("composite", layered, dry_run=True)
            self.assertNotEqual(preview["out"], call("composite", args, dry_run=True)["out"])
            result = call("composite", layered)
        self.assertEqual(result["base_video"], base)
        self.assertEqual(result["video"], preview["out"])
        frames = viz.read_video(result["video"])
        self.assertGreater(frames[4, 32, 12, 0], 220)
        self.assertGreater(frames[33, 32, 75, 0], 220)
        self.assertGreater(frames[33, 32, 90, 1], 200)
        self.assertLess(frames[80, 32, 90, 1], 120)
        with self.assertRaisesRegex(ToolError, "base_video"):
            call("composite", dict(args, original=base))
        with self.assertRaisesRegex(ToolError, "output distinct"):
            call("composite", dict(layered, out=base))
        self.job("short", flat()[:-1])
        for key in ("base_video", "edited"):
            with self.assertRaisesRegex(ToolError, key + " must match"):
                call("composite", dict(layered, **{key: client.video("short")}))

    def test_stacked_mask_growth_and_feather_do_not_erase_adjacent_work(self):
        self.job("src", flat())
        previous = flat()
        previous[:, :, :66] = [230, 25, 25]
        self.job("previous", previous)
        base = viz.read_video(client.video("previous"))
        draft = flat()
        draft[10:40, 20:50, 64:95] = [10, 235, 55]
        self.job("new", draft)
        selected = np.zeros((N, H, W), bool)
        selected[10:40, 20:50, 64:95] = True
        path = tools._writable(os.path.join(client.OUT, "change.npz"))
        args = dict(original="src", edited=client.video("new"), masks=path, base_video=client.video("previous"))
        for grow, fields in [(0, dict(hole=selected)), (4, dict(hole=selected)),
                             (2, dict(tint_source="src", tint_bits=np.packbits(selected, axis=-1),
                                      tint_shape=selected.shape))]:
            with self.subTest(grow=grow), mock.patch.object(viz, "write_video") as write:
                np.savez(path, **fields)
                info = call("composite", dict(args, grow=grow))
                frames = write.call_args.args[1]
                np.testing.assert_array_equal(frames[~selected], base[~selected])
                self.assertEqual(info["edit_share"], round(float(selected.mean()), 4))
                self.assertGreater(frames[25, 35, 65, 1], 160)

    def test_stacked_foreground_despill_stays_inside_the_saved_selection(self):
        original = np.full((N, H, W, 3), 220, np.uint8)
        foreground = np.zeros((N, H, W), bool)
        foreground[:, 10:50, 50:70] = True
        original[foreground] = 40
        original[:, 10:50, [50, 69]] = 130
        edit = original.copy()
        edit[~foreground] = (200, 20, 20)
        selected = np.zeros_like(foreground)
        selected[:, :, :60] = True
        path = tools._writable(os.path.join(client.OUT, "partial.npz"))
        args = dict(original="src", edited="/new.mp4", masks=path, base_video="/base.mp4", keep=["post"])
        for guard in (False, True):
            keep = foreground if guard else np.zeros_like(foreground)
            np.savez(path, hole=selected, tint_keep=keep)
            with mock.patch.object(layertools, "_frames", return_value=(original, "src")), \
                    mock.patch.object(tools, "_existing_video", side_effect=lambda path, *a: path), \
                    mock.patch.object(layertools, "_layer_grid", side_effect=[edit, original]), \
                    mock.patch.object(layertools, "_held", return_value=foreground), \
                    mock.patch.object(viz, "write_video") as write:
                call("composite", args)
                out = write.call_args.args[1]
            np.testing.assert_array_equal(out[~selected | keep], original[~selected | keep])
            np.testing.assert_array_equal(out[:, 15:45, 53:67], original[:, 15:45, 53:67])
            if not guard:
                self.assertLess(out[0, 30, 50, 1], 100)

    def test_keep_on_the_accepted_grid_uses_its_own_cache_and_interval_without_retiming_the_paint(self):
        self.job("src", flat())
        self.job("new", np.full_like(flat(), 25))
        prior = flat()
        prior[:, 20:52, 32:80] = 165          # only the accepted layer has this foreground
        self.job("prior", prior)
        base = client.video("prior")
        selected = np.zeros((N, H, W), bool)
        selected[:, 20:52, 32:96] = True
        masks = tools._writable(os.path.join(client.OUT, "paint.npz"))
        np.savez(masks, tint_bits=np.packbits(selected, axis=-1), tint_source="src", tint_shape=selected.shape)
        args = dict(original="src", edited="new", masks=masks, base_video=base, keep=["face"], shots=[[1, 2]])
        strict = dict(args, keep_source="base_video")
        preview = call("composite", strict, dry_run=True)
        self.assertEqual(self.per.calls, 0)
        raw = call("composite", args)
        self.assertEqual(raw["video"], call("composite", dict(args, keep_source="original"), dry_run=True)["out"])
        self.assertEqual(raw["keep_source"], "original")
        self.assertEqual(raw["keep_coverage"]["frames_seen"], 0)
        self.assertLess(viz.read_video(raw["video"])[28, 32, 48, 0], 40)
        self.assertNotEqual(preview["out"], raw["video"])
        with mock.patch.object(viz, "write_video", wraps=viz.write_video) as writer:
            kept = call("composite", strict)
        self.assertEqual(preview["out"], kept["video"])
        self.assertEqual(kept["keep_source"], "base_video")
        self.assertEqual(kept["keep_coverage"], dict(frames_seen=24, first=24, last=47, target_px=N*32*64,
                                                      held_target_px=24*32*48, peak_frame=24, peak_share=.75))
        self.assertEqual(kept["base_overlap"]["changed_again_px"], (N-24)*32*48)
        before_encode = writer.call_args.args[1]
        guard = ~selected
        guard[24:48, 20:52, 32:80] = True
        np.testing.assert_array_equal(before_encode[guard], viz.read_video(base)[guard])
        result = viz.read_video(kept["video"])
        self.assertGreater(result[28, 32, 48, 0], 150)
        self.assertLess(result[28, 32, 88, 0], 40)
        self.assertLess(result[50, 32, 48, 0], 40)
        calls = self.per.calls
        call("composite", strict)
        self.assertEqual(self.per.calls, calls)
        later = os.path.getmtime(base) + 5
        viz.write_video(base, flat(), crf=0)
        os.utime(base, (later, later))
        self.assertEqual(call("composite", strict)["keep_coverage"]["frames_seen"], 0)
        self.assertGreater(self.per.calls, calls)
        viz.write_video(base, prior, fps=25)
        with mock.patch.object(tools, "_perception", side_effect=AssertionError), \
                self.assertRaisesRegex(ToolError, "base_video must match"):
            call("composite", dict(strict, take=["hat"]))

    def test_base_guard_wins_over_large_overlap_fill_and_gradient_feather_but_take_and_leave_stay_on_source(self):
        import cv2

        source, prior, edit = flat(), flat(), flat()
        source[:, 12:52, 16:100] = 245          # robe
        source[:, 18:34, 24:36] = 165           # face inside the original robe
        prior[:, 16:48, 38:94] = 200            # foreground covers over half the old selection
        edit[:, 14:54, 84:120] = 50             # different size and position
        for name, frames in [("src", source), ("prior", prior), ("new", edit), ("fill", np.full_like(edit, 220))]:
            self.job(name, frames)
        subject = dict(take=["robe"], leave=["face"], take_edit=["helmet"], fill="fill", paste="gradient")
        args = dict(original="src", edited="new", base_video="prior", keep=["person"], keep_source="base_video",
                    subjects=[subject], shots=[[1, 2]], grow=1)
        with mock.patch.object(cv2, "seamlessClone", side_effect=cv2.error), \
                mock.patch.object(viz, "write_video", wraps=viz.write_video) as writer:
            result = call("composite", args)
        self.assertLess(result["overlap"], .2)
        self.assertEqual(result["overlap_min_frame"], 24)
        base = viz.read_video(client.video("prior"))
        guard = prior[..., 0] == 200
        np.testing.assert_array_equal(writer.call_args.args[1][guard], base[guard])
        output = viz.read_video(result["video"])
        for x, level in ((29, 100), (65, 200), (108, 50)):
            self.assertAlmostEqual(int(output[26, 26, x, 0]), level, delta=6)
        self.assertGreater(output[26, 42, 25, 0], 200)
        # The fill changes part of the old robe already replaced by the previous layer.
        self.assertGreater(result["base_overlap"]["changed_again_px"], 0)
        self.assertEqual(result["base_overlap"]["peak_frame"], 24)

    def test_removal_offers_explicit_stack_review_and_delivery_on_the_same_job(self):
        from pathlib import Path
        from types import SimpleNamespace
        from freedirector import agent
        from freedirector.video_agent import Toolbox

        self.job("src", flat())
        self.job("clean", np.full_like(flat(), 40))
        prior = flat()
        prior[5:20, 8:40, 32:64] = 165
        self.job("prior", prior)
        folder = Path(client.OUT)
        (folder / "spans").mkdir(parents=True)
        (folder / "spans/src.json").write_text(json.dumps(dict(first=3, end=48)))
        masks = str(folder / "removal.npz")
        np.savez(masks, hole=prior[..., 0] == 165)
        draft = dict(draft=client.video("clean"), masks=masks,
                     foreground=dict(overlap_with_hole_px=12, crossing=dict(indices=[10])))

        def run(name, args):
            if name == "layer_remove" and not args.get("dry_run"):
                return draft
            return call(name, args, dry_run=args.pop("dry_run", False))

        session = SimpleNamespace(dir=folder, run_tool=mock.Mock(side_effect=run),
                                  a=SimpleNamespace(finish_edit=True, dry_run_only=False))
        box = Toolbox(session, agent.harness_tools())
        proposal = box.invoke("layer_remove", dict(source="src", query="cart", protect=["post"]))
        self.assertEqual(session.run_tool.call_count, 1)
        self.assertEqual(proposal["inspect_call"]["args"]["indices"], [10])
        self.assertTrue(proposal["exact_call"]["dry_run"])
        self.assertEqual(box.handles.read(proposal["exact_call"]["reuse"])["value"]["protect_mode"], "exact")
        stack = dict(proposal["composite_call"], args=dict(base_video="prior", keep=["face"]))
        raw = box.call("tool_call", stack)
        self.assertEqual(session.run_tool.call_count, 2)
        self.assertEqual(raw["inspect_call"]["args"]["ref"], "prior")
        self.assertEqual(raw["keep_source"], "original")
        preview = box.call("tool_call", raw["base_keep_call"])
        self.assertTrue(preview["dry_run"])
        result = box.call("tool_call", preview["prepared"])
        self.assertEqual(session.run_tool.call_count, 4)
        self.assertEqual(result["keep_coverage"]["peak_share"], 1)
        self.assertEqual(result["edit_share"], 0)
        self.assertEqual(result["inspect_call"]["args"]["indices"], [5])
        self.assertIn("stack_tip", result)
        self.assertNotIn("base_keep_call", result)
        export = box.call("tool_call", dict(result["export_call"], dry_run=True))
        self.assertEqual((export["edited"], export["start"], export["frames"], export["layer_video"]),
                         ("src", 3, 45, result["video"]))

    def test_tint_composites_the_measured_paint_without_a_second_track(self):
        frames = flat()
        frames[:, 0:32, 64:96] = [30, 200, 30]
        self.job("t", frames)
        self.job("other", frames)
        args = dict(source="t", query="tile", rgb=[1, 0, 1], source_rgb=[0, 1, 0])
        mask = np.zeros(frames.shape[:-1], bool)
        mask[10:20, :40, 50:100] = True
        keep = np.zeros_like(mask)
        keep[:, :, 86:] = True
        with mock.patch.object(layertools, "_pixels", return_value=mask), \
                mock.patch.object(layertools, "_held", return_value=keep):
            res = call("draft_tint", args)
            with self.assertRaisesRegex(ToolError, "No clear"):
                call("draft_tint", dict(args, source_rgb=[0, 0, 1]))
        with np.load(res["masks"]) as data:
            self.assertEqual(data["tint_bits"].nbytes, mask.nbytes//8)
            self.assertEqual(data["keep_bits"].nbytes, keep.nbytes//8)
        swatch = res["source_hues"][0]
        np.testing.assert_allclose(swatch["rgb"], np.array([30, 200, 30])/255, atol=.04)
        self.assertIn(swatch["frame"], range(10, 20))
        self.assertLess(swatch["xy"][0]*frames.shape[2], 86)
        painted, saved = layertools._composite_masks(res["masks"], "t", keep.shape)
        np.testing.assert_array_equal(saved, keep)
        self.assertFalse(painted[keep].any())
        self.assertEqual(painted.any((1, 2)).sum(), 10)
        self.assertEqual(res["frames_with_tint"], round(10 / N, 3))
        with mock.patch.object(layertools, "_pixels", side_effect=AssertionError), \
                mock.patch.object(layertools, "_whole", side_effect=AssertionError):
            params = dict(edited=res["draft"], masks=res["masks"], grow=2)
            out = call("composite", dict(params, original="t"))
            with self.assertRaisesRegex(ToolError, "source job"):
                call("composite", dict(params, original="other"))
        movie = viz.read_video(out["video"]).astype(int)
        self.assertGreater(movie[12, 10, 74, 0], 160)
        self.assertLess(movie[12, 10, 74, 1], 50)
        for idx in [(12, 10, 92), (0, 10, 76), (20, 10, 76)]:
            self.assertLess(np.abs(movie[idx] - frames[idx]).max(), 12)

    def test_saved_tint_reads_legacy_arrays_and_rejects_invalid_packed_dimensions(self):
        path = tools._writable(os.path.join(client.OUT, "paint.npz"))
        shape = (4, 12, 19)
        bits = np.random.default_rng(1).random(shape) > .5
        np.savez(path, hole=bits, tint_keep=~bits, tint_source="t")
        got, kept = layertools._composite_masks(path, "t", shape)
        np.testing.assert_array_equal(got, bits)
        np.testing.assert_array_equal(kept, ~bits)
        np.savez(path, tint_bits=np.packbits(bits, axis=-1), tint_shape=shape, tint_source="t")
        got, kept = layertools._composite_masks(path, "t", (3, 12, 19))
        np.testing.assert_array_equal(got, bits[:3])
        self.assertIsNone(kept)
        with self.assertRaisesRegex(ToolError, "grid"):
            layertools._composite_masks(path, "t", (4, 12, 20))
        np.savez(path, tint_bits=bits, tint_shape=shape, tint_source="t")
        with self.assertRaisesRegex(ToolError, "packed"):
            layertools._composite_masks(path, "t", shape)

    def test_source_hue_tints_its_reflection_but_preserves_a_protected_edge(self):
        frames = flat()
        frames[:, 4:21, 44:76] = [30, 190, 40]
        frames[:, 36:56, 44:76] = [30, 160, 40]
        self.job("t", frames)
        subject = np.zeros(frames.shape[:3], bool)
        subject[:, 4:21, 44:76] = True
        mirror, keep = np.zeros_like(subject), np.zeros_like(subject)
        mirror[:, 36:56, 44:76] = True
        keep[:, :, 68:] = True
        path = tools._writable(os.path.join(client.OUT, "reflection.npz"))
        np.savez(path, cast=mirror, kind="reflection")
        with mock.patch.object(layertools, "_pixels", return_value=subject), \
                mock.patch.object(layertools, "_held", return_value=keep):
            res = call("draft_tint", dict(source="t", query="tile", source_rgb=[0, 1, 0],
                                          rgb=[1, 0, 0], cast=path))
        painted, saved = layertools._composite_masks(res["masks"], "t", keep.shape)
        self.assertTrue(painted[:, 44, 55].all())
        self.assertFalse(painted[keep].any())
        np.testing.assert_array_equal(saved, keep)
        movie = viz.read_video(res["draft"])
        self.assertGreater(movie[0, 44, 55, 0], movie[0, 44, 55, 1])
        with mock.patch.object(layertools, "_pixels", return_value=subject), \
                mock.patch.object(layertools, "_held", return_value=keep):
            brighter = call("draft_tint", dict(source="t", query="tile", source_rgb=[0, .3, 0],
                                                rgb=[1, 0, 0], cast=path, match_value=True))
        highlight = viz.read_video(brighter["draft"])
        # The surface and the reflection both sit above the sampled green. Both gain white.
        for y in (12, 44):
            self.assertGreater(int(highlight[0, y, 55, 2]) - int(movie[0, y, 55, 2]), 40)
        self.assertLess(highlight[0, 44, 71, 0], 65)

    def test_old_hue_is_validated_and_part_of_the_tint_key(self):
        args = dict(source="t", query="cloth", rgb=[.4, .6, .4])
        def preview(**extra):
            return call("draft_tint", dict(args, **extra), dry_run=True)["out"]
        self.assertEqual(len({preview(), preview(source_rgb=[.4, 0, 0]), preview(source_rgb=[1, 1, 0])}), 3)
        self.assertNotEqual(preview(source_rgb=[1, 0, 0]), preview(source_rgb=[1, 0, 0], extend_px=8))
        with self.assertRaisesRegex(ToolError, "source_rgb"):
            preview(extend_px=8)
        for old in ([1, 1, 1], [1, 2, 0], [1, 0]):
            with self.assertRaises(ToolError):
                preview(source_rgb=old)
        with self.assertRaisesRegex(ToolError, "Omit"):
            preview(source_rgb=[.5, 0, .5], select="bright")

    def test_the_guard_holds_every_cell_a_protected_object_touches_and_one_more_round_them_by_default(self):
        frames = flat()
        frames[:, 0:32, 64:96] = 255                   # the dog
        frames[:, 20:44, 88:100] = 200                 # a person in front: 3/8 of two cells, 3/16 of the next two
        self.job("t", frames)
        args = {"source": "t", "query": "dog", "rgb": [0.9, 0.1, 0.1], "protect": ["person"]}
        cells = lambda res: sorted(map(tuple, torch.load(res["guard"]["latent_file"])[0].nonzero().tolist()))
        tight, touch = (call("draft_tint", {**args, "guard": g}) for g in ("tight", "touch"))
        wide = call("draft_tint", args)
        self.assertEqual(cells(tight), [(1, 5), (2, 5)])            # read after the others: each guard its own file
        self.assertEqual(cells(touch), [(1, 5), (1, 6), (2, 5), (2, 6)])
        self.assertEqual(cells(wide), [(r, c) for r in range(4) for c in range(4, 8)])

    def test_an_import_is_read_from_its_own_file_not_from_its_reconstruction(self):
        frames = flat()
        frames[:, 0:32, 64:96] = 255
        os.makedirs(client.OUT)
        path = os.path.join(client.OUT, "clip.mp4")
        viz.write_video(path, frames, crf=0)
        self.job("t", flat(), kind="import", path=path, start_s=0.0)   # the take lost the dog; no span by default
        res = call("draft_tint", {"source": "t", "query": "dog", "rgb": [0.9, 0.1, 0.1]})
        self.assertEqual(latent_frames_with_cells(res["region"]), list(range(37)))

    def test_an_import_whose_clip_is_not_where_its_record_says_is_read_from_its_own_copy(self):

        frames = flat()
        frames[:, 0:32, 64:96] = 255
        self.job("t", frames, kind="import", path=os.path.join(client.OUT, "moved", "clip.mp4"), start_s=0.0)
        res = call("draft_tint", {"source": "t", "query": "dog", "rgb": [0.9, 0.1, 0.1]})
        self.assertEqual(latent_frames_with_cells(res["region"]), list(range(37)))

    def test_two_crops_share_an_unclipped_track_in_either_order(self):
        frames = flat()
        frames[:, 0:32, 32:96] = 255
        for i, boxes in enumerate((([0, 0, .5, 1], [.5, 0, 1, 1]), (None, [.5, 0, 1, 1]))):
            key = ["clip", i]
            first = layertools._pixels(key, frames, "dog", box=boxes[0])
            calls = self.per.calls
            second = layertools._pixels(key, frames, "dog", box=boxes[1])
            whole = layertools._pixels(key, frames, "dog")
            self.assertEqual(calls, self.per.calls)
            self.assertTrue(whole[:, 0:32, 32:96].all())
            self.assertFalse(second[:, :, :64].any())
            self.assertTrue(second[:, 0:32, 64:96].all())
            np.testing.assert_array_equal(first | second, whole)
            if boxes[0]:
                self.assertFalse(first[:, :, 64:].any())

    def test_a_rewritten_take_has_its_pixels_followed_again(self):
        frames = flat()
        frames[:, 0:32, 64:96] = 255
        self.job("t", frames)
        args = {"source": "t", "query": "dog", "rgb": [0.9, 0.1, 0.1]}
        call("draft_tint", args)
        calls = self.per.calls
        call("draft_tint", args)
        self.assertEqual(self.per.calls, calls)                    # the same file finds its pixels made
        later = os.path.getmtime(client.video("t")) + 10
        os.utime(client.video("t"), (later, later))
        call("draft_tint", args)
        self.assertGreater(self.per.calls, calls)

    def test_composite_takes_strong_changes_at_the_subject_with_reach_and_only_inside_what_an_edit_re_rendered(self):
        frames = flat()
        frames[:, 0:32, 64:96] = 255                    # the dog
        self.job("t", frames)
        edit = frames.copy()
        edit[:, 0:32, 64:96] = (240, 40, 40)            # the new dog
        edit[:, 40:48, 64:112] = 20                      # its shadow below it, partly past the region
        region = torch.zeros(37, 4, 8, dtype=torch.bool)
        region[:, 0:3, 4:6] = True                       # the dog's cells and the row below them
        path = os.path.join(client.OUT, "region.pt")
        os.makedirs(client.OUT, exist_ok=True)
        torch.save(region, path)
        self.job("e", edit, kind="branch", source="t", edits=[{"name": "dog", "mask": {"latent_file": path}}])
        args = {"edited": "e", "original": "t", "take": ["dog"], "take_edit": ["dog"]}
        res = call("composite", args)
        out = viz.read_video(res["video"]).astype(int)
        self.assertAlmostEqual(res["rendered_share"], 3 * 2 * 16 * 16 / (H * W), places=4)
        self.assertTrue(out[5, 16, 80, 0] > 200 and out[5, 16, 80, 1] < 80)        # the new dog
        self.assertLess(abs(out[5, 44, 80, 0] - 100), 8)                           # its shadow: by default the take's
        self.assertGreater(res["overlap"], 0.9)                                    # the encoding moves an edge
        out = viz.read_video(call("composite", {**args, "reach": 28})["video"]).astype(int)
        self.assertLess(out[5, 44, 80, 0], 60)                                     # with reach, its shadow inside
        self.assertLess(abs(out[5, 44, 106, 0] - 100), 8)                          # the shadow past it: the take's
        self.assertLess(abs(out[5, 56, 20, 0] - 100), 8)

    def test_composite_leaves_what_stands_in_front_as_it_was_where_the_edit_redrew_it(self):
        frames = flat()
        frames[:, 0:32, 64:96] = 255                    # the dog
        frames[:, 8:40, 76:84] = 200                    # a person in front of it
        self.job("t", frames)
        edit = frames.copy()
        edit[:, 0:32, 64:96] = 20                       # the dog dark
        edit[:, 8:40, 76:84] = 60                       # the person redrawn darker too
        self.job("e", edit)
        res = call("composite", {"edited": "e", "original": "t", "take": ["dog"], "keep": ["person"]})
        out = viz.read_video(res["video"]).astype(int)
        self.assertLess(out[5, 16, 68, 0], 40)                                     # the dog is the edit's
        self.assertLess(np.abs(out[5, 12:36, 76:84] - 200).max(), 20)              # the person, its edge too

    def test_a_patch_no_frame_shows_is_drawn_once_and_the_second_call_fills_the_whole_hole(self):
        frames = flat()
        frames[..., 0] = 60 + np.arange(W) * 0.8         # a wall, shaded from left to right
        frames[:, 20:44, 44:52] = 200                    # a person standing in front of it the whole time
        self.job("t", frames)
        args = {"source": "t", "query": "person", "grow": 6, "feet": 0}
        first = call("layer_remove", args)
        self.assertGreater(first["unknown_share"], 0)
        patch = first["patch"]
        self.assertEqual(latent_frames_with_cells(patch["mask"]), list(range(37)))   # a still: the same cells
        drawn = viz.read_video(patch["video"])
        drawn[:] = 90                                    # the model's drawing, a plain still
        self.job("drawn", drawn, kind="repair", source="patch")
        done = call("plate_complete", {"state": patch["state"], "drawn": "drawn"})
        self.assertLess(done["flicker"], 1.0)
        second = call("layer_remove", {**args, "plate": done["plate"]})
        self.assertEqual((second["unknown_share"], second["plate"], "patch" in second), (0.0, done["plate"], False))
        out = viz.read_video(second["draft"])[:, 20:44, 44:52, 0]
        self.assertFalse(((out >= 180) & (out < 220)).any())                      # the person is gone
        with np.load(second["masks"]) as m:
            self.assertTrue(m["hole"][:, 20:44, 44:52].all() and not m["unknown"].any())

    def test_the_share_of_the_hole_other_frames_show_is_read_on_the_hole_not_on_the_frame(self):
        """The share that picks a removal's plates: a person standing the whole time leaves none of their hole in any
        frame, though what no frame shows is a small share of each frame; one walking across shows all of it."""
        frames = flat()
        frames[..., 0] = 60 + np.arange(W) * 0.8         # a wall, shaded from left to right
        walks = frames.copy()
        frames[:, 20:44, 44:52] = 200                    # standing the whole time
        for i in range(N):
            x = i * (W - 8) // N
            walks[i, 20:44, x:x + 8] = 200               # walking from the left edge to the right
        self.job("t", frames)
        self.job("w", walks)
        args = {"query": "person", "grow": 6, "feet": 0}
        stands, crosses = (call("layer_remove", {**args, "source": s}) for s in ("t", "w"))
        self.assertEqual(stands["behind_seen"], 0.0)
        self.assertGreater(1 - stands["unknown_share"], 0.9)
        self.assertGreater(crosses["behind_seen"], 0.95)

    @staticmethod
    def cut_take():
        """A take that cuts at frame 62: a person standing in front of a wall all through the first shot; then another
        picture without them, a wall shaded from top to bottom with a green sign where the person stood."""
        frames = flat()
        frames[:62, ..., 0] = 60 + np.arange(W) * 0.8
        frames[:62, 20:44, 44:52] = 200
        y = np.arange(H)[:, None] + np.zeros(W)
        frames[62:] = np.stack([40 + 1.5 * y, 180 - 1.5 * y, 30 + 2 * y], -1).astype(np.uint8)
        frames[62:, 26:38, 42:54] = (30, 220, 30)
        return frames

    def test_a_take_that_cuts_is_taken_in_pieces_and_says_what_of_the_hole_no_frame_shows(self):

        frames = self.cut_take()
        self.job("t", frames)
        res = call("layer_remove", {"source": "t", "query": "person", "grow": 6, "feet": 0})
        self.assertEqual(res["shots"], [[0.0, 2.5833], [2.5833, 5.1667]])
        self.assertTrue(res["patch"][0] and res["patch"][1] is None)
        self.assertRegex(res["warnings"][0], r"^estimated 100% of the hole has no matched background fill")
        self.assertIn("not visual proof", res["warnings"][0])
        self.assertNotIn("in no frame of its shot", res["warnings"][0])
        draft = viz.read_video(res["draft"]).astype(int)
        self.assertLess(draft[10, 32, 48, 1], 130)                    # no green sign of the next shot in the hole
        with np.load(res["masks"]) as m:
            self.assertTrue(m["hole"][:62, 20:44, 44:52].all() and not m["hole"][62:].any())

    def test_remove_by_layers_draws_what_a_cut_takes_piece_never_shows(self):
        self.job("t", self.cut_take())
        self.worker()
        res = call("remove_by_layers", {"source": "t", "query": "person", "grow": 6, "feet": 0, "prompt": "A wall.",
                                        "id": "rm"})
        self.assertEqual([c["tool"] for c in res["calls"]], ["layer_remove", "import_video", "repair", "composite"])
        self.assertEqual(len(res["shots"]), 2)
        self.assertIn("estimated 100% of the hole has no matched background fill", res["warnings"][0])
        self.assertNotIn("covers it there all the time", res["warnings"][0])
        self.assertEqual(res["behind_seen"], 0.0)                                          # the first layer_remove's
        self.assertLess(viz.read_video(res["take"])[10, 32, 48, 1], 130)

    def test_composite_sets_several_edits_at_once_each_on_its_own_subject(self):
        frames = flat()
        frames[:, 0:32, 64:96] = 255                    # the dog
        frames[:, 40:60, 8:32] = 200                    # a person
        self.job("t", frames)
        edit = np.full_like(frames, 120)                # the edit re-rendered everything a little lighter
        edit[:, 0:32, 64:96] = 20                       # the dog dark
        edit[:, 40:60, 8:32] = 60                       # the person dark grey
        self.job("e", edit)
        res = call("composite", {"edited": "e", "original": "t", "subjects": [{"take": ["dog"]}, {"take": ["person"]}]})
        out = viz.read_video(res["video"]).astype(int)
        self.assertLess(out[5, 16, 80, 0], 40)                                     # the dog: the edit's
        self.assertLess(abs(out[5, 50, 20, 0] - 60), 10)                           # the person: the edit's
        self.assertLess(abs(out[5, 50, 100, 0] - 100), 8)                          # the rest: the original's
        self.assertEqual([s["take"] for s in res["subjects"]], [["dog"], ["person"]])
        self.assertTrue(all(s["edit_share"] > 0 for s in res["subjects"]))
        same = call("composite", {"edited": "e", "original": "t", "take": ["dog"], "subjects": [{"take": ["person"]}]})
        self.assertEqual(same["edit_share"], res["edit_share"])                    # take is one more subject

    def test_composite_leaves_the_parts_a_subject_holds_and_takes_its_own_colours(self):
        frames = flat()
        frames[:, 8:56, 24:104] = 245                   # a white robe
        frames[:, 8:22, 52:76] = (165, 120, 90)         # skin at its collar, inside the robe's tracked outline
        frames[:, 26:42, 50:80] = (240, 40, 40)         # a dark fold the robe encloses
        self.job("t", frames)
        edit = frames.copy()
        edit[:, 8:56, 24:104] = (200, 30, 30)           # all of it red, the collar's skin too
        self.job("e", edit)
        args = {"edited": "e", "original": "t"}
        left = viz.read_video(call("composite", {**args, "subjects": [{"take": ["robe"], "leave": ["face"]}]})
                              ["video"]).astype(int)
        self.assertLess(np.abs(left[5, 8:22, 52:76] - frames[5, 8:22, 52:76]).max(), 20)   # the face's skin as it was
        self.assertLess(abs(left[5, 45, 90, 0] - 200), 10)                                  # the robe: the edit's
        own = viz.read_video(call("composite", {**args, "subjects": [{"take": ["robe"], "select": "bright"}]})
                             ["video"]).astype(int)
        self.assertLess(np.abs(own[5, 10, 64] - (165, 120, 90)).max(), 10)                 # skin off its white
        self.assertLess(abs(own[5, 34, 64, 0] - 200), 12)                                   # the fold it encloses on
        self.assertLess(abs(own[5, 45, 90, 0] - 200), 10)
        res = call("draft_tint", {"source": "t", "query": "robe", "rgb": [0.6, 0.1, 0.1], "select": "all",
                                  "leave": ["face"]})
        draft = viz.read_video(res["draft"]).astype(int)
        self.assertLess(np.abs(draft[5, 8:22, 52:76] - frames[5, 8:22, 52:76]).max(), 20)  # the draft leaves it too
        self.assertLess(draft[5, 45, 90, 1], 60)

    def test_part_instances_are_reused_but_retested_against_each_new_subject(self):
        from freedirector.vision import regions
        frames = flat()
        frames[:, 8:22, 52:76] = (165, 120, 90)
        part = np.stack([self.per.level(f, "face") for f in frames])
        def track(subject):
            return layertools._tracked(self.per, frames, "face", regions.options(all=True), subject)
        self.assertFalse(track(part).any())
        np.testing.assert_array_equal(track(np.ones_like(part)), part)
        self.assertEqual(self.per.tracked, [len(frames)])
        frames[-1, 0, 1] ^= 1
        self.assertFalse(track(part).any())
        self.assertEqual(self.per.tracked, [len(frames)] * 2)

    def test_a_part_boxed_or_tracked_as_its_whole_person_leaves_only_the_part(self):
        self.per = Wide_shot()
        frames = flat()
        frames[:, 8:56, 24:104] = 245                   # a white robe
        frames[:, 8:22, 52:76] = (165, 120, 90)         # a hand's skin inside its outline
        self.job("t", frames)
        res = call("draft_tint", {"source": "t", "query": "robe", "rgb": [0.6, 0.1, 0.1], "select": "all",
                                  "leave": ["hands"]})
        draft = viz.read_video(res["draft"]).astype(int)
        for f in (5, 20):                                                                   # the hand carried, then not
            self.assertLess(draft[f, 45, 90, 1], 60, f)                                     # the robe painted
        self.assertLess(np.abs(draft[20, 8:22, 52:76] - frames[20, 8:22, 52:76]).max(), 20)  # the hand left
        edit = frames.copy()
        edit[:, 8:56, 24:104] = (200, 30, 30)
        self.job("e", edit)
        res = call("composite", {"edited": "e", "original": "t", "subjects": [{"take": ["robe"], "leave": ["hands"]}]})
        left = viz.read_video(res["video"]).astype(int)
        for f in (5, 20):
            self.assertLess(abs(left[f, 45, 90, 0] - 200), 10, f)                           # the robe: the edit's
        self.assertLess(np.abs(left[20, 8:22, 52:76] - frames[20, 8:22, 52:76]).max(), 20)  # the hand as it was

    def test_a_protected_object_inside_the_subjects_outline_is_held_but_not_one_that_holds_the_subject(self):
        frames = flat()
        frames[:, 8:56, 24:104] = 245                   # a white robe: the tracksuit
        frames[:, 8:22, 52:76] = (165, 120, 90)         # skin inside its outline: the trousers
        self.job("t", frames)
        args = {"source": "t", "rgb": [0.6, 0.1, 0.1], "select": "all"}
        draft = viz.read_video(call("draft_tint", {**args, "query": "robe", "protect": ["face"]})["draft"]).astype(int)
        self.assertLess(np.abs(draft[5, 8:22, 52:76] - frames[5, 8:22, 52:76]).max(), 20)  # held
        self.assertLess(draft[5, 45, 90, 1], 60)                                            # the robe painted
        draft = viz.read_video(call("draft_tint", {**args, "query": "face", "protect": ["robe"]})["draft"]).astype(int)
        self.assertLess(draft[5, 15, 64, 1], 60)                                            # held by the robe: painted
        self.assertLess(np.abs(draft[5, 45, 90] - 245).max(), 6)
        edit = frames.copy()
        edit[:, 8:56, 24:104] = (200, 30, 30)           # all of it red, the skin too
        self.job("e", edit)
        out = viz.read_video(call("composite", {"edited": "e", "original": "t", "take": ["robe"], "keep": ["face"]})
                             ["video"]).astype(int)
        self.assertLess(np.abs(out[5, 8:22, 52:76] - frames[5, 8:22, 52:76]).max(), 20)     # as it was
        self.assertLess(abs(out[5, 45, 90, 0] - 200), 10)                                   # the robe: the edit's

    def test_a_protected_object_inside_the_outline_is_held_with_the_strip_along_its_edge(self):
        frames = flat()
        frames[:, 8:56, 24:104] = 245                   # the tracksuit's jacket
        frames[:, 8:24, 50:78] = (155, 115, 85)         # the trousers' edge, in the tracksuit's outline only
        frames[:, 9:23, 51:77] = (165, 120, 90)         # the trousers
        self.job("t", frames)
        draft = viz.read_video(call("draft_tint", {"source": "t", "query": "tracksuit", "rgb": [0.6, 0.1, 0.1],
                                                   "select": "all", "protect": ["trousers"]})["draft"]).astype(int)
        self.assertLess(np.abs(draft[5, 7:24, 50:78] - frames[5, 7:24, 50:78]).max(), 20)  # the edge and past it
        self.assertLess(draft[5, 45, 90, 1], 60)                                            # the jacket painted
        edit = frames.copy()
        edit[:, 8:56, 24:104] = (200, 30, 30)           # all of the tracksuit red, the trousers too
        self.job("e", edit)
        out = viz.read_video(call("composite", {"edited": "e", "original": "t", "take": ["tracksuit"],
                                                "keep": ["trousers"]})["video"]).astype(int)
        self.assertLess(np.abs(out[5, 8:24, 50:78] - frames[5, 8:24, 50:78]).max(), 20)     # as it was
        self.assertLess(abs(out[5, 45, 90, 0] - 200), 10)                                   # the jacket: the edit's

    def test_dominant_takes_a_coloured_surface_in_light_and_in_shade_but_not_its_grey_window(self):
        frames = flat()
        frames[:, 8:56, 24:52] = (250, 205, 160)        # cardboard in light
        frames[:, 8:56, 52:80] = (242, 180, 128)        # turning away
        frames[:, 8:56, 80:104] = (232, 156, 98)        # in shade
        self.job("t", frames)
        draft = viz.read_video(call("draft_tint", {"source": "t", "query": "dog", "rgb": [0.1, 0.2, 0.9]})["draft"])
        for x in (38, 66, 92):
            self.assertTrue(draft[5, 30, x, 0] < 60 and draft[5, 30, x, 2] > 150, (x, draft[5, 30, x]))
        frames[:, 8:56, 24:60] = (250, 200, 150)        # in light: 45% of the box
        frames[:, 8:56, 60:88] = (238, 172, 122)        # in shade: 35%
        frames[:, 8:56, 88:104] = (240, 240, 250)       # a window, nearly grey: 20%
        self.job("b", frames)
        edit = frames.copy()
        edit[:, 8:56, 24:104] = (30, 60, 220)           # the new box, over the window too
        self.job("e", edit)
        out = viz.read_video(call("composite", {"edited": "e", "original": "b",
                                                "subjects": [{"take": ["dog"], "select": "dominant"}]})["video"])
        self.assertLess(abs(int(out[5, 30, 74, 2]) - 220), 12)                     # the shade: the edit's
        self.assertLess(np.abs(out[5, 30, 96].astype(int) - frames[5, 30, 96]).max(), 12)   # the window: the take's

    def test_a_larger_new_object_is_pasted_in_the_gradient_domain_and_the_place_it_leaves_is_filled(self):
        frames = flat()
        frames[:, 12:20, 52:76] = 140                   # a straw hat
        self.job("t", frames)
        edit = frames.copy()
        edit[:, 0:36, 32:96] = 125                      # the repair re-rendered round the new object lighter
        edit[:, 6:26, 46:82] = 50                       # a helmet, larger than the hat
        self.job("e", edit)
        args, subject = {"edited": "e", "original": "t"}, {"take": ["hat"], "take_edit": ["helmet"]}
        soft = viz.read_video(call("composite", {**args, "subjects": [subject]})["video"]).astype(int)
        flat_edge = call("composite", {**args, "subjects": [{**subject, "paste": "gradient"}]})
        grad = viz.read_video(flat_edge["video"]).astype(int)
        self.assertGreater(soft[5, 4, 64, 0], 115)                                 # a soft edge shows the re-render
        self.assertLess(abs(grad[5, 4, 64, 0] - 100), 8)                           # the original's tone at its edge
        self.assertLess(grad[5, 16, 64, 0], 40)                                    # the helmet, darker by as much
        wide = flat()
        wide[:, 12:20, 30:98] = 140                     # a wide hat
        self.job("t2", wide)
        edit = wide.copy()
        edit[:, 12:20, 30:98] = 185                     # where the hat was, the edit drew something else
        edit[:, 6:26, 56:72] = 50                       # a narrower helmet
        self.job("e2", edit)
        fill = os.path.join(client.OUT, "fill.mp4")     # layer_remove's draft of the hat: the wall behind it
        viz.write_video(fill, flat(), crf=0)
        res = call("composite", {"edited": "e2", "original": "t2", "subjects": [{**subject, "fill": fill}]})
        out = viz.read_video(res["video"]).astype(int)
        self.assertLess(abs(out[5, 16, 36, 0] - 100), 8)                           # the hat's brim: the wall
        self.assertLess(abs(out[5, 16, 64, 0] - 50), 8)                            # the helmet: the edit's
        self.assertGreater(res["filled_share"], 0)

    def test_fill_leaves_the_new_cast_and_crossing_subject_intact_in_either_order(self):
        source, edit = flat(), flat()
        source[:, 8:56, 12:116] = 140                 # old hat
        edit[:, 16:32, 24:44] = 50                    # new helmet
        edit[:, 16:32, 72:96] = 200                   # another subject in the old footprint
        shadow = np.zeros((N, H, W), bool)
        shadow[:, 36:46, 30:72] = True
        edit[shadow] = 25
        self.job("src", source)
        self.job("edit", edit)
        self.job("fill", flat() + 130)
        path = tools._writable(os.path.join(client.OUT, "cast.npz"))
        np.savez(path, cast=shadow, kind="shadow")
        helmet = dict(take_edit=["helmet"], cast=[path])
        crossing = dict(take_edit=["person"])
        replacement = dict(helmet, take=["hat"], fill="fill")
        args = dict(original="src", edited="edit", grow=0)
        selected = edit[..., 0] != 100
        vacant = (source[..., 0] == 140) & ~selected
        with mock.patch.object(viz, "write_video") as write:
            call("composite", dict(args, subjects=[helmet, crossing]))
            reference = write.call_args.args[1]
            for subjects in ([replacement, crossing], [crossing, replacement]):
                with self.subTest(subjects=subjects):
                    result = call("composite", dict(args, subjects=subjects))
                    frames = write.call_args.args[1]
                    # Even the first pixel at the boundary must be free of the fill's feather.
                    np.testing.assert_array_equal(frames[selected], reference[selected])
                    self.assertGreater(frames[5, 24, 56, 0], 220)
                    self.assertEqual(result["filled_share"], round(float(vacant.mean()), 4))
                    self.assertEqual(result["edit_share"], round(float(selected.mean()), 4))

    def test_shots_track_each_shot_on_its_own_and_change_nothing_outside_them(self):
        frames = flat()
        frames[:, 0:32, 64:96] = 255                    # the dog, in every frame
        self.job("t", frames)
        shots = [[0, 2], [3, N / 24]]
        res = call("draft_tint", {"source": "t", "query": "dog", "rgb": [0.9, 0.1, 0.1], "shots": shots})
        self.assertEqual(self.per.tracked, [48, 52])                               # one tracker run per shot
        draft = viz.read_video(res["draft"]).astype(int)
        self.assertLess(draft[10, 16, 80, 1], 60)                                  # tinted in the first shot
        self.assertGreater(draft[60, 16, 80, 1], 240)                              # not between the shots
        self.assertLess(draft[100, 16, 80, 1], 60)
        edit = frames.copy()
        edit[:, 0:32, 64:96] = 20
        self.job("e", edit)
        res = call("composite", {"edited": "e", "original": "t", "take": ["dog"], "shots": shots})
        out = viz.read_video(res["video"]).astype(int)
        self.assertTrue(out[10, 16, 80, 0] < 40 and out[60, 16, 80, 0] > 240)

    def test_layer_remove_takes_each_shot_with_its_own_plate(self):
        frames = flat()
        frames[:62, ..., 0] = 60                         # the first shot's wall
        frames[62:, ..., 0] = 140                        # after the cut, another place
        for i in range(N):                               # a person walking across in each shot
            x = 8 + (i % 62) * 100 // 62
            frames[i, 20:44, x:x + 8] = 200
        self.job("t", frames)
        cut = 62 / 24
        res = call("layer_remove", {"source": "t", "query": "person", "grow": 6, "feet": 0,
                                    "shots": [[0, cut], [cut, N / 24]]})
        self.assertEqual(res["patch"], [None, None])
        walls = [np.median(np.asarray(Image.open(p))[..., 0]) for p in res["plate"]]
        self.assertTrue(abs(walls[0] - 60) < 4 and abs(walls[1] - 140) < 4, walls)
        out = viz.read_video(res["draft"]).astype(int)[..., 0]
        self.assertLess(abs(out[30, 32, 60] - 60), 10)                             # gone, its own wall behind it
        self.assertLess(abs(out[92, 32, 60] - 140), 10)

    def test_foreground_and_kept_subject_cannot_become_a_second_copy_in_the_plate(self):
        frames = flat()
        target = np.zeros((N, H, W), bool)
        front = target.copy()
        target[:24, 16:48, 44:84] = True
        front[32:, 16:48, 44:84] = True
        frames[target] = 190
        frames[front] = 40
        self.job("pass", frames)
        os.makedirs(layertools._dir(), exist_ok=True)
        args = dict(source="pass", query="pedestrian", feet=0)
        kept = [[.5, .5, 3]]

        def selected(*a, at=None, **kw):
            return front if at == kept else target

        with mock.patch.object(layertools, "_pixels", side_effect=selected), \
                mock.patch.object(layertools, "_union", return_value=front):
            for settings in (dict(protect=["walker"]), dict(keep=kept)):
                r = call("layer_remove", dict(args, **settings))
                out = viz.read_video(r["draft"])
                self.assertAlmostEqual(int(out[8, 32, 64, 0]), 100, delta=5)
                self.assertAlmostEqual(int(out[48, 32, 64, 0]), 40, delta=5)
                self.assertEqual(r["unknown_share"], 0)

    def test_exact_foreground_wins_even_at_crossings_inside_the_removal_target(self):
        frames = flat()
        target = np.zeros((N, H, W), bool)
        front = target.copy()
        front[:, :, 57:63] = True
        for i in range(N):
            x = 8 + 78 * i // N
            target[i, 20:40, x:x+16] = True
        frames[target] = 190
        frames[front] = 40
        self.job("cross", frames)
        os.makedirs(layertools._dir(), exist_ok=True)  # The detector normally populates this directory.
        args = dict(source="cross", query="skater", protect=["post"], feet=0)
        with mock.patch.object(layertools, "_pixels", return_value=target), \
                mock.patch.object(layertools, "_union", return_value=front):
            margin = call("layer_remove", args)
            strict = call("layer_remove", dict(args, protect_mode="exact"))
        self.assertNotEqual(margin["draft"], strict["draft"])
        self.assertEqual(strict["foreground"]["overlap_with_hole_px"], 0)
        self.assertGreater(margin["foreground"]["overlap_with_hole_px"], 0)
        request = dict(video=strict["draft"], ref="cross", **strict["foreground"]["crossing"])
        seen = call("frames", request)
        self.assertEqual(seen["frames"]["video"], request["indices"])
        self.assertEqual(seen["frames"]["ref"], request["indices"])
        self.assertLessEqual(len(request["indices"]), 8)
        with np.load(margin["masks"]) as a, np.load(strict["masks"]) as b:
            self.assertTrue(a["hole"][front & target].all())
            self.assertFalse(b["hole"][front].any())
            self.assertTrue(b["hole"][target & ~front].all())
        out = viz.read_video(strict["draft"])
        self.assertLess(np.abs(out[front].astype(int) - 40).max(), 10)
        for name in ("layer_remove", "remove_by_layers"):
            with self.assertRaisesRegex(ToolError, "protect"):
                call(name, dict(source="cross", query="skater", protect_mode="exact"), dry_run=True)
            with self.assertRaisesRegex(ToolError, "camera=track"):
                call(name, dict(args, camera="keys", protect_frames=4), dry_run=True)

    def test_copy_tracks_once_keeps_the_original_and_never_uses_a_plate(self):
        frames = flat()
        subject = np.zeros((N, H, W), bool)
        subject[:, 18:38, 12:24] = True
        frames[subject] = 210
        self.job("cross", frames)
        args = dict(original="cross", edited="cross", take=["skater"],
                    place=dict(first=8, end=88, path=[[8, .5, 0]]))
        with mock.patch.object(layertools, "_pixels", return_value=subject) as track:
            result = call("composite", args)
        track.assert_called_once()
        self.assertEqual(result["placement"]["plate_px"], 0)
        self.assertEqual(result["placement"]["placed_frames"], 80)
        out = viz.read_video(result["video"])
        self.assertAlmostEqual(int(out[16, 25, 16, 0]), 210, delta=6)
        self.assertAlmostEqual(int(out[16, 25, 16 + W//2, 0]), 210, delta=6)
        self.assertAlmostEqual(int(out[2, 25, 16 + W//2, 0]), int(frames[2, 25, 16 + W//2, 0]), delta=6)

    def test_reposition_reuses_the_ungrown_removal_outline_and_saves_foreground(self):
        frames = flat()
        subject = np.zeros((N, H, W), bool)
        post = subject.copy()
        post[:, :, 84:90] = True
        for i in range(N):
            x = 12 + i // 8
            subject[i, 18:38, x:x+12] = True
        frames[subject] = 211
        frames[post] = 34
        self.job("cross", frames)
        os.makedirs(layertools._dir(), exist_ok=True)
        args = dict(source="cross", query="skater", protect=["post"], feet=6, grow=6, protect_mode="exact")
        with mock.patch.object(layertools, "_pixels", return_value=subject), \
                mock.patch.object(layertools, "_union", return_value=post):
            removal = call("layer_remove", args)
        plate = flat()
        plate[:] = 94
        self.job("clean", plate)
        setup = dict(edited="clean", original="cross", masks=removal["masks"],
                     place=dict(first=8, end=88, path=[[8, .5, 0]]))
        with mock.patch.object(layertools, "_pixels", side_effect=AssertionError):
            preview = call("composite", setup, dry_run=True)
            placed = call("composite", setup)
        self.assertTrue(removal["cutout"])
        self.assertEqual(placed["video"], preview["out"])
        self.assertEqual(placed["placement"]["placed_frames"], 80)
        cropped = viz.read_video(placed["video"])
        self.assertEqual(cropped.shape, frames.shape)
        self.assertAlmostEqual(int(cropped[16, 25, 20, 0]), 94, delta=6)
        self.assertAlmostEqual(int(cropped[16, 25, 80, 0]), 211, delta=6)
        self.assertAlmostEqual(int(cropped[16, 25, 87, 0]), 34, delta=6)
        self.assertAlmostEqual(int(cropped[16, 42, 80, 0]), int(frames[16, 42, 80, 0]), delta=6)
        self.assertAlmostEqual(int(cropped[2, 25, 16, 0]), 211, delta=6)
        self.assertAlmostEqual(int(cropped[88, 25, 30, 0]), 211, delta=6)
        with self.assertRaisesRegex(ToolError, "source job"):
            call("composite", dict(setup, original="clean"))
        masked = dict(edited=removal["draft"], masks=removal["masks"])
        self.assertGreater(call("composite", dict(masked, original="cross"))["edit_share"], 0)
        with self.assertRaisesRegex(ToolError, "layer_remove source job"):
            call("composite", dict(masked, original="clean"))
        with self.assertRaisesRegex(ToolError, "distinct"):
            call("composite", dict(setup, out=client.video("clean")))
        with self.assertRaisesRegex(ToolError, "single removal shot"):
            call("composite", dict(setup, place=dict(first=1, end=N+1, scale=2)))
        frames[:, :, 78:82] = 165
        self.job("prior", frames)
        guarded = call("composite", dict(setup, base_video="prior", keep=["face"], keep_source="base_video"))
        cropped = viz.read_video(guarded["video"])
        self.assertAlmostEqual(int(cropped[16, 25, 80, 0]), 165, delta=6)
        self.assertAlmostEqual(int(cropped[16, 25, 87, 0]), 34, delta=6)

    def test_mover_tracking_leaves_foreground_evidence_for_donor_exclusion(self):
        frames = flat()
        masks = {q: np.zeros((N, H, W), bool) for q in ("skater", "post", "dog")}
        masks["skater"][:, 12:34, 44:62] = True
        masks["post"][:, :, 57:62] = True
        masks["dog"][:, 44:60, 70:98] = True
        for mask, light in zip(masks.values(), (190, 40, 155)):
            frames[mask] = light
        self.job("cross", frames)
        os.makedirs(layertools._dir(), exist_ok=True)
        args = dict(source="cross", query="skater", protect=["post"], feet=0, protect_mode="exact",
                    camera="track", protect_frames=1, movers=["dog"], carried=0)
        with mock.patch.object(layertools, "_pixels", side_effect=lambda k, f, q, *a, **kw: masks[q].copy()), \
                mock.patch("freedirector.layers.donor_exclusion", side_effect=lambda x, *a: x) as project:
            result = call("layer_remove", args)
        self.assertEqual(result["movers"], 1)
        self.assertEqual(result["foreground"]["overlap_with_hole_px"], 0)
        np.testing.assert_array_equal(project.call_args.args[0], masks["post"])

    def test_layer_remove_at_a_point_takes_only_the_instance_there(self):
        """The high level's grounded points on a clip from outside: the walker on the right goes, the one on the left
        stays; without at, every instance goes."""
        self.per = Two_walkers()
        frames = flat()
        for i in range(N):
            x = 8 + i * 40 // N
            frames[i, 20:44, x:x + 8] = 200              # a walker in the left half
            frames[i, 20:44, x + 64:x + 72] = 200        # and one in the right
        self.job("t", frames)
        args = {"source": "t", "query": "person", "grow": 6, "feet": 0}
        one = viz.read_video(call("layer_remove", {**args, "at": [[0.71, 0.5, 2.0]]})["draft"]).astype(int)[..., 0]
        every = viz.read_video(call("layer_remove", args)["draft"]).astype(int)[..., 0]
        i, x = 48, 8 + 48 * 40 // N
        self.assertLess(abs(one[i, 32, x + 68] - 100), 10)          # the right walker gone, the wall behind him
        self.assertGreater(one[i, 32, x + 4], 180)                  # the left one kept
        self.assertLess(abs(every[i, 32, x + 4] - 100), 10)         # without at, both go
        auto = viz.read_video(call("layer_remove", {**args, "at": [[0.71, 0.5, 2.0]], "camera": "auto"})["draft"])
        self.assertLess(np.abs(auto.astype(int)[..., 0] - one).max(), 3)    # a still camera: as static
        kept = viz.read_video(call("layer_remove", {**args, "keep": [[0.2, 0.5, 2.0]]})["draft"]).astype(int)[..., 0]
        self.assertLess(abs(kept[i, 32, x + 68] - 100), 10)                # every instance but the one kept goes
        self.assertGreater(kept[i, 32, x + 4], 180)                        # the look-alike kept stays the clip's

    def test_a_kept_look_alike_beside_or_below_the_one_removed_never_enters_its_grown_hole(self):

        self.per = Two_walkers()
        for name, rows in (("beside", slice(20, 44)), ("below", slice(36, 60))):
            frames = flat()
            frames[:, 10:34, W // 2:W // 2 + 8] = 200                       # the one removed, right of the middle
            frames[:, rows, W // 2 - 8:W // 2] = 200                         # its look-alike, touching it on the left
            self.job(name, frames)
            res = call("layer_remove", {"source": name, "query": "person", "at": [[0.53, 0.3, 2.0]],
                                        "keep": [[0.47, (rows.start + 4) / H, 2.0]]})
            look_alike = np.zeros((N, H, W), bool)
            look_alike[:, rows, W // 2 - 8:W // 2] = True
            draft = viz.read_video(res["draft"]).astype(int)[..., 0]
            with np.load(res["masks"]) as m, self.subTest(name=name):
                self.assertTrue(m["hole"][:, 10:34, W // 2:W // 2 + 8].all())     # the one meant is in the hole
                self.assertEqual(int((m["hole"] & look_alike).sum()), 0)
                self.assertTrue((draft[look_alike] > 180).all())                  # its look-alike as the clip has it

    def test_also_takes_what_rides_on_the_subject_with_it_and_leaves_the_others_of_its_kind(self):
        self.per = Pieces()
        frames = flat()
        for i in range(N):
            x = 8 + i * 72 // N
            frames[i, 20:36, x:x + 20] = 255                       # a dog walks right
            frames[i, 0:20, x + 4:x + 14] = 200                    # with a person riding it
        frames[:, 40:60, 108:120] = 200                            # and another person who stands and watches
        self.job("t", frames)
        args = {"source": "t", "query": "dog", "feet": 0, "grow": 6}
        bare, both = call("layer_remove", args), call("layer_remove", {**args, "also": ["person"]})
        x = 8 + 60 * 72 // N
        rider, watcher = (60, slice(1, 7), slice(x + 6, x + 12)), (60, slice(42, 58), slice(110, 118))
        self.assertEqual(int(viz.read_video(bare["draft"])[rider][..., 0].min()), 200)   # rides on through the air
        out = viz.read_video(both["draft"])
        self.assertLess(np.abs(out[rider].astype(int) - 100).max(), 6)
        self.assertEqual(int(out[watcher][..., 0].min()), 200)
        self.assertEqual((both["subject"]["taken"], both["subject"]["riding"]), (1, ["person"]))
        res = call("cast", {"source": "t", "query": "dog", "also": ["person"]})
        with np.load(res["masks"]) as m:
            self.assertTrue(m["subject"][rider].all() and not m["subject"][watcher].any())
        self.assertEqual(res["subject"]["riding"], ["person"])
        chain = call("remove_by_layers", {**args, "cast": "shadow", "pick": "surest", "also": ["person"]})
        self.assertEqual([c["tool"] for c in chain["calls"]], ["cast", "layer_remove"])
        self.assertEqual(chain["subject"]["riding"], ["person"])
        self.assertEqual(chain["subject"]["taken"], 1)
        with np.load(chain["cast"]["masks"]) as m:
            self.assertTrue(m["subject"][rider].all() and not m["subject"][watcher].any())
        result = viz.read_video(chain["take"])
        self.assertLess(np.abs(result[rider].astype(int) - 100).max(), 6)
        self.assertEqual(int(result[watcher][..., 0].min()), 200)

    def test_a_rider_the_tracker_lost_is_asked_for_again_in_the_frames_without_him(self):
        self.per = Pieces()
        frames = flat()
        for i in range(N):
            x = 8 + i * 72 // N
            frames[i, 20:36, x:x + 20] = 255                       # a dog walks right
            frames[i, 0:20, x + 4:x + 14] = 200                    # with a person riding it
        self.job("t", frames)
        follow = self.per.video_masks

        def lets_go(clip, start, boxes):                           # the tracker loses the person at frame 80
            masks = follow(clip, start, boxes)
            if self.per.query == "person":
                masks[80:] = False
            return masks
        self.per.video_masks = lets_go
        out = call("layer_remove", {"source": "t", "query": "dog", "feet": 0, "grow": 6, "also": ["person"]})
        x = 8 + 100 * 72 // N
        self.assertLess(np.abs(viz.read_video(out["draft"])[100, 1:7, x + 6:x + 12].astype(int) - 100).max(), 6)

    def test_one_instance_is_taken_at_a_point_among_those_followed_on_their_own_and_the_others_stay(self):
        self.per = Pieces()
        frames = flat()
        for i in range(N):
            x = 8 + i * 72 // N
            frames[i, 4:20, x:x + 20] = 255                        # the dog to take, walking right
            frames[i, 44:56, 100:112] = 255                        # another dog lying still
        self.job("t", frames)
        args = {"source": "t", "query": "dog", "feet": 0, "grow": 6, "pick": "all"}
        every, one = call("layer_remove", args), call("layer_remove", {**args, "at": [[0.15, 0.2, 0]]})
        lying = (60, slice(46, 54), slice(102, 110))
        self.assertLess(np.abs(viz.read_video(every["draft"])[lying].astype(int) - 100).max(), 6)
        out = viz.read_video(one["draft"])
        self.assertEqual(int(out[lying][..., 0].min()), 255)
        x = 8 + 60 * 72 // N
        self.assertLess(np.abs(out[60, 6:18, x + 4:x + 16].astype(int) - 100).max(), 6)
        self.assertEqual((every["subject"]["instances"], every["subject"]["taken"], one["subject"]["taken"]), (2, 2, 1))
        with self.assertRaisesRegex(ToolError, "at the points"):
            call("layer_remove", {**args, "at": [[0.5, 0.5, 0]]})
        res = call("cast", {"source": "t", "query": "dog", "pick": "all", "at": [[0.15, 0.2, 0]]})
        with np.load(res["masks"]) as m:
            self.assertFalse(m["subject"][lying].any())
        # a point's time is its frame in its own shot: a shot it is not in takes nothing
        res = call("layer_remove", {**args, "at": [[0.15, 0.2, 0]], "shots": [[0, 2.5], [2.5, N / 24]]})
        with np.load(res["masks"]) as m:
            self.assertTrue(m["hole"][:60].any((1, 2)).all() and not m["hole"][60:].any())

    def test_a_subject_the_tracker_lets_go_of_is_asked_again_bridged_or_said_to_be_uncovered(self):
        self.per = Pieces()
        frames = flat()
        for i in range(N):
            x = 8 + i * 72 // N
            frames[i, 20:36, x:x + 20] = 255
        self.job("t", frames)
        follow, boxes = self.per.video_masks, self.per.boxes

        def lets_go(clip, start, b):                               # the tracker drops the dog over 50-53 and 70-89
            masks = follow(clip, start, b)
            masks[50:54] = False
            masks[70:90] = False
            return masks
        self.per.video_masks = lets_go
        args = {"feet": 0, "grow": 6, "pick": "surest"}
        res = call("layer_remove", {"source": "t", "query": "dog", **args})
        self.assertEqual(res["subject"]["redetected"], list(range(50, 54)) + list(range(70, 90)))
        self.assertEqual(res["subject"]["uncovered"], [])
        seen = []

        def blind(image, query, threshold=0.35):                   # and the detector does not see it there either
            seen.append(query)                                     # (it is asked for each frame in turn, once)
            frame = seen.count(query) - 1
            if query == "dog" and (50 <= frame < 54 or 70 <= frame < 90):
                return np.zeros((0, 4)), np.zeros(0)
            return boxes(image, query)
        frames[:, 60:, :] = 101                                    # another take
        self.job("u", frames)
        self.per.boxes = blind
        res = call("layer_remove", {"source": "u", "query": "dog", **args})
        self.assertEqual(res["subject"]["bridged"], list(range(50, 54)) + [70, 71, 88, 89])
        self.assertEqual(res["subject"]["uncovered"], list(range(72, 88)))
        out = viz.read_video(res["draft"])
        x = 8 + 51 * 72 // N
        self.assertLess(np.abs(out[51, 22:34, x + 3:x + 17].astype(int) - 100).max(), 6)

    def test_a_bystander_beside_the_hole_is_kept_without_being_named(self):
        self.per = Pieces()
        frames = flat()
        for i in range(N):
            x = 8 + i * 72 // N
            frames[i, 20:36, x:x + 20] = 255                       # a dog walks right
        frames[100:, 10:40, 104:112] = 200                         # to a person who stepped up just beyond its path
        self.job("t", frames)
        args = {"source": "t", "query": "dog", "feet": 0, "grow": 12, "pick": "surest"}
        kept, eaten = call("layer_remove", args), call("layer_remove", {**args, "others": False})
        at = (N - 1, slice(12, 38), slice(104, 112))
        self.assertTrue((viz.read_video(kept["draft"])[at][..., 0] > 190).all())
        self.assertFalse((viz.read_video(eaten["draft"])[at][..., 0] > 190).all())
        self.assertGreater(kept["subject"]["kept_share"], 0)
        self.assertEqual(eaten["subject"]["kept_share"], 0)

    def test_guard_cache_distinguishes_equal_area_tracks_and_bridged_support(self):
        self.per = Pieces()
        frames = flat()[:3]
        frames[:, 6:18, 16:24] = 200
        frames[:, 6:18, 40:48] = 200
        left = np.zeros(frames.shape[:3], bool)
        left[:, 6:18, 16:24] = True
        right = np.roll(left, 24, axis=2)
        with mock.patch.object(layertools, "_detections", wraps=layertools._detections) as detect:
            def guard(*masks):
                return layertools._front(["same-clip"], frames, ["person"], *masks)

            a = guard(left, left, left)
            b = guard(right, right, right)
            np.testing.assert_array_equal(a, right)
            np.testing.assert_array_equal(b, left)
            np.testing.assert_array_equal(guard(left.copy(), left, left), a)
            self.assertEqual(detect.call_count, 2)
            guard(left, right, left)
            guard(left, left, right)
            guard(right, left, left)
            self.assertEqual(detect.call_count, 5)

    def test_a_person_hanging_from_the_subject_s_feet_is_its_reflection_and_is_not_kept(self):
        self.per = Pieces()
        frames = flat()
        frames[:, 4:24, 40:52] = 255                               # a dog
        frames[:, 26:46, 40:52] = 200                              # a "person" under its feet: its reflection
        frames[:, 10:30, 70:78] = 200                              # a person standing beside it
        subject = np.zeros(frames.shape[:3], bool)
        subject[:, 4:24, 40:52] = True
        front = layertools._front(["k"], frames, ["person"], subject, subject, subject)
        self.assertTrue(front[:, 10:30, 70:78].all() and not front[:, 26:46, 40:52].any())

    def test_draft_tint_and_composite_at_a_point_take_only_the_instance_there(self):
        """restyle_by_draft's steps at the high level's grounded points on a clip from outside: the walker on the right
        is painted and set in, the one on the left stays as it was."""
        self.per = Two_walkers()
        frames = flat()
        for i in range(N):
            x = 8 + i * 40 // N
            frames[i, 20:44, x:x + 8] = 200
            frames[i, 20:44, x + 64:x + 72] = 200
        self.job("t", frames)
        at, i, x = [[0.71, 0.5, 2.0]], 48, 8 + 48 * 40 // N
        res = call("draft_tint", {"source": "t", "query": "person", "rgb": [0.2, 0.2, 0.9], "at": at})
        draft = viz.read_video(res["draft"]).astype(int)
        self.assertGreater(draft[i, 32, x + 68, 2] - draft[i, 32, x + 68, 0], 60)       # the right walker blue
        self.assertLess(np.abs(draft[i, 32, x + 4] - 200).max(), 8)                      # the left one as it was
        edit = frames.copy()
        edit[edit[..., 0] == 200] = 50                    # the edit turned both walkers dark ("helmet" level)
        self.job("e", edit)
        subject = {"take": ["person"], "take_edit": ["helmet"], "at": at}
        out = viz.read_video(call("composite", {"edited": "e", "original": "t", "subjects": [subject]})["video"])
        self.assertLess(abs(int(out[i, 32, x + 68, 0]) - 50), 12)                       # the right one the edit's
        self.assertGreater(int(out[i, 32, x + 4, 0]), 180)                               # the left one the clip's

    def test_draft_tint_distinguishes_pinned_miss_from_unpinned_absence_and_empty_crop(self):
        """a point miss must name the failing points rather than claiming the object is absent,
        leaving unpinned misses, empty-crop errors and unpinned successes unchanged."""
        self.per = Two_walkers()
        frames = flat()
        for i in range(N):
            x = 8 + i * 40 // N
            frames[i, 20:44, x:x + 8] = 200
            frames[i, 20:44, x + 64:x + 72] = 200
        self.job("t", frames)
        miss_at = [[0.01, 0.01, 2.0]]
        with self.assertRaises(ToolError) as pinned:
            call("draft_tint", {"source": "t", "query": "person", "rgb": [0.2, 0.2, 0.9], "at": miss_at})
        self.assertIn(f"at the points {miss_at}", str(pinned.exception))
        with self.assertRaises(ToolError) as absent:
            call("draft_tint", {"source": "t", "query": "bicycle", "rgb": [0.2, 0.2, 0.9]})
        self.assertIn("the detector finds no 'bicycle' in t", str(absent.exception))
        self.assertNotIn("at the points", str(absent.exception))
        ok = call("draft_tint", {"source": "t", "query": "person", "rgb": [0.2, 0.2, 0.9]})
        self.assertTrue(os.path.isfile(ok["draft"]))
        # Distinct empty visible-interval error when detections exist only in the padded tail.
        self.job("t_crop", frames, kind="import", path=client.video("t"))
        rec_path = os.path.join(client.job_dir("t_crop"), "record.json")
        with open(rec_path) as fh:
            rec = json.load(fh)
        with open(rec_path, "w") as fh:
            json.dump(dict(rec, tail_frames=N - 10), fh)
        with self.assertRaisesRegex(ToolError, "No visible pixels of 'person' inside the source interval and crop"):
            call("draft_tint", {"source": "t_crop", "query": "person", "rgb": [0.2, 0.2, 0.9],
                                "shots": [[0.5, 2.0]]})

    def test_draft_scores_only_visible_frames_while_rendering_the_full_grid(self):
        frames = flat()
        frames[:, 16:48, 32:64] = 255
        count = N - 16
        self.job("clip", frames[:count])
        self.job("t", frames, kind="import", path=client.video("clip"))
        record = os.path.join(client.job_dir("t"), "record.json")
        with open(record) as f:
            data = json.load(f)
        with open(record, "w") as f:
            json.dump(dict(data, tail_frames=N-count), f)
        drawn = flat()
        drawn[:count, 16:48, 32:64] = 50   # the new object vanishes only in the working tail
        self.worker(drawn)
        with mock.patch.object(tools, "_checks_of", return_value={"look": {"met": True}}) as check:
            result = call("restyle_by_draft", dict(source="t", query="dog", new_query="helmet", select="all",
                          rgb=[.2, .2, .2], prompt="A helmet.", phrase="helmet", id="swap"))
        paint, imp, repair, comp, detect = result["calls"]
        self.assertEqual((paint["visible_frames"], imp["arguments"]["frames"], comp["frames"]), (count, N, N))
        self.assertEqual((comp["overlap_min"], result["tries"][0]["shown"]), (1., 1.))
        self.assertEqual(detect["arguments"]["time"], [0, (count - 1) / tools.FPS])
        self.assertEqual(check.call_args.args[2]["look"]["entry"]["time"], [0, count / tools.FPS])

    def test_restyle_by_draft_is_one_recorded_call_and_its_replay_finds_its_jobs_cached(self):
        frames = flat()
        frames[:, 0:32, 64:96] = 255                    # a white dog
        self.job("t", frames)
        self.worker()
        os.makedirs(client.OUT)
        program = os.path.join(client.OUT, "program.json")
        args = {"source": "t", "query": "dog", "rgb": [0.95, 0.1, 0.1], "prompt": "A red dog.", "phrase": "red dog",
                "new_query": "dog", "id": "rd"}
        with trace(program):
            res = call("restyle_by_draft", args)
        with open(program) as f:
            self.assertEqual([c["tool"] for c in json.load(f)["program"]], ["restyle_by_draft"])
        self.assertEqual([s["tool"] for s in res["calls"]], ["draft_tint", "import_video", "repair", "composite",
                                                             "detect"])
        (_, imp), (_, rep) = self.asked
        self.assertEqual({k: imp[k] for k in ("id", "noise_from", "frames", "width", "height")},
                         {"id": "rd_draft", "noise_from": "t", "frames": N, "width": W, "height": H})
        self.assertEqual((rep["id"], rep["source"], rep["start"], rep["mask"]["feather"], rep["mask"]["dilate"]),
                         ("rd_k4", "rd_draft", 4, 1, 1))
        self.assertEqual((rep["region_bias"][0]["phrase"], res["take_job"], res["tries"][0]["shown"]),
                         ("red dog", "rd_k4", 1.0))
        out = viz.read_video(res["take"]).astype(int)
        self.assertTrue(out[5, 16, 80, 0] > 200 and out[5, 16, 80, 1] < 60)        # the red dog, set into the take
        self.asked.clear()
        again = replay(program)["calls"]
        self.assertEqual([(c["tool"], c["replay"], c["job"]) for c in again],
                         [("restyle_by_draft", "cached", "rd_draft, rd_k4")])
        self.assertEqual([t for t, _ in self.asked], ["import_video", "repair"])   # each step once, by the chain

    def test_restyle_by_draft_checks_each_try_as_a_replacement_of_the_same_shape_and_takes_one_that_passes(self):

        frames = flat()
        frames[:, 0:32, 64:96] = 255                    # a white dog
        self.job("t", frames)
        self.worker()
        os.makedirs(client.OUT)
        seen = []

        def checks_of(video, source, made, moved_video=None):
            seen.append((video, source, made, moved_video))
            return {"look": {"met": len(seen) == 2, "look_met": True, "motion": {"met": len(seen) == 2}}}
        with mock.patch.object(tools, "_checks_of", side_effect=checks_of):
            res = call("restyle_by_draft", {"source": "t", "query": "dog", "rgb": [0.95, 0.1, 0.1], "prompt": "A red dog.",
                                            "phrase": "red dog", "new_query": "dog", "seeds": [0, 2], "id": "rc"})
        (video, source, made, moved), _ = seen
        entry, cells = made["look"]["entry"], made["look"]["cells"]
        self.assertEqual((source, entry["kind"], entry["query"], entry["phrase"], entry["time"]),
                         ("t", "replace", "dog", "red dog", [0.0, round(N / 24, 3)]))
        self.assertEqual((tuple(cells.shape), bool(cells[5, 0:2, 4:6].all()), int(cells[5].sum())), ((37, 4, 8), True, 4))
        self.assertEqual((video, moved), (res["tries"][0]["video"], client.video("rc_k4")))
        self.assertEqual((res["take_job"], res["check"]["met"], res["tries"][0]["check"]["met"]), ("rc_k4_n2", True, False))
        self.assertNotIn("expect", entry)
        seen.clear()
        with mock.patch.object(tools, "_checks_of", side_effect=checks_of):
            call("restyle_by_draft", {"source": "t", "query": "dog", "rgb": [0.95, 0.1, 0.1], "prompt": "A red dog.",
                                      "phrase": "red dog", "new_query": "dog", "expect": "a dog with red fur",
                                      "id": "rx"})
        self.assertEqual(seen[0][2]["look"]["entry"]["expect"], "a dog with red fur")    # what its check asks

    def test_restyle_by_draft_repairs_each_stretch_of_its_subject_on_the_one_before(self):

        frames = flat()
        frames[:30, 0:32, 64:96] = 255                  # the dog, then gone for 2.5 s, then back
        frames[90:, 0:32, 64:96] = 255
        self.job("t2", frames)
        self.worker()
        os.makedirs(client.OUT)
        res = call("restyle_by_draft", {"source": "t2", "query": "dog", "rgb": [0.95, 0.1, 0.1], "prompt": "A red dog.",
                                        "phrase": "red dog", "new_query": "dog", "id": "rs"})
        repairs = [args for name, args in self.asked if name == "repair"]
        self.assertEqual([(r["id"], r["source"]) for r in repairs], [("rs_k4", "rs_draft"), ("rs_k4_t1", "rs_k4")])
        first, second = (r["time"] for r in repairs)
        self.assertTrue(first[0] == 0.0 and first[1] < 2.0 and second[0] > 3.0)
        self.assertEqual(res["take_job"], "rs_k4_t1")

    def test_restyle_by_draft_repairs_a_subject_in_one_stretch_whole_with_no_time(self):

        frames = flat()
        frames[10:60, 0:32, 64:96] = 255                # the dog in frames 10-59 only: latent frames 3-17
        self.job("t1", frames)
        self.worker()
        os.makedirs(client.OUT)
        res = call("restyle_by_draft", {"source": "t1", "query": "dog", "rgb": [0.95, 0.1, 0.1], "prompt": "A red dog.",
                                        "phrase": "red dog", "new_query": "dog", "id": "r1"})
        (repair,) = [args for name, args in self.asked if name == "repair"]
        self.assertEqual((repair["id"], repair["source"], "time" in repair, res["take_job"]),
                         ("r1_k4", "r1_draft", False, "r1_k4"))

    def test_restyle_by_draft_imports_its_draft_on_a_seeds_noise_when_the_clip_was_inverted(self):
        """An inversion's noise holds the clip's own picture: the draft imported on it was repaired back into the old
        subject (the box clip's man came back over his robot draft; on a seed's noise he became the robot)."""
        frames = flat()
        frames[:, 0:32, 64:96] = 255
        os.makedirs(client.OUT)
        path = os.path.join(client.OUT, "clip.mp4")
        viz.write_video(path, frames, crf=0)
        self.job("c", frames, kind="import", path=path, start_s=0.0, noise="invert")
        self.worker()
        call("restyle_by_draft", {"source": "c", "query": "dog", "rgb": [0.95, 0.1, 0.1], "prompt": "A red dog.",
                                  "phrase": "red dog", "new_query": "dog", "id": "ri"})
        (_, imp), _ = self.asked
        self.assertEqual((imp["id"], "noise_from" in imp), ("ri_draft", False))

    def test_a_take_whose_noise_came_from_an_inversion_counts_as_one(self):

        for name, job in (("inv", {"kind": "import", "noise": "invert"}), ("br", {"kind": "branch", "source": "inv"}),
                          ("cl", {"kind": "clip", "source": "br"}), ("nf", {"kind": "import", "noise_from": "cl"}),
                          ("gen", {"kind": "generate"}), ("nfg", {"kind": "import", "noise_from": "gen"}),
                          ("loop", {"kind": "branch", "source": "loop"})):
            self.job(name, flat(), **job)
        self.assertEqual([chains._inverted(j) for j in ("inv", "br", "cl", "nf", "gen", "nfg", "loop", "none")],
                         [True, True, True, True, False, False, False, False])

    def test_remove_by_layers_draws_only_what_no_frame_shows_beside_clean_cells_and_looks_at_it(self):
        """By a plate as under track, the draft is imported and only its unseen region redrawn from step 1 with the other
        cells shown clean, its place's words pulled in and its neighbours' pushed out; with words each drawing is looked
        at, another drawn from the next of the `seeds` given only where something new is seen, and the better take kept."""
        frames = flat()
        frames[..., 0] = 60 + np.arange(W) * 0.8         # a wall, shaded from left to right
        frames[:, 20:44, 44:52] = 200                    # a person standing in front of it the whole time
        self.job("t", frames)
        self.worker(drawn=np.full((N, H, W, 3), 90, np.uint8))
        args = {"source": "t", "query": "person", "grow": 6, "feet": 0}
        with self.assertRaisesRegex(ToolError, "give prompt"):
            call("remove_by_layers", args)
        res = call("remove_by_layers", {**args, "prompt": "A shaded wall.", "id": "rm"})
        self.assertEqual([s["tool"] for s in res["calls"]], ["layer_remove", "import_video", "repair", "composite"])
        self.assertEqual([(t, a["id"]) for t, a in self.asked], [("import_video", "rm_draft"), ("repair", "rm_draft_k1")])
        self.assertEqual((self.asked[1][1]["start"], self.asked[1][1]["hold"]), (1, "clean"))
        out = viz.read_video(res["take"])[:, 20:44, 44:52, 0]
        self.assertFalse(((out >= 180) & (out < 220)).any())                      # the person is gone
        del self.asked[:]
        said = {**args, "prompt": "A shaded wall. A chair.", "place": "A shaded wall", "push": ["A chair"], "id": "rw",
                "words": "man"}
        looks = [dict(met=False, score=-1., p=dict(new_thing=.9)), dict(met=True, score=.5, p={})]
        with mock.patch.object(chains, "looked", side_effect=[looks[0], dict(met=False, score=-2., p={})]):
            res = call("remove_by_layers", said)
        self.assertEqual(([a["id"] for t, a in self.asked if t == "repair"], len(res["drawings"])), (["rw_draft_k1"], 1))   # one, unasked
        del self.asked[:]
        said["seeds"] = [0, 1]
        with mock.patch.object(chains, "looked", side_effect=list(looks)) as look:
            res = call("remove_by_layers", said)
        self.assertEqual([a["id"] for t, a in self.asked if t == "repair"], ["rw_draft_k1", "rw_draft_k1_n1"])
        self.assertEqual([(b["phrase"], b["inside"]) for b in self.asked[1][1]["region_bias"]],
                         [("A chair", -4.0), ("A shaded wall", 2.0)])
        self.assertEqual((look.call_count, res["take"], [d["look"]["met"] for d in res["drawings"]], res["look"]["met"]),
                         (2, res["drawings"][1]["video"], [False, True], True))
        self.assertEqual((look.call_args.args[3:5], look.call_args.args[2][0].any()), (("remove", "man"), True))
        with mock.patch.object(chains, "looked", side_effect=[looks[1]]):
            self.assertEqual(len(call("remove_by_layers", said)["drawings"]), 1)          # one passed: no second
        for fill, kept in ((-1.4, "drawing"), (-.4, "fill")):       # both failed: the layers' own fill is looked at too
            with mock.patch.object(chains, "looked", side_effect=[looks[0]] * 2 + [{**looks[0], "score": fill}]):
                res = call("remove_by_layers", said)
            self.assertEqual((res["take"] == res["first"], res["look"]["score"], bool(res["unresolved"])),
                             (kept == "fill", max(fill, -1.), kept == "fill"))
            self.assertIn("each of 2 drawings put" if kept == "fill" else "what was drawn in its place", res["warnings"][-1])
        blurred = [dict(met=met, score=score, p=p, blurred=blur) for met, score, p, blur in (
            (False, .9, dict(new_thing=.9, swapped=.9), True), (False, -.1, dict(new_thing=.9), False), (True, .2, {}, False))]
        for seen, kept in ((blurred[:2], 1), ([blurred[1], blurred[0]], 0), ([blurred[0], blurred[2]], 1)):
            with mock.patch.object(chains, "looked", side_effect=list(seen)):       # fewer defects before a higher score
                res = call("remove_by_layers", {**said, "draw": True})
            self.assertEqual(res["take"], res["drawings"][kept]["video"])
        with mock.patch.object(chains, "looked", side_effect=[looks[0]] * 2):       # a drawing asked for is the one returned
            asked = call("remove_by_layers", {**said, "draw": True})
        self.assertEqual((asked["take"] == asked["first"], asked["look"]["met"], asked["unresolved"]), (False, False, None))
        with mock.patch.object(chains, "looked", return_value=looks[1]) as look:
            left = call("remove_by_layers", {**said, "draw": False})                      # nothing drawn: looked at as well
        self.assertEqual((left["look"]["met"], left["take"], look.call_count), (True, left["first"], 1))

    def test_layer_remove_by_flow_fills_each_frame_from_its_neighbours_under_a_pan_and_has_no_plate(self):
        import cv2
        rng = np.random.default_rng(0)
        wall = np.stack([cv2.GaussianBlur(rng.integers(30, 170, (H, W + 2 * N)).astype(np.float32), (0, 0), 2.0)
                         for _ in range(3)], -1)
        clean = np.stack([wall[:, 2 * i:2 * i + W] for i in range(N)]).astype(np.uint8)   # the picture moves 2 px a frame
        frames = clean.copy()
        there = slice(40, 70)
        frames[there, 20:44, 60:68] = 200                # a person the camera follows, for a while
        self.job("t", frames)
        args = {"source": "t", "query": "person", "camera": "flow", "grow": 6, "feet": 0}
        with self.assertRaisesRegex(ToolError, "no plate to complete"):
            call("layer_remove", {**args, "plate": "plate.png"})
        with self.assertRaisesRegex(ToolError, r"\$\.camera: 'pan' is not one of"):
            call("layer_remove", {**args, "camera": "pan"})
        res = call("layer_remove", args)
        self.assertEqual((res["plate"], "patch" in res, "unknown_region" in res, res["frames"]), (None, False, False, N))
        self.assertEqual(res["unknown_share"], 0.0)
        out = viz.read_video(res["draft"]).astype(int)
        err = lambda x: float(np.abs(x - clean)[there, 20:44, 60:68].mean())
        self.assertLess(err(out), 4)                                               # the wall behind, from other frames
        self.assertFalse((out[there, 20:44, 60:68, 0] >= 180).any())               # the person is gone
        self.assertLess(np.abs(out - frames)[:, :8].max(), 12)                     # nothing far from the hole moves
        still = call("layer_remove", {**args, "camera": "static"})                 # one plate smears a wall that moves
        self.assertGreater(err(viz.read_video(still["draft"]).astype(int)), 1.5 * err(out))

    def test_layer_remove_by_track_and_keys_fills_each_frame_along_the_background_s_motion_and_has_no_plate(self):
        import cv2
        rng = np.random.default_rng(0)
        wall = np.stack([cv2.GaussianBlur(rng.integers(30, 170, (H, W + 2 * N)).astype(np.float32), (0, 0), 2.0)
                         for _ in range(3)], -1)
        clean = np.stack([wall[:, 2 * i:2 * i + W] for i in range(N)]).astype(np.uint8)   # the picture moves 2 px a frame
        frames = clean.copy()
        there = slice(40, 70)
        frames[there, 20:44, 60:68] = 200                # a person the camera follows, for a while
        self.job("t", frames)
        args = {"source": "t", "query": "person", "grow": 6, "feet": 0}
        err = lambda x: float(np.abs(x - clean)[there, 20:44, 60:68].mean())
        for camera in ("track", "keys"):
            with self.assertRaisesRegex(ToolError, f"camera {camera} fills each frame from its neighbours"):
                call("layer_remove", {**args, "camera": camera, "plate": "plate.png"})
        track = call("layer_remove", {**args, "camera": "track"})                  # the motion completed, then followed
        self.assertEqual((track["plate"], track["unknown_share"], track["camera"]), (None, 0.0, "track"))
        got = viz.read_video(track["draft"]).astype(int)
        self.assertLess(err(got), 4)                                               # the wall behind, from other frames
        self.assertFalse((got[there, 20:44, 60:68, 0] >= 180).any())               # the person is gone
        self.assertLess(np.abs(got - frames)[:, :8].max(), 12)                     # nothing far from the hole moves
        held = call("layer_remove", {**args, "camera": "track", "aligned": True})  # the ring's misfit taken out
        self.assertNotEqual(held["draft"], track["draft"])
        self.assertLess(err(viz.read_video(held["draft"]).astype(int)), 4)
        keys = call("layer_remove", {**args, "camera": "keys"})                    # the same key frames, blended
        self.assertEqual((keys["plate"], keys["unknown_share"], keys["camera"]), (None, 0.0, "keys"))
        got = viz.read_video(keys["draft"]).astype(int)
        self.assertLess(err(got), 4)
        self.assertFalse((got[there, 20:44, 60:68, 0] >= 180).any())
        self.assertLess(np.abs(got - frames)[:, :8].max(), 12)
        far = call("layer_remove", {**args, "camera": "keys", "reach": 2})         # far places by track's way
        self.assertNotEqual(far["draft"], keys["draft"])
        self.assertLess(err(viz.read_video(far["draft"]).astype(int)), 4)
        for options, draft in [({"camera": "keys", "reach": 2, "parts": False}, far),
                               ({"camera": "track", "aligned": True}, held)]:
            with mock.patch("freedirector.layers.keyed", side_effect=AssertionError("repeated key fit")), \
                    mock.patch("freedirector.layers.track", side_effect=AssertionError("repeated track fit")):
                chain = call("remove_by_layers", {**args, **options, "flow": "dis"})
            self.assertEqual(chain["take"], draft["draft"])
            self.assertEqual([c["tool"] for c in chain["calls"]], ["layer_remove"])
        flows = [f for f in os.listdir(os.path.join(client.OUT, "layers")) if f.startswith("flows_dis_")]
        self.assertEqual(len(flows), 1)                                            # measured once, kept for both
        auto = call("layer_remove", {**args, "camera": "auto"})                    # auto chooses among its own three
        self.assertEqual(auto["camera"], "track")                                  # a pan of over half the width
        self.assertLess(err(viz.read_video(auto["draft"]).astype(int)), 4)

    def test_layer_remove_by_flow_takes_the_person_out_with_a_mover_elsewhere_in_the_frame(self):
        """Under camera flow each frame's fill is known only inside the hole, so the paste reads no tone round it
        and leaves the fill to the soft blend. A mover anywhere in the frame (a dog trotting along the picture's
        foot, never near the person) made it set in the dog's part of the hole alone, none, and keep the person."""
        import cv2
        rng = np.random.default_rng(3)
        wall = self.wall(W + 2 * N)
        frames = np.stack([wall[:, 2 * i:2 * i + W] for i in range(N)]).astype(np.uint8)
        coat = cv2.GaussianBlur(rng.integers(232, 256, (12, 28)).astype(np.float32), (0, 0), 1.0)
        for i in range(N):
            frames[i, 52:64, i // 4:i // 4 + 28] = coat[..., None]       # grey: the detector's dog
        there = slice(40, 70)
        frames[there, 20:44, 60:68] = 200                # a person the camera follows, for a while
        self.job("t", frames)
        res = call("layer_remove", {"source": "t", "query": "person", "camera": "flow", "grow": 6, "feet": 0,
                                    "movers": ["dog", "person"]})
        self.assertEqual((res["camera"], res["movers"]), ("flow", 1))
        self.assertEqual(len(res["warnings"]), 1)
        self.assertIn("Mover 'person' matched the removal target", res["warnings"][0])
        self.assertFalse((viz.read_video(res["draft"])[there, 20:44, 60:68, 0] >= 180).any())   # the person is gone

    def test_a_letterboxed_clip_s_bars_are_no_background_and_never_in_the_hole(self):

        import cv2
        rng = np.random.default_rng(2)
        tall = np.stack([cv2.GaussianBlur(rng.integers(30, 170, (H + N, W)).astype(np.float32), (0, 0), 2.0)
                         for _ in range(3)], -1)
        frames = np.stack([tall[i:i + H] for i in range(N)]).astype(np.uint8)     # the picture moves up 1 px a frame
        frames[:, :6] = frames[:, -6:] = 0                                        # the letterbox
        frames[30:70, 34:58, 56:72] = 200                                         # a person at the picture's foot
        self.job("t", frames)
        for camera in ("flow", "moving"):
            res = call("layer_remove", {"source": "t", "query": "person", "camera": camera, "grow": 6, "feet": 0})
            out = viz.read_video(res["draft"]).astype(int)
            with np.load(res["masks"]) as m:
                self.assertFalse(m["hole"][:, :6].any() or m["hole"][:, -6:].any(), camera)
            self.assertLess(out[:, -6:].mean(), 3, camera)                              # the bars stay black
            self.assertGreater(out[30:70, 34:58, 56:72].max(-1).min(), 20, camera)     # and stay out of the fill

    def test_an_import_made_without_a_span_gives_its_own_frames(self):
        frames = flat()
        frames[..., 0] = 60 + np.arange(W) * 0.8
        frames[30:60, 20:44, 44:52] = 200                # a person for a while: the other frames show the wall
        path = os.path.join(client.OUT, "clip.mp4")
        os.makedirs(client.OUT, exist_ok=True)
        viz.write_video(path, frames, crf=0)
        self.job("imp", frames, kind="import", path=path, start_s=0.0)                  # no span_s
        res = call("layer_remove", {"source": "imp", "query": "person", "grow": 6, "feet": 0})
        self.assertEqual((res["frames"], res["unknown_share"]), (N, 0.0))
        self.assertFalse((viz.read_video(res["draft"])[30:60, 20:44, 44:52, 0] >= 180).any())

    def test_what_the_object_carries_goes_with_it_under_camera_flow_and_stays_without_carried(self):
        import cv2
        rng = np.random.default_rng(0)
        wall = np.stack([cv2.GaussianBlur(rng.integers(30, 170, (H, W + 2 * N)).astype(np.float32), (0, 0), 2.0)
                         for _ in range(3)], -1)
        frames = np.stack([wall[:, 2 * i:2 * i + W] for i in range(N)]).astype(np.uint8)
        there = slice(40, 70)
        frames[there, 20:44, 60:68] = 200                # a person the camera follows
        frames[there, 24:30, 68:84] = 250                # and the racket in their hand: not a person to the detector
        self.job("t", frames)
        args = {"source": "t", "query": "person", "camera": "flow", "grow": 6, "feet": 0}
        res = call("layer_remove", args)
        self.assertGreater(res["carried_share"], 0)
        inner = slice(44, 66)
        self.assertFalse((viz.read_video(res["draft"])[inner, 24:30, 68:84, 0] >= 200).any())     # gone with them
        bare = call("layer_remove", {**args, "carried": 0})
        self.assertEqual(bare["carried_share"], None)
        self.assertTrue((viz.read_video(bare["draft"])[inner, 26, 80, 0] >= 240).all())            # left floating
        kept = call("layer_remove", {**args, "protect": ["dog"]})                  # named as standing in front: kept
        self.assertTrue((viz.read_video(kept["draft"])[inner, 26, 73:84, 0] >= 240).all())      # but for its 4 px at them
        self.assertFalse((viz.read_video(kept["draft"])[inner, 34:42, 61:67, 0] >= 180).any())     # the person is gone

    def test_under_camera_flow_another_of_its_kind_is_never_the_background_its_hole_takes(self):

        import cv2
        self.per = Two_walkers()
        rng = np.random.default_rng(0)
        wall = np.stack([cv2.GaussianBlur(rng.integers(30, 170, (H, W + N)).astype(np.float32), (0, 0), 2.0)
                         for _ in range(3)], -1)
        frames = np.stack([wall[:, N - i:N - i + W] for i in range(N)]).astype(np.uint8)   # the background slides right
        frames[:60, 20:44, 40:48] = 200                  # the one removed, followed by the camera, then gone
        frames[:, 20:44, 64:72] = 200                    # and another, the camera following him
        self.job("t", frames)
        res = call("layer_remove", {"source": "t", "query": "person", "at": [[0.34, 0.5, 1.0]], "camera": "flow",
                                    "grow": 6, "feet": 0, "steady": 0})       # each frame's fill as its sources give it
        draft = viz.read_video(res["draft"]).astype(int)[..., 0]
        with np.load(res["masks"]) as m:
            hole = m["hole"][:60]
        self.assertGreater(int(hole.sum()), 0)
        self.assertEqual(int((draft[:60][hole] >= 180).sum()), 0)        # none of him in it
        self.assertTrue((draft[:, 20:44, 64:72] >= 180).all())           # and he stays
        inputs = dict(source="t", query="person", at=[[.34, .5, 1.]], camera="flow", grow=6, feet=0, steady=0)
        with mock.patch("freedirector.layers.seen", side_effect=AssertionError("repeated donor fit")):
            self.assertEqual(call("layer_remove", inputs), res)
        pixels = layertools._pixels

        def changed(*args, **kwargs):
            values = pixels(*args, **kwargs).copy()
            if not kwargs.get("at"):
                values[1, 0, 0] ^= True
            return values

        with mock.patch.object(layertools, "_pixels", changed), \
                mock.patch("freedirector.layers.seen", side_effect=RuntimeError("refit required")):
            with self.assertRaisesRegex(RuntimeError, "refit required"):
                call("layer_remove", inputs)

    def test_what_the_object_carries_goes_with_it_under_a_still_camera_when_carried_is_given(self):

        import cv2
        rng = np.random.default_rng(0)
        wall = np.stack([cv2.GaussianBlur(rng.integers(30, 170, (H, W)).astype(np.float32), (0, 0), 2.0)
                         for _ in range(3)], -1)
        frames = np.repeat(wall[None], N, 0).astype(np.uint8)
        for i in range(60):                                  # a person walking right, then out of the picture
            frames[i, 20:44, 4 + 2 * i:12 + 2 * i] = 200
            frames[i, 24:30, 12 + 2 * i:28 + 2 * i] = 250    # the bag in their hand: not a person to the detector
        self.job("t", frames)
        args = {"source": "t", "query": "person", "camera": "static", "grow": 6, "feet": 0}
        res, bare = call("layer_remove", {**args, "carried": 48}), call("layer_remove", args)
        self.assertGreater(res["carried_share"], 0)
        self.assertEqual(bare["carried_share"], None)
        out, left = viz.read_video(res["draft"]), viz.read_video(bare["draft"])
        for i in range(10, 50, 8):
            self.assertFalse((out[i, 25:29, 12 + 2 * i:28 + 2 * i, 0] >= 200).any(), i)  # gone with them
            self.assertTrue((left[i, 25:29, 22 + 2 * i:26 + 2 * i, 0] >= 240).all(), i)  # left floating
            self.assertFalse((out[i, 22:42, 6 + 2 * i:10 + 2 * i, 0] >= 180).any(), i)   # the person is gone

    def walk(self):
        """A dog walks right, its shadow beside it (not under it, where layer_remove's `feet` reach anyway)."""
        frames = flat()
        for i in range(N):
            x = 8 + i * 72 // N
            frames[i, 8:32, x:x + 16] = 255
            frames[i, 20:32, x + 18:x + 42] = 50
        self.job("t", frames)
        return frames

    def test_cast_finds_the_shadow_and_layer_remove_takes_it_out_with_the_subject(self):
        self.walk()
        res = call("cast", {"source": "t", "query": "dog"})
        x = 8 + 60 * 72 // N
        with np.load(res["masks"]) as m:
            self.assertTrue(m["cast"][60, 22:30, x + 20:x + 40].all())
            self.assertFalse(m["cast"][60, :, :x].any() or m["cast"][60, 40:].any())
        self.assertEqual(res["frames_with_cast"], 1.0)
        self.assertGreater(res["cast_vs_subject"], 0.6)
        self.assertGreater(res["detector_part"], 0.6)              # most of it the detector saw
        self.assertEqual((res["frames_without_plate"], len(viz.read_video(res["overlay"]))), (0.0, N))
        cells = torch.load(res["region"]["latent_file"])
        self.assertTrue(cells[18, 1, (x + 30) // 16])              # the shadow's cell, right of the dog's
        args = {"source": "t", "query": "dog", "feet": 0, "grow": 6}
        bare, whole = call("layer_remove", args), call("layer_remove", {**args, "cast": res["masks"]})
        at = (60, slice(22, 30), slice(x + 26, x + 40))
        self.assertLess(viz.read_video(bare["draft"])[at][..., 0].max(), 70)             # the shadow walks on alone
        self.assertLess(np.abs(viz.read_video(whole["draft"])[at].astype(int) - 100).max(), 6)
        self.assertGreater(whole["hole_share"], bare["hole_share"])
        self.assertTrue(torch.load(whole["region"]["latent_file"])[18, 1, (x + 30) // 16])

    def test_a_dark_piece_on_the_side_the_shadow_does_not_fall_to_is_no_cast_unless_the_reading_leaves_it_in(self):
        frames = self.walk()                                       # the shadow falls to the dog's right
        for i in range(50, 56):
            x = 8 + i * 72 // N
            frames[i, 20:32, x - 12:x - 4] = 50                    # something dark at its left for a few frames
        self.job("u", frames)
        at = (52, slice(22, 30), slice(8 + 52 * 72 // N - 10, 8 + 52 * 72 // N - 6))
        plain = call("cast", {"source": "u", "query": "dog", "reading": []})
        read = call("cast", {"source": "u", "query": "dog"})
        with np.load(plain["masks"]) as a, np.load(read["masks"]) as b:
            self.assertTrue(a["cast"][at].all() and not b["cast"][at].any())
            x = 8 + 60 * 72 // N
            self.assertTrue(b["cast"][60, 22:30, x + 20:x + 40].all())      # the shadow itself stays
        self.assertEqual((read["refused"], "followed" in read), (False, False))
        old = call("cast", {"source": "u", "query": "dog", "reading": list(layertools.READINGS)})
        self.assertEqual(old["followed"], "the subject's")         # it moves over the ground with the dog
        self.assertNotEqual(old["masks"], read["masks"])

    def test_a_shadow_that_never_leaves_its_place_is_lifted_and_asks_the_model_for_nothing(self):
        frames = flat()
        frames[:, 8:32, 40:56] = 255                    # a dog that stands still
        frames[:, 20:32, 58:84] = 50                    # and its shadow beside it
        self.job("t", frames)
        masks = call("cast", {"source": "t", "query": "dog"})["masks"]
        args = {"source": "t", "query": "dog", "feet": 0, "grow": 6, "cast": masks}
        filled, lifted = call("layer_remove", {**args, "shadow": "fill"}), call("layer_remove", args)
        self.assertEqual((filled["lifted_share"], lifted["lifted_share"] > 0.02), (0.0, True))
        self.assertLess(lifted["unknown_share"], 0.7 * filled["unknown_share"])     # the dog's place only
        at = (5, slice(24, 29), slice(70, 80))                     # the shadow's body, inside its drawn-in edge
        self.assertLess(np.abs(viz.read_video(lifted["draft"])[at].astype(int) - 100).max(), 8)
        with np.load(lifted["masks"]) as m:                         # filled from the lifted frames' plate: known
            self.assertTrue(m["hole"][at].all() and not m["unknown"][at].any())

    def test_composite_takes_the_edit_on_the_cast_too(self):
        frames = self.walk()
        edit = frames.copy()
        edit[frames[..., 0] == 255] = (240, 40, 40)                # the new dog
        edit[frames[..., 0] == 50] = (20, 20, 60)                  # and its shadow, drawn again
        os.makedirs(client.OUT, exist_ok=True)
        path = os.path.join(client.OUT, "edit.mp4")
        viz.write_video(path, edit, crf=0)
        masks = call("cast", {"source": "t", "query": "dog"})["masks"]
        x = 8 + 60 * 72 // N
        at = (60, 26, x + 30)
        args = {"edited": path, "original": "t", "take": ["dog"]}
        self.assertLess(np.abs(viz.read_video(call("composite", args)["video"])[at].astype(int) - 50).max(), 8)
        out = viz.read_video(call("composite", {**args, "cast": [masks]})["video"])[at].astype(int)
        self.assertLess(np.abs(out - (20, 20, 60)).max(), 10)
        with self.assertRaisesRegex(ToolError, "cast: no masks at"):
            call("composite", {**args, "cast": [os.path.join(client.OUT, "none.npz")]})

    def test_layer_remove_validates_cast_before_detection_and_handles_malformed_masks(self):
        frames = flat()
        frames[:, 8:32, 40:56] = 255                    # white dog
        frames[:, 20:32, 58:84] = 50                    # shadow beside it
        frames[:, 20:32, 66:74] = 200                   # foreground person over part of shadow
        self.job("t", frames)
        os.makedirs(client.OUT, exist_ok=True)
        bad_cases = []

        missing = os.path.join(client.OUT, "missing_cast.npz")
        bad_cases.append(("missing", missing, "cast: no masks at"))

        corrupt = os.path.join(client.OUT, "corrupt.npz")
        with open(corrupt, "wb") as f:
            f.write(b"not a zip")
        bad_cases.append(("corrupt", corrupt, "cannot read masks"))

        npy_file = os.path.join(client.OUT, "array.npy")
        np.save(npy_file, np.zeros((N, H, W), bool))
        bad_cases.append(("npy", npy_file, "not a cast .npz"))

        no_key = os.path.join(client.OUT, "no_key.npz")
        np.savez_compressed(no_key, other=np.zeros((N, H, W), bool))
        bad_cases.append(("no_key", no_key, "no 'cast'"))

        for label, arr in (
            ("rank0", np.array(True)),
            ("rank1", np.zeros((N,), bool)),
            ("rank2", np.zeros((H, W), bool)),
            ("rank4", np.zeros((N, H, W, 1), bool)),
        ):
            p = os.path.join(client.OUT, f"{label}.npz")
            np.savez_compressed(p, cast=arr)
            bad_cases.append((label, p, "expected 3D"))

        wrong_hw = os.path.join(client.OUT, "wrong_hw.npz")
        np.savez_compressed(wrong_hw, cast=np.zeros((N, H + 2, W), bool))
        bad_cases.append(("wrong_hw", wrong_hw, f"the clip {W}x{H}, {N}"))

        short_n = os.path.join(client.OUT, "short_n.npz")
        np.savez_compressed(short_n, cast=np.zeros((N - 1, H, W), bool))
        bad_cases.append(("short_n", short_n, f"{N - 1} frames"))

        # Malformed cast masks fail with concise ToolError before any target, exclusion or mover tracking.
        for label, path, pattern in bad_cases:
            with self.subTest(case=label), \
                    mock.patch.object(layertools, "_pixels") as pixels, \
                    mock.patch.object(layertools, "_picked") as picked, \
                    mock.patch.object(layertools, "_union") as union:
                with self.assertRaisesRegex(ToolError, pattern):
                    call("layer_remove", {"source": "t", "query": "dog", "protect": ["post"],
                                          "movers": ["van"], "cast": path})
                pixels.assert_not_called()
                picked.assert_not_called()
                union.assert_not_called()

        # dry_run does no cast file I/O; creating the cast file afterwards works cleanly.
        late = os.path.join(client.OUT, "late_cast.npz")
        with mock.patch.object(layertools, "_cast_of", wraps=layertools._cast_of) as cast_loader:
            preview = call("layer_remove", {"source": "t", "query": "dog", "feet": 0, "cast": late}, dry_run=True)
            self.assertTrue(preview["dry_run"])
            cast_loader.assert_not_called()

        # Valid longer mask (prefix slicing), reflection -> shadow='fill', exclusion masking, and single load.
        longer = np.zeros((N + 5, H, W), bool)
        longer[:, 20:32, 58:84] = True
        np.savez_compressed(late, cast=longer, kind="reflection")
        with mock.patch.object(layertools, "_cast_of", wraps=layertools._cast_of) as cast_loader:
            refl = call("layer_remove", {"source": "t", "query": "dog", "feet": 0, "grow": 6,
                                         "protect": ["person"], "protect_mode": "exact", "cast": late})
            cast_loader.assert_called_once()
        self.assertEqual(refl["lifted_share"], 0.0)        # reflection forces shadow='fill'
        with np.load(refl["masks"]) as m:
            self.assertTrue(m["hole"][5, 25, 80])          # cast pixel outside foreground is in hole
            self.assertFalse(m["hole"][5, 25, 70])         # foreground exclusion keeps protected pixel out

        # Compatibility with older valid cast archives that omit 'kind' (defaults to 'shadow').
        old_style = os.path.join(client.OUT, "old_cast.npz")
        np.savez_compressed(old_style, cast=longer[:N])
        with mock.patch.object(layertools, "_cast_of", wraps=layertools._cast_of) as cast_loader:
            lifted = call("layer_remove", {"source": "t", "query": "dog", "feet": 0, "grow": 6, "cast": old_style})
            cast_loader.assert_called_once()
        self.assertGreater(lifted["lifted_share"], 0.02)

    def test_draft_tint_paints_the_reflection_and_its_region_covers_it(self):
        frames = flat()
        frames[:, 4:28, 64:96] = 255                    # a white dog standing still
        frames[:, 30:46, 64:96] = 150                   # its pale reflection in the floor under it
        self.job("t", frames)
        mirror = call("cast", {"source": "t", "query": "dog", "kind": "reflection"})
        self.assertEqual(mirror["frames_with_cast"], 1.0)           # no plate under a subject that stays: the detector's
        plain = call("draft_tint", {"source": "t", "query": "dog", "rgb": [0.9, 0.1, 0.1], "select": "all"})
        res = call("draft_tint", {"source": "t", "query": "dog", "rgb": [0.9, 0.1, 0.1], "select": "all",
                                  "cast": mirror["masks"]})
        self.assertNotEqual(plain["draft"], res["draft"])
        at = (5, 38, 80)
        self.assertEqual(viz.read_video(plain["draft"])[at].tolist(), [150, 150, 150])
        r, g, _ = viz.read_video(res["draft"])[at].astype(int)
        self.assertTrue(r > g + 30 and g < 130, (r, g))             # reddened, by its own brightness
        row = lambda out: torch.load(out["region"]["latent_file"])[1, 2, 4:6].tolist()
        self.assertEqual((row(plain), row(res)), ([False, False], [True, True]))

    @staticmethod
    def wall(width, lo=30, hi=170, seed=0):
        """A textured wall `width` px wide, of which each frame shows a window."""
        import cv2
        rng = np.random.default_rng(seed)
        return np.stack([cv2.GaussianBlur(rng.integers(lo, hi, (H, width)).astype(np.float32), (0, 0), 2.0)
                         for _ in range(3)], -1)

    def test_camera_auto_goes_by_how_far_the_picture_moved_and_whether_one_plate_fits_round_the_hole(self):
        """A rider's clip: the camera follows the rider over 15.7 widths of picture and one plate came out
        smeared. camera auto takes static for a still camera, track for a picture that moves by more than half its
        width either way from the middle frame, and for a smaller move track only where one plate is off round the
        hole (a post nearer than the wall slides past it), moving where it fits; each with what it went by."""
        hole = np.zeros((N, H, W), bool)
        hole[:, 20:44, 56:72] = True                             # an object the camera keeps in the middle
        moved = lambda off: np.stack([np.array([[1, 0, off[i] - off[N // 2]], [0, 1, 0], [0, 0, 1.0]])
                                      for i in range(N)])        # each frame's matrix to the middle frame
        wall = self.wall(W + 2 * N)
        windows = lambda off: np.stack([wall[:, o:o + W] for o in off]).astype(np.uint8)
        still = [0] * N
        self.assertEqual(layertools._camera("auto", windows(still), hole, hole, hole, moved(still)),
                         ("static", None, {"camera": "static", "travel_px": 0.0}))
        pan = [2 * i for i in range(N)]
        mode, cam, facts = layertools._camera("auto", windows(pan), hole, hole, hole, moved(pan))
        self.assertEqual((mode, facts), ("track", {"camera": "track", "travel_px": 124.0}))   # 62 frames of 2 px
        self.assertEqual(layertools._camera("flow", windows(still), hole, hole, hole, None)[0], "flow")  # as asked
        slow = [i // 2 for i in range(N)]
        mode, _, facts = layertools._camera("auto", windows(slow), hole, hole, hole, moved(slow))
        self.assertEqual((mode, facts["travel_px"], facts["misfit_share"]), ("moving", 31.0, 0.0))
        frames, post = windows(slow), self.wall(24, 10, 60, seed=1)
        for i in range(N):                                       # a post nearer than the wall: 1 px a frame
            x = 52 + N // 2 - i
            lo, hi = max(x, 0), min(x + 24, W)
            frames[i, :, lo:hi] = post[:, lo - x:hi - x]
        mode, _, facts = layertools._camera("auto", frames, hole, hole, hole, moved(slow))
        self.assertEqual(mode, "track")
        self.assertGreater(facts["misfit_share"], layertools.MISFIT)
        self.assertEqual(layertools._camera("auto", frames, hole, hole, hole, moved(slow), "plate.png")[0], "moving")

    def test_camera_auto_takes_track_where_one_plate_cannot_hold_keeping_the_matrices_it_went_by(self):
        """Where one plate cannot hold (here a pan of more than half the picture's width) camera auto takes track,
        not flow, and keeps the matrices it measured for track to follow the background along; a shot given a
        completed plate stays moving however far it pans, and a camera asked for is taken as asked."""
        hole = np.zeros((N, H, W), bool)
        hole[:, 20:44, 56:72] = True
        pan = [2 * i for i in range(N)]
        cam = np.stack([np.array([[1, 0, pan[i] - pan[N // 2]], [0, 1, 0], [0, 0, 1.0]]) for i in range(N)])
        wall = self.wall(W + 2 * N)
        frames = np.stack([wall[:, o:o + W] for o in pan]).astype(np.uint8)
        mode, kept, facts = layertools._camera("auto", frames, hole, hole, hole, cam)
        self.assertEqual((mode, facts), ("track", {"camera": "track", "travel_px": 124.0}))
        self.assertIs(kept, cam)
        self.assertEqual(layertools._camera("auto", frames, hole, hole, hole, cam, "plate.png")[:2], ("moving", cam))
        for asked in ("static", "moving", "flow", "track", "keys"):
            mode, _, facts = layertools._camera(asked, frames, hole, hole, hole, cam)
            self.assertEqual((mode, facts), (asked, {"camera": asked, "travel_px": 124.0}))

    def test_layer_remove_says_the_camera_auto_took_and_carries_by_default_under_track(self):
        wall = self.wall(W + 2 * N)
        frames = np.stack([wall[:, 2 * i:2 * i + W] for i in range(N)]).astype(np.uint8)
        frames[40:70, 20:44, 60:68] = 200                # a person the camera follows, for a while
        self.job("pan", frames)
        args = {"query": "person", "camera": "auto", "grow": 6, "feet": 0}
        res = call("layer_remove", {**args, "source": "pan"})
        self.assertEqual((res["camera"], res["plate"], "misfit_share" in res), ("track", None, False))
        self.assertGreater(res["travel_px"], W / 2)
        self.assertIsNotNone(res["carried_share"])               # track's default reach, used
        self.assertFalse((viz.read_video(res["draft"])[44:66, 20:44, 60:68, 0] >= 180).any())
        still = flat()
        still[..., 0] = 60 + np.arange(W) * 0.8
        still[30:60, 20:44, 44:52] = 200
        self.job("still", still)
        res = call("layer_remove", {**args, "source": "still"})
        self.assertEqual((res["camera"], res["carried_share"]), ("static", None))
        self.assertLessEqual(res["travel_px"], layertools.STILL_PX)
        with mock.patch("freedirector.layers.motion", side_effect=AssertionError("repeated camera fit")):
            for job in ("still", "pan"):
                result = call("layer_remove", dict(args, source=job))
                self.assertEqual(result["camera"], "track" if job == "pan" else "static")

    def test_remove_by_layers_under_track_or_flow_draws_what_no_frame_shows_on_its_draft_only_when_asked(self):
        """Under camera track (auto's choice for a picture that moves by more than half its width) or flow there is
        no plate to complete: what no frame shows (here a poster the camera pans with, never off the wall) is drawn
        by a repair of the draft imported, and only those pixels are set into the draft, the rest staying the frames'
        own. draw=False draws nothing and needs no prompt: the take is the draft, where no frame shows in
        unresolved."""
        wall = self.wall(W + 2 * N)
        frames = np.stack([wall[:, 2 * i:2 * i + W] for i in range(N)]).astype(np.uint8)
        for i in range(N):                                       # on the wall, so it moves with it: 2 px a frame
            x = 160 - 2 * i
            frames[i, 20:44, max(x, 0):max(x + 8, 0)] = 200
        self.job("t", frames)
        self.worker(drawn=np.full((N, H, W, 3), 90, np.uint8))
        args = {"source": "t", "query": "person", "grow": 6, "feet": 0, "carried": 0}
        for camera, took, name in (("auto", "track", "rm"), ("flow", "flow", "rf")):
            with self.subTest(camera=camera):
                del self.asked[:]
                with self.assertRaisesRegex(ToolError, "give prompt") as caught:
                    call("remove_by_layers", {**args, "camera": camera})
                partial = caught.exception.partial
                self.assertTrue(os.path.isfile(partial["draft"]))
                self.assertEqual((partial["source"], partial["camera"]), ("t", took))
                self.assertIn("unknown_region", partial)
                self.assertFalse(self.asked)
                with mock.patch("freedirector.layers.seen", side_effect=AssertionError("repeated donor scan")), \
                        mock.patch("freedirector.layers.track", side_effect=AssertionError("repeated track fit")):
                    left = call("remove_by_layers", {**args, "camera": camera, "draw": False})
                    res = call("remove_by_layers", {**args, "camera": camera, "prompt": "A wall.", "id": name})
                self.assertEqual(([s["tool"] for s in left["calls"]], left["take"], left["camera"],
                                  left["unresolved"]["unknown_region"], left["unresolved"]["share_of_hole"]),
                                 (["layer_remove"], partial["draft"], took, partial["unknown_region"],
                                  round(1 - left["behind_seen"], 4)))
                self.assertEqual(res["first"], partial["draft"])
                self.assertEqual([s["tool"] for s in res["calls"]],
                                 ["layer_remove", "import_video", "repair", "composite"])
                (_, imp), (_, rep) = self.asked                  # draw=False asked the worker nothing
                self.assertEqual((imp["id"], imp["frames"], rep["id"], rep["source"], rep["mask"]["feather"]),
                                 (f"{name}_draft", N, f"{name}_draft_k1", f"{name}_draft", 1))
                self.assertEqual((res["camera"], res["drawings"][0]["job"], res["take"]),
                                 (took, f"{name}_draft_k1", res["drawings"][0]["video"]))
                out, draft = viz.read_video(res["take"]).astype(int), viz.read_video(res["first"]).astype(int)
                self.assertLess(np.abs(out[50, 26:38, 62:66] - 90).max(), 6)                # drawn where no frame shows
                self.assertLess(np.abs(out[50, :, :40] - draft[50, :, :40]).mean(), 2)      # the frames' own elsewhere

    def test_under_flow_what_no_frame_shows_in_no_latent_cell_stays_the_blur_and_is_no_region(self):
        """What no frame shows comes back as unknown_region only where it holds a latent cell, its file read as the
        worker reads it: a few stray pixels made a region of none, and remove_by_layers imported the draft for a
        repair the worker refuses. They stay the draft's blur, and the take is the draft."""
        from freedirector import layers
        wall = self.wall(W + 2 * N)
        frames = np.stack([wall[:, 2 * i:2 * i + W] for i in range(N)]).astype(np.uint8)
        frames[40:70, 20:44, 60:68] = 200                # a person the camera follows, for a while
        self.job("t", frames)
        self.worker()
        args = {"source": "t", "query": "person", "camera": "flow", "grow": 6, "feet": 0}
        seen = layers.seen

        def blind(rows, cols):                           # in frame 50, no other frame shows the wall there
            def partly(*a, **k):
                fill, known, source = seen(*a, **k)
                known[50, rows, cols] = False
                return fill, known, source
            return mock.patch.object(layers, "seen", partly)

        with blind(slice(30, 32), slice(62, 64)):        # four pixels of one cell
            res = call("layer_remove", args)
            with np.load(res["masks"]) as m:
                self.assertEqual(int(m["unknown"].sum()), 4)
            self.assertEqual({"unknown_region", "unknown_masks"} & set(res), set())
            taken = call("remove_by_layers", args)
        self.assertEqual(([c["tool"] for c in taken["calls"]], taken["take"], self.asked),
                         (["layer_remove"], taken["first"], []))
        # The second mock changes the donor algorithm while every real input stays identical.
        from freedirector.harness.composition import removal
        with mock.patch.dict(removal._recent, clear=True), blind(slice(26, 38), slice(56, 72)):
            res = call("layer_remove", args)
        self.assertTrue(latent_frames_with_cells(res["unknown_region"]) and "unknown_masks" in res)

    def test_remove_by_layers_finds_the_cast_first_and_its_knobs_go_to_layer_remove_only_when_given(self):
        self.walk()
        self.worker(drawn=flat())
        args = {"source": "t", "query": "dog", "feet": 0, "grow": 6, "prompt": "A floor.", "id": "rc"}
        res = call("remove_by_layers", {**args, "cast": "shadow", "protect": ["person"], "steady": 0})
        found, removed = (c["arguments"] for c in res["calls"][:2])
        self.assertEqual([c["tool"] for c in res["calls"][:2]], ["cast", "layer_remove"])
        self.assertEqual((found["kind"], found["all"], found["camera"]), ("shadow", True, "static"))
        self.assertEqual((removed["cast"], removed["protect"], removed["steady"]),
                         (res["cast"]["masks"], ["person"], 0))
        self.assertEqual(res["cast"]["frames_with_cast"], 1.0)
        x = 8 + 60 * 72 // N
        at = (60, slice(22, 30), slice(x + 26, x + 40))
        self.assertLess(np.abs(viz.read_video(res["take"])[at].astype(int) - 100).max(), 6)   # the shadow is gone
        given = call("remove_by_layers", {**args, "cast": res["cast"]["masks"]})          # a cast call's masks
        self.assertEqual((given["calls"][0]["tool"], "cast" in [c["tool"] for c in given["calls"]]),
                         ("layer_remove", False))
        plain = call("remove_by_layers", args)["calls"][0]["arguments"]
        self.assertEqual(set(plain) & {"carried", "protect", "steady", "cast", "shadow", "pick", "also",
                                       "others", "parts", "flow", "reach", "aligned"}, set())

    def test_chain_shares_instance_selection_but_not_camera_reach_with_cast(self):
        selection = dict(pick="surest", also=["rider"], others=False)
        motion = dict(camera="keys", parts=True, reach=3, flow="dis", protect=["post"], protect_mode="exact")
        # Keep the real registry, validation and step recorder. No detector or worker required.
        def result(name, args):
            if name == "cast":
                return dict(masks="cast.npz", overlay="preview", cast_share=0, cast_vs_subject=0, frames_with_cast=0)
            return dict(draft="out.mp4", unknown_share=0, masks="subject.npz", plate=None)

        with mock.patch.object(chains, "call", side_effect=result):
            out = call("remove_by_layers", dict(source="t", query="horse", cast="shadow", **selection, **motion))
        found, erased = (step["arguments"] for step in out["calls"])
        for args in (found, erased):
            self.assertEqual({k: args[k] for k in selection}, selection)
        self.assertEqual(found["camera"], "moving")
        self.assertFalse({"reach", "parts", "flow", "protect", "protect_mode"} & found.keys())
        self.assertEqual({k: erased[k] for k in motion}, motion)
        self.assertEqual(erased["cast"], "cast.npz")

    def test_remove_by_layers_drawing_nothing_takes_its_first_draft_and_names_what_no_frame_shows(self):
        """draw=False: remove_by_layers stops after its cast and layer_remove though a prompt is given, its take the
        first draft, and names what no frame shows in unresolved (its share of the place, the masks, the unknown
        region a drawing would take); nothing is imported, repaired or set in. With every pixel
        seen unresolved is None, and a dry run lists only the cast and layer_remove."""
        region = dict(latent_file="hole.pt")
        patch = dict(video="patch.mp4", mask=dict(latent_file="p.pt"), state="s.npz")
        drafted = dict(draft="first.mp4", masks="subject.npz", plate=None, unknown_share=.04, behind_seen=.7,
                       camera="track", travel_px=140.)
        first, asked = {}, []

        # The real registry and step recorder, no detector or worker: any drawing step fails the test.
        def result(name, args):
            asked.append(name)
            if name == "cast":
                return dict(masks="cast.npz", overlay="preview", cast_share=.1, cast_vs_subject=.2, frames_with_cast=.9)
            if name == "layer_remove":
                return dict(first)
            raise AssertionError(f"{name}: draw=False draws nothing")

        args = dict(source="t", query="horse", camera="auto", cast="shadow", prompt="A field.", id="rm", draw=False)
        cases = [(dict(unknown_region=region, unknown_masks="unknown.npz", patch=[None, patch]),
                  dict(unknown_region=region, unknown_masks="unknown.npz")),
                 (dict(unknown_share=0., behind_seen=1., patch=None), None)]                  # every pixel seen
        for left, named in cases:
            with self.subTest(left=sorted(left)):
                first.clear()
                first.update(drafted, **left)
                del asked[:]
                with mock.patch.object(chains, "call", side_effect=result):
                    out = call("remove_by_layers", args)
                unresolved = named and dict(share_of_hole=.3, unknown_share=.04, masks="subject.npz", **named)
                self.assertEqual((asked, [step["tool"] for step in out["calls"]]), (["cast", "layer_remove"],) * 2)
                self.assertEqual((out["take"], out["first"], out["masks"], out["plate"], out["camera"],
                                  out["cast"]["masks"], out["unresolved"]),
                                 ("first.mp4", "first.mp4", "subject.npz", None, "track", "cast.npz", unresolved))
                self.assertNotIn("drawings", out)
        self.assertEqual(call("remove_by_layers", args, dry_run=True)["steps"], ["cast", "layer_remove"])
        self.assertEqual(call("remove_by_layers", dict(args, cast=None), dry_run=True)["steps"], ["layer_remove"])
        self.assertGreater(len(call("remove_by_layers", dict(args, draw=True), dry_run=True)["steps"]), 2)

    def test_a_finished_edit_is_looked_at_round_its_object_beside_the_original(self):
        """check_edit: the pictures cut round the tracked object at a few moments it is shown in, a new look's at one
        size; the new object's path read beside the old one's; no judge running, no verdict."""
        frames = flat()
        frames[:, 20:44, 44:52] = 200                       # a person standing there
        self.job("t", frames)
        edited = os.path.join(client.OUT, "edited.mp4")
        os.makedirs(client.OUT, exist_ok=True)
        viz.write_video(edited, np.where(frames == 200, 200, 160).astype(np.uint8), crf=0)
        asked = []

        def judge(rows):
            asked.append(rows)
            return [.9 if "Does the second image show" in q or "complete, sharp" in q or "empty in" in q
                    or "removal clean" in q else .1 for _, q in rows]
        args = dict(source="t", edited=edited, words="the person")
        with mock.patch("freedirector.runtime.servers.encoders", return_value=["x"]), mock.patch.object(tools, "_judge_group", judge):
            res = call("check_edit", dict(args, change="replace", phrase="a robot", query="person", new_query="person"))
            self.assertEqual((res["met"], res["path"]["met"], res["score"], len(res["pictures"]), len(asked[0])),
                             (True, True, 1.6, 3, 12))
            from PIL import Image
            before, after = map(Image.open, res["pictures"][0])
            self.assertEqual((max(before.size), before.size), (640, after.size))
            self.assertGreater(np.asarray(after).mean(), np.asarray(before).mean())
            res = call("check_edit", dict(args, change="remove", query="person"))
            self.assertEqual((res["met"], res["check"], len(res["pictures"])), (True, "place", 4))
            # An identical/unchanged video must never pass check_edit even if the judge says yes.
            same = os.path.join(client.OUT, "same.mp4")
            viz.write_video(same, frames, crf=0)
            noop = call("check_edit", dict(source="t", edited=same, words="the person", change="recolor", phrase="red", query="person"))
            self.assertIs(noop["met"], False)
            self.assertTrue(noop["no_change"])
            # Padded working tail frames must never be sampled in seen_at or pictures.
            rec_path = os.path.join(client.job_dir("t"), "record.json")
            with open(rec_path) as fh:
                rec = json.load(fh)
            rec["job"].update(kind="import", path=same)
            rec["tail_frames"] = 4
            with open(rec_path, "w") as fh:
                json.dump(rec, fh)
            clipped = call("check_edit", dict(args, change="recolor", phrase="red", query="person"))
            self.assertTrue(all(f < len(frames) - 4 for f, _ in clipped["seen_at"]))
            with mock.patch.object(verify, "check_path", return_value=dict(met=False, furthest=.8)):
                res = call("check_edit", dict(args, change="replace", phrase="a robot", query="person", new_query="car"))
            self.assertIs(res["met"], False)
            for bad in (dict(change="remove", phrase="a robot"), dict(change="recolor")):
                with self.assertRaisesRegex(ToolError, "every change but a removal"):
                    call("check_edit", dict(args, query="person", **bad))
        with mock.patch("freedirector.runtime.servers.encoders", return_value=[]):
            res = call("check_edit", dict(args, change="remove", query="person"))
            self.assertEqual((res["met"], res["p"], "freedirector up" in res["why"]), (None, {}, True))

    def test_what_an_object_stands_on_is_no_cast_of_it(self):

        def result(name, args):
            if name == "cast":
                return dict(masks="cast.npz", overlay="o.mp4", cast_share=.21, cast_vs_subject=1.68, frames_with_cast=1.)
            self.took = args.get("cast")
            return dict(draft="first.mp4", masks="subject.npz", plate=None, unknown_share=0., behind_seen=1.,
                        warnings=["one"])
        args = dict(source="t", query="bottle", cast="shadow", draw=False)
        with mock.patch.object(chains, "call", side_effect=result):
            out = call("remove_by_layers", args)
            self.assertEqual((self.took, "cast" in out, out["warnings"][0]), (None, False, "one"))
            self.assertIn("1.68 times its own size", out["warnings"][1])
            call("remove_by_layers", dict(args, cast="cast.npz"))
        self.assertEqual(self.took, "cast.npz")

    def test_cast_takes_camera_auto_as_layer_remove_reads_a_still_camera_and_remove_by_layers_passes_it_on(self):

        from freedirector import layers
        self.walk()
        wall = self.wall(W + N)[..., :1].repeat(3, -1)                            # grey: no detector's level
        pan = np.stack([wall[:, i:i + W] for i in range(N)]).astype(np.uint8)     # the picture moves 1 px a frame
        for i in range(N):
            x = 8 + i * 72 // N
            pan[i, 8:32, x:x + 16] = 255
            pan[i, 20:32, x + 18:x + 42] = 50
        self.job("pan", pan)
        homography = {}
        for source in ("t", "pan"):
            for camera in ("static", "moving", "auto"):
                with mock.patch.object(layers, "plate", wraps=layers.plate) as plate:
                    call("cast", {"source": source, "query": "dog", "camera": camera})
                homography[source, camera] = plate.call_args.args[2] is not None
        self.assertEqual(homography, {("t", "static"): False, ("t", "moving"): True, ("t", "auto"): False,
                                      ("pan", "static"): False, ("pan", "moving"): True, ("pan", "auto"): True})
        self.worker(drawn=flat())
        res = call("remove_by_layers", {"source": "t", "query": "dog", "feet": 0, "grow": 6, "camera": "auto",
                                        "cast": "shadow", "prompt": "A floor.", "id": "ra"})
        self.assertEqual([(c["tool"], c["arguments"]["camera"]) for c in res["calls"][:2]],
                         [("cast", "auto"), ("layer_remove", "auto")])
        self.assertEqual(res["camera"], "static")

    def test_a_kept_look_alike_keeps_its_shadow_without_at_or_when_the_tracker_runs_onto_it(self):

        frames = flat()
        for x in (8, 72):                                  # two dogs standing still, each with its shadow beside it
            frames[:, 8:32, x:x + 16] = 255
            frames[:, 20:32, x + 18:x + 42] = 50
        self.worker(drawn=flat())
        right, left = [[0.63, 0.3, 2.0]], [[0.13, 0.3, 2.0]]
        for name, per, at in (("n", Two_walkers(), {}), ("b", Bleeding(), {"at": right})):
            self.per = per
            self.job(name, frames)
            with self.subTest(at=at):
                res = call("remove_by_layers", {"source": name, "query": "dog", "feet": 0, "grow": 6, "cast": "shadow",
                                                "keep": left, "prompt": "A floor.", "id": f"k{name}", **at})
                take = viz.read_video(res["take"]).astype(int)[..., 0]
                self.assertLess(np.abs(take[:, 22:30, 30:46] - 50).max(), 8)      # the kept one's shadow stays
                self.assertGreater(take[:, 12:28, 12:20].min(), 240)              # and so does the dog
                self.assertLess(np.abs(take[:, 22:30, 94:110] - 100).max(), 8)    # the one taken out's shadow goes
                found = call("cast", {"source": name, "query": "dog", "all": True, "keep": left, **at})
                with np.load(found["masks"]) as m:
                    self.assertFalse(m["cast"][:, :, :W // 2].any() or m["subject"][:, :, :W // 2].any())
                    self.assertTrue(m["cast"][:, 22:30, 92:112].all())

    def test_distinct_points_on_same_instance_diagnose_explicit_keep_not_detector_miss(self):
        frames = flat()
        frames[:, 8:32, 8:24] = 255                        # one dog on the left (x in [8, 24))
        self.per = Two_walkers()
        self.job("same", frames)
        # Distinct numeric triples that both land inside the same left dog: passes input check, collides at track time.
        at, keep = [[0.11, 0.3, 2.0]], [[0.15, 0.3, 2.0]]
        for tool in ("cast", "layer_remove", "remove_by_layers"):
            with self.subTest(case="collision", tool=tool), \
                    self.assertRaisesRegex(ToolError, r"explicit `keep` track.*re-anchor") as cm:
                call(tool, {"source": "same", "query": "dog", "at": at, "keep": keep})
            self.assertNotIn("the detector finds no", str(cm.exception))
        # True empty detector miss (even with keep provided) still reports a genuine miss.
        for tool in ("cast", "layer_remove"):
            with self.subTest(case="miss", tool=tool), \
                    self.assertRaisesRegex(ToolError, r"^the detector finds no 'bicycle' in same"):
                call(tool, {"source": "same", "query": "bicycle", "at": at, "keep": keep})

    def test_restyle_by_draft_paints_and_sets_in_the_reflection_it_is_given(self):
        frames = flat()
        frames[:, 4:28, 64:96] = 255                    # a white dog standing still
        frames[:, 30:46, 64:96] = 150                   # its pale reflection in the floor under it
        self.job("t", frames)
        self.worker()
        os.makedirs(client.OUT, exist_ok=True)
        mirror = call("cast", {"source": "t", "query": "dog", "kind": "reflection"})["masks"]
        res = call("restyle_by_draft", {"source": "t", "query": "dog", "rgb": [0.95, 0.1, 0.1], "prompt": "A red dog.",
                                        "phrase": "red dog", "new_query": "dog", "id": "rr", "cast": mirror})
        tint, set_in = (c["arguments"] for c in res["calls"] if c["tool"] in ("draft_tint", "composite"))
        self.assertEqual((tint["cast"], set_in["subjects"][0]["cast"]), (mirror, [mirror]))
        r, g, _ = viz.read_video(res["take"])[5, 38, 80].astype(int)
        self.assertTrue(r > g + 30, (r, g))                        # the reflection reddened in the take


@unittest.skipUnless(CV2, "the layer tools need OpenCV: pip install freedirector[layers]")
class WholeObject(Jobs, unittest.TestCase):
    """A whole-object replacement and recolour of a two-colour car behind a post: the real draft and compositor on
    stand-in tracks, and a stand-in worker whose repair re-rendered everything it was given."""

    def setUp(self):
        super().setUp()
        frames = flat()
        self.post = np.zeros((N, H, W), bool)
        self.post[:, 4:60, 56:68] = True
        self.old = np.zeros_like(self.post)
        self.old[:, 10:50, 20:100] = True
        self.old &= ~self.post
        frames[:, 10:36, 20:100] = 30
        frames[:, 10:36, 20:100, 0] = np.linspace(170, 220, 26).astype(np.uint8)[:, None]   # a lit red body
        frames[:, 36:50, 20:100] = (30, 40, 200)                                              # over a blue foot
        frames[self.post] = 60
        self.job("t", frames)
        self.new = np.zeros_like(self.post)
        self.new[:, 14:32, 30:52] = True                       # a smaller new object in the old one's place
        drawn = np.full_like(frames, 110)
        drawn[self.new] = (40, 190, 60)
        drawn[self.post] = 90
        self.worker(drawn)
        tracks = {"car": self.old, "post": self.post}
        for name, fake in (("_pixels", lambda key, frames, query, *a, **k: tracks[query].copy()),
                           ("_whole", lambda key, frames, query, *a, **k: self.new.copy())):
            patch = mock.patch.object(layertools, name, side_effect=fake)
            patch.start()
            self.addCleanup(patch.stop)

    def chain(self, **args):
        """restyle_by_draft's result, its steps' arguments by tool and its composite before encoding."""
        args = {"source": "t", "query": "car", "rgb": [.2, .8, .3], "prompt": "A green toy on a street.",
                "phrase": "green toy", "new_query": "toy", "protect": ["post"], "verify": False, **args}
        with mock.patch.object(viz, "write_video", wraps=viz.write_video) as writer:
            res = call("restyle_by_draft", args)
        frames = next(c.args[1] for c in writer.call_args_list if os.path.basename(c.args[0]).startswith("composite_"))
        return res, {c["tool"]: c["arguments"] for c in res["calls"]}, frames.astype(int)

    def test_a_replacement_takes_the_whole_old_instance_while_a_restyle_keeps_its_colour_cut(self):
        from freedirector import layers
        source = viz.read_video(client.video("t")).astype(int)
        far = ~layers.grow(self.old | self.new | self.post, 14)    # past both outlines, their growth and feather
        foot = np.zeros_like(self.old)
        foot[:, 44:50, 24:44] = foot[:, 44:50, 82:96] = True      # the old blue foot, away from the post and new car
        inside = layers.grow(self.post, -3)
        for finish, job in (("replace", "rp"), ("redraw", "rd")):
            with self.subTest(finish=finish):
                _, steps, out = self.chain(finish=finish, id=job, start=3)
                self.assertEqual(steps["draft_tint"]["select"], "dominant")
                (placed,) = steps["composite"]["subjects"]
                self.assertEqual((placed["take"], placed["take_edit"], steps["composite"]["keep"]),
                                 (["car"], ["toy"], ["post"]))
                self.assertEqual(placed.get("select"), None if finish == "replace" else "dominant")
                np.testing.assert_array_equal(out[far], source[far])
                np.testing.assert_array_equal(out[inside], source[inside])
                if finish == "replace":       # the same raw repair leaves no stripe of the old car
                    self.assertLess(np.abs(out[foot] - 110).max(), 12)
                else:                         # a deliberate colour cut keeps the old foot exactly
                    np.testing.assert_array_equal(out[foot], source[foot])

    def test_a_plain_recolour_paints_the_whole_tracked_surface_and_no_background(self):
        from freedirector import layers
        from freedirector.harness.targeting import subject
        plan = subject.draft("car", "lime")
        self.assertEqual({k: plan.options.get(k) for k in ("finish", "select", "source_rgb")},
                         {"finish": "tint", "select": "all", "source_rgb": None})
        self.assertEqual(chains.renders_needed("restyle_by_draft", plan.options), 0)
        source = viz.read_video(client.video("t")).astype(int)
        far = ~layers.grow(self.old, 4)
        body, foot = np.zeros_like(self.old), np.zeros_like(self.old)
        body[:, 16:30, 26:50] = True
        foot[:, 40:47, 26:50] = True
        inside = layers.grow(self.post, -3)
        for select in ("all", "dominant"):
            with self.subTest(select=select):
                options = {**plan.options, "select": select, "verify": False}
                res, steps, out = self.chain(**options, rgb=plan.colour, phrase=plan.phrase,
                                             prompt=f"A {plan.phrase} by a post.")
                self.assertEqual([c["tool"] for c in res["calls"]], ["draft_tint", "composite"])
                self.assertEqual((steps["draft_tint"]["select"], steps["draft_tint"]["fixed_outline"]), (select, True))
                self.assertTrue((out[body][:, 1] > out[body][:, 0] + 100).all())
                np.testing.assert_array_equal(out[far], source[far])
                np.testing.assert_array_equal(out[inside], source[inside])
                if select == "all":           # the blue foot is part of the car and takes the colour too
                    self.assertTrue((out[foot][:, 1] > out[foot][:, 2] + 60).all())
                else:                         # an explicit colour class leaves it as it was
                    np.testing.assert_array_equal(out[foot], source[foot])


class Repairs(Jobs, unittest.TestCase):
    """restyle_by_repair, which needs no OpenCV: a subject's tracked cells, two repairs on its source, its look."""
    MET = {"p": {"is_there": .9}, "score": .9, "met": True}

    def chain(self, source, **args):
        self.worker()
        os.makedirs(client.OUT, exist_ok=True)
        with mock.patch.object(chains, "looked", return_value=self.MET) as looked:
            res = call("restyle_by_repair", {"source": source, "query": "dog", "prompt": "A red dog.",
                                             "phrase": "red dog", **args})
        return res, looked

    def test_restyle_by_repair_is_one_recorded_call_of_repairs_on_the_subjects_tracked_cells(self):

        frames = flat()
        frames[:, 0:32, 64:96] = 255                    # a white dog: latent rows 0-1, columns 4-5
        self.job("t", frames)
        os.makedirs(client.OUT)
        program = os.path.join(client.OUT, "program.json")
        with trace(program):
            res, looked = self.chain("t", id="rr", start=2)
        with open(program) as f:
            self.assertEqual([c["tool"] for c in json.load(f)["program"]], ["restyle_by_repair"])
        self.assertEqual([s["tool"] for s in res["calls"]], ["make_mask", "repair", "repair"])
        (_, one), (_, two) = self.asked
        self.assertEqual([(r["id"], r["source"], r["start"], r["region_bias"][0]["inside"],
                           r["region_bias"][0]["outside"], r["region_bias"][0]["steps"]) for r in (one, two)],
                         [("rr_p1", "t", 2, 4.0, 0.0, [2, 3, 4, 5, 6, 7]), ("rr_p2", "rr_p1", 5, 7.0, 0.0, [5, 6, 7])])
        self.assertEqual((one["prompt"], one["region_bias"][0]["phrase"], one["hold"], two["hold"], "margin" in one,
                          one["mask"]["feather"], one["keep_audio"]), ("A red dog.", "red dog", "clean", "clean", False, 1, True))
        self.assertTrue("renoise_seed" not in one and "time" not in one)    # the source's own noise, its whole time
        cells = torch.load(res["region"]["latent_file"])                 # grown a cell
        self.assertEqual((tuple(cells.shape), bool(cells[5, 0:3, 3:7].all()), int(cells[5].sum())),
                         ((37, 4, 8), True, 12))
        self.assertEqual((res["passes"], res["take_job"], res["look"]), (["rr_p1", "rr_p2"], "rr_p2", self.MET))
        source, video, (where,), change, words, phrase = looked.call_args.args
        self.assertEqual((source, video, change, words, phrase, looked.call_args.kwargs),
                         ("t", client.video("rr_p2"), "replace", "dog", "red dog", {"beside": True}))
        self.assertTrue(where[40, 8, 80] and not where[40, 60, 8])        # looked at where the dog was
        self.asked.clear()
        with mock.patch.object(chains, "looked", return_value=self.MET):
            again = replay(program)["calls"]
        self.assertEqual([(c["tool"], c["replay"], c["job"]) for c in again],
                         [("restyle_by_repair", "cached", "rr_p1, rr_p2")])
        self.assertEqual([t for t, _ in self.asked], ["repair", "repair"])   # each step once, by the chain
        self.asked.clear()
        for id, more in (("rf", {}), ("rb", {"room": True, "seed": 3})):         # its own cells grown one, or their box with room round it
            res, _ = self.chain("t", id=id, **more)
            (_, once), = self.asked
            self.assertEqual((once["id"], once["start"], once["region_bias"][0]["inside"], once["hold"], once["renoise_seed"]),
                             (f"{id}_p1", 0, 2.0, "clean", more.get("seed", 1)))
            drawn = torch.load(res["region"]["latent_file"])[5]
            self.assertEqual((bool(drawn[cells[5]].all()), res["passes"]), (True, [f"{id}_p1"]))
            self.assertEqual(int(drawn.any(0).sum() * drawn.any(1).sum()), int(drawn.sum()))
            self.assertEqual(int(drawn.sum()) > 12, "room" in more)
            self.asked.clear()

    def test_a_new_surface_starts_later_and_is_looked_at_in_the_words_one_sees(self):

        frames = flat()
        frames[:, 0:32, 64:96] = 255
        self.job("t", frames)
        epithet, seen = "legendary shadow ninja warrior", "a ninja in a black hood and mask"
        _, looked = self.chain("t", prompt=f"A {epithet}.", phrase=epithet, expect=seen, change="restyle", words="white dog", id="re")
        self.assertEqual((looked.call_args.args[3:], looked.call_args.kwargs), (("restyle", "white dog", seen), {"beside": False}))
        self.assertEqual([(a["start"], a["region_bias"][0]["phrase"]) for _, a in self.asked], [(4, epithet), (5, epithet)])
        self.asked.clear()
        res, _ = self.chain("t", start=5, inside=7, id="r5")             # from step 5 the first pass is the last
        self.assertEqual(([a["id"] for _, a in self.asked], res["passes"]), (["r5_p1"], ["r5_p1"]))

    def test_the_subject_is_painted_whole_first_and_what_stands_before_it_drawn_again_not_held(self):

        frames = flat()
        frames[:, 0:32, 64:96] = 255
        self.job("t", frames)
        painted = []

        def step(calls_, name, **args):
            if name != "draft_tint":
                return STEP(calls_, name, **args)
            painted.append(args)
            calls_.append({"tool": name})
            return {"draft": client.video("t")}
        STEP = chains._step
        with mock.patch.object(chains, "_step", step), mock.patch.object(chains, "_held_parts", return_value=None) as parts:
            res, _ = self.chain("t", rgb=[.8, .1, .1], protect=["face"], leave=["post"], id="rp")
        (tint,), (brought, one, two) = painted, self.asked
        self.assertEqual((tint["query"], tint["rgb"], tint["select"], tint["protect"]), ("dog", [.8, .1, .1], "all", ["face", "post"]))
        self.assertEqual(parts.call_args.args[2], ["face"])                      # the post is only left unpainted
        self.assertEqual((brought[0], brought[1]["noise_from"]), ("import_video", "t"))
        self.assertEqual([(a["id"], a["source"]) for _, a in (one, two)], [("rp_p1", "rp_paint"), ("rp_p2", "rp_p1")])
        self.assertNotIn("protect", one[1]["mask"])
        self.assertEqual((res["draft"], [s["tool"] for s in res["calls"]]),
                         (client.video("t"), ["make_mask", "draft_tint", "import_video", "repair", "repair", "finish_edit", "composite"]))

    @unittest.skipUnless(CV2, "composite needs OpenCV")
    def test_restyle_by_repair_restores_leave_on_cells_and_box_before_looked(self):
        """Foreground items passed in leave are restored over the finished repair on both cells and box routes
        before looked() evaluates the take, so occluders survive and the look sees the exported pixels."""
        frames = flat()
        frames[:, 0:32, 64:96] = 255                                           # white dog (red=255)
        frames[:, 0:32, 74:82] = (140, 20, 220)                                # foreground hat (red=140, blue=220)
        self.job("t", frames)
        drawn = frames.copy()
        drawn[:, 0:32, 64:96] = (230, 30, 20)                                  # repair obliterates dog + hat to red
        self.worker(drawn=drawn)
        for tag, extra in (("cells", dict(start=0)), ("box", dict(room=True))):
            with self.subTest(route=tag):
                seen_videos = []
                def fake_looked(src, vid, *a, **kw):
                    seen_videos.append(vid)
                    return {"p": {"is_there": 1.0, "old_left": 0.0, "natural": 0.9, "damage": 0.0, "added": 0.0},
                            "score": 1.0, "met": True, "changed_beside": 0.0, "changed_inside": 0.5}
                with mock.patch.object(chains, "looked", side_effect=fake_looked):
                    res = call("restyle_by_repair", {"source": "t", "query": "dog", "prompt": "A red robot.",
                                                     "phrase": "red robot", "leave": ["hat"], "id": f"fg_{tag}", **extra})
                self.assertIn("take", res)
                self.assertEqual(res["restored_front"], ["hat"])
                self.assertTrue(os.path.isfile(res["pre_overlay"]))
                self.assertNotEqual(res["pre_overlay"], res["take"])
                self.assertEqual(seen_videos, [res["take"]])                   # looked() ran AFTER foreground restore
                self.assertEqual([s["tool"] for s in res["calls"]][-2:], ["finish_edit", "composite"])
                pre_out = viz.read_video(res["pre_overlay"]).astype(int)
                self.assertGreater(pre_out[5, 16, 78, 0], 180)                 # pre_overlay keeps repair pixels before hat paste
                out = viz.read_video(res["take"]).astype(int)
                self.assertGreater(out[5, 16, 78, 2], 180)                     # blue foreground hat restored in front
                self.assertGreater(out[5, 16, 68, 0], 180)                     # red robot kept beside hat
        orig_step = chains._step
        def fail_comp(steps, name, **kw):
            if name == "composite":
                raise ToolError("no foreground detections")
            return orig_step(steps, name, **kw)
        with mock.patch.object(chains, "looked", return_value={"p": {}, "score": 1.0, "met": True}), \
                mock.patch.object(chains, "_step", side_effect=fail_comp):
            failed = call("restyle_by_repair", {"source": "t", "query": "dog", "prompt": "A red robot.",
                                                "phrase": "red robot", "leave": ["hat"], "id": "fg_err", "start": 0})
        self.assertNotIn("restored_front", failed)
        self.assertNotIn("pre_overlay", failed)
        self.assertTrue(any("not set back in front" in w for w in failed.get("warnings", ())))

    def test_restyle_by_repair_holds_every_cell_protect_touches_and_one_round_it(self):

        frames = flat()
        frames[:, 0:64, 32:112] = 240                   # a white robe: latent rows 0-3, columns 2-6
        frames[:, 0:16, 64:80] = 168                    # the skin of its face: row 0, column 4
        self.job("t", frames)
        res, _ = self.chain("t", query="robe", protect=["face"], start=2, id="rf")
        (_, one), (_, two) = self.asked
        self.assertEqual((one["mask"]["protect"], two["mask"]["protect"]), (res["held"], res["held"]))
        held, cells = torch.load(res["held"]["latent_file"]), torch.load(res["region"]["latent_file"])
        self.assertEqual(held[5].nonzero().tolist(), [[0, 3], [0, 4], [0, 5], [1, 3], [1, 4], [1, 5]])
        self.assertEqual((int(cells[5].sum()), int((cells[5] & ~held[5]).sum())), (28, 22))   # grown a cell; redrawn
        self.asked.clear()
        res, _ = self.chain("t", query="robe", id="rn")
        self.assertTrue("protect" not in self.asked[0][1]["mask"] and "held" not in res)

    def test_restyle_by_repair_holds_no_part_in_the_frames_where_it_is_the_subject_itself(self):
        """In a wide shot the detector boxes the whole person for "hands" too, and the tracker carries the hand onto
        the whole person for a while: that instance is no part there, so the robe is not held whole."""
        self.per = Wide_shot()
        frames = flat()
        frames[:, 0:64, 32:112] = 240
        frames[:, 0:16, 64:80] = 168                    # the hand
        self.job("t", frames)
        res, _ = self.chain("t", query="robe", protect=["hands"], id="rw")
        held = torch.load(res["held"]["latent_file"])
        self.assertEqual(latent_frames_with_cells(res["held"])[0], 3)    # frames 0-9, carried: nothing held
        self.assertEqual(held[5].nonzero().tolist(), [[0, 3], [0, 4], [0, 5], [1, 3], [1, 4], [1, 5]])

    def test_restyle_by_repair_takes_a_seeds_noise_in_the_subject_when_the_clip_was_inverted(self):

        frames = flat()
        frames[:, 0:32, 64:96] = 255
        self.job("c", frames, kind="import", noise="invert", path=os.path.join(client.OUT, "moved", "clip.mp4"))
        self.chain("c", start=2, id="ri")
        self.assertEqual([a.get("renoise_seed") for _, a in self.asked], [1, 1])

    def test_restyle_by_repair_repairs_each_stretch_of_its_subject_on_the_one_before_in_each_pass(self):
        frames = flat()
        frames[:30, 0:32, 64:96] = 255                  # the dog, then gone for 2.5 s, then back
        frames[90:, 0:32, 64:96] = 255
        self.job("t2", frames)
        res, _ = self.chain("t2", start=2, id="rs")
        self.assertEqual([(a["id"], a["source"], a["start"]) for _, a in self.asked],
                         [("rs_p1", "t2", 2), ("rs_p1_t1", "rs_p1", 2), ("rs_p2", "rs_p1_t1", 5),
                          ("rs_p2_t1", "rs_p2", 5)])
        first, second = (a["time"] for _, a in self.asked[:2])
        self.assertTrue(first[0] == 0.0 and first[1] < 2.0 and second[0] > 3.0)
        self.assertEqual((res["passes"], res["take_job"]), (["rs_p1_t1", "rs_p2_t1"], "rs_p2_t1"))

    def test_a_repairs_subject_is_tracked_in_each_shot_from_its_points_there(self):
        self.assertEqual(chains._subject("man"),
                         {"detector": {"query": "man", "track": True, "grid": "latent", "dilate": 1}})
        at = [[0.5, 0.4, 1.0], [0.6, 0.4, 2.0], [0.3, 0.5, 6.0]]
        spec = chains._subject("man", at, [[0, 4], [5, 9], [10, 12]])
        self.assertEqual([(leaf["detector"]["within"], leaf["detector"].get("near")) for leaf in spec["union"]],
                         [([0, 4], [0.5, 0.4, 1.0]), ([0, 4], [0.6, 0.4, 2.0]), ([5, 9], [0.3, 0.5, 6.0]),
                          ([10, 12], None)])
        self.assertEqual(chains._subject("man", protect=["car"])["detector"]["protect"], ["car"])
        for t in (3.999, 4.0):
            point = [.4, .5, t]
            a, b = chains._subject("man", [point], [[0, 4], [4, 8]])["union"]
            self.assertNotIn("near", a["detector"])
            self.assertEqual(b["detector"]["near"], point)

    def test_repair_points_cannot_silently_fall_back_to_a_different_instance(self):
        for shots, time in (([[0, 1], [2, 3]], 1.5), ([[0, 4]], 4.), ([[0, 2], [1, 3]], 1.)):
            at = [[.4, .5, time]]
            with self.assertRaisesRegex(ToolError, "inside exactly one"):
                chains._subject("person", at, shots)
            with self.assertRaisesRegex(ToolError, "inside exactly one"):
                chains.remove_by_repair("take", "person", "A street.", at=at, shots=shots, dry_run=True)
            with self.assertRaisesRegex(ToolError, "inside exactly one"):
                chains.restyle_by_repair("take", "person", "A person.", "person", at=at,
                                             shots=shots, dry_run=True)


class Removals(Jobs, unittest.TestCase):
    """remove_by_repair, which needs no OpenCV but for reading a shadow and the share of the hole other frames show:
    the object's tracked cells with its neighbours held out, one repair on its source, its finish and its check
    (finish_edit, which has its own tests, stood in for)."""
    GONE = {"gone": {"check": "gone", "met": True, "seen_share": 0.0, "samples": 9}}
    AT = [[0.62, 0.25, 1.0]]

    def chain(self, source, check=GONE, fakes=None, **args):
        self.worker()
        os.makedirs(client.OUT, exist_ok=True)
        finish = lambda dry_run=False, **a: {"video": f"/runs/finish/{a['edited']}.mp4"}
        fakes = {"finish_edit": finish, **(fakes or {})}
        with mock.patch.dict(TOOLS, {k: dataclasses.replace(TOOLS[k], fn=fn) for k, fn in fakes.items()}), \
                mock.patch.object(tools, "_checks_of", return_value=check) as checks_of:
            res = call("remove_by_repair", {"source": source, "query": "dog", "prompt": "A green park.", **args})
        return res, checks_of


    def test_retouch_checks_the_donor_and_writes_the_draft(self):
        self.job("t", flat())
        patch = dict(keys=[[1, 4, 4, 30, 4, 30, 30]], frame=N)
        args = dict(source="t", draft=client.video("t"), patches=[patch])
        with self.assertRaisesRegex(ToolError, "donor frame"):
            call("layer_retouch", args, dry_run=True)
        with self.assertRaisesRegex(ToolError, "donor frame"):
            call("layer_retouch", args)
        patch["frame"] = 0
        patch["shutter"] = [4, -2, .1]
        preview = call("layer_retouch", args, dry_run=True)
        self.assertTrue(preview["dry_run"])
        self.assertTrue(preview["geometry_available"])
        self.assertEqual(preview["patches"][0]["covered_interval"], [1, 2])
        self.assertEqual(preview["patches"][0]["donor_frame"], 0)
        self.assertEqual(len(viz.read_video(call("layer_retouch", args)["draft"])), N)

    def test_retouch_can_use_the_exact_saved_hole_and_reports_a_missing_tone_rim(self):
        self.job("t", flat())
        path = os.path.join(client.job_dir("t"), "selected.npz")
        patch = dict(keys=[[3, 2, 2, 68, 2, 68, 44, 2, 44]], bias=[100, 0, 0])
        args = dict(source="t", draft=client.video("t"), patches=[patch])
        with self.assertRaisesRegex(ToolError, "masks"):
            call("layer_retouch", dict(args, match_tone=True), dry_run=True)
        hole = np.zeros((N, H, W), bool)
        hole[3, 12:34, 22:45] = True
        np.savez_compressed(path, hole=hole)
        selected = dict(args, masks=path, match_tone=True)
        preview = call("layer_retouch", selected, dry_run=True)
        self.assertNotEqual(preview["out"], call("layer_retouch", args, dry_run=True)["out"])
        res = call("layer_retouch", selected)
        self.assertEqual(preview["out"], res["draft"])
        self.assertNotIn("warnings", res)
        out = viz.read_video(res["draft"])
        self.assertGreater(out[3, 24, 31, 0], 170)
        self.assertLess(out[3, 24, 55, 0], 120)
        np.savez_compressed(path, hole=np.ones_like(hole))
        self.assertIn("Insufficient rim", call("layer_retouch", selected)["warnings"][0])
        np.savez_compressed(path, hole=hole.astype(np.uint8))
        with self.assertRaisesRegex(ToolError, "boolean hole"):
            call("layer_retouch", selected)
        with self.assertRaisesRegex(ToolError, "Cannot read masks"):
            call("layer_retouch", dict(selected, masks=path + ".missing"))

    def test_remove_by_repair_redraws_the_objects_cells_from_step_1_its_neighbours_held_and_finishes_on_the_clip(self):

        frames = flat()
        frames[:, 0:32, 64:96] = 255                    # the dog: latent rows 0-1, columns 4-5
        frames[:, 0:32, 96:112] = 200                   # a person beside it, in the column its growth reaches
        self.job("t", frames)
        os.makedirs(client.OUT)
        program = os.path.join(client.OUT, "program.json")
        scene = "A man in a red coat on the green grass of a park."
        with trace(program):
            res, checks_of = self.chain("t", prompt=scene, protect=["person"], pull=["green grass"],
                                        push=["a man in a red coat"], at=self.AT, id="rm")
        with open(program) as f:
            self.assertEqual([c["tool"] for c in json.load(f)["program"]], ["remove_by_repair"])
        self.assertEqual([s["tool"] for s in res["calls"]], ["make_mask"] * 3 + ["repair", "finish_edit"])
        ((_, one),) = self.asked
        steps = [1, 2, 3, 4, 5, 6, 7]
        self.assertEqual([(b["phrase"], b["inside"], b["outside"], b["steps"]) for b in one["region_bias"]],
                         [("green grass", 2.0, 0.0, steps),      # pulled softer than pushed
                          ("a man in a red coat", -4.0, 0.0, steps)])
        self.assertEqual((one["id"], one["source"], one["start"], one["prompt"], one["margin"], one["mask"]["feather"],
                          one["keep_audio"]), ("rm", "t", 1, scene, {"grow": 1, "weight": 1}, 1, True))
        self.assertTrue("renoise_seed" not in one and "time" not in one)    # the source's own noise, its whole time
        region, guard = (torch.load(s["latent_file"]).bool() for s in (res["region"], one["mask"]["protect"]))
        self.assertTrue(guard.any() and region.any() and not (region & guard).any())
        self.assertEqual((res["held"], 0.5 <= res["kept"] < 1), (["person"], True))
        self.assertEqual((res["take"], res["take_job"], res["check"]["met"], res["check"]["gone"]),
                         ("/runs/finish/rm.mp4", "rm", True, True))
        video, source, made = checks_of.call_args.args
        entry = made["gone"]["entry"]
        self.assertEqual((video, source, entry["kind"], entry["query"], entry["at"]),
                         ("/runs/finish/rm.mp4", "t", "remove", "dog", self.AT))
        self.asked.clear()
        with mock.patch.dict(TOOLS, {"finish_edit": dataclasses.replace(
                TOOLS["finish_edit"], fn=lambda dry_run=False, **a: {"video": f"/runs/finish/{a['edited']}.mp4"})}), \
                mock.patch.object(tools, "_checks_of", return_value=self.GONE):
            again = replay(program)["calls"]
        self.assertEqual([(c["tool"], c["replay"], c["job"]) for c in again], [("remove_by_repair", "cached", "rm")])
        self.assertEqual([t for t, _ in self.asked], ["repair"])

    def test_remove_by_repair_runs_looked_and_fails_on_damage(self):
        """Finding 8: remove_by_repair runs looked(..., change='remove') on its finished video and marks
        check.met=False when the visual look fails even if the detector no longer boxes the original class."""
        frames = flat()
        frames[:, 0:32, 64:96] = 255
        self.job("t", frames)
        out_mp4 = os.path.join(client.OUT, "finish_rm.mp4")
        os.makedirs(client.OUT, exist_ok=True)
        viz.write_video(out_mp4, frames, crf=0)
        bad_look = {"p": {"old_left": 0.0, "damage": 0.95, "natural": 0.0, "clean": 0.0}, "score": -0.95, "met": False}
        with mock.patch.object(chains, "looked", return_value=bad_look) as looked:
            res, _ = self.chain("t", prompt="A green park.", at=self.AT, id="rm_dmg",
                                fakes={"finish_edit": lambda dry_run=False, **a: {"video": out_mp4}})
        looked.assert_called_once()
        self.assertEqual(looked.call_args.args[3], "remove")
        self.assertEqual(res["look"], bad_look)
        self.assertFalse(res["check"]["met"])

    def test_check_final_propagates_look_and_edit_verdict_on_export_video_layer_video(self):
        """Finding 8: check_final on export_video(layer_video=...) traces back to the producing edit's look/check
        instead of returning met=None and hiding failed edits behind delivery.met=True."""
        prog = os.path.join(client.OUT, "program.json")
        os.makedirs(client.OUT, exist_ok=True)
        layer_mp4 = os.path.abspath(os.path.join(client.OUT, "take_layer.mp4"))
        export_mp4 = os.path.abspath(os.path.join(client.OUT, "exported.mp4"))
        calls_log = [
            {"tool": "restyle_by_repair", "arguments": {"source": "t", "query": "dog"},
             "result": {"take": layer_mp4, "take_job": "j1",
                        "look": {"p": {"is_there": 0.9, "damage": 0.99}, "score": -0.1, "met": False}}},
            {"tool": "export_video", "arguments": {"edited": "t", "layer_video": layer_mp4, "start": 0, "frames": 22},
             "result": {"edited": "t", "layer_video": layer_mp4, "frames": 22,
                        "views": {"edited": {"path": export_mp4, "packets_verified": True}}}},
        ]
        with open(prog, "w") as f:
            json.dump({"program": calls_log}, f)
        verdict = call("check_final", {"final": export_mp4, "program": prog})
        self.assertFalse(verdict["met"])
        self.assertEqual(verdict["producer"], "restyle_by_repair")
        self.assertTrue(verdict["checks"]["delivery"]["met"])
        self.assertFalse(verdict["checks"]["look"]["met"])

    def test_remove_by_repair_refuses_a_phrase_not_in_its_prompt_before_any_step(self):

        self.job("t", flat())
        self.worker()
        bad = {"source": "t", "query": "dog", "prompt": "A green park.", "pull": ["green park"],
               "push": ["an orange traffic cone"]}
        for dry_run in (True, False):
            with self.assertRaisesRegex(ToolError, r"not in the prompt: \['an orange traffic cone'\]"):
                call("remove_by_repair", bad, dry_run=dry_run)
        self.assertEqual((self.per.calls, self.asked), (0, []))

    def test_remove_by_repair_takes_a_seeds_noise_on_an_inverted_clip_and_repairs_each_stretch_on_the_one_before(self):
        frames = flat()
        frames[:30, 0:32, 64:96] = 255                  # the dog, then gone for 2.5 s, then back
        frames[90:, 0:32, 64:96] = 255
        self.job("c", frames, kind="import", noise="invert")
        res, _ = self.chain("c", id="rs")
        self.assertEqual([(a["id"], a["source"], a.get("renoise_seed"), a["start"]) for _, a in self.asked],
                         [("rs", "c", 1, 1), ("rs_t1", "rs", 1, 1)])
        self.assertEqual((res["take_job"], res["take"], res["held"]), ("rs_t1", "/runs/finish/rs_t1.mp4", []))
        self.assertEqual(res["check"]["not_checked"], "no points (at): the check follows the instance from them")
        self.assertIsNone(res["check"]["met"])

    def test_remove_by_repair_names_the_plates_where_it_drew_the_object_back_and_cast_where_a_shadow_is_left(self):
        """The layer tools as its adjustments: drawn back where other frames show its place (layer_remove's
        behind_seen at least ladders.PLATES_SEEN), remove_by_layers' plates; a shadow left outside what was redrawn
        (more than ladders.CAST_LEFT of the cast tool's), cast."""
        frames = flat()
        frames[:, 0:32, 64:96] = 255
        frames[:, 32:40, 64:96] = 50                    # its shadow below it
        self.job("t", frames)
        back = {"gone": {"check": "gone", "met": False, "seen_share": 1.0, "samples": 9}}
        shown = []
        layer = lambda dry_run=False, **a: shown.append(a) or {"behind_seen": shown_share}
        shadow = np.zeros((N, H, W), bool)
        shadow[:, 32:40, 64:96] = True
        os.makedirs(client.OUT)
        np.savez_compressed(os.path.join(client.OUT, "c.npz"), cast=shadow, kind="shadow")
        cast = lambda dry_run=False, **a: {"masks": os.path.join(client.OUT, "c.npz"), "overlay": "c.mp4",
                                           "cast_share": 0.03}
        fakes = {"layer_remove": layer, "cast": cast}
        shown_share = 0.95
        res, _ = self.chain("t", check=back, fakes=fakes, at=self.AT, id="rb")
        check = res["check"]
        self.assertEqual((check["met"], check["gone"], check["behind_seen"], "shadow" in check), (False, False, 0.95,
                                                                                                  False))
        self.assertEqual((shown[0]["query"], shown[0]["camera"], shown[0]["at"]), ("dog", "auto", self.AT))
        self.assertIn("remove_by_layers fills it from them (its plates)", " ".join(check["adjust"]))
        shown_share = 0.5
        res, _ = self.chain("t", check=back, fakes=fakes, at=self.AT, id="rc")
        self.assertEqual((res["check"]["behind_seen"], "adjust" in res["check"]), (0.5, False))
        biased, _ = self.chain("t", check=back, fakes=fakes, at=self.AT, id="rc_bias", pull=["green park"])
        self.assertIn("remove them from pull", " ".join(biased["check"]["adjust"]))
        self.assertIs(biased["check"]["met"], False)
        drawn = np.zeros((N, H, W), np.float32)
        drawn[:, 0:36] = 1.0                            # the repair redrew half the shadow's rows
        with mock.patch.object(layertools, "_rendered", return_value=drawn):
            res, _ = self.chain("t", fakes=fakes, shadow=True, at=self.AT, id="rd")
        check = res["check"]
        self.assertEqual((check["met"], check["gone"], check["shadow"]["cast_left"], "behind_seen" in check),
                         (True, True, 0.5, False))
        drawn[:, 34:36] = 0.0
        with mock.patch.object(layertools, "_rendered", return_value=drawn):
            res, _ = self.chain("t", fakes=fakes, shadow=True, at=self.AT, id="re")
        check = res["check"]
        self.assertEqual((check["met"], check["gone"], check["shadow"]["cast_left"]), (False, True, 0.75))
        self.assertIn("its shadow is left (75% of it outside what was redrawn): cast \"shadow\"",
                      " ".join(check["adjust"]))
        res, _ = self.chain("t", fakes=fakes, cast="shadow", at=self.AT, id="rf")
        self.assertEqual([s["tool"] for s in res["calls"]], ["make_mask", "cast", "repair", "finish_edit"])
        thrown = torch.load(res["region"]["union"][1]["latent_file"]).bool()
        self.assertTrue(thrown[:, 2, 4:6].all())                 # the shadow's cells (rows 32-40: latent row 2)

    def test_the_cast_and_the_layers_share_cannot_be_read_without_opencv_and_leave_the_check_to_the_gone(self):
        frames = flat()
        frames[:, 0:32, 64:96] = 255
        self.job("t", frames)
        back = {"gone": {"check": "gone", "met": False, "seen_share": 1.0, "samples": 9}}
        broken = lambda dry_run=False, **a: (_ for _ in ()).throw(RuntimeError("layer operations need OpenCV"))
        res, _ = self.chain("t", check=back, fakes={"layer_remove": broken, "cast": broken}, shadow=True,
                            at=self.AT, id="rn")
        check = res["check"]
        self.assertEqual((check["met"], check["behind_seen"], check["shadow"]),
                         (False, "not measured: RuntimeError: layer operations need OpenCV",
                          {"not_checked": "RuntimeError: layer operations need OpenCV"}))
        self.assertNotIn("adjust", check)


class DetachedSpeckSuppression(unittest.TestCase):
    """detached 1-pixel mask specks with no spatial or temporal support must not dilate into holes or punch
    through foreground protection, while real fine details, disconnected parts, and crossings stay intact."""

    def test_drop_specks_clears_isolated_singletons_and_preserves_fine_details(self):
        from freedirector.layers.masks import drop_specks

        # 1. Main body plus detached 1px grid specks on multiple frames (even repeated at the same pixel across frames).
        m = np.zeros((8, 64, 64), bool)
        m[:, 10:25, 10:25] = True
        m[1, 50, 50] = True
        m[2, 50, 50] = True                                # repeated singleton without non-singleton support
        m[5, 48, 20] = True
        m[3, 12, 27] = True                                # 1px edge scrap within 7x7 of body: must stay
        clean = drop_specks(m)
        self.assertTrue(clean[:, 10:25, 10:25].all())
        self.assertTrue(clean[3, 12, 27])
        self.assertFalse(clean[1, 50, 50])
        self.assertFalse(clean[2, 50, 50])
        self.assertFalse(clean[5, 48, 20])

        # 2. Negative controls: thin 1px wire, small 2x2 moving subject, disconnected 2px part,
        # temporally supported 1px disappearing tip, and intentional pure 1px point mask.
        wire = np.zeros((6, 64, 64), bool)
        wire[:, 8:40, 32] = True
        self.assertTrue(np.array_equal(drop_specks(wire), wire))

        tiny = np.zeros((6, 64, 64), bool)
        for f in range(6):
            tiny[f, 20 + f:22 + f, 20 + f:22 + f] = True
        self.assertTrue(np.array_equal(drop_specks(tiny), tiny))

        disc = np.zeros((6, 64, 64), bool)
        disc[:, 5:15, 5:15] = True
        disc[2, 50, 50:52] = True
        self.assertTrue(np.array_equal(drop_specks(disc), disc))

        tip = np.zeros((6, 64, 64), bool)
        tip[0:3, 20:28, 20:28] = True
        tip[3, 24, 24] = True
        self.assertTrue(np.array_equal(drop_specks(tip), tip))

        pt = np.zeros((6, 64, 64), bool)
        pt[2, 30, 30] = True
        self.assertTrue(np.array_equal(drop_specks(pt), pt))

    @unittest.skipUnless(CV2, "OpenCV required for removal selection")
    def test_removal_selection_keeps_foreground_crossing_and_blocks_speck_punchthrough(self):
        frames = np.zeros((6, 64, 96, 3), np.uint8)
        obj = np.zeros((6, 64, 96), bool)
        obj[:, 10:30, 10:26] = True                        # real background subject
        obj[2, 42, 70] = True                              # detached 1px speck sitting on protected foreground
        front = np.zeros((6, 64, 96), bool)
        front[:, 16:56, 20:84] = True                      # foreground crossing subject at x=20..26 and covering (42,70)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(client, "OUT", tmp), \
             mock.patch.object(layertools, "_track_pixels", side_effect=[obj.copy(), front.copy()]):
            sel = layertools._removal_selection(
                "src", "k_cross", frames, 6, None, "chimney",
                box=None, at=None, keep=None, pick=None, also=None, others=True,
                protect=["dancer"], protect_mode="margin", movers=None, cast=None, shadow="lift",
            )
        # Detached speck dropped before grow/margin erosion -> protected foreground at (42, 70) stays untouched!
        self.assertFalse(sel.subject[2, 42, 70])
        self.assertTrue(sel.front[2, 38:47, 66:75].all())
        # Real subject body and foreground crossing margin behave normally.
        self.assertTrue(sel.subject[:, 10:30, 10:26].all())
        self.assertFalse(sel.front[2, 20, 22])             # margin around real crossing withdrawn as expected
        self.assertTrue(sel.front[2, 20, 40])              # foreground away from subject stays protected

    def test_pixels_cleans_detached_specks_from_fresh_and_cached_tracks(self):
        frames = np.zeros((4, 32, 32, 3), np.uint8)
        raw = np.zeros((4, 32, 32), bool)
        raw[:, 4:12, 4:12] = True
        raw[1, 26, 26] = True                              # detached 1px SAM speck
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(client, "OUT", tmp):
            with mock.patch.object(layertools, "_track_pixels", return_value=raw.copy()) as track:
                fresh = layertools._pixels("k_speck", frames, "chimney")
                cached = layertools._pixels("k_speck", frames, "chimney")
            self.assertEqual(track.call_count, 1)
            self.assertFalse(fresh[1, 26, 26])
            self.assertFalse(cached[1, 26, 26])
            self.assertTrue(fresh[:, 4:12, 4:12].all())
            self.assertTrue(cached[:, 4:12, 4:12].all())

    def test_exact_at_keep_conflict_refused_before_work_in_direct_tools(self):
        exact = dict(source="s", query="dog", at=[[0.3, 0.5, 1.0]], keep=[[0.3, 0.5, 1.0]])
        int_float = dict(source="s", query="dog", at=[[0.3, 0.5, 1]], keep=[[0.3, 0.5, 1.0]])
        multi = dict(source="s", query="dog",
                     at=[[0.1, 0.2, 0.5], [0.3, 0.5, 1.0]],
                     keep=[[0.8, 0.5, 0.5], [0.3, 0.5, 1.0]])
        with mock.patch.object(layertools, "_frames", side_effect=AssertionError("loaded frames")), \
                mock.patch.object(layertools, "_pixels", side_effect=AssertionError("tracked pixels")):
            for tool in ("layer_remove", "cast", "remove_by_layers"):
                for args in (exact, int_float, multi):
                    for dry in (True, False):
                        with self.subTest(tool=tool, dry=dry, at=args["at"]), \
                                self.assertRaisesRegex(ToolError, r"`at`.*`keep`.*different instance"):
                            call(tool, args, dry_run=dry)
                # Near, same rounded frame different float t, same xy different t, distinct keep all preview cleanly.
                for at, keep in (([[0.3, 0.5, 1.0]], [[0.301, 0.5, 1.0]]),
                                 ([[0.3, 0.5, 1.0]], [[0.3, 0.5, 1.001]]),
                                 ([[0.3, 0.5, 1.0]], [[0.3, 0.5, 2.0]]),
                                 ([[0.3, 0.5, 1.0]], [[0.8, 0.5, 1.0]])):
                    res = call(tool, {"source": "s", "query": "dog", "at": at, "keep": keep}, dry_run=True)
                    self.assertTrue(res["dry_run"])

    def test_exclude_kept_distinguishes_true_miss_explicit_collision_bystanders_prefix_and_partial(self):
        empty = np.zeros((6, 16, 16), bool)
        subj = np.zeros((6, 16, 16), bool)
        subj[:4, 2:10, 2:10] = True                        # 4 * 64 = 256 pixel-times in output prefix [:4]
        full = subj.copy()
        # 1. Genuine miss (with or without explicit keep) -> detector miss, never blames keep.
        for kept in (None, full):
            with self.assertRaisesRegex(ToolError, r"^the detector finds no 'dog' in src"):
                layertools._exclude_kept(empty, kept, "src", "dog", at=[[0.2, 0.2, 0.5]], keep=[[0.8, 0.2, 0.5]])
        # 2. Complete elimination by explicit keep -> actionable explicit keep error, not detector miss.
        with self.assertRaisesRegex(ToolError, r"explicit `keep` track.*re-anchor `at` and `keep`") as cm:
            layertools._exclude_kept(subj, full, "src", "dog", at=[[0.2, 0.2, 0.5]], keep=[[0.25, 0.2, 0.5]])
        self.assertNotIn("the detector finds no", str(cm.exception))
        # 3. Context-frame prefix boundary (limit=4): empty in [:4] but nonempty in [4:] -> genuine miss.
        ctx_only = np.zeros((6, 16, 16), bool)
        ctx_only[4:, 2:10, 2:10] = True
        with self.assertRaisesRegex(ToolError, r"^the detector finds no 'dog' in src"):
            layertools._exclude_kept(ctx_only, full, "src", "dog", at=[[0.2, 0.2, 0.5]],
                                     keep=[[0.8, 0.2, 0.5]], limit=4)
        # Nonempty in [:4], completely wiped by keep in [:4], leftover only in context [4:] -> explicit keep error.
        both = subj | ctx_only
        with self.assertRaisesRegex(ToolError, r"explicit `keep` track"):
            layertools._exclude_kept(both, full, "src", "dog", at=[[0.2, 0.2, 0.5]],
                                     keep=[[0.25, 0.2, 0.5]], limit=4)
        # 4. Automatic bystanders (extra_kept) must NOT blame explicit keep, whether keep is None or partial.
        partial_keep = np.zeros_like(subj)
        partial_keep[:4, 2:6, 2:10] = True
        with self.assertRaisesRegex(ToolError, r"^the detector finds no 'dog' in src"):
            layertools._exclude_kept(subj, None, "src", "dog", extra_kept=full)
        with self.assertRaisesRegex(ToolError, r"^the detector finds no 'dog' in src"):
            layertools._exclude_kept(subj, partial_keep, "src", "dog", keep=[[0.8, 0.2, 0.5]], extra_kept=full)
        # When explicit keep alone eliminates all of subj even with extra_kept present -> blame explicit keep.
        with self.assertRaisesRegex(ToolError, r"explicit `keep` track"):
            layertools._exclude_kept(subj, full, "src", "dog", keep=[[0.25, 0.2, 0.5]], extra_kept=partial_keep)
        # 5. Partial overlap: no threshold, exact bit-for-bit pixels for both tiny and heavy overlap.
        slight = np.zeros_like(subj)
        slight[0, 2, 2:5] = True                           # 256 -> 253
        heavy = subj.copy()
        heavy[0, 2, 2] = False                             # 256 -> 1 (0.39% remaining)
        for mask, expected in ((slight, 253), (heavy, 1)):
            out, combined = layertools._exclude_kept(subj, mask, "src", "dog", keep=[[0.8, 0.2, 0.5]], limit=4)
            self.assertEqual(int(out[:4].sum()), expected)
            self.assertTrue(np.array_equal(out, subj & ~mask))
            self.assertIs(combined, mask)


if __name__ == "__main__":
    unittest.main()
