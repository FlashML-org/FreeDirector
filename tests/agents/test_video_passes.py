# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Exercise the video adapter against real stored-step planning, with no worker."""
from collections import OrderedDict
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image

from freedirector.harness import ToolError, call
from freedirector.vision.measure import Perception, _FrameEncoder
from freedirector.video_agent.workflow import passes
from tests.film import test_film_patch


class Passes(TestCase):
    def setUp(self):
        fixture = test_film_patch.Evidence()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.args = dict(source="root", first=0, end=22, mode="compose", entry=3, limbs=[],
                         prompt="A lit sign and a silver bell.",
                         regions=[dict(name="sign", box=[0, 0, .375, .375], phrase="lit sign"),
                                  dict(name="bell", box=[.625, .5, 1, 1], first=5, end=22,
                                       protect=[.875, .75, 1, 1], phrase="silver bell")])

    def test_shot_support_uses_only_final_masks_on_the_selected_chain(self):
        import hashlib
        import json
        from freedirector.harness import client

        def write(job, source, index):
            folder = Path(client.job_dir(job))
            folder.mkdir(exist_ok=True)
            cells = np.zeros((9, 7, 8, 8), bool)
            cells[2, :, :, :] = True   # An intermediate state is not the final support.
            cells[-1, index, 4, 2] = True
            data = np.packbits(cells).tobytes()
            record = dict(job=dict(id=job, kind="branch", source=source, mask={}, start=2),
                          grid_steps=8, canvas=[128, 128, 22], support_sha256=hashlib.sha256(data).hexdigest())
            (folder/"support.bin").write_bytes(data)
            (folder/"record.json").write_text(json.dumps(record))

        plan = dict(requested_shots=[1, 2], timeline=[dict(shot=1, first=0, end=9),
                                                     dict(shot=2, first=9, end=22)])
        write("left", "root", 0)
        write("right", "root", 5)
        write("both", "left", 5)
        self.assertEqual(passes.shot_support("left", plan, True)["no_support"], [2])
        self.assertEqual(passes.shot_support("right", plan, False)["no_support"], [1])
        report = passes.shot_support("both", plan, True)
        self.assertEqual(report["no_support"], [])
        self.assertEqual(report["review_call"]["args"], dict(video="both", ref="root", shot_ids=[1, 2]))
        (Path(client.job_dir("left"))/"support.bin").write_bytes(b"damaged")
        self.assertNotIn("no_support", passes.shot_support("both", plan, True))

    def test_remeasuring_a_named_mask_cannot_change_an_earlier_branch(self):
        from freedirector.harness import tools

        def measure(box):
            res = call("make_mask", dict(name="selection", source="root", mask=dict(box=box), overlay=False))
            spec = res["file_spec"]
            job = tools._job("branch", None, source="root", start=4, mask=spec)
            return job["id"], spec["file"]

        left = [0, 0, .5, 1]
        a, first = measure(left)
        old = torch.load(first, weights_only=True)
        b, second = measure([.5, 0, 1, 1])
        self.assertNotEqual(a, b)
        self.assertNotEqual(first, second)
        self.assertTrue(torch.equal(old, torch.load(first, weights_only=True)))
        self.assertFalse(torch.equal(old, torch.load(second, weights_only=True)))
        self.assertEqual((a, first), measure(left))

    def test_raw_detector_pixels_only_for_an_unmodified_track(self):
        from pathlib import Path
        from freedirector.vision import regions
        from freedirector.harness import client
        window = [0, .5]
        spec = dict(detector=dict(query="bell", track=True, grid="latent", within=window),
                    time=window, feather=0)
        Path(client.video("root")).touch()
        px = np.zeros((22, 128, 128), bool)
        px[:12, :20, :40] = True

        def build(per, video, out, **args):
            torch.save(torch.ones((7, 8, 8), dtype=torch.bool), out)
            regions.save_pixels(out[:-3] + "_px.npz", px)
            return "ok"

        def observe(mask, dry_run=False):
            return call("make_mask", dict(source="root", mask=mask, overlay=False), dry_run=dry_run)

        with patch("freedirector.harness.tools._perception"), patch.object(regions, "make", side_effect=build) as make:
            self.assertNotIn("tracked_pixels", observe(spec, dry_run=True))
            result = observe(spec)
            self.assertEqual(result["track_window"], [0, 12])
            sidecar = result["tracked_pixels"]
            np.testing.assert_array_equal(regions.load_pixels(sidecar), px)
            self.assertNotEqual(sidecar, result["file_spec"]["latent_file"])
            self.assertEqual(observe(spec)["tracked_pixels"], sidecar)
            clipped = observe(dict(spec, time=[0, .25]))
            self.assertNotIn("tracked_pixels", clipped)
            self.assertNotIn("track_window", clipped)
            leaf = dict(detector=spec["detector"])
            composite = observe(dict(union=[leaf, dict(box=[0, 0, 1, 1])]))
            self.assertNotIn("tracked_pixels", composite)
            self.assertNotIn("track_window", composite)
            Path(sidecar).unlink()
            self.assertNotIn("tracked_pixels", observe(spec))
            make.assert_called_once()

    def test_mask_observation_and_redundant_first_anchor_on_a_real_grid(self):
        box = [.375, .375, .625, .625]
        part = dict(name="gap", kind="redraw", first=5, end=22, box=box,
                    anchors=[dict(frame=5, box=box), dict(frame=21, box=[.25, .2, .75, .8])],
                    protect=dict(detector=dict(query="curtains", all=True, track=True)))
        args = dict(self.args, regions=[part])
        ready = passes.film_inputs(args)
        self.assertEqual(len(part["anchors"]), 2)
        self.assertEqual(len(ready["regions"][0]["anchors"]), 1)
        with self.assertRaisesRegex(ToolError, "make_mask") as error:
            call("edit_region", ready, dry_run=True)
        help = passes.mask_help(ready, {"error": str(error.exception)})
        observe = help["mask_calls"]["regions[0].protect"]
        self.assertEqual(observe["name"], "make_mask")
        self.assertEqual(observe["args"], dict(source="root", mask=part["protect"]))
        # Use an explicit foreground instead of starting a detector on this synthetic fixture.
        resolved = call("make_mask", dict(source="root", mask=dict(box=[0, 0, .375, 1], feather=0),
                                          overlay=False))
        ready["regions"][0]["protect"] = resolved["file_spec"]
        preview = call("edit_region", ready, dry_run=True)
        self.assertTrue(preview["resolved"])
        self.assertEqual(preview["renders"], 1)
        changed = dict(part, box=[.1,.2,.6,.7])
        self.assertEqual(passes.film_inputs(changed), changed)

    def test_single_branch_with_separate_attention_and_foreground_hold(self):
        passes.compose(self.args)
        plan = call("edit_region", self.args, dry_run=True)
        self.assertEqual((plan["renders"], plan["start"]), (1, 3))
        self.assertEqual([b["phrase"] for b in plan["biases"]], ["lit sign", "silver bell"])
        self.assertNotEqual(plan["biases"][0]["region"], plan["biases"][1]["region"])
        self.assertNotEqual(plan["regions"][0]["groups"], plan["regions"][1]["groups"])
        self.assertEqual(plan["regions"][1]["protect"]["box"], [.875, .75, 1, 1])

    def test_no_silent_drop_on_overlap_or_unknown_words(self):
        self.args["regions"][1]["box"] = [0, 0, 1, 1]
        passes.compose(self.args)
        with self.assertRaisesRegex(ToolError, "overlap"):
            call("edit_region", self.args, dry_run=True)
        with self.assertRaisesRegex(ToolError, "unique substring"):
            passes.compose({**self.args, "regions": [dict(name="other", phrase="not in prompt")]})

    def test_all_bad_biases_are_reported_at_once_with_target_text(self):
        prompt = "Sky over snow. Warm sky. The green bell rings."
        args = dict(self.args, prompt=prompt, regions=[
            dict(name="cloud", phrase="sky"), dict(name="lamp", phrase="the green lantern")])
        with self.assertRaises(ToolError) as reason:
            passes.compose(args)
        self.assertIn("cloud phrase is repeated", str(reason.exception))
        self.assertIn("lamp phrase is absent", str(reason.exception))
        self.assertIn("The green bell", str(reason.exception))
        self.assertEqual(args["regions"][0]["phrase"], "sky")

    def test_case_and_overlapping_matches_follow_the_encoder(self):
        self.args["regions"][0]["phrase"] = "LIT SIGN"
        passes.compose(self.args)
        preview = call("edit_region", self.args, dry_run=True)
        self.assertEqual(preview["biases"][0]["phrase"], "LIT SIGN")
        with self.assertRaisesRegex(ToolError, "repeated"):
            passes.compose(dict(prompt="aAa", regions=[dict(name="cloth", phrase="Aa")]))

    def test_sheets_show_a_flag_in_the_affected_span(self):
        result = dict(job="right", issues=[dict(kind="seam", frames=[[3, 4]])])
        sheets = dict(passes.comparisons(self.args, result))
        self.assertIn(3 / 24, sheets["sign"]["times"])
        self.assertNotIn(3 / 24, sheets["bell"]["times"])
        history = {}
        passes.guidance(self.args, result, history)
        self.assertIn("Recurring", passes.guidance(self.args, dict(result, job="left"), history))

    def test_motion_gaps_include_both_frames_without_recommending_another_render(self):
        result = dict(job="right", issues=[dict(kind="unverified", scope="motion_pairs", frames=[[8, 8]])])
        sheet = dict(passes.comparisons(self.args, result))["bell"]
        self.assertTrue({7 / 24, 8 / 24}.issubset(sheet["times"]))
        self.assertIn("incomplete", passes.guidance(self.args, result, {}))

    def test_short_signal_peak_is_compared_only_on_its_region(self):
        result = dict(job="right", temporal_support=[dict(region="bell", peak_frame=18, changed_frames=2)])
        sheets = dict(passes.comparisons(self.args, result))
        self.assertIn(18 / 24, sheets["bell"]["times"])
        self.assertNotIn(18 / 24, sheets["sign"]["times"])

    def test_in_shot_transition_is_a_comparison_pair_for_its_region_only(self):
        from freedirector.film.review import _transitions
        rows = [dict(frame=i, regions={"bell": {}} if 7 <= i < 15 else {}, jump=[2, 4]) for i in range(22)]
        rows[15].update(expected_cut=True, jump=[1, 60])
        rows[12].update(jump=[0, 32])
        result = dict(job="right", transitions=_transitions(rows))
        edge, = result["transitions"]
        self.assertEqual((edge["region"], edge["frames"], edge["increase"]), ("bell", [6, 7], 2))
        sheets = dict(passes.comparisons(self.args, result))
        self.assertTrue({6/24, 7/24}.issubset(sheets["bell"]["times"]))
        self.assertNotIn(6/24, sheets["sign"]["times"])
        rows[7]["jump"] = [8, 3]
        self.assertFalse(_transitions(rows))
        whole = [dict(frame=i, active=i in (3, 4), jump=[0, i]) for i in range(7)]
        self.assertEqual(_transitions(whole)[0]["frames"], [4, 5])


class DetectionReuse(TestCase):
    def test_vision_is_reused_only_for_the_same_tensors_and_released_on_failure(self):
        encoder = Mock(side_effect=lambda *_: [object()])
        vision = _FrameEncoder(encoder)
        x, mask = torch.zeros(1), torch.ones(1)
        with self.assertRaisesRegex(ValueError, "bad query"):
            with vision.reuse(x, mask):
                first = vision(x, mask).pop()
                self.assertIs(vision(x, mask)[0], first)
                self.assertIsNot(vision(x.clone(), mask)[0], first)
                self.assertIsNot(vision(x, mask.clone())[0], first)
                with vision.reuse(x, mask):
                    self.assertIsNot(vision(x, mask)[0], first)
                self.assertIs(vision(x, mask)[0], first)
                raise ValueError("bad query")
        self.assertIsNone(vision._frame.get())
        self.assertIsNot(vision(x, mask)[0], first)
        self.assertEqual(encoder.call_count, 5)

    def test_mixed_hits_keep_independent_queries_and_do_not_use_a_joined_caption(self):
        class Inputs(dict):
            def to(self, device):
                return self

        detector = Perception.__new__(Perception)
        detector.dm = Mock(training=False)
        detector.device = "cpu"
        detector._detections = OrderedDict()
        detector._vision = _FrameEncoder(Mock())
        detector._infer_boxes = Mock(return_value=(np.ones((1, 4)), np.ones(1)))
        image = Image.new("RGB", (4, 4))
        detector.boxes(image, "sail")
        detector.dp = Mock(side_effect=[Inputs(pixel_values=object(), pixel_mask=object()),
                                        Inputs(input_ids=2), Inputs(input_ids=3)])
        detector._predict = Mock(side_effect=lambda args, *_: (np.zeros((1, 4)), np.array([args["input_ids"]])))
        grouped = detector.boxes_many(image, ["CAR.", "sail", "wave", "sail"])
        self.assertEqual(list(grouped), ["CAR.", "sail", "wave"])
        self.assertEqual([int(s[0]) for _, s in grouped.values()], [2, 1, 3])
        self.assertEqual([c.kwargs.get("text") for c in detector.dp.call_args_list], [None, "car.", "wave."])
        grouped["wave"][1][:] = 4
        self.assertEqual(detector.boxes(image, "wave")[1][0], 3)
        self.assertEqual(detector._infer_boxes.call_count, 1)
        self.assertEqual(detector._predict.call_count, 2)

    def test_internal_frame_measurements_match_standalone_reports(self):
        from freedirector.harness import tools
        from freedirector.codecs import viz
        image = np.zeros((2, 16, 16, 3), dtype=np.uint8)
        image[1] = 255
        per = Mock()

        def infer(img, query, threshold):
            if img.getpixel((0, 0))[0] or query == "wave":
                return np.zeros((0, 4)), np.zeros(0)
            return np.array([[.1, .2, .3, .4], [.23, .3334, .88, 1.]]), np.array([.455, .98])

        per.boxes.side_effect = infer
        per.boxes_many.side_effect = lambda img, qs, threshold: {q: infer(img, q, threshold) for q in qs}
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(tools.client, "OUT", tmp),
              patch.object(tools, "_perception", return_value=per),
              patch.object(tools, "_existing_video", return_value=str(Path(tmp) / "synthetic.mp4")),
              patch.object(viz, "read_video", wraps=viz.read_video) as read):
            viz.write_video(str(Path(tmp) / "synthetic.mp4"), image)
            measured = tools.frame_detections("synthetic", ["sail", "wave"], .35)
            self.assertEqual(read.call_count, 1)
            self.assertEqual(per.boxes_many.call_count, 2)
            for q, samples in measured.items():
                result = tools.detect("synthetic", q, every=1, threshold=.35)
                self.assertEqual(samples, result["samples"])
            self.assertEqual(measured["sail"][0]["boxes"][0], [.23, .333, .88, 1., .98])

    def test_only_exact_rgb_and_settings_on_the_same_detector_are_reusable(self):
        detector = Perception.__new__(Perception)
        detector.dm = Mock(training=False)
        detector._detections = OrderedDict()
        detector._infer_boxes = Mock(return_value=(np.ones((1, 4)), np.ones(1)))
        image = Image.new("RGB", (8, 4))
        b, s = detector.boxes(image, "sail")
        b[:] = 0
        s[:] = 0
        b, s = detector.boxes(image.copy(), "sail")
        self.assertTrue(b.all() and s.all())
        self.assertEqual(detector._infer_boxes.call_count, 1)
        detector.boxes(image, "sail", threshold=.5)
        detector.boxes(image, "sail", text_threshold=.5)
        detector.boxes(image, "boat")
        detector.boxes(Image.new("RGB", (4, 8)), "sail")
        image.putpixel((0, 0), (0, 0, 1))
        detector.boxes(image, "sail")
        self.assertEqual(detector._infer_boxes.call_count, 6)
