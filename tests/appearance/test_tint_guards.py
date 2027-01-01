# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Per-query protection on synthetic tint drafts and the draft step of a restyle."""
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from freedirector import layers
from freedirector.codecs import viz
from freedirector.harness import ToolError, call
from freedirector.harness.composition import chains
from freedirector.harness import client
from freedirector.harness.composition import layertools
from tests.composition.test_layertools import CV2, Jobs, N, flat


@unittest.skipUnless(CV2, "needs OpenCV")
class TintGuards(Jobs, unittest.TestCase):
    def test_white_core_warning_does_not_change_explicit_paint_or_count_padding(self):
        frames = flat()
        frames[:, 8:56, 12:100] = 45
        frames[:4, 8:56, 12:56] = 150
        self.job("t", frames)
        subject = np.zeros(frames.shape[:3], bool)
        subject[:, 8:56, 12:100] = True
        args = dict(source="t", query="cloth", rgb=[1, 1, 1], select="all", fixed_outline=True)
        with patch.object(layertools, "_pixels", return_value=subject):
            flat_white = call("draft_tint", dict(args, flatten=1))
            shaded = call("draft_tint", dict(args, select="neutral", rgb=[.9] * 3))
            # A white tail alone must not trigger advice about visible material.
            with patch.object(layertools, "_visible_view", return_value=np.s_[:4, 12:52, 62:96]), \
                 patch.object(layers, "tint", return_value=(
                     np.where((np.arange(N) >= 4)[:, None, None, None], np.uint8(255), frames),
                     subject.astype(np.float32))):
                tail = call("draft_tint", args)
        self.assertIn("select=neutral", " ".join(flat_white["warnings"]))
        self.assertNotIn("near white", " ".join(shaded["warnings"] + tail["warnings"]))

    def test_part_union_cannot_hide_the_owner_or_hold_unrelated_objects(self):
        from freedirector.vision import regions

        frames = flat()[:3]
        owner = np.zeros(frames.shape[:3], bool)
        owner[:, 16:48, 40:80] = True
        masks = np.zeros_like(owner)
        masks[:, :, :32] = True  # another instance makes whole-frame IoU small
        masks[0, 20:32, 45:52] = True
        masks[1] |= owner[1]
        self.per.sam3 = Mock()
        self.per.sam3.text_masks.return_value = masks
        held = layertools._tracked(self.per, frames, "buckle", regions.options(all=True), owner, concept=True)
        np.testing.assert_array_equal(held[0] & owner[0], masks[0] & owner[0])
        self.assertFalse(held[1:].any())
        self.per.sam3.text_masks.return_value = np.zeros_like(owner)
        with patch.object(regions, "instance_tracks", return_value=[masks]):
            fallback = layertools._tracked(self.per, frames, "buckle", regions.options(all=True), owner, concept=True)
        np.testing.assert_array_equal(held, fallback)

    def test_measured_hues_do_not_override_the_requested_paint_method(self):
        frames = flat()
        frames[:, 8:56, 12:100] = (30, 65, 125)
        frames[:, 20:42, 40:60] = 92
        self.job("t", frames)
        subject = np.zeros(frames.shape[:3], bool)
        subject[:, 8:56, 12:100] = True
        args = dict(source="t", query="cloth", rgb=[1, .5, 0], fixed_outline=True)
        with patch.object(layertools, "_pixels", return_value=subject), \
                patch.object(layers, "tint_hue", wraps=layers.tint_hue) as tint_hue:
            measured = call("draft_tint", args)
            swatch = measured["source_hues"][0]
            self.assertGreater(swatch["sample_share"], .5)
            tint_hue.assert_not_called()
            draft = call("draft_tint", dict(args, source_rgb=swatch["rgb"], match_value=True))
            tint_hue.assert_called_once()
        painted, _ = layertools._composite_masks(draft["masks"], "t", subject.shape)
        self.assertFalse(painted[:, 24:38, 44:56].any())
        self.assertTrue(painted[:, 12:50, 16:36].all())
        np.testing.assert_allclose(viz.read_video(draft["draft"])[0, 24, 22], [255, 128, 0], atol=10)

    def test_a_colour_words_hue_that_selects_little_paints_the_dominant_class(self):

        frames = flat()
        frames[:, 8:56, 12:100] = (79, 84, 48)                       # a dark olive surface
        self.job("o", frames)
        subject = np.zeros(frames.shape[:3], bool)
        subject[:, 8:56, 12:100] = True
        args = dict(source="o", query="jacket", rgb=[0.5, 0, 0.125], fixed_outline=True, source_rgb=[0, 128 / 255, 0])
        with patch.object(layertools, "_pixels", return_value=subject):
            named = call("draft_tint", dict(args, source_near=True))
            self.assertGreater(layertools._composite_masks(named["masks"], "o", subject.shape)[0].mean(), .2)
            self.assertIn("its dominant colour class painted instead", " ".join(named["warnings"]))
            with self.assertRaisesRegex(ToolError, "No clear source_rgb match"):
                call("draft_tint", args)

    def test_fixed_outline_limits_even_a_full_frame_repair_to_the_guarded_surface(self):
        frames = flat()
        self.job("t", frames)
        self.worker(drawn=np.full_like(frames, (240, 20, 20)))
        surface = np.zeros(frames.shape[:3], bool)
        surface[2:, 12:52, 32:96] = True
        strap = np.zeros_like(surface)
        strap[:, 12:52, 54:68] = True
        self.per.sam3 = Mock()
        self.per.sam3.text_masks.side_effect = [surface, strap]
        args = dict(source="t", query="bag", rgb=[1, 0, 0], select="all", leave=["strap"],
                    phrase="red bag", prompt="A red bag.", verify=False, finish="refine", id="rd")
        with self.assertRaisesRegex(ToolError, "also"):
            call("restyle_by_draft", dict(args, also=["belt"]), dry_run=True)
        with patch.object(layertools, "_whole", side_effect=AssertionError("cannot expand the painted surface")):
            result = call("restyle_by_draft", args)
        self.assertEqual(self.per.sam3.text_masks.call_count, 2)
        saved, guard = layertools._composite_masks(result["calls"][0]["masks"], "t", surface.shape)
        self.assertFalse(saved[~surface | strap].any())
        np.testing.assert_array_equal(guard, strap)
        movie = viz.read_video(result["take"])
        self.assertGreater(movie[-1, 32, 40, 0], 220)
        for pixel in (movie[0, 32, 40], movie[-1, 32, 60], movie[-1, 32, 20]):
            np.testing.assert_allclose(pixel, 100, atol=7)

    def test_overlapping_guards_cannot_leave_only_the_working_tail_editable(self):
        frames = flat()
        self.job("t", frames, kind="import", path=str(Path(client.OUT) / "source.mp4"))
        path = Path(client.job_dir("t")) / "record.json"
        path.write_text(json.dumps(dict(json.loads(path.read_text()), tail_frames=4)))
        subject = np.zeros(frames.shape[:3], bool)
        subject[:, 8:40, 32:96] = True
        left, right = np.zeros_like(subject), np.zeros_like(subject)
        left[:-4, :, :65] = True
        right[:-4, :, 64:] = True
        with patch.object(layertools, "_pixels", side_effect=[subject, left, right]), \
                patch.object(layers, "tint", side_effect=AssertionError("An empty edit cannot be painted")):
            with self.assertRaisesRegex(ToolError, "'panel', 'strap'.*cover all visible pixels of 'bag'"):
                call("draft_tint", dict(source="t", query="bag", rgb=[0, 1, 0], leave=["panel", "strap"]))

    def test_each_query_counts_its_effective_mask_before_union_without_retracking(self):
        frames = flat()
        frames[:24, 8:56, 24:104] = 245
        frames[:24, 8:24, 52:76] = 165
        frames[1, 8:56, 24:104] = 165  # The part fills the robe for one frame.
        frames[:, 16:48, :12] = 200
        self.job("t", frames)
        # The stand-in tracks the same small patch for face and trousers, and the whole robe for tracksuit.
        args = dict(source="t", query="robe", rgb=[1, 0, 0], select="all", leave=["face", "tracksuit"],
                    protect=["trousers", "person", "tracksuit"])
        with patch.object(layertools, "_pixels", wraps=layertools._pixels) as pixels:
            result = call("draft_tint", args)
        self.assertEqual([c.args[2] for c in pixels.call_args_list], ["robe", *args["leave"], *args["protect"]])
        self.assertEqual(result["guards"], [
            dict(query="face", role="leave", frames_seen=23, frames_on_subject=23),
            dict(query="tracksuit", role="leave", frames_seen=0, frames_on_subject=0),
            dict(query="trousers", role="protect", frames_seen=24, frames_on_subject=24),
            dict(query="person", role="protect", frames_seen=N, frames_on_subject=24),
            dict(query="tracksuit", role="protect", frames_seen=0, frames_on_subject=0),
        ])
        self.assertEqual(len(result["warnings"]), 3)
        self.assertIn("1 of 24 visible frames. The first gap is at frame 1.", result["warnings"][-1])
        for warning, role in zip(result["warnings"], ("leave", "protect")):
            self.assertIn(role, warning)
            self.assertIn("tracksuit", warning)
            self.assertIn("retry", warning)
        painted, kept = layertools._composite_masks(result["masks"], "t", frames.shape[:3])
        expected = layers.grow(self.per.level(frames, "trousers"), 4) | self.per.level(frames, "person")
        np.testing.assert_array_equal(kept, expected)
        self.assertFalse(painted[kept].any())

    def test_temporary_conflicts_report_the_first_gap_without_blocking_other_frames(self):
        frames = flat()
        self.job("t", frames)
        subject = np.zeros(frames.shape[:3], bool)
        subject[:, 8:40, 32:96] = True
        extra = np.zeros_like(subject)
        extra[:, 8:40, :16] = True
        part = np.zeros_like(subject)
        part[6:9] = subject[6:9]
        with patch.object(layertools, "_pixels", side_effect=[subject, extra, part]):
            draft = call("draft_tint", dict(source="t", query="bag", rgb=[0, 1, 0], leave=["button", "strap"]))
        warning, = draft["warnings"]
        self.assertIn("strap", warning)
        self.assertNotIn("button", warning)
        self.assertIn("3 of ", warning)
        self.assertIn("first gap is at frame 6.", warning)

    def test_counts_exclude_shot_gaps_edge_padding_and_repeated_tail(self):
        frames = flat()
        frames[:, 8:48, 24:96] = 245
        frames[:, 16:32, 104:120] = 140
        frames[:, 16:32, :8] = 200
        frames[24:96, 16:32, :16] = 200
        frames[120:, 16:32, :16] = 200
        self.job("t", frames, kind="import", path=str(Path(client.OUT) / "moved.mp4"), pad=True)
        record = Path(client.job_dir("t")) / "record.json"
        record.write_text(json.dumps(dict(json.loads(record.read_text()), source_box=[8, 8, 120, 56],
                                          tail_frames=N-120)))
        result = call("draft_tint", dict(source="t", query="dog", rgb=[1, 0, 0], shots=[[0, 1], [4, N/24]],
                                         leave=["hat"], protect=["person"]))
        self.assertEqual(result["guards"], [
            dict(query="hat", role="leave", frames_seen=48, frames_on_subject=48),
            dict(query="person", role="protect", frames_seen=0, frames_on_subject=0),
        ])
        self.assertEqual(len(result["warnings"]), 1)
        self.assertIn("person", result["warnings"][0])

    def test_hue_tint_excludes_the_tail_of_an_older_import_without_a_recorded_count(self):
        frames = flat()
        frames[:, 8:48, 24:96] = [245, 60, 50]
        frames[:, 16:32, :12] = 200
        path = str(Path(client.OUT).parent / "short.mp4")
        viz.write_video(path, frames[:-4], crf=0)
        self.job("t", frames, kind="import", path=path)
        result = call("draft_tint", dict(source="t", query="dog", rgb=[0, 1, 0], source_rgb=[1, 0, 0],
                                         protect=["person"]))
        self.assertEqual(result["guards"], [
            dict(query="person", role="protect", frames_seen=N-4, frames_on_subject=N-4),
        ])
        self.assertEqual(result["warnings"], [])

    def test_nested_draft_reports_empty_guards_and_leaves_unprotected_paint_unchanged(self):
        frames = flat()
        frames[:, :32, 64:96] = 255
        self.job("t", frames)
        self.worker()
        args = dict(source="t", query="dog", rgb=[.95, .1, .1])
        plain = call("draft_tint", args)
        self.assertEqual((plain["guards"], plain["warnings"], plain["guard"]), ([], [], None))
        with patch.object(chains, "_checked", return_value={}):
            chain = call("restyle_by_draft", dict(args, prompt="A red dog.", phrase="red dog", new_query="dog",
                                                   id="rd", leave=["collar"], protect=["fence"]))
        draft = chain["calls"][0]
        self.assertEqual(draft["tool"], "draft_tint")
        self.assertEqual(draft["guards"], [
            dict(query="collar", role="leave", frames_seen=0, frames_on_subject=0),
            dict(query="fence", role="protect", frames_seen=0, frames_on_subject=0),
        ])
        self.assertEqual(len(draft["warnings"]), 2)
        self.assertIn("collar", draft["warnings"][0])
        self.assertIn("fence", draft["warnings"][1])
        self.assertIsNone(draft["guard"])
        with np.load(plain["masks"]) as a, np.load(draft["masks"]) as b:
            np.testing.assert_array_equal(a["tint_bits"], b["tint_bits"])

    def test_draft_tint_preview_reuses_shot_point_grouping_for_rounded_frames_and_exclusive_end(self):
        base = dict(source="t", query="dog", rgb=[0.9, 0.1, 0.1])
        invalid = [
            ("exclusive_end", [[0.0, 1.0]], [[0.5, 0.5, 1.0]]),
            ("rounds_to_end", [[0.0, 1.0]], [[0.5, 0.5, 23.6 / 24]]),
            ("gap_between_shots", [[0.0, 0.5], [1.0, 1.5]], [[0.5, 0.5, 0.75]]),
            ("outside_shot", [[0.5, 1.0]], [[0.5, 0.5, 0.25]]),
            ("overlapping_shots", [[0.0, 1.0], [0.5, 1.5]], [[0.5, 0.5, 0.75]]),
        ]
        for label, shots, at in invalid:
            with self.subTest(invalid=label):
                with self.assertRaisesRegex(ToolError, r"must be inside exactly one selected shot"):
                    call("draft_tint", dict(base, shots=shots, at=at), dry_run=True)

        valid = [
            ("start_frame", [[0.0, 1.0]], [[0.5, 0.5, 0.0]]),
            ("last_valid_frame", [[0.0, 1.0]], [[0.5, 0.5, 23 / 24]]),
            ("rounds_inside", [[0.0, 1.0]], [[0.5, 0.5, 23.4 / 24]]),
            ("cut_belongs_to_second", [[0.0, 0.5], [0.5, 1.0]], [[0.5, 0.5, 0.5]]),
        ]
        for label, shots, at in valid:
            with self.subTest(valid=label):
                res = call("draft_tint", dict(base, shots=shots, at=at), dry_run=True)
                self.assertTrue(res["dry_run"])
