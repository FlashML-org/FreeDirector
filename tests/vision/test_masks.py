# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Mask specs: their form (freedirector.vision.maskspec and the harness's mask schema) and their algebra in the
worker's Masks on the token and the 16 px latent grid (no model or GPU needed).

    python -m unittest tests.vision.test_masks
"""
import os
import shutil
import tempfile
import unittest
from unittest import mock

import torch

from freedirector.inference import edits
from freedirector.vision import maskspec
from freedirector.inference import sampler
from freedirector.codecs import viz
from freedirector.runtime.env import ENV
from freedirector.harness import ToolError, call, client, tools
from freedirector.harness import schema as S
from freedirector.harness.registry import validate
from freedirector.worker import Masks, footprint

CV = sampler.canvas(960, 544, 124)            # token grid [37, 17, 30], latent grid [37, 34, 60]
F_, H, W = CV.latent_frames, *CV.latent_hw
BOX = {"box": [0.5, 0.5, 0.7, 0.75]}           # token rows 8-12, columns 15-20


class Form(unittest.TestCase):
    def test_good_specs_pass(self):
        for spec in ({"box": [0, 0, 1, 1]},
                     {"union": [{"file": "a.pt"}, {"latent_file": "b.pt", "flip": True, "dilate": 1}],
                      "feather": 1, "protect": {"box": [0, 0, 0.1, 0.1]}},
                     {"minus": [{"box": [0, 0, 1, 1]}, {"detector": {"query": "dog", "grid": "latent"}}]}):
            self.assertEqual(maskspec.problems(spec), [])
            self.assertEqual(validate(spec, S.MASK), [])

    def test_shape_spec_is_checked_inside_compositions(self):
        good = dict(kind="ellipse", box=[.1, .2, .8, .9], inner=.6, degrees=-30)
        self.assertEqual(validate(dict(shape=good), S.MASK), [])
        for bad in (None, dict(good, kind="line"), dict(good, box=[.6, 0, .1, 1]), dict(good, inner=1),
                    dict(good, degrees=True), dict(good, degrees=float("nan")), dict(good, angle=24)):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, r"minus\[1\].shape"):
                maskspec.check(dict(minus=[BOX, dict(shape=bad)]))

    def test_bad_specs_are_refused(self):
        """They evaluated to the whole frame: an unknown key was ignored, an empty spec was all ones."""
        cases = {"empty": {}, "unknown key": {"box": [0, 0, 1, 1], "dilation": 2},
                 "only a modifier": {"invert": True}, "two bases": {"box": [0, 0, 1, 1], "file": "a.pt"},
                 "feather inside": {"union": [{"box": [0, 0, 1, 1], "feather": 1}]},
                 "protect inside": {"minus": [{"box": [0, 0, 1, 1]}, {"box": [0, 0, 1, 1], "protect": BOX}]},
                 "empty union": {"union": []}, "minus of one": {"minus": [{"box": [0, 0, 1, 1]}]},
                 "a part without a base": {"union": [BOX, {"shift": [0, 0.1]}]}, "not an object": {"union": ["a"]}}
        masks = Masks("cpu")
        for name, spec in cases.items():
            with self.subTest(name):
                self.assertTrue(maskspec.problems(spec))
                with self.assertRaises(ValueError):
                    masks.mask(spec, None, None, CV)
                with self.assertRaises(ValueError):
                    masks.lat_mask(spec, None, None, CV)

    def test_schema_checks_types_and_keys(self):
        self.assertEqual(set(S.MASK["properties"]), set(maskspec.KEYS))
        for spec in ({"box": [0, 0, 1]}, {"file": "a.pt", "dilate": 1.5}, {"file": "a.pt", "feather": 0.5},
                     {"box": [0, 0, 1, 1], "dilation": 1}, {"detector": {"query": "dog", "grid": "fine"}},
                     {"attention": {"names": ["dog"], "frac": 2}}, {"kmeans": {"k": 6, "cluster": [1]}}):
            with self.subTest(spec=spec):
                self.assertTrue(validate(spec, S.MASK))

    def test_the_worker_refuses_detector_leaves(self):
        with self.assertRaises(ValueError):
            Masks("cpu").mask({"detector": {"query": "dog"}}, None, None, CV)


class Algebra(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        self.masks = Masks("cpu")
        self.sub = torch.zeros(F_, H, W, dtype=torch.bool)
        self.sub[:, 9:14, 21:29] = True                       # odd rows: not aligned with the 2x2 token cells
        self.sub_file = self.save(self.sub, "sub_lat.pt")

    def save(self, m, name):
        path = os.path.join(self.dir, name)
        torch.save(m, path)
        return path

    def lat(self, spec):
        return self.masks.lat_mask(spec, None, None, CV)

    def test_latent_file_stays_at_16px(self):
        self.assertTrue(torch.equal(self.lat({"latent_file": self.sub_file}), self.sub.float()))
        self.assertTrue(torch.equal(self.masks.mask({"latent_file": self.sub_file}, None, None, CV),
                                    footprint(self.sub)))

    def test_shape_cells_rotate_in_pixel_space_and_compose_with_existing_masks(self):
        spec = dict(kind="rectangle", box=[21/W, 9/H, 29/W, 14/H])
        self.assertTrue(torch.equal(self.lat(dict(shape=spec)), self.sub.float()))
        spec = dict(kind="ellipse", box=[24/W, 15/H, 36/W, 19/H])
        ellipse = self.lat(dict(shape=spec)).bool()
        y, x = torch.meshgrid(torch.arange(H) + .5 - 17, torch.arange(W) + .5 - 30, indexing="ij")
        self.assertTrue(torch.equal(ellipse[0], (x/6)**2 + (y/2)**2 <= 1))
        ring = self.lat(dict(shape=dict(spec, degrees=90, inner=.5))).bool()
        radius = (x/2)**2 + (y/6)**2
        self.assertTrue(torch.equal(ring[0], (radius <= 1) & (radius >= .25)))
        masks = [dict(shape=spec), dict(shape=dict(spec, degrees=90, inner=.5))]
        self.assertTrue(torch.equal(self.lat(dict(minus=masks)).bool(), ellipse & ~ring))

    def test_shift_path_follows_each_latent_group_time_and_holds_the_endpoints(self):
        from freedirector.codecs import viz
        times = viz.latent_seconds(CV.frames, F_)
        path = [[times[1], 0, 0], [times[3], -2/H, 6/W]]
        spec = dict(latent_file=self.sub_file, shift_path=path)
        self.assertEqual(validate(spec, S.MASK), [])
        got = self.lat(spec)
        self.assertTrue(torch.equal(got[0], self.sub[0].float()))
        self.assertTrue(torch.equal(got[2], self.sub[2].roll((-1, 3), (0, 1)).float()))
        self.assertTrue(torch.equal(got[-1], self.sub[-1].roll((-2, 6), (0, 1)).float()))
        for invalid in ([], path[::-1], path * 2, [[0, 0]], [[0, 2, 0]], [[0, False, 1]], [[0, None, 0]]):
            with self.assertRaisesRegex(ValueError, "shift_path"):
                self.lat(dict(spec, shift_path=invalid))
        with self.assertRaisesRegex(ValueError, "choose shift"):
            self.lat(dict(spec, shift=[0, 0]))

    def test_scaled_mask_uses_the_move_map_before_clipping_at_the_edge(self):
        path = [[0, .12, 0], [2, -.08, .55]]
        times = viz.latent_seconds(CV.frames, F_)
        for scale in (.45, 1.7):
            for spec in (dict(latent_file=self.sub_file), BOX):
                subject = self.lat(spec).bool()
                theta = edits.subject_theta(subject, lambda t: min(times[t]/2, 1)*.55,
                                             lambda t: .12 - min(times[t]/2, 1)*.2, scale)
                expected = edits.warp_frames(subject.float()[None], theta)[0] >= .5
                got, fine = self.masks.grid_mask(dict(spec, scale=scale, shift_path=path), None, None, CV)
                self.assertTrue(fine)
                self.assertTrue(torch.equal(got, expected))
                direct = self.lat(dict(spec, scale=scale, shift=[-.08, .55]))
                self.assertTrue(torch.equal(direct[-1], expected[-1]))
        for scale in (0, -1, True, float("inf"), "2", 1e-100, 10**400):
            with self.assertRaisesRegex(ValueError, "scale"):
                self.lat(dict(BOX, scale=scale))

    def test_latent_file_modifiers(self):
        """shift, flip, dilate, temporal and time apply on the 16 px grid; they were dropped at the top level."""
        f = {"latent_file": self.sub_file}
        shifted = torch.zeros_like(self.sub)
        shifted[:, 9:14, 27:35] = True                        # dx 0.1 = 6 latent cells
        self.assertTrue(torch.equal(self.lat({**f, "shift": [0, 0.1]}), shifted.float()))
        self.assertTrue(torch.equal(self.lat({**f, "flip": True}), self.sub.flip(-1).float()))
        grown = torch.zeros_like(self.sub)
        grown[:, 7:16, 19:31] = True                          # dilate 1 = one 32 px cell = two latent cells
        self.assertTrue(torch.equal(self.lat({**f, "dilate": 1}), grown.float()))
        one = torch.zeros_like(self.sub)
        one[10, 9:14, 21:29] = True
        spread = self.lat({"latent_file": self.save(one, "one_lat.pt"), "temporal": 2})
        self.assertEqual(spread.flatten(1).amax(1).nonzero().flatten().tolist(), [8, 9, 10, 11, 12])
        for time in ([0, 1.0], [2.0, 3.55]):
            on = self.lat({**f, "time": time}).flatten(1).amax(1) > 0
            self.assertEqual(on.tolist(), viz.latents_in(*time, CV.frames, F_))
        self.assertTrue(torch.equal(self.lat({**f, "invert": True}), (~self.sub).float()))

    def test_trail_joins_a_mask_to_its_path_behind_it(self):
        """A 2-cell square moving right 2 cells a frame, then back left (a swing), then jumping (a cut): its trail
        lies behind it each way, the jump draws no long one, and a still mask's trail is itself."""
        m = torch.zeros(F_, H, W, dtype=torch.bool)
        for f, x in enumerate([10, 12, 14, 16, 14, 12, 40]):
            m[f, 20:22, x:x + 2] = True
        out = self.lat({"latent_file": self.save(m, "path_lat.pt"), "trail": 1}) > 0
        self.assertEqual((bool(out[2, 20, 12]), bool(out[2, 20, 16])), (True, False))     # moving right: behind left
        self.assertEqual((bool(out[5, 20, 14]), bool(out[5, 20, 10])), (True, False))     # moving left: behind right
        self.assertLessEqual(int(out[6].sum()), int(m[6].sum()) + 4)
        still = torch.zeros_like(m)
        still[:, 20:22, 10:12] = True
        self.assertTrue(torch.equal(self.lat({"latent_file": self.save(still, "still_lat.pt"), "trail": 2}) > 0,
                                    still))

    def test_bbox_fills_each_frame_to_its_rectangle(self):
        """The room a new object takes its own shape in: an L of cells becomes its bounding rectangle in its frame,
        then dilate grows that; a frame without cells stays empty."""
        ell = torch.zeros(F_, H, W, dtype=torch.bool)
        ell[3, 10:20, 30:33] = True
        ell[3, 18:20, 30:40] = True
        f = {"latent_file": self.save(ell, "ell_lat.pt"), "bbox": True}
        box = torch.zeros_like(ell)
        box[3, 10:20, 30:40] = True
        self.assertTrue(torch.equal(self.lat(f), box.float()))
        grown = torch.zeros_like(ell)
        grown[3, 8:22, 28:42] = True                          # dilate 1 = one 32 px cell = two latent cells
        self.assertTrue(torch.equal(self.lat({**f, "dilate": 1}), grown.float()))

    def test_compositions_keep_the_finest_grid(self):
        """A union holding a latent_file is on the 16 px grid (it was pooled to its 32 px footprint)."""
        box = self.masks.mask(BOX, None, None, CV)
        union = self.lat({"union": [{"latent_file": self.sub_file}, BOX]})
        self.assertTrue(torch.equal(union, (self.sub | (edits.to_latent(box, CV) > 0)).float()))
        minus = self.lat({"minus": [BOX, {"latent_file": self.sub_file}]})
        self.assertTrue(torch.equal(minus, ((edits.to_latent(box, CV) > 0) & ~self.sub).float()))
        both = self.lat({"intersect": [{"latent_file": self.sub_file}, {"latent_file": self.sub_file, "flip": True}]})
        self.assertTrue(torch.equal(both, (self.sub & self.sub.flip(-1)).float()))
        mirrored = self.lat({"union": [{"latent_file": self.sub_file}, {"latent_file": self.sub_file, "flip": True}]})
        self.assertTrue(torch.equal(mirrored, (self.sub | self.sub.flip(-1)).float()))
        self.assertTrue(torch.equal(self.lat({"union": [BOX, BOX]}), edits.to_latent(box, CV)))   # token stays token

    def test_region_of_a_latent_union(self):
        spec = {"union": [{"latent_file": self.sub_file}, {"latent_file": self.sub_file, "flip": True}], "feather": 1,
                "protect": {"latent_file": self.sub_file, "flip": True}}
        lat = self.masks.edit_region(spec, None, None, CV)
        self.assertTrue((lat[self.sub] == 1).all())
        self.assertTrue((lat[self.sub.flip(-1)] == 0).all())                       # protected
        ring = edits.dilate_mask(self.sub, 1) & ~self.sub
        self.assertTrue(((lat[ring] > 0) & (lat[ring] < 1)).all())                 # the feather, 16 px wide

    def test_files_on_the_wrong_grid_are_refused(self):
        tok_file = self.save(footprint(self.sub), "sub_tok.pt")
        with self.assertRaises(ValueError):
            self.lat({"latent_file": tok_file})
        with self.assertRaises(ValueError):
            self.lat({"file": self.sub_file})


class Resolve(unittest.TestCase):
    """The harness checks a spec at every level and wires a detector's guard file into the protect."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name in ("JOBS", "QUEUE", "OUT"):
            patch = mock.patch.object(client, name, tmp.name)
            patch.start()
            self.addCleanup(patch.stop)

    def spec(self, mask):
        return call("make_mask", {"source": "take", "mask": mask}, dry_run=True)["spec"]

    def test_guard_joins_the_protect(self):
        people = {"detector": {"query": "person", "minus": ["cup"], "grid": "latent"}}
        spec = self.spec({"union": [people, BOX], "feather": 1})
        guard = {"latent_file": spec["union"][0]["latent_file"][:-3] + "_guard.pt"}
        self.assertEqual(spec["protect"], guard)
        spec = self.spec({"union": [people, BOX], "protect": BOX})
        self.assertEqual(spec["protect"], {"union": [BOX, guard]})
        plain = self.spec({"detector": {"query": "person"}})
        self.assertNotIn("protect", plain)

    def test_detector_base_keeps_an_explicit_detector_guard_and_resolves_both(self):
        main = dict(detector=dict(query="coat", protect=["hand"]))
        guard = dict(detector=dict(query="scarf", grid="latent"))
        resolved = self.spec(dict(main, protect=guard))
        self.assertEqual(resolved["protect"]["union"],
                         [self.spec(guard), dict(file=resolved["file"][:-3] + "_guard.pt")])
        with self.assertRaisesRegex(ToolError, r"mask\.bbox alongside .*mask\.detector"):
            self.spec(dict(detector=dict(query="coat", bbox=True)))
        with self.assertRaisesRegex(ToolError, r"union\[0\]\.bbox"):
            self.spec(dict(union=[dict(detector=dict(query="coat", bbox=True))]))

    def test_a_protect_mask_is_named_apart_from_those_made_before_the_drifting_track_fix(self):

        def named(opts, *marks):
            return f"raincoat_{tools._digest(['/nowhere/take.mp4', None, opts, *marks, tools.MASKS_BUILT])}.pt"
        held, bare = {"query": "raincoat", "protect": ["face"]}, {"query": "raincoat"}
        with mock.patch.object(ENV.SEGMENTER, "value", "sam2.1"):
            files = [os.path.basename(self.spec({"detector": {**o, "video": "/nowhere/take.mp4"}})["file"])
                     for o in (held, bare)]
        self.assertEqual(files, [named(held, "protect spares the object where it was picked"), named(bare)])

    def points(self, *at, query="person", protect=("young man",), within=None):
        """An object's detector leaves, one a point, as kinds makes them."""
        return [{"detector": {"query": query, "near": list(p), "track": True, "grid": "latent",
                              **({"protect": list(protect)} if protect else {}),
                              **({"within": list(within)} if within else {})}} for p in at]

    def bystanders(self):
        return self.points([0.1, 0.6, 1.0], [0.6, 0.6, 1.0])

    @staticmethod
    def guard(resolved):
        return {"latent_file": resolved["latent_file"][:-3] + "_guard.pt"}

    def region(self, spec, cells):
        """The worker's region of a resolved spec, its files written first ({path: bool cells})."""
        for path, m in cells.items():
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save(m, path)
        return Masks("cpu").edit_region(spec, None, None, CV)

    def test_an_objects_points_guard_less_their_own_cells(self):
        a, b = self.bystanders()
        spec = self.spec({"union": [a, b]})
        files = [{"latent_file": part["latent_file"]} for part in spec["union"]]
        self.assertEqual(spec["protect"], {"minus": [{"union": [self.guard(f) for f in files]}, {"union": files}]})
        holder = {"detector": {"query": "fighter", "all": True, "dilate": 8, "grid": "latent"}}
        narrowed = self.spec({"intersect": [{"union": [a, b]}, holder]})     # of: the holder only narrows
        self.assertEqual(narrowed["protect"], spec["protect"])

    def test_other_specs_keep_their_guards(self):
        """As before the points' rule: one object in two shots (the toy's job), at two places (a move), narrowed by
        a holder (of), beside another object with other protect words; and a minus's second mask, taken away, holds
        nothing."""
        a, b = self.bystanders()
        ga, guard_b = self.guard(self.spec(a)), self.guard(self.spec(b))
        early, late = self.points([0.1, 0.6, 1.0], within=[0, 2]) + self.points([0.1, 0.6, 3.0], within=[2, 4])
        shots = self.spec({"union": [early, late]})
        self.assertEqual(shots["protect"], {"union": [self.guard(p) for p in shots["union"]]})
        self.assertEqual(self.spec({"union": [a, {**a, "shift": [0.2, 0]}]})["protect"], {"union": [ga, ga]})
        holder = {"detector": {"query": "fighter", "all": True, "dilate": 8, "grid": "latent"}}
        self.assertEqual(self.spec({"intersect": [a, holder]})["protect"], ga)
        other = self.points([0.6, 0.6, 1.0], protect=("young woman",))[0]
        self.assertEqual(self.spec({"union": [a, other]})["protect"], {"union": [ga, self.guard(self.spec(other))]})
        self.assertEqual(self.spec({"minus": [a, b]})["protect"], ga)
        self.assertNotEqual(ga, guard_b)

    def test_two_objects_under_one_protect_word_are_both_edited(self):
        """Each bystander's guard holds the other (a man too) and the young man beside the first: the region
        re-renders both bystanders and still holds the young man from the feather."""
        spec = self.spec({"union": self.bystanders(), "feather": 1})
        first, second, man = (torch.zeros(F_, H, W, dtype=torch.bool) for _ in range(3))
        first[:, 2:8, 2:10], second[:, 2:8, 30:38], man[:, 2:8, 10:14] = True, True, True
        a, b = (part["latent_file"] for part in spec["union"])
        region = self.region(spec, {a: first, b: second, a[:-3] + "_guard.pt": second | man,
                                    b[:-3] + "_guard.pt": first | man})
        self.assertTrue((region[first] == 1).all() and (region[second] == 1).all())
        self.assertTrue((region[man] == 0).all())

    def test_a_holder_never_frees_a_protected_neighbour(self):
        """replace(query="sword", of="fighter", protect=["hand"]): the hand beside the blade, inside the fighter's
        grown cells, is held from the feather."""
        sword = self.points([0.3, 0.3, 1.0], query="sword", protect=("hand",))[0]
        holder = {"detector": {"query": "fighter", "all": True, "dilate": 8, "grid": "latent"}}
        spec = self.spec({"intersect": [sword, holder], "feather": 1})
        blade, hand, body = (torch.zeros(F_, H, W, dtype=torch.bool) for _ in range(3))
        blade[:, 4:10, 10:14], hand[:, 4:10, 14:18], body[:, 0:20, 0:30] = True, True, True
        s, f = (part["latent_file"] for part in spec["intersect"])
        region = self.region(spec, {s: blade, s[:-3] + "_guard.pt": hand, f: body})
        self.assertTrue((region[blade] == 1).all())
        self.assertTrue((region[hand] == 0).all())

    def test_a_taken_away_objects_guard_holds_nothing(self):
        """minus(a, b) with both under "young man": b's guard holds a, and a is still re-rendered."""
        spec = self.spec({"minus": self.bystanders(), "feather": 1})
        first, second, man = (torch.zeros(F_, H, W, dtype=torch.bool) for _ in range(3))
        first[:, 2:8, 2:10], second[:, 2:8, 30:38], man[:, 2:8, 10:14] = True, True, True
        a, b = (part["latent_file"] for part in spec["minus"])
        region = self.region(spec, {a: first, b: second, a[:-3] + "_guard.pt": second | man,
                                    b[:-3] + "_guard.pt": first | man})
        self.assertTrue((region[first] == 1).all())
        self.assertTrue((region[man] == 0).all())

    def test_nested_problems_are_refused(self):
        for mask in ({"union": [BOX, {"box": [0, 0, 1, 1], "feather": 1}]},
                     {"union": [BOX, {"box": [0, 0, 1, 1], "dilate": -1}]},
                     {"minus": [BOX, {"detector": {"query": "cup", "grid": "fine"}}]},
                     {"union": [BOX, {"file": "a.pt", "flip": "yes"}]}):
            with self.subTest(mask=mask), self.assertRaises(ToolError):
                self.spec(mask)


if __name__ == "__main__":
    unittest.main()
