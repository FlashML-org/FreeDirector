# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The latent operations (freedirector.edit.operations.ops), by layer: each operation alone (its raw form and what it refuses, saying
what it takes), then the contract between the layers (every recipe's edit decompiles into operations that compile
back to that very edit, each kind is the composition its docstring names, and an Edit shows the Pass its action
renders). An action and compose of its Pass through the real branch tool: tests.planning.test_edit's Harness.

    python -m unittest tests.planning.test_ops
"""
import json
import os
import unittest

from freedirector import edit
from freedirector.edit.operations.ops import Copy, Fill, Flip, Lock, Pass, Refine, Renoise, Shift, Steer, pull, push
from freedirector.edit.region import Region
from freedirector.edit.values import Shot, Take
from freedirector.harness.rendering import kinds

OBJ = Region({"detector": {"query": "person", "within": [0.667, 1.583]}})
TAKE = Take("take1", "[Shot 1] A couple argues. [Shot 2] Three curious bystanders run past.",
            (Shot(1, 0.0, 0.667), Shot(2, 0.667, 1.583)), 1.583, 1344, 768)


def cases():
    """Try each entry at every supported setting with two synthetic object names."""
    for kind, spec in kinds.KINDS.items():
        for query in ("ball", "cup"):
            entry = dict(kind=kind, name=kind, time=[0, 1], query=query)
            if kind == "remove":
                entry["at"] = [.5, .5, .25]
            if kind in ("move", "duplicate"):
                entry["dx"] = .2
            if kind.startswith("replace"):
                entry["phrase"] = "box"
            if kind == "replace":
                entry["rgb"] = [.2, .3, .4]
            for attempt in range(1, 2 + len(spec.tries)):
                try:
                    edit, _ = kinds.expand(dict(entry, attempt=attempt))
                except ValueError:
                    if attempt == 1:
                        raise
                    continue
                yield dict(entry=entry, attempt=attempt, edit=edit)


class Operations(unittest.TestCase):
    def test_each_operation_compiles_to_its_raw_state_op_or_steering(self):
        spec = OBJ.spec
        self.assertEqual(Fill(OBJ).raw(), {"type": "remove", "fill": "auto", "seed": "take", "mask": spec})
        self.assertEqual(Fill(OBJ, "hold", 2).raw(), {"type": "remove", "fill": "knn_hold", "seed": 2, "mask": spec})
        refilled = Pass(OBJ, [0, 1], ops=(Fill(OBJ, "knn", exclude=OBJ.grow(1)),), entry=4).edit()
        self.assertEqual(refilled["state_ops"][0]["exclude"], OBJ.grow(1).spec)       # a refill's: never from these
        self.assertEqual(Pass.of(refilled).edit("pass"), refilled)
        self.assertEqual(Shift(OBJ, 0.25).raw(),
                         {"type": "move", "dx": 0.25, "fill": "auto", "seed": "take", "mask": spec})
        self.assertEqual(Flip(OBJ, "plate").raw(), {"type": "mirror", "fill": "plate", "seed": "take", "mask": spec})
        self.assertEqual(Copy(OBJ, -0.2).raw(), {"type": "duplicate", "dx": -0.2, "mask": spec})
        copied = Pass(OBJ.shift(-0.2), [0, 1], ops=(Copy(OBJ, -0.2),), entry=2).edit()
        self.assertEqual(Pass.of(copied).edit("pass"), copied)
        self.assertEqual(Renoise(OBJ, 3).raw(), {"type": "renoise", "seed": 3, "mask": spec})
        self.assertEqual(Renoise(OBJ, paint=(0.6, 0.85, 0.18)).raw(),
                         {"type": "renoise", "seed": "take", "mask": spec, "fill_rgb": [0.6, 0.85, 0.18],
                          "blur_mask": spec})
        self.assertEqual(Renoise([0.1, 0.2, 0.3, 0.4]).raw()["mask"], {"box": [0.1, 0.2, 0.3, 0.4]})
        self.assertEqual((pull("a toy").raw(), push("bystanders", region=OBJ).raw()),
                         ({"phrase": "a toy", "inside": 3.0, "outside": 0.0},
                          {"phrase": "bystanders", "inside": -2.0, "region": spec}))
        self.assertEqual((Refine("man", OBJ).raw(), Lock().raw()),
                         ({"at": 3, "dilate": 1, "margin": 1, "query": "man", "with": spec}, {"from": 3, "blur": 2}))

    def test_an_operation_refuses_what_the_worker_cannot_do_saying_what_it_takes(self):
        for op, message in ((Fill(OBJ, "smear"), "fill 'smear': one of auto, plate, knn, hold"),
                            (Fill(OBJ, seed=1.5), 'seed 1.5: "take"'),
                            (Flip(OBJ, seed=True), "seed True: "),
                            (Shift(OBJ, 1.2), "dx 1.2: a fraction of the frame's width, between -1 and 1"),
                            (Copy(OBJ, -1.5), "dx -1.5: a fraction of the frame's width, between -1 and 1"),
                            (Renoise(OBJ, paint=(1, 2, 0)), r"rgb \[1, 2, 0\]: three numbers in 0..1"),
                            (Renoise(OBJ, outline=OBJ), "an outline is painted with paint"),
                            (Steer("bystanders", 0), "0 does nothing"),
                            (Steer(" ", -2), "give the prompt's words")):
            with self.subTest(message=message), self.assertRaisesRegex(edit.EditError, message):
                op.raw()

    def test_a_pass_needs_something_to_do_a_step_and_its_operations_in_their_place(self):
        for p, message in ((Pass(OBJ, [0.667, 1.583]), "a pass needs an operation"),
                           (Pass(OBJ, [0.667, 1.583], ops=(Fill(OBJ),), entry=8), "entry 8: the step it enters at"),
                           (Pass(OBJ, [0.667, 1.583], ops=(push("x"),)), "ops are Fill, Shift, Flip, Renoise or Copy, not "
                                                                         "Steer")):
            with self.subTest(message=message), self.assertRaisesRegex(edit.EditError, message):
                p.edit()
        p = Pass(OBJ, TAKE.shot(2), ops=(Fill(OBJ),), steer=(push("bystanders"),))
        self.assertEqual(p.edit("gone"), {"name": "gone", "start": 1, "time": [0.667, 1.583],
                                          "mask": {**OBJ.spec, "feather": 1}, "state_ops": [Fill(OBJ).raw()],
                                          "region_bias": [{"phrase": "bystanders", "inside": -2.0}]})
        self.assertEqual(p.changed(entry=3).edit("gone")["start"], 3)

    def test_a_raw_edit_no_operation_makes_is_refused_naming_its_part(self):
        """Not read with a part dropped (a steer's steps) nor failing on a recorded form (a refine as a list)."""
        raw = Pass(OBJ, [0, 1], ops=(Fill(OBJ),), refine=Refine("dog", OBJ)).edit()
        steps = {"phrase": "dog", "inside": 3.0, "steps": [2, 3, 4]}
        no_time = {k: v for k, v in raw.items() if k != "time"}
        for bad, message in (({**raw, "color": {"target_rgb": [1, 0, 0]}}, "the edit has color, which no operation"),
                             ({**raw, "state_ops": [{"type": "zoom", "mask": OBJ.spec}]}, "the state op zoom"),
                             ({**raw, "state_ops": [{**Fill(OBJ).raw(), "seam": 0}]}, "remove with seam"),
                             ({**raw, "state_ops": [{**Copy(OBJ, 0.1).raw(), "seed": 2}]}, "duplicate with seed"),
                             ({**raw, "region_bias": [steps]}, "the edit has region_bias .*steps"),
                             ({**raw, "refine": [raw["refine"]]}, "the edit has refine"),
                             ({**raw, "lock": {"from": 3}}, "the edit has lock"),
                             ({**raw, "state_ops": [{"type": "remove"}]}, "the state op remove has no mask"),
                             (no_time, "the edit has no time")):
            with self.subTest(message=message), self.assertRaisesRegex(edit.EditError, message):
                Pass.of(bad)
        self.assertEqual(Pass.of(raw).edit("pass"), raw)


class Contract(unittest.TestCase):
    def test_every_recipes_edit_decompiles_into_operations_that_compile_back_to_it(self):
        entries = list(cases())
        self.assertGreaterEqual(len(entries), 40)
        for g in entries:
            with self.subTest(kind=g["entry"]["kind"], attempt=g["attempt"], name=g["edit"]["name"]):
                self.assertEqual(Pass.of(g["edit"]).edit(g["edit"]["name"]), g["edit"])

    def test_each_kind_is_the_composition_its_docstring_names(self):
        first = {}
        for g in list(cases()):
            if g["attempt"] == 1 and not g["entry"].get("knobs"):
                first.setdefault(g["entry"]["kind"], (g["entry"], Pass.of(g["edit"])))
        self.assertEqual(set(first), set(kinds.KINDS))
        op = {"remove": Fill, "move": Shift, "mirror": Flip, "count": Renoise, "duplicate": Copy, "replace": Renoise,
              "replace_shape": Renoise}
        for kind, (entry, p) in first.items():
            with self.subTest(kind=kind):
                steer = p.steer or ()
                self.assertEqual([type(o) for o in p.ops], [op[kind]])
                self.assertEqual(len([s for s in steer if s.strength < 0]), len(entry.get("push") or []))
                self.assertEqual(len([s for s in steer if s.strength > 0]), 1 if entry.get("phrase") else 0)
                self.assertEqual((p.refine is not None, p.lock is not None), (kind == "mirror", kind == "replace"))
                self.assertEqual(p.entry, kinds.KINDS[kind].settings["start"])
                if kind.startswith("replace"):
                    self.assertEqual(p.ops[0].paint is not None, kind == "replace")

    def test_an_edit_shows_the_pass_its_action_renders(self):
        made = edit.Edit.remove("person", [0.146, 0.555, 0.71], protect=["sedan car"], push=["curious bystanders"])
        p = made.latent(TAKE)
        self.assertEqual(p.edit("remove"), kinds.expand(made.entry(TAKE))[0])
        self.assertEqual(([type(o).__name__ for o in p.ops], p.when, p.entry, [(s.words, s.strength) for s in p.steer]),
                         (["Fill"], [0.667, 1.583], 1, [("curious bystanders", -2)]))
        self.assertEqual(made.with_knobs(fill="knn").latent(TAKE).ops[0].method, "knn")
        with self.assertRaisesRegex(edit.EditError, "edit remove: kind remove takes no knob smear"):
            made.with_knobs(smear=1).latent(TAKE)


if __name__ == "__main__":
    unittest.main()
