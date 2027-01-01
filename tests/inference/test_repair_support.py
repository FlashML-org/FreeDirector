# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Nominal repair support, trust boundaries, decode errors, and real receipt shaping."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from freedirector.edit.operations import primitives
from freedirector.harness.composition import chains
from freedirector.harness import client
from freedirector.harness.verification import observations
from freedirector.video_agent.workflow import subject
from tests.composition.test_layertools import Jobs, flat
from tests.planning.test_subject_edits import SubjectEdits


def _save_pt(path, obj):
    torch.save(obj, str(path))
    return {"latent_file": str(path)}


class TestNominalRepairSupport(unittest.TestCase):
    def test_empty_partial_full_and_unprotected_support(self):
        # 1. Empty request -> held_fraction is None.
        empty = torch.zeros((4, 3, 4), dtype=torch.bool)
        pub = observations.nominal_support(empty)
        self.assertEqual(pub["status"], "ok")
        self.assertEqual(pub["scope"], "nominal_before_feather")
        self.assertEqual(pub["requested"], 0)
        self.assertEqual(pub["held_inside"], 0)
        self.assertEqual(pub["available"], 0)
        self.assertIsNone(pub["held_fraction"])
        self.assertEqual(pub["fully_blocked_steps"], [])
        self.assertEqual(pub["fully_blocked_count"], 0)

        # 2. No protection -> all requested cells available.
        req = torch.zeros((4, 3, 4), dtype=torch.bool)
        req[0, 0:2, 0:2] = True  # 4 cells
        req[2, 1:3, 1:3] = True  # 4 cells
        pub_free = observations.nominal_support(req, None)
        self.assertEqual(pub_free["requested"], 8)
        self.assertEqual(pub_free["held_inside"], 0)
        self.assertEqual(pub_free["available"], 8)
        self.assertEqual(pub_free["held_fraction"], 0.0)
        self.assertEqual(pub_free["fully_blocked_steps"], [])

        # 3. Partial protection blocking step 0 completely and half of step 2.
        prot = torch.zeros_like(req)
        prot[0] = True
        prot[2, 1, 1:3] = True
        pub_part = observations.nominal_support(req, prot)
        self.assertEqual(pub_part["requested"], 8)
        self.assertEqual(pub_part["held_inside"], 6)
        self.assertEqual(pub_part["available"], 2)
        self.assertEqual(pub_part["held_fraction"], 0.75)
        self.assertEqual(pub_part["fully_blocked_steps"], [0])
        self.assertEqual(pub_part["fully_blocked_count"], 1)

        # 4. Full protection -> available == 0, both active steps blocked.
        pub_full = observations.nominal_support(req, torch.ones_like(req))
        self.assertEqual(pub_full["available"], 0)
        self.assertEqual(pub_full["held_fraction"], 1.0)
        self.assertEqual(pub_full["fully_blocked_steps"], [0, 2])
        self.assertEqual(pub_full["fully_blocked_count"], 2)

        # 5. Shifted supports with equal remaining counts report counts accurately without inventing equality.
        r1 = torch.zeros((4, 3, 4), dtype=torch.bool)
        r1[1, 0:2, 0:2] = True
        r2 = torch.zeros((4, 3, 4), dtype=torch.bool)
        r2[1, 1:3, 2:4] = True
        p1, p2 = observations.nominal_support(r1), observations.nominal_support(r2)
        self.assertEqual(p1["available"], p2["available"])
        self.assertNotIn("comparison", p1)
        self.assertNotIn("comparison", p2)

        # 6. Box expansion covered by protection leaves identical remaining count and reports higher held_inside.
        r_box = torch.zeros((4, 3, 4), dtype=torch.bool)
        r_box[1, 0:3, 0:4] = True
        guard = torch.zeros((4, 3, 4), dtype=torch.bool)
        guard[1, 0:3, 0:4] = True
        guard[1, 0:2, 0:2] = False
        p_box = observations.nominal_support(r_box, guard)
        self.assertGreater(p_box["requested"], p1["requested"])
        self.assertEqual(p_box["available"], p1["available"])
        self.assertEqual(p_box["held_inside"], p_box["requested"] - p1["available"])

    def test_trust_boundary_and_corrupt_or_empty_artifacts_in_both_roles(self):
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as outside:
            trusted = Path(root)
            out_dir = Path(outside)
            valid_t = torch.zeros((2, 3, 4), dtype=torch.bool)
            valid_t[0, 1, 1] = True
            valid_spec = _save_pt(trusted / "valid.pt", valid_t)
            outside_spec = _save_pt(out_dir / "outside.pt", valid_t)

            # Symlink inside client.OUT must be rejected.
            sym = trusted / "link.pt"
            os.symlink(trusted / "valid.pt", sym)
            sym_spec = {"latent_file": str(sym)}

            # Empty, truncated/corrupt, non-binary, wrong-shape, and non-tensor artifacts under trusted client.OUT.
            empty_pt = trusted / "empty.pt"
            empty_pt.write_bytes(b"")
            garbage_pt = trusted / "garbage.pt"
            garbage_pt.write_bytes(b"\x80\x04\x95corrupt-pickle-stream")
            badzip_pt = trusted / "badzip.pt"
            badzip_pt.write_bytes(b"PK\x03\x04truncated-zip")
            nonbin_spec = _save_pt(trusted / "nonbin.pt", torch.full((2, 3, 4), 0.5))
            wrongshape_spec = _save_pt(trusted / "wrongshape.pt", torch.zeros((2, 3, 5), dtype=torch.bool))
            dict_spec = _save_pt(trusted / "dict.pt", {"not": "a tensor"})

            with mock.patch.object(client, "OUT", str(trusted)):
                for bad in (outside_spec, sym_spec, {"latent_file": str(empty_pt)},
                            {"latent_file": str(garbage_pt)}, {"latent_file": str(badzip_pt)},
                            nonbin_spec, dict_spec):
                    pub_primary = observations.nominal_support_from_specs(bad, None)
                    self.assertEqual(pub_primary["status"], "unavailable")

                    # Valid 2x3x4 primary + bad held mask MUST return unavailable (never drop protection!).
                    pub_held = observations.nominal_support_from_specs(valid_spec, bad)
                    self.assertEqual(pub_held["status"], "unavailable")

                pub_mismatch = observations.nominal_support_from_specs(valid_spec, wrongshape_spec)
                self.assertEqual(pub_mismatch["status"], "unavailable")
                self.assertEqual(pub_mismatch["reason"], "protection_shape_mismatch")

                pub_grid = observations.nominal_support_from_specs(valid_spec, None, expected_shape=(3, 3, 4))
                self.assertEqual(pub_grid["status"], "unavailable")
                self.assertEqual(pub_grid["reason"], "grid_shape_mismatch")


class TestRepairSupportIntegration(Jobs, unittest.TestCase):
    MET = {"p": {"is_there": .9}, "score": .9, "met": True}

    def test_restyle_by_repair_reports_support_before_render_and_flows_through_chain_run(self):
        frames = flat()
        frames[:, 0:32, 64:96] = 255
        self.job("t", frames)
        os.makedirs(client.OUT, exist_ok=True)
        self.worker()

        # Dry-run semantics are strictly preserved (zero calls, zero mask loading).
        dry = chains.restyle_by_repair("t", "dog", "A red dog.", "red dog", dry_run=True, id="dr")
        self.assertTrue(dry["dry_run"])
        self.assertEqual(dry["jobs"], ["dr_p1"])
        self.assertEqual(self.asked, [])

        # Observe exact execution order: nominal_support_from_specs runs BEFORE _repaired.
        order = []
        orig_support = observations.nominal_support_from_specs
        orig_repaired = chains._repaired

        def spy_support(*a, **kw):
            order.append("support")
            return orig_support(*a, **kw)

        def spy_repaired(*a, **kw):
            order.append("repaired")
            return orig_repaired(*a, **kw)

        with (
            mock.patch.object(observations, "nominal_support_from_specs", side_effect=spy_support),
            mock.patch.object(chains, "_repaired", side_effect=spy_repaired),
            mock.patch.object(chains, "looked", return_value=self.MET),
        ):
            res = chains.restyle_by_repair("t", "dog", "A red dog.", "red dog", id="r1")

        self.assertEqual(order, ["support", "repaired"])
        self.assertEqual([s["tool"] for s in res["calls"]], ["make_mask", "repair"])
        (_, sent), = self.asked
        self.assertEqual((sent["id"], sent["start"], sent["renoise_seed"], sent["mask"]["feather"]),
                         ("r1_p1", 0, 1, 1))
        sup = res["repair_support"]
        self.assertEqual(sup["status"], "ok")
        self.assertEqual(sup["scope"], "nominal_before_feather")
        self.assertEqual(sup["shape"], [37, 4, 8])
        self.assertEqual(sup["held_inside"], 0)
        self.assertEqual(sup["available"], sup["requested"])
        self.assertGreater(sup["requested"], 0)
        encoded = json.dumps(sup)
        self.assertNotIn("signature", encoded)
        self.assertNotIn("fingerprint", encoded)

        # Flows cleanly through chain_run and repair_checked without altering next_try or met.
        video = mock.Mock(id="t", prompt="A red dog.", shots=(), seconds=6.0, width=128, height=64, fps=24.0)
        with mock.patch.object(primitives, "_tool", return_value=res):
            run = primitives.repair_checked(
                primitives.chain_run("restyle", "restyle_by_repair", video,
                                     {"source": "t", "query": "dog", "prompt": "A red dog.", "phrase": "red dog"},
                                     ("take", "take_job"), False)
            )
        self.assertEqual(run.checks["repair_support"], sup)
        self.assertIs(run.met, True)


class TestRepairSupportVideoAgentShaping(unittest.TestCase):
    def setUp(self):
        SubjectEdits.setUp(self)

    def run_tool(self, name, args):
        return SubjectEdits.run_tool(self, name, args)

    def test_repair_support_flows_through_agent_direct_and_context_lookup(self):
        support = {
            "status": "ok",
            "scope": "nominal_before_feather",
            "grid": "latent_16px",
            "shape": [13, 30, 54],
            "requested": 120,
            "held_inside": 30,
            "available": 90,
            "held_fraction": 0.25,
            "fully_blocked_steps": [0],
            "fully_blocked_count": 1,
            "note": "Nominal latent-grid cell support before feathering.",
        }
        self.outputs["restyle_by_repair"] = dict(self.outputs["restyle_by_repair"], repair_support=support)

        # Video-agent receipt carries repair_support cleanly.
        res = subject.run(self.video, query="mug", target="red wooden cube", action="replace")
        self.assertEqual(res.get("repair_support"), support)

        # Contextual read-only edit_recipe(on="take1") exposes repair_support in take summary.
        ctx = self.video.call("edit_recipe", dict(query="fixes", on=res["take"]))
        self.assertEqual(ctx["take"].get("repair_support"), support)

        # Direct result shaping also preserves repair_support cleanly.
        self.video.direct = True
        direct = subject.run(self.video, query="mug", target="blue glass cube", action="replace")
        self.assertEqual(direct.get("repair_support"), support)


if __name__ == "__main__":
    unittest.main()
