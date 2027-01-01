# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Opt in with FREEDIRECTOR_NATIVE_FILM_VIDEO=/absolute/path/to/moving.mp4 and a running branch worker.
Uses 44 presentation frames starting at the first video PTS. The jobs and records stay in the test home.
"""
import hashlib
import os
import unittest
import uuid
from pathlib import Path

import av
import torch

from freedirector.harness import call, client

INPUT = os.environ.get("FREEDIRECTOR_NATIVE_FILM_VIDEO")


def trajectory(name):
    return torch.load(Path(client.job_dir(name)) / "traj.pt", weights_only=True, map_location="cpu", mmap=True)


@unittest.skipUnless(INPUT, "requires FREEDIRECTOR_NATIVE_FILM_VIDEO and a worker with native film ops")
class NativeFilm(unittest.TestCase):
    def test_plan_reconstruction_and_native_entries(self):
        prefix = "film_test_" + uuid.uuid4().hex[:10]

        def run(tool, suffix, **kw):
            name = prefix + "_" + suffix
            result = call(tool, dict(kw, id=name, timeout=1800))
            self.assertEqual(result["job"], name)
            return name

        plan = call("plan_span", dict(path=INPUT, start=0, end=5, first_edit=2, width=640, height=352))
        args = plan["import_args"]
        self.assertEqual(args["frames"], 22)
        prompt = ("integrated_multimodal_description: A short moving shot in natural light."
                  "\n\noverall_soundscape: Room tone.\nnon_diegetic_music: None.")
        base = run("import_video", "source", **args, seed=849, prompt=prompt)
        with av.open(str(Path(client.job_dir(base)) / "recon.mp4")) as c:
            grid = [(f.width, f.height, f.pts * f.time_base * 24) for f in c.decode(video=0)]
        self.assertEqual(grid, [(640, 352, i) for i in range(22)])
        donor = run("import_video", "donor", **dict(args, start_s=args["start_s"] + 22 / 24),
                    seed=850, prompt=prompt)

        # The rightmost 4 of the 40 latent columns stay protected, even at the entry op.
        area = dict(box=[0.25, 0, 1, 1])
        region = dict(area, feather=0, protect=dict(box=[0.9, 0, 1, 1]))
        later = dict(region, time=[13 / 24, 22 / 24])
        cut = dict(region, time=[9 / 24, 13 / 24])
        op = dict(type="reference", donor=donor, mask=area, src_frame=1, dst_frame=4, count=3)
        ref = run("branch", "reference", source=base, mask=later, start=3, start_reason="Keep the layout.",
                  state_ops=[dict(op, gain=0.95)], prompt=prompt, keep_audio=True)
        motifs = [dict(type="cross_cut", mask=dict(box=box), src_frame=k, dst_frame=3, gain=g)
                  for box, k, g in [([0, 0, 0.5, 1], 4, 0.58), ([0.5, 0, 1, 1], 5, 0.70)]]
        final = run("branch", "list", source=ref, prompt=prompt, keep_audio=True, edits=[
            dict(name="rigid", start=5, mask=later, state_ops=[dict(op, full_state=True)]),
            dict(name="transition", start=7, mask=cut, state_ops=motifs)])

        audit = call("audit_latents", dict(edited=final))
        self.assertTrue(audit["exact"], audit)
        # Literal boxes also permit a legacy reconstruction. A deployed worker must save both passes.
        self.assertEqual([(p["job"], p["provenance"]) for p in audit["passes"]],
                         [(ref, "worker snapshot"), (final, "worker snapshot")])
        for name, expected in [(ref, ["reference"]), (final, ["reference", "cross_cut", "cross_cut"])]:
            record = client.record(name)
            snapshot = Path(client.job_dir(name), "support.bin")
            self.assertTrue(snapshot.is_file(), snapshot)
            data = snapshot.read_bytes()
            self.assertTrue(data, snapshot)
            self.assertEqual(hashlib.sha256(data).hexdigest(), record["support_sha256"], name)
            job = record["job"]
            self.assertNotIn("state", job)
            self.assertEqual([o["type"] for e in job.get("edits", [job]) for o in e["state_ops"]], expected)
        review = call("check_pass", dict(edited=final, limbs=[]))
        self.assertEqual(review["scope"], "general only")
        self.assertIsNone(review["met"])
        self.assertEqual(review["missing"], ["original acceptance criteria"])
        self.assertEqual(review["saved_checks"], 0)
        self.assertEqual(review["check_ids"], [])
        span = call("check_continuity", dict(edited=final, parent=base, end=9))
        self.assertEqual(review["noise_transfers"], span["noise_transfers"])
        transfer, = span["noise_transfers"]
        self.assertEqual(transfer["donor"], donor)
        z, d, r, f = map(trajectory, [base, donor, ref, final])
        self.assertEqual(transfer["changed_values"], int((f["eps"] != r["eps"]).sum()))

        def entry(traj, k):
            return traj["states"][k]["x"].float()

        dst = (slice(None), slice(4, 7), slice(None), slice(10, 36))
        src = (slice(None), slice(1, 4), slice(None), slice(10, 36))
        sigma = z["states"][3]["sigma"]
        clean = (1 - sigma) * d["video"][src].float() + sigma * z["eps"][dst].float()
        expected = torch.lerp(entry(z, 3)[dst], clean, 0.95)
        self.assertFalse(torch.equal(entry(r, 3)[dst], entry(z, 3)[dst]))
        torch.testing.assert_close(entry(r, 3)[dst], expected, rtol=0.001, atol=2e-5)
        self.assertTrue(torch.equal(r["eps"], z["eps"]))
        self.assertEqual(d["states"][5]["sigma"], f["states"][5]["sigma"])
        self.assertTrue(torch.equal(entry(f, 5)[dst], entry(d, 5)[src]))
        self.assertTrue(torch.equal(f["eps"][dst], d["eps"][src]))
        self.assertTrue(torch.equal(f["eps"][..., 36:], z["eps"][..., 36:]))
        for k, lo, hi, gain in [(4, 10, 20, 0.58), (5, 20, 36, 0.70)]:
            delta = r["video"][:, k, :, lo:hi].float() - z["video"][:, k, :, lo:hi].float()
            original = entry(r, 7)[:, 3, :, lo:hi]
            expected = original + (1 - r["states"][7]["sigma"]) * gain * delta
            actual = entry(f, 7)[:, 3, :, lo:hi]
            self.assertFalse(torch.equal(actual, original))
            self.assertTrue(torch.equal(actual, expected.half().float()))

        # The action review saves a real no-cuts requirement on this same render.
        # A later general check must include it, without adding a second check.
        from freedirector.film.review import review as action_review
        saved = action_review(final, cuts=[], limbs=[])
        self.assertIs(saved["met"], True, saved)
        self.assertEqual(saved["scope"], "saved action checks")
        self.assertEqual(saved["check_lifetime"], "saved")
        checked = call("check_pass", dict(edited=final, limbs=[]))
        self.assertEqual(checked["scope"], "saved and general")
        self.assertEqual(checked["saved_checks"], 1)
        self.assertEqual(checked["check_ids"], [saved["check_id"]])
        self.assertIs(checked["met"], True, checked)
        self.assertEqual(checked["missing"], [])
