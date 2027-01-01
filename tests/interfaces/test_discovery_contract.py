"""Discover and preview edits via the same registry used by the command line."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from freedirector import agent
from freedirector.harness import TOOLS, ToolError, call, client, specs
from freedirector.video_agent import Take, recipes


class DiscoveryContract(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.multiple(client, JOBS=str(self.root / "jobs"),
                                         OUT=str(self.root / "out"), QUEUE=str(self.root / "queue")))
        self.calls = []

    def take(self, kind):
        """Only the source record is needed for geometry and dry-run dispatch."""
        name = f"{kind}_take"
        folder = Path(client.job_dir(name))
        folder.mkdir(parents=True)
        record = dict(canvas=[128, 64, 22], job=dict(id=name, kind=kind))
        (folder / "record.json").write_text(json.dumps(record))
        options = SimpleNamespace(take=name, finish_edit=True, dry_run_only=False)
        session = SimpleNamespace(dir=self.root, a=options, run_tool=self.dispatch)
        return Take(session, agent.fn, agent.harness_tools())

    def dispatch(self, name, args):
        self.assertIs(args.pop("dry_run", None), True, "only previews may reach the harness")
        self.calls.append((name, args))
        return call(name, args, dry_run=True)

    def test_every_tool_has_one_listing_and_a_read_only_schema(self):
        names = [row["name"] for row in specs()]
        self.assertCountEqual(names, list(TOOLS))
        box = self.take("generate")
        groups = box.call("edit_recipe", dict(raw=True))
        self.assertCountEqual([key for group in groups.values() for key in group], names)
        for name in names:
            with self.subTest(name=name):
                self.assertIn(name, box.call("edit_recipe", dict(raw=True, query=name)))
                schema = box.call("tool_call", dict(name=name))
                self.assertEqual(schema["name"], name)
                self.assertEqual(schema["parameters"]["required"], TOOLS[name].parameters["required"])
        self.assertFalse(self.calls)

    def test_recipe_index_and_mixed_language_queries_are_read_only(self):
        for kind, origin, key, disabled in (("generate", "generated", "latent_remove", "flow_fill"),
                                            ("import", "imported", "flow_fill", "latent_remove")):
            box = self.take(kind)
            listing = box.call("edit_recipe", {})
            self.assertEqual(listing["origin"], origin)
            expected = [c.key for c in recipes.CARDS if not c.file_only and c.origin in (origin, "either")]
            self.assertCountEqual([k for keys in listing["index"].values() for k in keys], expected)
            for query in ("remove with parallax", "跟拍移除物体", "remove 跟拍移除物体"):
                self.assertIn(key, box.call("edit_recipe", dict(query=query))["recipes"])
            self.assertFalse(box.call("edit_recipe", dict(query=disabled))["recipes"])
            with self.assertRaises(ToolError):
                box.call("tool_call", dict(recipe=disabled, args={}))
        self.assertFalse(self.calls)

    def preview(self, box, key, inputs):
        card = box.call("edit_recipe", dict(query=key))["recipes"][key]
        self.assertTrue(card["tool_call"]["dry_run"])
        self.assertFalse(self.calls)
        result = box.call("tool_call", dict(recipe=key, args=inputs))
        self.assertTrue(result["dry_run"])
        self.assertEqual(len(self.calls), 1)
        prepared = result["prepared"]
        self.assertEqual(prepared["name"], card["tool"])
        saved = box.call("tool_call", dict(reuse=prepared["reuse"]))
        self.assertFalse(saved["executed"])
        self.assertEqual(len(self.calls), 1)
        box.call("tool_call", dict(prepared, dry_run=True))
        self.assertEqual(self.calls, [(card["tool"], saved["value"])] * 2)
        self.assertFalse(Path(client.QUEUE).exists())
        return result, saved["value"]

    def test_imported_flow_binds_frame_ranges_at_natural_cuts(self):
        box = self.take("import")
        spans = self.root / "spans"
        spans.mkdir()
        timeline = [dict(first=0, end=10), dict(first=10, end=22)]
        (spans / "import_take.json").write_text(json.dumps(dict(timeline=timeline)))
        inputs = dict(source="import_take", first=4, end=16, query="ball")
        result, bound = self.preview(box, "flow_fill", inputs)
        self.assertEqual(bound, dict(source="import_take", query="ball", camera="track", flow="dis",
                                     shots=[[4/24, 10/24], [10/24, 16/24]]))
        self.assertFalse(Path(result["out"]).exists())

    def test_generated_removal_binds_the_mask_to_the_branch_and_state_op(self):
        box = self.take("generate")
        mask = dict(detector=dict(query="ball"))
        result, bound = self.preview(box, "latent_remove", dict(source="generate_take", mask=mask))
        self.assertEqual(bound["state_ops"], [dict(type="remove", mask=mask, fill="auto")])
        self.assertEqual(result["submit"]["mask"], result["submit"]["state_ops"][0]["mask"])
        self.assertEqual(result["submit"]["start"], 1)
        self.assertEqual(result["would"], "submit")
        self.assertIn("unknown", result["mask_size"])
        self.assertFalse(Path(result["submit"]["mask"]["file"]).exists())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "worker mask evaluation needs torch")
    def test_geometric_mask_has_measurable_coverage_without_a_model(self):
        box = self.take("generate")
        mask = dict(box=[.25, .25, .75, .75])
        result, _ = self.preview(box, "latent_remove", dict(source="generate_take", mask=mask))
        self.assertGreater(result["mask_size"]["coverage"], 0)
        self.assertLess(result["mask_size"]["coverage"], 1)
