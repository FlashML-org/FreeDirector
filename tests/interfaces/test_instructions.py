# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The agent's system prompt (freedirector/harness/agent.md, through instructions()): it stays short, its table carries
every kind with its defaults, and every edit it shows is one branch accepts (no model needed).

    python -m unittest tests.interfaces.test_instructions
"""
import json
import os
import re
import unittest

from freedirector.harness import TOOLS, guide, instructions
from freedirector.harness.rendering import kinds
from freedirector.harness import specs
from freedirector.harness import schema as S
from freedirector.harness.registry import SHARED, types, validate

SHOWN = re.compile(r"`(?:([a-z_]+) )?(\{[^`]*\}|\[[^`]*\])`")


class Instructions(unittest.TestCase):
    def test_it_is_short_and_its_tables_carry_every_kind_and_look(self):
        text = instructions()
        self.assertNotIn("{kinds}", text)
        self.assertNotIn("{looks}", text)
        self.assertLess(len(text), 12000)
        self.assertIn(kinds.table(), text)
        self.assertIn(kinds.looks_table(), text)

    def test_every_edit_and_call_it_shows_is_valid(self):
        edits, looks, calls = [], [], []
        for tool, text in SHOWN.findall(instructions()):
            value = json.loads(text)
            if tool:
                calls.append((tool, value))
                (looks if tool == "flowedit" else edits).extend(value.get("edits", []))
            else:
                edits += value if isinstance(value, list) else [value]
        self.assertEqual([tool for tool, _ in calls], ["branch", "branch", "branch", "flowedit"])
        for tool, args in calls:
            with self.subTest(call=tool, id=args.get("id")):
                self.assertEqual(validate(args, TOOLS[tool].parameters), [])
        self.assertGreaterEqual(len(edits), 10)
        for e in edits:
            with self.subTest(edit=e["name"]):
                self.assertEqual(validate(e, S.EDIT), [])
                if "kind" in e:
                    self.assertEqual(kinds.problems(e), [])
        self.assertEqual({e["kind"] for e in looks}, set(kinds.LOOKS))
        for e in looks:
            with self.subTest(look=e["name"]):
                self.assertEqual((validate(e, S.LOOK_EDIT), kinds.look_problems(e)), ([], []))

    def test_it_names_each_tool_its_steps_use(self):
        text = instructions()
        for name in ("find_shots", "detect", "frames", "branch", "flowedit", "compare", "ask", "check_seams", "repair",
                     "finish_edit", "guide"):
            with self.subTest(tool=name):
                self.assertIn(f"`{name}`", text)
                self.assertIn(name, TOOLS)


def titled(schema, top=True):
    """The shared types copied into `schema` below its top."""
    if isinstance(schema, list):
        return [t for v in schema for t in titled(v, False)]
    if not isinstance(schema, dict):
        return []
    return ([schema["title"]] if "title" in schema and not top else []) + [
        t for v in schema.values() for t in titled(v, False)]


class Named(unittest.TestCase):
    def test_each_shared_type_is_given_once_and_named_in_the_tools(self):
        named = specs("openai", named=True)
        self.assertEqual([s["function"]["name"] for s in named], list(TOOLS))
        for s in named:
            with self.subTest(tool=s["function"]["name"]):
                self.assertEqual(titled(s["function"]["parameters"]), [])
        given = types()
        self.assertEqual([t.split(": ")[0] for t in given.splitlines()], list(SHARED))
        self.assertEqual([titled(json.loads(t.split(": ", 1)[1])) for t in given.splitlines()], [[]] * len(SHARED))
        self.assertLess(len(json.dumps(named)) + len(given), len(json.dumps(specs("openai"))) / 2)

    def test_the_instructions_with_types_give_each_type_the_specs_name(self):
        text = instructions(types=True)
        self.assertTrue(text.startswith(instructions()))
        self.assertTrue(text.rstrip().endswith(types().splitlines()[-1]))

    def test_a_named_parameter_keeps_its_own_description(self):
        branch = next(s for s in specs("openai", named=True) if s["function"]["name"] == "branch")
        mask = branch["function"]["parameters"]["properties"]["mask"]
        self.assertTrue(mask["description"].startswith("the region allowed to change (see make_mask)"))
        self.assertTrue(mask["description"].endswith("a mask (its schema in the system prompt's types)"))
        self.assertEqual(mask["type"], "object")

    def test_markdown_contains_every_registered_tool(self):
        from freedirector import cli
        text = cli.tools_markdown()
        for name in TOOLS:
            self.assertIn(name, text)


NAME = re.compile(r"(?<![\w./<{-])[a-z][a-z0-9]*(?:_[a-z0-9]+)+(?!\w)")
KNOWN = {
    # what the tools return or write
    "carried_share", "changed_outside", "content_threshold", "cut_salience", "decode_steps", "dynamics_pca",
    "edit_masks", "editable_fraction", "editable_tok", "file_spec", "frames_without_plate", "kept_region_psnr",
    "lifted_share", "maps_s", "misfit_share", "other_cuts", "plate_tok", "preview_s", "re_rendered", "recon_psnr_db",
    "seam_excess", "t_seconds", "take_job", "travel_px", "unknown_masks", "unknown_region", "x0_s",
    "behind_seen", "unknown_share", "cast_left", "check_id", "check_ids", "check_lifetime", "noise_transfers",
    "scene_shade_dropped", "steadied_frames", "voted_frames", "tracked_pixels", "track_window", "source_hues",
    "painted_region",
    "file_prefix",
    # the kinds' checks (verify)
    "changed_around", "left_at_old", "look_met", "mirrored_share", "not_checked", "p_pair", "p_yes", "seen_share",
    "is_there", "old_left", "changed_beside",
    # a job's experimental fields (the stage's are refused, never offered) and the warnings' codes
    "flip_time", "reframe_at", "shot_route", "object_mask", "one_box", "op_cut", "old_words",
    # the sections of an H3 prompt
    "integrated_multimodal_description", "non_diegetic_music", "overall_soundscape",
    # what a front end adds, and the examples' job ids
    "edit_subject", "dry_run", "write_file", "my_looks", "my_pass", "my_pass2", "my_probe", "my_take"}


class Names(unittest.TestCase):
    def test_every_name_the_agent_reads_is_a_tool_a_field_or_known(self):
        """A snake_case name in a tool's text, the instructions or the use cards (guide) is a tool, a parameter, an
        enum value, a kind or one of KNOWN: a removed tool or warning named there (restyle_subject, coarse_grid)
        fails."""
        names = set(TOOLS) | set(kinds.KINDS) | KNOWN
        texts = [instructions()] + list(guide.cards().values())

        def walk(s):
            if isinstance(s, dict):
                names.update(s.get("properties") or {})
                names.update(x for x in s.get("enum") or [] if isinstance(x, str))
                texts.extend([s["description"]] if isinstance(s.get("description"), str) else [])
                for v in s.values():
                    walk(v)
            elif isinstance(s, list):
                for v in s:
                    walk(v)
        for s in specs("openai"):
            texts.append(s["function"]["description"])
            walk(s["function"]["parameters"])
        self.assertEqual({w for t in texts for w in NAME.findall(t)} - names, set())
        self.assertEqual([t[:60] for t in texts if "playbook" in t.lower()], [])


if __name__ == "__main__":
    unittest.main()
