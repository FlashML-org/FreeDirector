# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""freedirector agent's runner with the endpoint and the clock stood in for: a session has no limit but those given (max_tokens,
turns, hours, cost, nudges), each one given still kept when the session goes on and for its final check; every turn
sends the whole history as it was said unless told to compact it, each reasoning and image once; on OpenRouter, Kimi's
reasoning, a provider pinned in --extra-body and the costs reported reach the request and the session's records, and
the key goes nowhere but its header.

    python -m unittest tests.agents.test_agent_runner
"""
import contextlib
import datetime
import io
import json
import os
import subprocess
import tempfile
import types
import unittest
from unittest import mock

from PIL import Image

from freedirector import agent

TMP = tempfile.TemporaryDirectory()
HOME = TMP.name
LOCAL = "http://localhost:8000/v1"
KEY = "mock-provider-value"                     # a stand-in: no real key is read
PLANNED = ("plan", {"steps": [{"step": "probe the mirror (branch, stop 4)", "status": "in_progress"}]})
CLOSED = ("plan", {"steps": [{"step": "probe the mirror (branch, stop 4)", "status": "done", "result": "r1: swapped"}]})
BRANCH = ("branch", {"source": "take1", "edits": []})


def tearDownModule():
    TMP.cleanup()


def call(name, args, k=0):
    return {"id": f"c{k}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def said(*calls, content="", cost=None, usage=None, provider=None, **message):
    """A model turn: its tool calls ((name, arguments) pairs), its text, its reasoning fields (`message`) and the
    usage the endpoint reports with it."""
    msg = {"role": "assistant", "content": content, **message}
    if calls:
        msg["tool_calls"] = [call(name, args, k) for k, (name, args) in enumerate(calls)]
    usage = usage or ({"cost": cost} if cost is not None else None)
    return {"choices": [{"message": msg, "finish_reason": "tool_calls" if calls else "stop"}],
            **({"usage": usage} if usage else {}), **({"provider": provider} if provider else {})}


def settings(**given):
    a = dict(model="m", base_url=LOCAL, api_key_file="", api_key_env=None, effort="max", extra_body={}, key="",
             temperature=1.0, top_p=0.95, max_tokens=None, keep_recent=None, keep_images=None)
    return types.SimpleNamespace(**{**a, **given})


def image(path):
    return {"role": "user", "content": [
        {"type": "text", "text": f"The images from your last tool calls, in order: {path}"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/AAAA"}}]}


def history(rounds):
    """A session's history: the brief, then `rounds` of a reply with its reasoning, its long result and the image
    it showed."""
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "Swap the couple."}]
    for k in range(rounds):
        messages += [{"role": "assistant", "content": "", "reasoning": f"thought {k}",
                      "tool_calls": [call("view_image", {"path": f"{k}.png"}, k)]},
                     {"role": "tool", "tool_call_id": f"c{k}", "content": "x" * 3000}, image(f"{k}.png")]
    return messages


class Runner(unittest.TestCase):
    """freedirector agent --take with the endpoint stood in for (every body posted kept, with its headers) and a clock of the
    test's own, which stamps the transcript too."""

    def setUp(self):
        patch = mock.patch.object(agent, "RH", HOME)
        patch.start()
        self.addCleanup(patch.stop)
        self.folder = os.path.join(HOME, "agents", self.id().rsplit(".", 1)[-1])
        os.makedirs(os.path.join(HOME, "runs", "jobs", "take1"), exist_ok=True)
        with open(os.path.join(HOME, "runs", "jobs", "take1", "record.json"), "w") as fh:
            fh.write("{}")
        self.request = os.path.join(HOME, "request.md")
        with open(self.request, "w") as fh:
            fh.write("Swap the couple in the first shot, as in a mirror.\n")
        self.clock, self.posted, self.checks = [1_800_000_000.0], [], []
        self.ids = iter(f"r{k}" for k in range(1, 50))

    def stamp(self):
        return datetime.datetime.fromtimestamp(self.clock[0]).astimezone().isoformat(timespec="seconds")

    def session(self, replies, *options, base_url=LOCAL, model="m", turn_s=0, checked=None, listed=()):
        """Run freedirector agent with the model's turns given, each model call `turn_s` s of the test's clock (`checked`: what
        check_final returns, or does given its timeout; `listed`: OpenRouter's models). When the turns run out the
        container stops (no end is written) and the outcome is None. Returns (outcome, what the runner printed)."""
        def opened(req, timeout):
            if isinstance(req, str):                                  # top_effort asking OpenRouter's models
                return contextlib.closing(io.BytesIO(json.dumps({"data": list(listed)}).encode()))
            self.posted.append((json.loads(req.data), dict(req.header_items())))
            self.clock[0] += turn_s
            if not replies:
                raise SystemExit("the container stopped")
            return contextlib.closing(io.BytesIO(json.dumps(replies.pop(0)).encode()))

        def call_tool_cli(name, args, program, dry, folder, **kw):
            if name == "check_final":
                self.checks.append(kw.get("timeout"))
                return checked(kw.get("timeout")) if callable(checked) else dict(checked or {"unchecked": "a stand-in"})
            return {"job": next(self.ids)}
        out = io.StringIO()
        with mock.patch.object(agent.OPENER, "open", opened), mock.patch.object(agent, "call_tool_cli", call_tool_cli), \
                mock.patch.object(agent.time, "time", lambda: self.clock[0]), \
                mock.patch.object(agent.time, "sleep", lambda s: None), mock.patch.object(agent, "now", self.stamp), \
                contextlib.redirect_stdout(out):
            try:
                agent.main([self.folder, self.request, "--model", model, "--base-url", base_url, "--take", "take1",
                            *options])
            except SystemExit as e:
                if str(e) != "the container stopped":
                    raise
                return None, out.getvalue()
        with open(os.path.join(self.folder, "outcome.json")) as fh:
            return json.load(fh), out.getvalue()

    def records(self):
        with open(os.path.join(self.folder, "transcript.jsonl")) as fh:
            return [json.loads(line) for line in fh]

    def test_a_session_has_no_limit_but_those_given(self):
        """Before, every turn asked for at most 32768 tokens and a session ended at 5 hours, $5 or a fourth turn in a
        row with no tool call. Given no limit, none is sent or kept: seven turns with no tool call, each nudged,
        eleven of two hours and $2 each, the tools never cut to finish, and the final check in freedirector's own time."""
        idle = [said(content=f"thinking {k}", cost=2.0) for k in range(7)]
        turns = ([said(PLANNED, cost=2.0)] + idle + [said(BRANCH, cost=2.0), said(CLOSED, cost=2.0),
                                                     said(("finish", {"report": "one pass", "final_run": "r1"}),
                                                          cost=2.0)])
        outcome, _ = self.session(turns, turn_s=7200)
        bodies = [body for body, _ in self.posted]
        self.assertEqual((outcome["ended"], outcome["final_run"], outcome["cost_usd"], outcome["hours"]),
                         ("finish", "r1", 22.0, 22.0))
        self.assertEqual([("max_tokens" in b, len(b["tools"]) == len(bodies[0]["tools"])) for b in bodies],
                         [(False, True)] * 11)
        self.assertEqual(sum(m == {"role": "user", "content": agent.NUDGE} for m in bodies[-1]["messages"]), 7)
        self.assertEqual(self.checks, [None])                     # no timeout of its own: freedirector's for the call

    def test_a_session_goes_on_past_its_four_hundredth_turn(self):
        """Before, a session went no further than turn 400 unless told."""
        os.makedirs(self.folder)
        with open(os.path.join(self.folder, "transcript.jsonl"), "w") as fh:
            for rec in ({"role": "start", "model": "m"},
                        {"role": "assistant", "content": "", "turn": 399, "tool_calls": [call("plan", PLANNED[1])]},
                        {"role": "tool", "name": "plan", "tool_call_id": "c0", "content": "{}"}):
                fh.write(json.dumps({"t": self.stamp(), **rec}) + "\n")
        outcome, _ = self.session([said(("finish", {"report": "nothing to keep"}))])
        self.assertEqual((outcome["ended"], len(self.posted), self.records()[-3]["turn"]), ("finish", 1, 400))

    def test_interruption_closes_transcript_before_resume(self):
        opened = []

        def track(path, mode="r", *args, **kwargs):
            f = open(path, mode, *args, **kwargs)
            if mode == "a" and os.path.basename(path) == "transcript.jsonl":
                opened.append(f)
            return f

        with mock.patch.object(agent, "open", track, create=True):
            self.assertIsNone(self.session([])[0])
        self.assertEqual(len(opened), 1)
        self.assertTrue(opened[0].closed)

    def test_each_limit_given_ends_the_session_and_counts_on_when_it_goes_on(self):
        """--max-turns, --max-cost and --max-nudges given: a session whose container stopped goes on with the turns,
        the costs and the nudges in a row it had, and each limit ends it where it would have."""
        cases = (("--max-turns", "3", [said(content="a"), said(content="b")], [said(content="c"), said(content="d")],
                  "turn limit", 1),
                 ("--max-cost", "0.5", [said(content="a", cost=0.3)], [said(content="b", cost=0.3),
                                                                      said(content="c", cost=0.3)],
                  "budget limit", 1),
                 ("--max-nudges", "2", [said(content="a"), said(content="b")], [said(content="c"), said(content="d"),
                                                                               said(content="e")],
                  "no tool calls", 1))
        for option, value, before, after, ended, calls in cases:
            with self.subTest(option=option):
                self.folder = os.path.join(HOME, "agents", "limit" + option)
                self.assertEqual(self.session(before, option, value)[0], None)       # the container stopped
                posted = len(self.posted)
                outcome, _ = self.session(after, option, value)
                self.assertEqual((outcome["ended"], len(self.posted) - posted), (ended, calls))
        self.assertEqual(outcome["cost_usd"], 0.0)
        self.folder = os.path.join(HOME, "agents", "nudged")
        outcome, _ = self.session([said(content=k) for k in "abcd"], "--max-nudges", "2")
        nudges = sum(r.get("content") == agent.NUDGE for r in self.records())
        self.assertEqual((outcome["ended"], nudges), ("no tool calls", 2))

    def test_hours_given_count_on_when_the_session_goes_on_and_bound_its_final_check(self):
        """--max-hours 1: 3200 s were run before the container stopped, so going on, the session's first turn offers
        only finish, and the final check gets what is left of the hour."""
        self.assertIsNone(self.session([said(PLANNED), said(BRANCH)], "--max-hours", "1", turn_s=1600)[0])
        posted = len(self.posted)
        outcome, _ = self.session([said(("finish", {"report": "one pass", "final_run": "r1"}))], "--max-hours", "1",
                                  turn_s=100, checked=lambda timeout: {"unchecked": f"{timeout:.0f} s were left"})
        body = self.posted[posted][0]
        self.assertEqual([t["function"]["name"] for t in body["tools"]], ["finish"])
        self.assertEqual(body["messages"][-1], {"role": "user", "content": agent.TIME_UP.format(renders="r1")})
        self.assertEqual((outcome["ended"], outcome["final_check"]), ("time limit", {"unchecked": "300 s were left"}))

    def test_with_no_time_limit_the_final_check_and_the_code_run_in_their_own_time(self):
        """With no --max-hours a session has no end (None, never infinity, which subprocess and select refuse):
        check_final runs within freedirector's own timeout for a call, and the code waits with none; given hours, both still
        get what is left of them."""
        from freedirector.edit import landlock, sandbox
        s = agent.Session(types.SimpleNamespace(session=self.folder, dry_run_only=False, plan_only=False,
                                                prompt_file="", look_prompt_file="", docs=agent.DOCS, take="take1",
                                                max_renders=0, api_key_file="", api_level="pixels"))
        self.assertEqual((s.end, s.deadline, s.reserve), (None, None, None))
        s.final_run, given = "r1", []

        def run(cmd, **kw):
            given.append(kw["timeout"])
            return types.SimpleNamespace(stdout='{"request": "branch", "met": true, "checks": {}}', stderr="",
                                         returncode=0)

        def late(cmd, **kw):
            raise subprocess.TimeoutExpired(cmd, kw["timeout"])
        with mock.patch.object(agent.ENV.HARNESS_SERVER, "value", None):
            with mock.patch.object(agent.subprocess, "run", run):
                self.assertTrue(s.final_check()["met"])
            with mock.patch.object(agent.subprocess, "run", late):
                self.assertEqual(s.final_check(), {"unchecked": "check_final took longer than its 7200 s"})
        self.assertEqual(given, [7200])
        waited = []

        class Stand:
            def __init__(self, folder, scratch, level, drop_env=()):
                pass

            def run(self, code, rules, timeout):
                waited.append(timeout)
                return {"stdout": "", "error": None, "images": [], "renders": [], "landlock": 6}

            def close(self):
                pass
        hourly = agent.Session(types.SimpleNamespace(**vars(s.a), max_hours=1))
        with mock.patch.object(sandbox, "Sandbox", Stand), mock.patch.object(landlock, "abi", lambda: 8):
            s.run_code("print(1)")
            hourly.run_code("print(1)")
        self.assertIsNone(waited[0])
        self.assertAlmostEqual(waited[1], 3000, delta=60)

    def test_with_no_history_options_every_turn_sends_the_whole_history_as_it_was_said(self):
        """Before, from the 25th message on older results were cut to 1500 characters and older reasoning dropped,
        images went in the last two image messages only, and every result was cut at 30000 characters (a doc's
        detailed schemas among them, the transcript keeping only the cut). Now every message goes whole, with its
        reasoning as the provider named it, and every image message with its images."""
        os.makedirs(self.folder)
        for name, colour in zip("abc", ("red", "green", "blue")):
            Image.new("RGB", (16, 16), colour).save(os.path.join(self.folder, f"{name}.png"))
        schemas = "| `max_tokens` | integer | the most tokens |\n" * 1500
        with open(os.path.join(self.folder, "schemas.md"), "w") as fh:
            fh.write(schemas)
        with open(os.path.join(self.folder, "notes.md"), "w") as fh:
            fh.write("n" * 2000)
        turns = [said(("view_image", {"path": f"{n}.png"}), reasoning_content=f"look at {n}") for n in "abc"]
        turns += [said(("read_file", {"path": "schemas.md"}), reasoning_content="the schemas")]
        turns += [said(("read_file", {"path": "notes.md"}), reasoning_content=f"thought {k}") for k in range(20)]
        outcome, _ = self.session(turns + [said(("finish", {"report": "read"}))])
        sent = self.posted[-1][0]["messages"]
        self.assertEqual((outcome["ended"], len(sent)), ("finish", 53))
        self.assertEqual([m["reasoning_content"] for m in sent if m["role"] == "assistant"],
                         ["look at a", "look at b", "look at c", "the schemas"] + [f"thought {k}" for k in range(20)])
        self.assertEqual([[p["type"] for p in m["content"]] for m in sent if agent.pictured(m)],
                         [["text", "image_url"]] * 3)
        results = [json.loads(m["content"]) for m in sent if m["role"] == "tool"]
        self.assertEqual([r.get("text") for r in results[3:]], [schemas] + ["n" * 2000] * 20)
        kept = [r for r in self.records() if r.get("name") == "read_file"][0]
        self.assertEqual(json.loads(kept["content"])["text"], schemas)
        self.assertFalse([b for b, _ in self.posted if "max_tokens" in b])

    def test_kimi_on_openrouter_keeps_its_reasoning_its_pinned_provider_and_its_reported_costs(self):
        """OpenRouter, Kimi pinned to Moonshot's own servers in --extra-body: each request asks the highest effort
        OpenRouter lists, usage reporting and the provider as given, with no max_tokens; Kimi's reasoning_details go
        back as returned, once (not its reasoning text again); the transcript keeps each turn's usage and provider
        as reported and outcome.json their costs; the key goes in the Authorization header and nowhere else."""
        model = "moonshotai/kimi-k2-thinking"
        pinned = {"provider": {"only": ["moonshotai"], "allow_fallbacks": False}}
        listed = [{"id": "other/model", "reasoning": {"supported_efforts": ["max"]}},
                  {"id": model, "reasoning": {"supported_efforts": ["low", "medium", "high", "xhigh"]}}]
        thought = "The couple stand left and right: a plan first."
        details = [{"type": "reasoning.text", "text": thought, "format": "unknown", "index": 0}]
        usages = [{"prompt_tokens": 12000 + k, "completion_tokens": 900, "total_tokens": 12900 + k, "cost": cost,
                   "prompt_tokens_details": {"cached_tokens": 8000}, "completion_tokens_details": {"reasoning_tokens": 700}}
                  for k, cost in enumerate((0.0125, 0.004, 0.0031))]
        turns = [said(PLANNED, reasoning=thought, reasoning_details=details, usage=usages[0], provider="Moonshot AI"),
                 said(CLOSED, reasoning="closed", reasoning_details=[dict(details[0], text="closed")],
                      usage=usages[1], provider="Moonshot AI"),
                 said(("finish", {"report": "planned"}), usage=usages[2], provider="Moonshot AI")]
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": KEY}):
            outcome, printed = self.session(turns, "--extra-body", json.dumps(pinned), base_url=agent.OPENROUTER,
                                            model=model, listed=listed)
        (first, headers), (second, _) = self.posted[:2]
        for body in (first, second):
            self.assertEqual({k: body.get(k) for k in ("model", "reasoning", "usage", "provider", "max_tokens")},
                             {"model": model, "reasoning": {"effort": "xhigh"}, "usage": {"include": True},
                              "provider": pinned["provider"], "max_tokens": None})
        self.assertEqual(headers["Authorization"], f"Bearer {KEY}")
        self.assertEqual(second["messages"][2], {"role": "assistant", "content": "", "reasoning_details": details,
                                                 "tool_calls": [call(*PLANNED)]})
        records = self.records()
        self.assertEqual([(r["usage"], r["provider"]) for r in records if r["role"] == "assistant"],
                         [(u, "Moonshot AI") for u in usages])
        self.assertEqual((outcome["ended"], outcome["cost_usd"], records[-1]["cost_usd"]), ("finish", 0.0196, 0.0196))
        for name in os.listdir(self.folder):
            with open(os.path.join(self.folder, name)) as fh:
                self.assertNotIn(KEY, fh.read(), name)
        self.assertNotIn(KEY, printed)

    def test_max_tokens_goes_only_when_given(self):
        given = settings(max_tokens=64)
        bare = types.SimpleNamespace(**{k: v for k, v in vars(settings()).items() if k != "max_tokens"})
        self.assertEqual([agent.request(a, history(0), [])[0].get("max_tokens", "none") for a in
                          (settings(), bare, given)], ["none", "none", 64])
        self.session([said(("finish", {"report": "r"}))], "--max-tokens", "4096")
        self.assertEqual(self.posted[0][0]["max_tokens"], 4096)

    def test_a_session_going_on_sends_each_reasoning_once_and_its_images_again(self):
        """A transcript written before kept OpenRouter's reasoning twice (reasoning_content and reasoning_details)
        and an image the same turn showed twice: going on, its reply goes back with its reasoning_details alone and
        its image message with the image, once."""
        os.makedirs(self.folder)
        shown = os.path.join(self.folder, "sheet.png")
        Image.new("RGB", (16, 16), "red").save(shown)
        details = [{"type": "reasoning.text", "text": "look again", "format": "unknown", "index": 0}]
        asked = [call("view_image", {"path": "sheet.png"})]
        with open(os.path.join(self.folder, "transcript.jsonl"), "w") as fh:
            for rec in ({"role": "start", "model": "m"},
                        {"role": "assistant", "content": "", "reasoning_content": "look again",
                         "reasoning_details": details, "tool_calls": asked, "turn": 0},
                        {"role": "tool", "name": "view_image", "tool_call_id": "c0", "content": "{}"},
                        {"role": "user", "images": [shown, shown]}):
                fh.write(json.dumps({"t": self.stamp(), **rec}) + "\n")
        self.session([said(("finish", {"report": "seen"}))])
        sent = self.posted[0][0]["messages"]
        self.assertEqual(sent[2], {"role": "assistant", "content": "", "reasoning_details": details, "tool_calls": asked})
        self.assertEqual([[p["type"] for p in m["content"]] for m in sent if agent.pictured(m)], [["text", "image_url"]])

    def test_a_reply_keeps_its_reasoning_once_as_the_provider_named_it(self):
        details = [{"type": "reasoning.encrypted", "data": "opaque"}, {"type": "reasoning.text", "text": "t"}]
        asked = [call("plan", PLANNED[1])]
        self.assertEqual(agent.reply({"content": None, "reasoning": "t", "reasoning_details": details,
                                      "tool_calls": [dict(asked[0], index=0)]}),
                         {"role": "assistant", "content": "", "reasoning_details": details, "tool_calls": asked})
        for given in ({"reasoning_content": "t"}, {"reasoning": "t"}, {"reasoning_content": "t", "reasoning": "t"}):
            key = "reasoning_content" if "reasoning_content" in given else "reasoning"
            self.assertEqual(agent.reply({"content": "a", **given}), {"role": "assistant", "content": "a", key: "t"})
        self.assertEqual(agent.reply({"content": "a", "reasoning": "", "reasoning_details": []}),
                         {"role": "assistant", "content": "a"})

    def test_an_image_shown_twice_in_a_turn_is_sent_once(self):
        os.makedirs(self.folder)
        a, b = (os.path.join(self.folder, f"{n}.png") for n in "ab")
        for path in (a, b):
            Image.new("RGB", (16, 16), "red").save(path)
        s = agent.Session(types.SimpleNamespace(session=self.folder, dry_run_only=False, prompt_file="",
                                                look_prompt_file="", docs=agent.DOCS))
        s.images = [a, b, a]
        message = s.image_message()
        self.assertEqual([p["type"] for p in message["content"]], ["text", "image_url", "image_url"])
        self.assertTrue(message["content"][0]["text"].endswith(f"in order: {a}, {b}"))
        self.assertEqual(s.images, [])


class History(unittest.TestCase):
    """The history options given, 0 too: --keep-recent cuts the older results and drops the older reasoning,
    --keep-images sends images in the latest image messages only, each on its own."""

    def sent(self, messages, **given):
        return agent.request(settings(**given), messages, [])[0]["messages"]

    def test_with_none_or_keep_recent_0_the_history_is_sent_as_it_is(self):
        messages = history(30)
        for given in ({}, {"keep_recent": 0}, {"keep_images": None}):
            self.assertIs(self.sent(messages, **given), messages)          # not copied, nor cut

    def test_keep_images_is_honoured_0_too_whatever_keep_recent_says(self):
        """When image input is disabled, hidden images cannot be reopened by the model."""
        messages = history(30)
        for given, kept in (({"keep_images": 0}, 0), ({"keep_images": 0, "keep_recent": 0}, 0),
                            ({"keep_images": 2}, 2), ({"keep_images": 2, "keep_recent": 0}, 2),
                            ({"keep_images": 40}, 30)):
            with self.subTest(**given):
                sent = self.sent(messages, **given)
                pictured = [i for i, m in enumerate(sent) if agent.pictured(m)]
                self.assertEqual(pictured, [4 + 3 * k for k in range(30 - kept, 30)])
                named = [m["content"] for i, m in enumerate(sent) if i % 3 == 1 and i > 1 and i not in pictured]
                note = "(shown earlier, use view_image to reopen)" if kept else "(image input disabled)"
                self.assertEqual(named, [f"The images from your last tool calls, in order: {k}.png {note}"
                                         for k in range(30 - kept)])
                self.assertEqual([m for i, m in enumerate(sent) if i % 3 != 1 or i < 2],
                                 [m for i, m in enumerate(messages) if i % 3 != 1 or i < 2])

    def test_text_only_preserves_all_text_and_skips_reading_local_images(self):
        messages = [{"role": "user", "content": [{"type": "text", "text": "one"},
                                                  {"type": "image_url", "image_url": {"url": "data:test"}},
                                                  {"type": "text", "text": "two"}]}]
        self.assertEqual(self.sent(messages, keep_images=0)[0]["content"], "one\ntwo (image input disabled)")
        self.assertTrue(agent.pictured(messages[0]))
        s = agent.Session(types.SimpleNamespace(session=".", dry_run_only=False, prompt_file="",
                                                look_prompt_file="", docs=agent.DOCS, keep_images=0))
        s.images = ["test.png", "test.png"]
        with mock.patch.object(Image, "open", side_effect=AssertionError):
            text = s.image_message()["content"]
        self.assertEqual(text.count("test.png"), 1)
        self.assertIn("disabled", text)
        self.assertFalse(s.images)

    def test_keep_recent_cuts_the_older_results_and_drops_every_kind_of_older_reasoning(self):
        messages = history(30)
        for k, key in enumerate(agent.REASONING):
            messages[2 + 3 * k][key] = messages[2 + 3 * k].pop("reasoning")
        sent = self.sent(messages, keep_recent=24)
        cut = (len(messages) - 24) // agent.BLOCK * agent.BLOCK
        self.assertEqual(cut, 60)
        for i, (was, now) in enumerate(zip(messages, sent)):
            if was["role"] == "tool":
                self.assertEqual(now["content"].startswith("x" * 1500) and now["content"].endswith("keeps it whole]")
                                 if i < cut else now["content"] == "x" * 3000, True, i)
            elif was["role"] == "assistant":
                self.assertEqual(now, {k: v for k, v in was.items() if k not in agent.REASONING} if i < cut else was)
        self.assertEqual(sum(agent.pictured(m) for m in sent), 30)

    def test_a_history_option_below_0_is_refused(self):
        for option in ("--keep-recent", "--keep-images"):
            with self.assertRaisesRegex(SystemExit, "0 or more"):
                agent.main([HOME, os.path.join(HOME, "brief.md"), "--model", "m", "--base-url", LOCAL, option, "-1"])


if __name__ == "__main__":
    unittest.main()
