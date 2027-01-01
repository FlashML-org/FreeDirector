"""Bound post-edit inspection in both interactive and evaluation sessions.

Count *replies*, not the number of frames in a batch. Only nominate results the
editor could actually select. Session.finish remains the delivery authority.
"""
import hashlib
import json
import math
import os


class CheckBudget:
    CONSECUTIVE = 18
    LIMIT = 60
    REPEATS = 5
    REPEAT_NUDGE = 2
    REPEAT_NOTE = (
        "No new evidence was received in repeated observations. "
        "Inspect an actually different view if needed, repair a specific defect, "
        "or finish the best available result."
    )
    NO_CANDIDATE_REPEAT_NOTE = (
        "No new evidence was received in repeated observations. "
        "No edited result exists yet; inspect an actually different view if needed, "
        "or start the requested edit."
    )

    def __init__(self):
        self.reset()

    def reset(self):
        """New editing context, never just a new candidate."""
        self.candidates = []
        self.finalists = []
        self.evidence = {}
        self.reason = None
        self.seen = set()
        self._pre_seen = set()
        self.checks = self.consecutive = self.repeats = 0
        self._pre_repeats = 0
        self.warned = False
        self._repeat_nudged = False

    @staticmethod
    def _prediction_only(result):
        """Positive evidence from the returned file inventory alone (no file I/O)."""
        files = result.get("files")
        if not isinstance(files, list):
            return False
        has_prediction = any(isinstance(f, str) and f == "prediction.mp4" for f in files)
        has_video = any(isinstance(f, str) and f == "video.mp4" for f in files)
        return has_prediction and not has_video

    @staticmethod
    def _classify(s, name, result):
        if (result.get("error") or result.get("dry_run") or result.get("partial")
                or result.get("executed") is False or result.get("status") == "failed"
                or result.get("manual_export_call") or result.get("same_as")):
            return None, False
        args = result.get("finish_args")
        target = args.get("final_run") if isinstance(args, dict) else None
        if result.get("pending_review"):
            target = result.get("final_run")
        if isinstance(target, str) and target:
            if target in s.exported and (target in s.jobs or target in s.made):
                return target, False
            if (s.a.video and target in s.made
                    and os.path.realpath(target) in getattr(s.video, "layer_exports", {})):
                return target, False
        # Do not substitute the underlying render for a protected overlay,
        # an incomplete layer, or the last probe of a multi-pass operation.
        if name == "edit_subject":
            take = result.get("take")
            if isinstance(take, str) and hasattr(s.video, "takes") and take in s.video.takes.names():
                return take, False
            return None, False
        if result.get("take") or result.get("pre_overlay") or result.get("draft"):
            return None, False
        job = result.get("take_job")
        if not job and result.get("status") in ("done", "cached"):
            job = result.get("job")
        if isinstance(job, str) and job in s.jobs and job != getattr(s.a, "take", None):
            if CheckBudget._prediction_only(result):
                return None, True
            return job, False
        return None, False

    @staticmethod
    def _candidate(s, name, result):
        return CheckBudget._classify(s, name, result)[0]

    def _remember(self, target, result):
        # Only evidence on the chosen artifact counts. A successful export is
        # not a visual pass and must not erase a previous negative check.
        review = result.get("export_review")
        for check in (result.get("look"), result.get("check"),
                      review.get("layer_check") if isinstance(review, dict) else None):
            if not isinstance(check, dict) or check.get("not_checked"):
                continue
            met = check.get("met", check.get("gone"))
            if type(met) is bool:
                score = check.get("score")
                self.evidence[target] = (met, score if type(score) in (int, float)
                                         and math.isfinite(score) else None)
                break
        if result.get("unresolved"):
            self.evidence[target] = (False, None)
        if target in self.candidates:
            return False
        self.candidates.append(target)
        self.seen.clear()
        self._pre_seen.clear()
        self._pre_repeats = 0
        # Fresh renders break a streak but do not reset the cumulative limit.
        self.consecutive = self.repeats = 0
        self._repeat_nudged = False
        self.warned = False
        return True

    @staticmethod
    def _image_digests(s):
        images = set()
        for path in s.images:
            try:
                with open(path, "rb") as stream:
                    images.add(hashlib.file_digest(stream, "sha256").digest())
            except OSError:
                continue
        return images

    def ranked(self, s):
        """Emergency order only. Never drop a usable edit just because it failed a look."""
        def rank(target):
            met, score = self.evidence.get(target, (None, None))
            return ({True: 2, None: 1, False: 0}[met], score if score is not None else 0,
                    target in s.exported)
        return sorted(self.candidates, key=rank, reverse=True)

    def fallback(self, s, finish, reason, preferred=None):
        """Only after a failed selection turn or deadline. Use the usual audited finish, never copy a file."""
        order = self.ranked(s)
        if preferred in order:
            order.remove(preferred)
            order.insert(0, preferred)
        for target in order:
            with s.tool_turn(last_turn=True):
                finish(dict(final_run=target, report=f"Best available edit ({reason}); automatic fallback, "
                            "visual quality not confirmed. Defects may remain."), reason)
            if s.done is not None:
                return True
        return False

    def review_choice(self, target, result):
        """Allow at most two finalist comparisons during selection on original requested targets."""
        if (not isinstance(result, dict) or result.get("pending_review") is not True
                or result.get("error") or result.get("ok")
                or not isinstance(target, str) or target not in self.candidates
                or target in self.finalists or len(self.finalists) >= 2):
            return None
        self.finalists.append(target)
        if len(self.finalists) == 1:
            return (
                "Inspect this comparison and confirm the same listed final_run with finish unless "
                "another listed option is visibly better; a switch gets ONE final comparison."
            )
        first, second = (json.dumps(item) for item in self.finalists)
        return (
            f"Final decision now. Use finish with one of these two exact identifiers: {first} or {second}. "
            "Compare the two exports to the original and brief, favor visibly intact detail and motion. "
            "No more editing."
        )

    def accepts(self, name, args):
        """The only allowed tool request on a decision turn."""
        if name != "finish" or not isinstance(args, dict):
            return False
        target = args.get("final_run")
        allowed = self.finalists if len(self.finalists) >= 2 else self.candidates
        return (isinstance(target, str) and target in self.candidates and target in allowed
                and isinstance(args.get("report"), str) and bool(args["report"].strip()))

    def after(self, s, batch, *, stale=None):
        """Record one complete reply. A limit requests a decision, never commits the newest file."""
        if s.done is not None or not getattr(s.a, "finish_edit", False) or not s._review_enabled():
            return
        changed = False
        saw_inspect = False
        saw_other = False
        for name, invoked, result in batch:
            if not isinstance(result, dict):
                saw_other = True
                continue
            target, skipped_prediction = self._classify(s, name, result)
            if target and self._remember(target, result):
                changed = True
            action = invoked if name == "tool_call" else name
            if (action in ("frames", "view_image", "make_mask", "ask", "detect", "compare")
                    or (action or "").startswith("check_")):
                saw_inspect = True
            elif not skipped_prediction:
                saw_other = True
        # Autonomous editors still need a real deliverable, but inspections never force selection.
        if getattr(s.a, "autonomous", False) or not batch or changed:
            return
        if not saw_inspect and not saw_other:
            return
        inspecting = not saw_other
        if not self.candidates:
            if stale is not None:
                self._pre_repeats = stale
            elif inspecting:
                images = self._image_digests(s)
                self._pre_repeats = self._pre_repeats + 1 if images and images <= self._pre_seen else 0
                self._pre_seen.update(images)
            else:
                self._pre_repeats = 0
            if self._pre_repeats < self.REPEAT_NUDGE:
                self._repeat_nudged = False
            elif self._pre_repeats == self.REPEAT_NUDGE and not self._repeat_nudged:
                self._repeat_nudged = True
                return self.NO_CANDIDATE_REPEAT_NOTE
            return
        if inspecting:
            self.checks += 1
        self.consecutive = self.consecutive + 1 if inspecting else 0
        if stale is not None:
            self.repeats = stale
        elif inspecting:
            images = self._image_digests(s)
            self.repeats = self.repeats + 1 if images and images <= self.seen else 0
            self.seen.update(images)
        else:
            self.repeats = 0
        if self.repeats < self.REPEAT_NUDGE:
            self._repeat_nudged = False
        left = min(self.CONSECUTIVE - self.consecutive, self.LIMIT - self.checks, self.REPEATS - self.repeats)
        if left > 1:
            self.warned = False
        if left <= 0:
            self.reason = "repeated_observations" if self.repeats >= self.REPEATS else "inspection_budget"
        elif left == 1 and (inspecting or self.repeats == self.REPEATS - 1) and not self.warned:
            self.warned = True
            return ("Inspection limit near. Compare the actual edits and finish the best available version. "
                    "Report remaining defects. Another check may switch to selection only.")
        elif self.repeats == self.REPEAT_NUDGE and not self._repeat_nudged:
            self._repeat_nudged = True
            return self.REPEAT_NOTE
