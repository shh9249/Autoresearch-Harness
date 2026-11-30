"""Run from the workspace root with unittest; no network or GPU is required."""
import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Lock

from . import APIError, CandidateFailure, run_search
from .editor import EditError, apply_response, replace_block


def accept_review(*_):
    return {"verdict": "ok", "change_summary": "Updated the implementation.", "feedback": ""}


def comparable_records(records):
    return [dict(record, attempts=[{k: v for k, v in attempt.items() if not k.endswith("_seconds")}
                                   for attempt in record["attempts"]]) for record in records]


def edit(value):
    fence = chr(96) * 3
    return f"### FILE: solve.py\n{fence}python\nx = {value}\n{fence}"


class FreshRunTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sources = {"solve.py": "x = 0\n"}

    def run_case(self, method, model, evaluate, budget=1, **options):
        return run_search(method, sources=self.sources, baseline=0, task="Increase x.",
                          budget=budget, output=self.root/method, model=model, evaluate=evaluate,
                          **{"review": accept_review, **options})

    def test_four_algorithms(self):
        def model(role, prompt):
            if "editing" in role:
                old = int(re.search(r"### FILE: solve.py\nx = (\d+)", prompt)[1])
                return edit(old + 1)
            return "Increase x by one."
        def score(directory):
            return int((directory/"solve.py").read_text().split()[-1])
        for name in ("ar","multi_ar","aira_mcts","openevolve"):
            with self.subTest(name=name):
                records = self.run_case(name, model, score, budget=9)
                self.assertEqual(len(records), 9)
                self.assertTrue(all(r["status"] == "success" for r in records))
                self.assertTrue(any(r["parent"] != 0 for r in records))
                self.assertEqual(json.loads((self.root/name/"trajectory.json").read_text())["records"], records)

    def test_failures_do_not_cross_slots(self):
        proposals = iter(["", "Original research intent.", "Fresh independent proposal."])
        responses = iter(["invalid", edit(1), edit(2), edit(2), edit(2), edit(2)])
        feedback = []
        scores = iter([float("nan"), 2])
        def model(role, prompt):
            if "editing" not in role:
                return next(proposals)
            feedback.append(prompt)
            return next(responses)
        rows = self.run_case("ar", model, lambda _: next(scores), budget=3, metric="official_score")
        self.assertEqual([r["status"] for r in rows], ["proposal_failed","success","candidate_failed"])
        self.assertEqual([len(r["attempts"]) for r in rows], [0,3,3])
        for prompt in feedback:
            self.assertIn("Metric: official_score (higher is better)", prompt)
            self.assertIn("Preserve existing imports, class structure, and function signatures", prompt)
            self.assertIn("unless the instruction explicitly requires modifying them", prompt)
            self.assertIn("Do not add command-line arguments.", prompt)
            self.assertIn("Do not skip sections or leave placeholders.", prompt)
        self.assertIn("malformed_response", feedback[1])
        self.assertIn("### Original proposal\nOriginal research intent.", feedback[1])
        self.assertIn("### FILE: solve.py\nx = 0", feedback[1])
        self.assertIn("non_finite_metric", feedback[2])
        self.assertNotIn("malformed_response", feedback[2])
        self.assertIn("### Original proposal\nOriginal research intent.", feedback[2])
        self.assertIn("### FILE: solve.py\nx = 1", feedback[2])
        self.assertIn("Fresh independent proposal.", feedback[3])
        self.assertNotIn("Original research intent.", feedback[3])
        self.assertEqual(rows[2]["parent"], 2)

    def test_proposal_alignment_is_required_before_evaluation(self):
        original = "regularization = 0.1\nlearning_rate = 0.01\n"
        unrelated = "regularization = 0.1\nlearning_rate = 0.02\n"
        intended = "regularization = 0.2\nlearning_rate = 0.01\n"
        proposal = "Increase the regularization term from 0.1 to 0.2."
        fence = chr(96) * 3

        for method in ("ar", "multi_ar"):
            with self.subTest(method=method):
                edits = []
                evaluations = []

                def model(role, prompt):
                    if "verify the original proposal" in role:
                        data = json.loads(prompt)
                        self.assertEqual(data["proposal"], proposal)
                        self.assertEqual(data["parent_source"]["solve.py"], original)
                        if data["candidate_source"]["solve.py"] == unrelated:
                            return json.dumps(dict(verdict="proposal_mismatch",
                                                   change_summary="Increased the learning rate.",
                                                   feedback="Restore the learning rate and update regularization."))
                        return json.dumps(accept_review())
                    if "editing existing source" in role:
                        edits.append(prompt)
                        code = unrelated if len(edits) == 1 else intended
                        return f"### FILE: solve.py\n{fence}python\n{code}{fence}"
                    return proposal

                def evaluate(directory):
                    evaluations.append((directory / "solve.py").read_text())
                    return 1

                row, = run_search(method, sources={"solve.py": original}, baseline=0,
                                  task="Optimize a training objective.", budget=1,
                                  output=self.root/method, model=model, evaluate=evaluate, max_repairs=1)
                self.assertEqual(row["proposal"], proposal)
                self.assertEqual(row["candidate_status"], "valid")
                self.assertEqual(evaluations, [intended])
                self.assertEqual(row["attempts"][0]["failure"]["code"], "proposal_mismatch")
                self.assertIn(proposal, edits[1])
                self.assertIn("Restore the learning rate", edits[1])
                self.assertIn(unrelated, edits[1])

    def test_direct_edit_algorithms_summarize_without_a_proposal_call(self):
        for method in ("aira_mcts", "openevolve"):
            with self.subTest(method=method):
                events = []

                def model(role, prompt):
                    if "editing existing source" in role:
                        events.append("edit")
                        if len(events) == 1:
                            return edit(1)
                        self.assertIn("### Original search instruction", prompt)
                        self.assertIn("### First observed code change\nChanged x.", prompt)
                        self.assertIn("Fix the implementation.", prompt)
                        return edit(2)
                    if "summarize the actual" in role:
                        events.append("summary")
                        data = json.loads(prompt)
                        self.assertNotIn("proposal", data)
                        self.assertEqual(data["parent_source"], self.sources)
                        if len(events) == 2:
                            return json.dumps(dict(verdict="implementation_error",
                                                   change_summary="Changed x.",
                                                   feedback="Fix the implementation."))
                        return json.dumps(accept_review())
                    self.assertIn("experiment analyst", role)
                    events.append("analysis")
                    return "Test analysis."

                def evaluate(directory):
                    events.append("evaluate")
                    self.assertEqual((directory / "solve.py").read_text(), "x = 2\n")
                    return 2

                row, = run_search(method, sources=self.sources, baseline=0, task="Increase x.",
                                  budget=1, output=self.root/method, model=model, evaluate=evaluate,
                                  max_repairs=1)
                self.assertEqual(events, ["edit", "summary", "edit", "summary", "evaluate", "analysis"])
                self.assertEqual(row["initial_change_summary"], "Changed x.")

    def test_native_post_evaluation_analysis_contracts(self):
        task = "T" * 500 + " TASK_TAIL"
        error = "Invalid evaluation. " + "E" * 600
        for method, limit in (("aira_mcts", 500), ("openevolve", 300)):
            with self.subTest(method=method):
                def evaluate(_):
                    raise CandidateFailure("invalid", error)

                def model(role, prompt):
                    if "editing" in role:
                        return edit(1)
                    self.assertIn("Success: False", prompt)
                    self.assertNotIn("Last attempt", prompt)
                    if method == "aira_mcts":
                        self.assertEqual(role, "You are an ML experiment analyst. Be concise and actionable.")
                        self.assertIn("Action: draft\nPlan: Draft #1", prompt)
                        self.assertIn("Execution result: loss = N/A (lower is better)", prompt)
                        self.assertIn(f"Error: {error[:300]}\n", prompt)
                        self.assertIn("TASK_TAIL", prompt)
                    else:
                        self.assertEqual(role, "You are an ML experiment analyst. Be concise.")
                        self.assertIn("Primary Metric (loss): None", prompt)
                        self.assertIn(error[:500], prompt)
                        self.assertNotIn(error[:501], prompt)
                        self.assertNotIn("Plan:", prompt)
                        self.assertNotIn("TASK_TAIL", prompt)
                    return "  " + "a" * 600 + "  "

                row, = run_search(method, sources=self.sources, baseline=0, task=task,
                                  budget=1, output=self.root/method, model=model,
                                  evaluate=evaluate, review=accept_review, max_repairs=0,
                                  metric="loss", direction="lower")
                self.assertNotIn("analysis_error", row)
                self.assertEqual(row["analysis"], "a" * limit)

    def test_branch_barriers_and_shared_journal(self):
        proposals, gate, lock = [], Barrier(2), Lock()
        proposal_gate = Barrier(2)
        def model(role, prompt):
            if "editing" in role:
                gate.wait(timeout=5)
                return edit(1)
            if "[BRANCH INITIALISATION]" not in prompt:
                proposal_gate.wait(timeout=5)
            with lock:
                proposals.append(prompt)
                return f"Unique plan {len(proposals)}"
        def score(_):
            gate.wait(timeout=5)
            return 1
        records = self.run_case("multi_ar", model, score, budget=4, branches=2)
        self.assertIn("Unique plan 1", proposals[1])
        for prompt in proposals[2:]:
            self.assertIn("Unique plan 1", prompt)
            self.assertIn("Unique plan 2", prompt)
        self.assertEqual([(r["slot"], r["group"]) for r in records], [(1,0),(2,1),(3,0),(4,1)])
        self.assertEqual([r["parent"] for r in records], [0,0,1,2])

    def test_exhausted_proposal_and_infrastructure_failure(self):
        def unavailable(role, prompt):
            raise APIError("Test provider failure.")
        rows = self.run_case("ar", unavailable, lambda _: self.fail("Unexpected evaluation"))
        self.assertEqual(rows[0]["status"], "proposal_failed")
        self.assertEqual(rows[0]["attempts"], [])
        def unavailable_editor(role, prompt):
            if "editing" in role:
                raise APIError("Test editor transport failure.")
            return "Change x."
        with self.assertRaises(APIError):
            self.run_case("multi_ar", unavailable_editor, lambda _: self.fail("Unexpected evaluation"))
        record = json.loads((self.root/"multi_ar"/"slot-00001"/"result.json").read_text())
        self.assertEqual(record["status"], "infrastructure_error")
        self.assertEqual(len(record["attempts"]), 1)

    def test_rejected_edit_publishes_no_attempt_directory(self):
        def model(role, prompt):
            if "editing" in role:
                return edit(1) + "\n### FILE: missing.py"
            return "Change x."
        row, = self.run_case("ar", model, lambda _: self.fail("Unexpected evaluation"), max_repairs=0)
        self.assertEqual(row["status"], "candidate_failed")
        self.assertFalse((self.root/"ar"/"slot-00001"/"attempt-0").exists())

    def test_editor(self):
        self.assertEqual(replace_block("  a\n  b", "a\nb", "c\n  d"), "  c\n    d")
        self.assertEqual(replace_block("  a\na", "a", "b"), "  a\nb")
        with self.assertRaises(EditError) as ambiguous:
            replace_block("  a\n    a", "a", "b")
        self.assertEqual(ambiguous.exception.feedback["code"], "ambiguous_search")
        with self.assertRaises(EditError) as failed:
            apply_response(edit(1) + "\n<<<<<<< SEARCH\nx = 20\n=======\nx = 3\n>>>>>>> REPLACE", self.sources)
        self.assertIn("nearby_source", failed.exception.feedback)
        self.assertEqual(self.sources["solve.py"], "x = 0\n")
