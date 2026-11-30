"""Cross-check native continuations and source-specific conversions."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from . import rebuild, resume_search, run_search, upstream
from .checkpoint import History, candidate_row, dump
from .test_resume import score, worker
from .test_search import accept_review, comparable_records


class BranchAndTreeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)

    def fixture(self, source, nodes, direction="higher"):
        rows = []
        for step, (parent, value, group) in enumerate(nodes):
            path = f"s{step}.sources.json" if value is not None else None
            if path:
                dump(self.tmp/path, {"solve.py":f"x = {value}\n"})
            rows.append(candidate_row(step, parent, step, path, value, f"Trial {step}",
                                      error="failed" if value is None else None,
                                      provenance=dict(algorithm=source, branch=group)))
        p = self.tmp/"input.json"
        dump(p, dict(candidates=rows, source=source, task="task", task_description="Optimize x.",
                     metric="x", direction=direction, cutoff=len(rows)-1, task_system="System.",
                     evaluation_protocol={}))
        return p

    def test_native_splits_match_full_run(self):
        from collections import Counter
        for name in ("multi_ar", "aira_mcts"):
            for boundary in (1, 3, 5):
                with self.subTest(name=name, boundary=boundary):
                    directory = self.tmp/f"{name}-{boundary}"
                    full, split = [], []
                    def runner(calls):
                        def model(role, prompt):
                            calls.append((role, prompt))
                            return worker(role, prompt)
                        return model
                    cfg = dict(method=name, sources={"solve.py":"x = 0\n"}, task="Improve x.",
                               task_system="System.", baseline=0, branches=4, evaluate=score)
                    all_rows = run_search(**cfg, budget=7, output=directory/"full", model=runner(full))
                    prefix = run_search(**cfg, budget=boundary, output=directory/"part", model=runner(split))
                    tail = resume_search(directory/"part"/"checkpoint.json", method=name, history_mode="inherit",
                                         budget=7-boundary, output=directory/"end", evaluate=score, model=runner(split))
                    self.assertEqual(comparable_records(prefix+tail), comparable_records(all_rows))
                    # Parallel proposals and edits can arrive in a different order.
                    self.assertEqual(Counter(split), Counter(full))
                    self.assertEqual([c for c in split if "[BRANCH INITIALISATION]" in c[1]],
                                     [c for c in full if "[BRANCH INITIALISATION]" in c[1]])

    def test_copied_ar_history_survives_partial_wave_and_historical_cutoff(self):
        p = self.fixture("ar", [(None,0,None),(0,4,None),(1,8,None)])
        cfg = dict(method="multi_ar", history_mode="inherit", evaluate=score)
        all_prompts, tail_prompts = [], []
        def model(calls):
            def call(role, prompt):
                if "Propose one" in role:
                    calls.append(prompt)
                return worker(role, prompt)
            return call
        run = resume_search(p, **cfg, budget=7, branches=4, output=self.tmp/"full", model=model(all_prompts))
        cropped = json.loads((self.tmp/"full"/"checkpoint.json").read_text())
        cropped["cutoff"] = 3
        dump(self.tmp/"full"/"at3.json", cropped)
        tail = resume_search(self.tmp/"full"/"at3.json", **cfg, budget=6, output=self.tmp/"end",
                             model=model(tail_prompts))
        self.assertEqual(comparable_records(tail), comparable_records(run[1:]))
        self.assertCountEqual(tail_prompts, all_prompts[1:])
        self.assertIn("Trial 1", tail_prompts[0].split("## Branch History (this branch only)", 1)[1])
        self.assertNotIn("Shared AR history", tail_prompts[0])

    def test_flatten_and_record_breaker_seeds(self):
        for src in ("multi_ar", "aira_mcts"):
            p = self.fixture(src, [(None,2,None),(0,9,0),(0,5,1),(2,None,1),(1,11,0)])
            captured = []
            def model(role, prompt):
                captured.append(prompt)
                return worker(role, prompt)
            row, = resume_search(p, method="ar", history_mode="inherit", budget=1,
                                 output=self.tmp/(src+"ar"), model=model, evaluate=score)
            self.assertEqual(row["parent"], 4)
            self.assertRegex(captured[0], r"2\s+\|\s+5\.000000\s+\|\s+discard")
            self.assertNotIn("Cross-branch", captured[0])
        rows = resume_search(p, method="multi_ar", history_mode="inherit", branches=3, budget=3,
                             output=self.tmp/"seeds", model=worker, evaluate=score)
        self.assertEqual([r["parent"] for r in rows], [4,1,0])

    def test_aira_to_multibranch_shows_only_the_seed_ancestry(self):
        source = self.fixture("aira_mcts", [(None,1,None), (0,8,None), (0,3,None),
                                           (1,7,None), (2,None,None), (4,10,None), (1,6,None)])
        prompts = []
        def model(role, prompt):
            if "Propose one" in role:
                prompts.append(prompt)
            return worker(role, prompt)

        cfg = dict(method="multi_ar", history_mode="inherit", model=model, evaluate=score)
        part = self.tmp/"seeded-branches"
        first, = resume_search(source, **cfg, budget=1, branches=3, output=part)
        out = self.tmp/"remaining-branches"
        tail = resume_search(part/"checkpoint.json", **cfg, budget=2, output=out)
        self.assertEqual([r["parent"] for r in [first, *tail]], [5,1,0])
        for prompt, steps in zip(prompts, [{2,4,5}, {1}, set()]):
            self.assertNotIn("Shared AIRA history", prompt)
            self.assertIn("Baseline: x = 1", prompt)
            local = prompt.split("## Branch History (this branch only)", 1)[1].split(
                "## Cross-branch Journal", 1)[0]
            self.assertEqual({step for step in range(1,7) if f"Trial {step}" in local}, steps)
        self.assertIn("Failure: failed", prompts[0])
        self.assertIn("Increase the parameter by one.", prompts[1])
        hist = History.read(out/"checkpoint.json")
        self.assertEqual(list(hist.by_step), list(range(10)))
        self.assertEqual(hist.by_step[5]["parent_id"], 4)

    def test_common_ancestor_counted_once(self):
        p = self.fixture("multi_ar", [(None,0,None),(0,4,0),(1,7,0),(1,None,1),(3,6,1)])
        h = History.read(p)
        root,j,_,_ = rebuild.mcts(h, True, h.sources(h.best))
        self.assertEqual([n.node_id for n in root.children], [1])
        self.assertEqual([n.node_id for n in root.children[0].children], [2,3])
        self.assertEqual((root.explore_count,root.cumulative_value), (3,17))
        self.assertEqual(j.nodes[-1].parent.node_id, 3)

    def test_aira_failed_leaves_remain_selectable_after_resume(self):
        def reject(*_):
            return dict(verdict="implementation_error", change_summary="Changed x.",
                        feedback="Test failure before evaluation.")

        def capture(role, prompt):
            if "editing existing" in role:
                self.assertIn("Describe your plan in 3-5 sentences before implementing.", prompt)
            return worker(role, prompt)

        start = self.tmp/"failed-aira"
        original = run_search("aira_mcts", sources={"solve.py":"x = 0\n"}, baseline=0, task="Increase x.",
                              budget=2, output=start, max_repairs=0, model=capture, review=reject,
                              evaluate=lambda _: self.fail("Rejected edit reached the evaluator"))
        self.assertTrue(all(row["status"] == "candidate_failed" for row in original))
        hist = History.read(start/"checkpoint.json")
        root, _, low, high = rebuild.mcts(hist, True, hist.sources(hist.best))
        first, second = root.children
        self.assertEqual([n.explore_count for n in (root, first, second)], [0, 0, 0])
        self.assertEqual(upstream.uct_value(first, root, 1.41, high, low, "higher"), -1e8)
        self.assertEqual(upstream.search_policy(root, 1.41, high, low, "higher"), [root, first])

        def resume_worker(role, prompt):
            if "editing existing" in role:
                self.assertIn("Describe your improvement plan in 3-5 sentences before implementing.", prompt)
                self.assertIn("### FILE: solve.py\nx = 1", prompt)
            return worker(role, prompt)

        out = self.tmp/"continued-aira"
        row, = resume_search(start/"checkpoint.json", method="aira_mcts", history_mode="inherit",
                             budget=1, output=out, model=resume_worker, review=accept_review, evaluate=score)
        self.assertEqual((row["parent_id"], row["metric"]), (first.node_id, 2))
        hist = History.read(out/"checkpoint.json")
        root, _, _, _ = rebuild.mcts(hist, True, hist.sources(hist.best))
        self.assertEqual([n.explore_count for n in (root, *root.children)], [1, 1, 0])

    def test_oe_import_copies_all_multibranch_history(self):
        for direction, expected_best in [("higher",2),("lower",1)]:
            vals = [5, 3, 9, 5, 4, 7, 7] if direction=="higher" else [5, 2, 9, 5, 4, 7, 3]
            p = self.fixture("multi_ar", list(zip([None,0,0,0,1,2,3], vals,
                                                  [None,0,1,2,0,1,2])), direction)
            h = History.read(p)
            db = rebuild.population(h, True, h.sources(h.best), islands=2)
            self.assertEqual(db.get_best_program().step_id, expected_best)
            for island, ids in enumerate(db.islands):
                local_archive = db._archive_members_on_island(sorted(db.archive), island)
                self.assertEqual(set(local_archive), ids)
                self.assertEqual({db.programs[k].step_id for k in local_archive}, set(range(7)))
                self.assertTrue(all(db.programs[k].island == island for k in local_archive))
            rows = resume_search(p, method="openevolve", history_mode="inherit", budget=4, islands=2,
                                 output=self.tmp/direction, model=worker, evaluate=score)
            self.assertEqual([r["group"] for r in rows], [0,1,0,1])

    def test_oe_import_copies_aira_forks(self):
        p = self.fixture("aira_mcts", [(None,0,None),(0,1,None),(0,2,None),(1,3,None),
                                       (1,4,None),(2,5,None),(3,6,None),(4,7,None),(7,None,None)])
        h = History.read(p)
        db = rebuild.population(h, True, h.sources(h.best))
        for members in db.islands:
            by_step = {db.programs[k].step_id: db.programs[k] for k in members}
            self.assertEqual(set(by_step), set(range(8)))
            for step in range(1, 8):
                source_parent = h.by_id[h.by_step[step]["parent_id"]]["step"]
                self.assertEqual(by_step[step].parent_id, by_step[source_parent].id)
        self.assertEqual(len(db.archive), 8)
