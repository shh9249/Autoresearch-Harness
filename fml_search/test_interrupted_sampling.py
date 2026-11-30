import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .checkpoint import Writer
from .sampling import sample_search
from .test_resume import worker, score
from .test_sampling import accept


def run(root, method, interrupt=False):
    def decide(role, prompt):
        with (root/"decisions.log").open("a") as log:
            print(json.loads(prompt)["budget"]["used"], file=log)
        return json.dumps(dict(config_id=method, reason="Test."))
    def judge(path):
        with (root/"evaluated.log").open("a") as log:
            print(path.parent.name, file=log)
        return score(path)
    append = Writer.append
    def commit(writer, rec, *args):
        append(writer, rec, *args)
        if interrupt and rec["slot"] == 2:
            os._exit(73)
    with patch.object(Writer, "append", commit):
        return sample_search("independent", sources={"solve.py":"x = 0\n"}, baseline=0,
                             allowed_scope=["solve.py"], baseline_parameters={}, task="Increase x.",
                             output=root/"sample", evaluate=judge, model=worker, review_model=accept,
                             controller_model=decide, B=8,T=2,K=2,resume=True)


class RecoveryTest(unittest.TestCase):
    def test_process_exit_mid_stage(self):
        for method in ("ar","multi_ar"):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cmd = [sys.executable, "-B", "-m", __name__.rsplit(".",1)[0]+".test_interrupted_sampling",
                       str(root), method]
                self.assertEqual(subprocess.run(cmd).returncode, 73)
                result = run(root, method)
                self.assertEqual((root/"decisions.log").read_text().splitlines(), ["0","4"])
                self.assertEqual(sorted((root/"evaluated.log").read_text().splitlines()),
                                 [f"slot-{s:05d}" for s in range(1,9)])
                leaf = json.loads((root/"sample"/result["leaves"][0]["path"]).read_text())
                rows = [r for s in leaf["research_history"] for r in s["candidates"]]
                self.assertEqual([r["current_id"] for r in rows], list(range(1,9)))
                self.assertEqual([r["round_idx"] for r in rows[:4]], [0,1,2,3] if method=="ar" else [0,0,1,1])


if __name__ == "__main__":
    run(Path(sys.argv[1]),sys.argv[2],True)
