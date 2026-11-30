# AHC026 cross-machine handoff · 2026-11-30

Read `conversation.jsonl` for the chronological user/assistant discussion. Each line carries the original timestamp, role and message text. Credentials are redacted. The transcript is intended as context for a new session.

## Restore results

From the checkout root on the receiving machine, extract each ZIP under the same parent-level runs directory. The archives include their own experiment directory.

```powershell
Expand-Archive handoff/2026-11-30/ahc026-2026-11-26.zip ../runs
Expand-Archive handoff/2026-11-30/ahc026-night-20261128.zip ../runs
```

Compare archive sizes and SHA-256 hashes with `archives.json`. Candidate checkpoint references are relative within the archived run. Some judge metadata also records the original machine's absolute paths. For inspection, use the corresponding archived judge directory. Native binaries, API relay transport logs and the unrelated isolated repair drill are excluded. Live execution requires a separate local ALE toolchain and credentials as described in the repository README.

## Results to inspect

Under `ahc026-night-20261128/`:

- `events.jsonl` and `independent-{1,2,3}/complete.json` contain wall time, actual token usage and terminal score. Best scores on AHC026 seed 0 were 9227, 9065 and 9239.
- `tree/sample/sampling.json` indexes 30 edges and 16 leaves from 750 physical candidates. B=100, four stages, five multibranch workers. Each leaf has 100 logical candidate slots.
- `fork-repeat-400/states.json` identifies four original checkpoints; `comparisons.json` contains eight paired repeats. Each method used 25 slots per repeat. Across all jobs 1,450 physical slots were committed.
- For same-state stage gains, single-branch AR won 8 times, tied 4 times and lost 3 times. Excluding the common baseline, the mean paired gain difference was -0.7 points. This is one tree on one public seed.

## Code checks

From the repository root: `python -B -m unittest discover -s fml_search -t .`. For auditing, start with `fml_search/sampling.py` (checkpoint recovery), `night_run.py` (double scoring and supervision) and `fork_repeat.py` (paired repeats). The Windows supervisor could launch a separate Codex session during the repair drill, but that session could not run its regression test due to sandbox provisioning.
