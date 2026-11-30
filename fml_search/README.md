# FML search configurations

Use `run_search` for fresh candidate trajectories. It accepts a source snapshot, a measured baseline score, an English task description, a fixed candidate budget, a new output path and an evaluator. The evaluator receives an isolated directory containing the edited source files. It returns a finite raw metric or raises `CandidateFailure(code, message)` for a candidate-side failure. Unexpected evaluator errors stop the run and preserve the failing slot's record. Multibranch runs require thread-safe model and evaluator callbacks.

| Method | Search choices | Candidate generation |
| --- | --- | --- |
| `ar` | Continue from the best candidate. Keep strict improvements in the configured metric direction. | Propose one change, then edit. |
| `multi_ar` | Each branch maintains its own incumbent. The `branches` argument sets the number. | First proposals run in branch order and see prior sibling proposals. Initialized branches propose concurrently from the same prior-wave journal. Edits and evaluations also run concurrently. A partial final wave respects the remaining budget. |
| `aira_mcts` | Use FML's UCT selection and draft/improve operators. Attach each child before evaluation and propagate successful evaluations along the path. Zero-visit children receive UCT `-1e8`, including failed children. | Edit directly using the draft or improve instruction, then summarize the actual edit. Failed children remain in the tree and journal. |
| `openevolve` | Sample parents and inspirations from the FML island database. Preselect parents for a generation and migrate at the database's configured interval. | Edit directly using the evolutionary context, then summarize the actual edit. Successful children enter the population. Failed slots remain in the trace. |

Search prompt bodies and search primitives come from the archived FML-bench checkout at `d336651ebea50c622c256f02ded82b68b4451fdc`. See `upstream.py` and `LICENSE-FML`. The runner adapts them to shared slot accounting and editor syntax. The standalone multibranch prompts start from a supplied candidate and omit geometric switching signals. The inherited ML-specific wording should be reviewed before comparing performance on non-ML tasks.

## Calling the runner

```python
from pathlib import Path
from autoresearch_rebuild.fml_search import run_search

# initial_sources maps exact relative file names to source text.
# baseline_metric is the measured score of initial_sources on the same evaluator.
records = run_search(
    "multi_ar", sources=initial_sources, baseline=baseline_metric,
    task=task_description, budget=20, branches=3, max_repairs=2,
    output=Path("runs/trial-001"), evaluate=evaluate_candidate,
    metric="score", direction="higher",
)
```

The default model callback uses DeepSeek Flash with thinking disabled and reads its credential from the environment. A custom callback takes a system role and a user prompt and returns text. The transport retries transient upstream errors separately from candidate repairs.

## Editing, accounting and records

Each slot has an initial attempt and up to `max_repairs` additional attempts. An empty proposal or an exhausted proposal API request ends the slot as `proposal_failed`. Keep the error detail when separating provider failures from model behavior. An exhausted editor request or evaluator infrastructure fault records `infrastructure_error` and interrupts the run. A completed slot costs one candidate regardless of its attempt count. Count actual evaluations separately using the attempts with `evaluation_started`. Supplied baseline evaluation is outside the candidate budget.

The editor accepts whole-file blocks and SEARCH/REPLACE blocks. It tries an exact match first and then a unique match under a uniform indentation shift. It adjusts replacement indentation, reports nearby source on a miss, and validates the entire response before publishing the attempt directory. Each repair receives the current source, the previous attempt's structured failure feedback and the original proposal or search instruction. For directly generated edits, repairs can also use the first observed change summary.

Each slot has a `result.json`, editor request/response records and any source snapshots submitted to evaluation. A completed run also writes `trajectory.json`. Cross-slot debug is disabled. Compare candidate count, actual evaluator calls and repair count separately.

## Open review items

- **Match the worker's reasoning stages in search comparisons.** The current AR variants generate an explicit proposal before editing and check the implementation against it. AIRA and OpenEvolve generate an edit directly and summarize it afterward. The earlier comparison treated this difference as part of the algorithm, so it could not isolate the effect of search organization. For the controlled comparison, use a common worker workflow for proposal, editing, review and repair while retaining each algorithm's parent selection and history construction. Ablate the native and matched workflows within each algorithm. Hold the task, model, candidate budget and evaluation protocol fixed, and report model calls, tokens, time and final score.
- **AIRA proposal extraction.** The draft and improve instructions request a 3–5 sentence plan before implementation. The editor expects file or patch blocks and has no separate plan field. Revisit how to capture the generated plan and distinguish it from the search instruction and the observed code-change summary.
- **Switch information in model inputs.** Review whether to give the target worker the full pre-switch history and whether to expose the switch explicitly. For AR to AIRA, the two pending choices are showing the full source history as extra context and tagging imported nodes with action `imported`. For transfers to OpenEvolve, decide how much source history is visible beyond the active island populations. AIRA and OE to multibranch AR show each branch's seed lineage while the full source tree stays in the checkpoint. Evaluate a common visibility policy across transitions.
- **Failure handling across search algorithms.** The shared repair budget is contained within each candidate slot. AIRA retains failed nodes and ranks them with the native zero-visit UCT value. OpenEvolve keeps failures in the public history and excludes them from the islands. Upstream AIRA can expand debug children, and upstream OpenEvolve can sample a buggy program for debugging. For OE to single-branch AR, consider including failed candidates in experiment history, including attempts that failed before evaluation. Review OE to AIRA's treatment of these nodes and incoming OE island eligibility under the same policy. Distinguish visibility as research evidence, eligibility for selection or debug, and traceability of original parent IDs.
- **Island diversity after importing shared history.** With the same imported history on every island, compare which original parents the islands sample and how similar their new edits are. Equal population size can coexist with similar search directions.
- The first no-effect check rejects unchanged source snapshots. An optional `effective(parent_sources, staged_sources)` callback can apply task-specific checks. The semantic effectiveness protocol is pending.
- Fresh multibranch search starts all branches at the supplied baseline. Sequential first proposals exchange sibling ideas. Later proposals use a common journal snapshot and run concurrently. Results are recorded in branch order.
- The source port uses the native default AIRA and OpenEvolve settings. Public reconstruction rules for segment boundaries are documented below. Source-to-target refinements and controller observation schemas can be added separately.

## Continuing from public history

Every algorithm uses the same entry point. Each segment receives the same model and evaluation callbacks as the preceding segment. The caller binds the evaluator to the recorded task and evaluation protocol. Python callables and model credentials are supplied at runtime.

```python
from autoresearch_rebuild.fml_search import resume_search

records = resume_search(
    "runs/ar-001/checkpoint.json", method="aira_mcts", history_mode="inherit",
    budget=5, output="runs/aira-002", model=worker, evaluate=evaluate_candidate,
)
```

The output directory must be new. The segment atomically publishes its own `checkpoint.json` after each terminal slot in global step order. Ancestor source paths are rebased to their existing artifacts; new source snapshots live in the segment directory. Keep the directory tree together when moving an experiment. A completed segment also writes its own `trajectory.json`. An interrupted wave can be restarted from the last published prefix in another directory; already executed but unpublished sibling evaluations can incur additional cost.

**Input fields.** The checkpoint contains `task`, `metric`, `direction` (higher/lower), `candidates`, inclusive `cutoff`, `task_description`, `evaluation_protocol`, `source` and the English `task_system` string. Every candidate carries `id`, `parent_id`, `step`, `code_path`, raw `score`, `description`, `error`, `action` (defaults to improve), and `provenance`. The original baseline occupies step zero with a null parent. Failed candidates carry a null score and can have a null code path. Use an ordinary source file, a source-only directory, or a `*.sources.json` mapping exact target names to text. Relative paths resolve against the checkpoint directory. Provenance records the originating algorithm, native action, terminal status and applicable branch or island.

**Visibility.** Both modes select the best finite raw score through the cutoff, breaking ties by earliest step. Both preserve the visible prefix in the public archive. In `best_only`, only the winning source is loaded and becomes the target algorithm's baseline. Earlier candidate descriptions, journals and source algorithm state are hidden from the model. Its system context includes the original baseline metric as a reference. In `inherit`, the target also reconstructs its native working state from the visible candidates and builds its usual prompts. Original baseline, starting incumbent, and current parent can be distinct.

**AR source, full-history continuation.** The following rules apply to checkpoints produced by AR.

| Target | AR-source initialization and first decision |
| --- | --- |
| AR | Restore the accepted code, baseline reference and original experiment log, including native failure labels. Use the same system and proposal prompt as uninterrupted AR. New checkpoints retain the active log boundary even if AR itself started from a best-only segment. Older checkpoints lacking that boundary default to the native full AR prefix. |
| Multibranch AR | Seed distinct branches from strict running record breakers in reverse chronological order, filling remaining branches with the original baseline. Copy the AR experiments into each branch's own history with full proposal text and any recorded change summaries and failures. First proposals are sequential and see earlier sibling proposals. The shared journal starts recording branch activity at the switch. |
| AIRA-MCTS | Import successful and failed candidates through the same node fields, with their actual saved source, parent, proposal and evaluation outcome. Each scored experiment contributes one observation at its node and each ancestor. UCT selects the expansion parent using the original zero-visit penalty for unvisited children. Older failures without a snapshot inherit the parent's source. |
| OpenEvolve | Copy the baseline and all scored source candidates into each island, retaining local lineage links and unique public identities. See the shared import rule below. |

**Other native sources, full-history continuation.** Each row specifies the target's first decision and the information available to it.

| Source | AR target | Multibranch AR target | AIRA target | OpenEvolve target |
| --- | --- | --- | --- | --- |
| Multibranch AR | Merge all branches by global step. Recompute record breakers against one incumbent and use the best code with the linear AR prompt. | Restore original K, branch seeds, accepted code, private logs, shared background and journal. A partially completed wave retains its cursor, earlier sibling proposals and pre-wave journal visibility. | Construct one tree by stable identity. Shared ancestors occur once. Backpropagate each scored result once along its primary-parent path, then select by UCT. | Apply the shared import rule to scored candidates from all branches. |
| AIRA | Flatten the tree in global order and start from the global best. | Take the best K strict running records and fill unused positions with the original baseline. Each branch inherits only the primary-parent path from the baseline to its seed, in root-to-seed order. The checkpoint retains the full source tree. | Rebuild the original journal, tree, analyses, visits and raw-score totals. Resume an unfinished two-child expansion at the saved parent. | Apply the shared import rule to the scored tree. |
| OpenEvolve | Use evaluated candidates in global order, recompute strict improvements and continue from the best. | Seed from the best K strict running records among evaluated candidates and fill from the baseline. Show each branch only its seed's primary-parent path. The full source history stays in the checkpoint. | Link real evaluations by their original primary parents. Migrant program instances refer to the source candidate step. The same evaluation contributes one score, regardless of the number of migration copies. | Restore the database, migration state, RNG and frozen generation plan from the cutoff-specific sidecar. |

**Shared OpenEvolve import.** For AR, multibranch AR, and AIRA in `inherit` mode, each island gets a local copy of each scored historical candidate. A source candidate occupies at most one elite archive entry and contributes one diversity reference. Island-local archive sampling resolves that entry to the corresponding local copy. Newly generated candidates use native OpenEvolve identity and archive behavior. Migration skips imported copies already present at the destination. The public checkpoint keeps one row per actual candidate and preserves original parent IDs. The private OpenEvolve population links through the closest scored ancestor when a parent failed.

The imported migration clock counts unique scored source candidates, excluding the baseline. Its interval in candidate slots is `migration_interval * num_islands`. With three islands and 87 imported candidates, progress starts at 27, and migration runs after three more candidate slots. Later slots include failed attempts as in the native generation counter. The sidecar stores the clock and copies. Fresh, best-only, and previously saved native OpenEvolve states use their respective original scheduling rules.

**Native state files.** The same output bundle works across machines. Include the referenced ancestor code snapshots and the `oe-state/` directories. OE stores compressed JSON with program membership, primary source steps, archive, feature maps, diversity references, RNG and queued parent/inspiration IDs. Candidate source code is loaded by public step. An older OE checkpoint without its native state file can switch to another algorithm; exact OE continuation reports the missing sidecar. Older multibranch checkpoints without initialization metadata can recover observed branch histories from provenance, but may require an explicit K and cannot guarantee the original prompt background. Older AIRA files without a saved expansion cursor start a fresh expansion.

**OE import conventions.** Local public checkpoints contain one row per candidate slot. Slot provenance records whether evaluation started. Transfers from OE to single-branch AR and AIRA omit known pre-evaluation failures from the transferred experiment state while retaining the slots in the audit trail. For external files that explicitly store migration rows, use `native_action=migrate` or `migration`; `original_candidate_id` or the copy's parent must identify a preceding visible candidate or alias. A scored run with the same code as an earlier run remains a separate observation.

**Unrecognized external sources.** Without source-specific metadata, the public reconstruction defaults are as follows.

| Target | Initial reconstruction in inherit mode |
| --- | --- |
| AR | Replay scores chronologically to rebuild keep/discard/crash history. Start at the historical incumbent. |
| Multibranch AR | Restore matching branch provenance where available. Distribute unassigned or foreign records by `(step - 1) % branches`, reconstruct each branch's incumbent and history, seed empty branches from the global best, and rebuild the shared journal. |
| AIRA-MCTS | Build the parent tree from stable IDs and backpropagate one raw-score observation per successful historical candidate. Retain failed edges. A legacy failed row without a code snapshot inherits the parent's source as its starting code. |
| OpenEvolve | Seed each island with the original baseline. Insert successful candidates chronologically with ancestry, descriptions, complexity and diversity through the native database API, rebuilding the islands, archive, feature map and diversity references. Prefer matching island provenance, otherwise assign by step. Start a fresh migration interval at the boundary. |

External public-history reconstruction can produce different choices from a native continuation.

**Identity.** A segment starting at cutoff 20 emits global steps 21, 22, and so on, including failed slots. Existing integer or string IDs are preserved; new candidates normally use their global step as ID. If an imported ID already occupies that number, the writer uses a collision-free string ID and retains the numeric step for ordering. Result records carry both `parent` (parent step, for the earlier result format) and `parent_id` (the stable public ID). Independent experimental forks have separate lineages; when comparing sibling outputs, qualify a candidate ID by its run directory.

## Fixed-interval controller and sampling

`sample_search` accepts the standard evaluator and worker callbacks together with the editable scope, baseline parameters, global candidate budget B, number of stages T, multibranch width K and repeat count R. Defaults are B=100, T=4, K=5 and R=1. Decision positions are `floor(B*n/T)` for n from zero through T-1. The terminal boundary is B. Each stage spends the difference between its next two boundaries across all branches. Each path has its own candidate IDs; qualify IDs with repeat and path when joining different leaves.

```python
from autoresearch_rebuild.fml_search import sample_search

report = sample_search(
    "independent", sources=initial_sources, baseline=baseline_metric,
    task=task_description, allowed_scope=["solve.py"], baseline_parameters=parameters,
    metric="official_score", direction="higher", evaluate=evaluate_candidate,
    B=10, T=2, K=3, R=1, output="runs/controller-001",
)
```

The controller chooses `ar` or `multi_ar` for the next fixed-budget stage. The prompt describes initial states, native continuation, rebuilding on switches, worker history, and same-wave visibility. Its English `reason` is limited to 100 characters and saved with the decision. Only `config_id` reaches the executor. DeepSeek uses a forced strict-schema function call on its beta chat endpoint with thinking disabled. The controller also validates custom callbacks locally, rejects duplicate keys, and sends the validation error on a retry.

Controller schema v2 stores `schema_version` in each observation and leaf file, and `controller_schema_version` in the sampling manifest. Unversioned files are v1 (stage then branch). In v2, `research_history` lists completed stages with cumulative `best_before`, `best_after` and a flat `candidates` list in increasing path-step order. Stage, round and branch indices start at zero. A partly completed native wave counts as round zero in the next stage. Use `parent_id` for ancestry. The controller receives scores rounded to four decimals; raw checkpoint and selection scores retain full precision. Inside one sampling run, every physical candidate across all repeats and forks has a unique integer ID, with the shared baseline at 0. Shared prefixes retain their original IDs. Imported integer or string IDs and parent links retain their types; `step` counts candidate opportunities along the individual path.

AR and multibranch AR record a proposal before editing. Their review compares it with the parent and edited sources, summarizes the actual change, and returns `proposal_mismatch` for missing or substituted behavior. AIRA and OpenEvolve generate edits directly. Their review summarizes the parent-to-candidate change and checks for ineffective changes or concrete defects. Their legacy `proposal` field holds the search instruction, while `initial_change_summary` records the first effective-looking edit for repair context. Each check can return `no_op` or `implementation_error`. Rejected edits consume the same `max_repairs` allowance as evaluator failures. Native logs retain `no-op`; the v2 controller uses `valid`, `failed` and `no_op`. Its change summary appends the evaluation outcome to the code summary, or is null if the summary is unavailable. A valid verdict suffices to proceed without a summary. If the combined review request fails, the runner requests only the verdict and feedback. The reviewer uses JSON object mode and disabled thinking. A custom worker can supply its own `review` callback or handle the review JSON prompt through its model callback. The callback receives `None` for the proposal in AIRA and OpenEvolve.

Independent sampling executes R separate paths, each with T controller decisions. Tree sampling enumerates both configurations at each decision without consulting the controller. It executes each prefix once per tree and stores child runs in separate directories. At B=100 and T=4 this means 16 leaves and 30 edges of 25 slots, or 750 physical candidate slots per tree. Each leaf contains 100 logical slots. `observation.json` and each child's `decision.json` preserve the information and action available at the decision. The global `sampling.json` indexes the leaves; each leaf's `path.json` contains all realized stages including the last. Judge attempts and review calls are available in per-slot logs.

## AHC026 joint live smoke

Use the same output root for the following three invocations. They are separate so the first four candidates can be inspected before committing the remaining budget. AHC026 uses the English statement, the supplied Python baseline, the official seed-0 score and DeepSeek Flash with thinking disabled. Set `DEEPSEEK_API_KEY` in the launcher environment. The three parts execute sequentially; the per-process limit is four concurrent API calls. The initial solver is scored once per invocation outside the candidate budget.

```powershell
python -m autoresearch_rebuild.fml_search.ahc026_smoke independent runs/ahc026-joint-01
python -m autoresearch_rebuild.fml_search.ahc026_smoke tree runs/ahc026-joint-01
python -m autoresearch_rebuild.fml_search.ahc026_smoke switches runs/ahc026-joint-01
```

When the launcher is network-restricted, run the API relay in a separate process with network access. The relay accepts the key through a masked prompt and uses the DeepSeek endpoint. Pass the same relay directory to each smoke invocation with `--relay`. The launcher and its evaluators can stay in the workbench sandbox. Create an empty file named `stop` in the relay directory to shut it down, or use the time limit.

```powershell
python -m autoresearch_rebuild.fml_search.api_relay runs/ahc026-joint-01/api-relay --seconds 7200
python -m autoresearch_rebuild.fml_search.ahc026_smoke independent runs/ahc026-joint-01 --relay runs/ahc026-joint-01/api-relay
```

| Part | Physical slots | Acceptance checks |
| --- | ---: | --- |
| Independent, B=4 T=2 K=3 R=1 | 4 | Inspect both real JSON decisions, the second observation's two preceding slots, actual change summaries, scores and any repair feedback. Record model, edit/review latency and repair counts to update the time estimate. |
| Tree, B=10 T=2 K=3 R=1 | 30 | Two shared 5-slot prefixes and four 5-slot suffixes. Check 4 leaves, 6 edges, global parent IDs, no sibling evidence leakage and same-config state continuation. |
| Remaining rotation | 25 | Run 5 fresh slots each for AIRA and OE. Run three 5-slot switches (multibranch AR to OE, OE to AIRA, AIRA to AR). The tree already exercised AR to multibranch AR. Check that both OE islands get the same historical prefix and that its candidates appear only once in the public checkpoint. |

The three parts total 59 physical slots. Review a successfully evaluated candidate from each algorithm and inspect the first child at each switch. Treat repeated invalid edits, review schema errors or expired judge calls as diagnostic findings even when the stage reaches its slot count. Wall-clock time depends on actual code generation and repairs. Plan approximately one to two hours and re-estimate after the first part.

## Verification

Run all suites with `python -B -m unittest discover -s autoresearch_rebuild/fml_search -t .`.

From the workspace root run `python -B -m unittest -v autoresearch_rebuild.fml_search.test_search`. Tests inject a deterministic model and evaluator. They cover all four methods, branch visibility and concurrent execution, slot accounting, repair inputs, and atomic edit failure. The AHC026 integration smoke used a scripted edit on public seed 0 and the local official scorer. Moving obstructing boxes two stacks ahead changed the score from 7945 to 8280. This exercises transport between the search and evaluation components; it supplies no evidence about model quality.
