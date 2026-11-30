"""Run independent controlled paths or exhaustively branch over configuration sequences."""
import json
from functools import partial
from pathlib import Path

from .candidate import deepseek, deepseek_json
from .checkpoint import History, candidate_row, dump
from .control import CONFIGS, CONTROLLER_SCHEMA_VERSION, decide, deepseek_decision, observation, review_edit
from .editor import validate_names
from .search import resume_search, run_search


def sample_search(mode, *, sources, baseline, task, allowed_scope, baseline_parameters,
                  output, evaluate, metric="score", direction="higher", B=100, T=4, K=5, R=1, resume=False,
                  max_repairs=2, task_id=None, task_system="", evaluation_protocol=None,
                  model=deepseek, controller_model=deepseek_decision, review_model=deepseek_json):
    """Produce one manifest plus immutable per-path observations, actions and checkpoints."""
    if mode not in ("independent", "tree"):
        raise ValueError("mode must be independent or tree")
    if any(type(v) is not int or v < 1 for v in (B,T,K,R)) or T > B:
        raise ValueError("B, T, K and R must be positive integers with T <= B.")
    if type(max_repairs) is not int or max_repairs < 0:
        raise ValueError("max_repairs must be a nonnegative integer.")
    if not sources:
        raise ValueError("Provide editable source files.")
    validate_names(sources)
    out = Path(output)
    bounds = [B*n//T for n in range(T+1)]
    initial = candidate_row(0,None,0,"baseline.sources.json",baseline,"Original baseline",action="baseline")
    task_system = (task_system + "\nEditable scope: " + json.dumps(allowed_scope, ensure_ascii=False)).strip()
    meta = dict(task=task_id or task, metric=metric, direction=direction, candidates=[initial], cutoff=0,
                source="baseline", task_description=task, evaluation_protocol=evaluation_protocol,
                task_system=task_system)
    root = History(meta, out)
    manifest = dict(controller_schema_version=CONTROLLER_SCHEMA_VERSION, mode=mode, B=B, T=T, K=K, R=R, boundaries=bounds,
                    completed_edges=0, executed_candidate_slots=0, leaves=[])
    out.mkdir(parents=True, exist_ok=resume)
    def read(path):
        return json.loads(path.read_text(encoding="utf8"))
    spec = dict(mode=mode, B=B, T=T, K=K, R=R, max_repairs=max_repairs, meta=meta,
                sources=sources, allowed_scope=allowed_scope, baseline_parameters=baseline_parameters)
    if (out/"spec.json").exists():
        if read(out/"spec.json") != spec:
            raise ValueError("Resume configuration differs from the original run.")
    else:
        if any(out.iterdir()):
            raise ValueError("Missing resume specification in an existing run.")
        dump(out/"spec.json", spec)
    dump(out/"baseline.sources.json", sources)
    dump(out/"checkpoint.json", meta)
    if not (out/"sampling.json").exists():
        dump(out/"sampling.json", manifest)
    common = dict(evaluate=evaluate, model=model, review=partial(review_edit, review_model),
                  branches=K, max_repairs=max_repairs)

    def traverse(prefix, checkpoint, history, choices, repeat):
        stage = len(choices)
        if stage == T:
            final = observation(history, choices, bounds, K, allowed_scope, baseline_parameters)
            dump(prefix/"path.json", dict(schema_version=CONTROLLER_SCHEMA_VERSION, **final))
            manifest["leaves"].append(dict(repeat=repeat, configs=list(choices),
                                           checkpoint=checkpoint.relative_to(out).as_posix(),
                                           path=(prefix/"path.json").relative_to(out).as_posix(),
                                           best_id=history.best["id"], best_score=history.best["score"]))
            dump(out/"sampling.json", manifest)
            return
        obs = observation(history, choices, bounds, K, allowed_scope, baseline_parameters)
        dump(prefix/"observation.json", dict(schema_version=CONTROLLER_SCHEMA_VERSION, **obs))
        if mode == "independent":
            saved = prefix/"chosen.json"
            if saved.exists():
                decisions = [read(saved)]
            else:
                decisions = [decide(controller_model, obs)]
                dump(saved, decisions[0])
        else:
            decisions = [dict(config_id=name, reason="Exhaustive program enumeration.") for name in CONFIGS]
        for decision in decisions:
            name = decision["config_id"]
            node = prefix / f"s{stage}-{name}"
            node.mkdir(exist_ok=resume)
            dump(node/"decision.json", dict(source="controller" if mode=="independent" else "enumeration",
                                            **decision))
            segment = node/"run"
            kwargs = dict(method=name, budget=bounds[stage+1]-bounds[stage], output=segment,
                          stage_index=stage, first_candidate_id=manifest["executed_candidate_slots"]+1, **common)
            prior_dirs = [segment, *sorted(node.glob("recovery-*"))]
            child_checkpoint = checkpoint
            child = history
            for prior in prior_dirs:
                cp = prior/"checkpoint.json"
                if cp.exists():
                    recovered = History.read(cp)
                    if not child.cutoff <= recovered.cutoff <= bounds[stage+1]:
                        raise ValueError("Invalid recovery cutoff.")
                    child_checkpoint, child = cp, recovered
            remaining = bounds[stage+1] - child.cutoff
            if segment.exists():
                segment = node/f"recovery-{len(prior_dirs):05d}"
            kwargs.update(output=segment, budget=remaining, first_candidate_id=kwargs["first_candidate_id"] + child.cutoff - bounds[stage])
            if remaining and stage == 0 and child.cutoff == 0:
                run_search(sources=sources, baseline=baseline, task=task, task_id=task_id,
                                     task_system=task_system, evaluation_protocol=evaluation_protocol,
                                     metric=metric, direction=direction, **kwargs)
            elif remaining:
                resume_search(child_checkpoint, history_mode="inherit", **kwargs)
            if remaining:
                child_checkpoint = segment/"checkpoint.json"
                child = History.read(child_checkpoint)
            if child.cutoff != bounds[stage+1]:
                raise RuntimeError("Search exceeded or fell short of its stage budget.")
            manifest["executed_candidate_slots"] += bounds[stage+1] - bounds[stage]
            manifest["completed_edges"] += 1
            dump(out/"sampling.json", manifest)
            traverse(node, child_checkpoint, child, (*choices, name), repeat)

    for repeat in range(R):
        prefix = out/f"rep-{repeat:03d}"
        prefix.mkdir(exist_ok=resume)
        traverse(prefix, out/"checkpoint.json", root, (), repeat)
    return manifest
