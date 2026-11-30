"""Repeat fixed, one-stage continuations of four completed AHC026 tree states."""
import hashlib
import json
import msvcrt
import os
import random
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path
from threading import Lock

from .candidate import APIError, deepseek, deepseek_json
from .checkpoint import History, dump
from .control import review_edit
from .night_run import read, repeat_score
from .search import resume_search


def digest(data):
    return hashlib.sha256(data).hexdigest()


def newest(node):
    paths = [node/"run"/"checkpoint.json", *sorted(node.glob("recovery-*/checkpoint.json"))]
    return next(p for p in reversed(paths) if p.exists())


def select(tree, seed):
    manifest = read(tree/"sample/sampling.json")
    span = manifest["B"] // manifest["T"]
    assert (manifest["R"],manifest["T"],len(manifest["leaves"]),manifest["executed_candidate_slots"]) == (1,4,16,30*span)
    states = []
    for obs in sorted((tree/"sample/rep-000").rglob("observation.json")):
        node = obs.parent
        if node.name == "rep-000":
            continue
        cp = newest(node)
        state = History.read(cp)
        assert state.cutoff in (span,2*span,3*span)
        states.append(dict(checkpoint=cp.relative_to(tree).as_posix(), sha256=digest(cp.read_bytes()),
                           cutoff=state.cutoff,best=state.best["score"]))
    assert len(states)==14
    return dict(seed=seed,eligible=len(states),states=random.Random(seed).sample(states,4),
                span=span,K=manifest["K"],first_id=manifest["executed_candidate_slots"]+1)


def audited_model(log, plain, structured):
    lock = Lock()
    def wrap(call, role, prompt):
        # Match identical requests independently of thread completion order.
        key = digest(json.dumps([call==structured,role,prompt],ensure_ascii=False).encode())
        result = call(role,prompt)
        with lock, log.open("a",encoding="utf8") as stream:
            print(json.dumps([key,digest(result.encode())]),file=stream)
        return result
    return lambda role,prompt:wrap(plain,role,prompt), lambda role,prompt:wrap(structured,role,prompt)


def trial(cp, state, out, method, first_id, span, k, plain=deepseek, structured=deepseek_json, evaluator=None):
    out.mkdir(exist_ok=True)
    if (out/"complete.json").exists():
        return read(out/"complete.json")
    assert digest(cp.read_bytes())==state["sha256"]
    if not (out/"start.json").exists():
        dump(out/"start.json",time.time())
    start=state["cutoff"]
    previous=sorted(out.glob("part-*"))
    source=cp
    for p in previous:
        if (p/"checkpoint.json").exists():
            source=p/"checkpoint.json"
    done=History.read(source).cutoff-start
    assert 0<=done<=span
    os.environ["FML_USAGE_LOG"]=str(out/"usage.jsonl")
    plain, structured=audited_model(out/"api_hashes.jsonl",plain,structured)
    if done<span:
        part=out/f"part-{len(previous):03d}"
        resume_search(source,method=method,history_mode="inherit",budget=span-done,branches=k,
                      stage_index=start//span, first_candidate_id=first_id+done,output=part,
                      evaluate=evaluator or (lambda p:repeat_score(out,p/"solve.py")),model=plain,
                      review=lambda *args:review_edit(structured,*args))
        source=part/"checkpoint.json"
    hist=History.read(source)
    assert hist.cutoff==start+span
    rows=[]
    for r in hist.rows:
        if r["step"]<=start: continue
        rows.append(dict(parent_step=hist.by_id[r["parent_id"]]["step"],proposal=r["description"],
                         code=digest(json.dumps(hist.sources(r),sort_keys=True).encode()) if r["code_path"] else None,
                         score=r["score"],status=r["provenance"]["candidate_status"]))
    assert len(rows)==span
    uf=out/"usage.jsonl"
    usage=[json.loads(s)["usage"] for s in uf.read_text().splitlines()] if uf.exists() else []
    result=dict(best=hist.best["score"],samples=rows,checkpoint=source.relative_to(out).as_posix(),
                seconds=round(time.time()-read(out/"start.json"),2),calls=len(usage),
                tokens={k:sum(v.get(k,0) for v in usage if v) for k in ("prompt_tokens","completion_tokens","prompt_cache_hit_tokens","prompt_cache_miss_tokens")})
    dump(out/"complete.json",result)
    return result


def compare(pair, dirs):
    logs=[]
    for path in dirs:
        values=defaultdict(set)
        for line in (path/"api_hashes.jsonl").read_text().splitlines():
            key,reply=json.loads(line)
            values[key].add(reply)
        logs.append(values)
    common=logs[0].keys() & logs[1].keys()
    different=sum(len(logs[0][key]|logs[1][key])>1 for key in common)
    rows=zip(pair[0]["samples"],pair[1]["samples"])
    first={}
    for offset,(a,b) in enumerate(rows,1):
        for field in a:
            if a[field]!=b[field]: first.setdefault(field,offset)
    return dict(final_bests=[v["best"] for v in pair],first_different_slot=first,
                shared_request_hashes=len(common),shared_requests_with_distinct_responses=different)


def execute(root, tree, plain=deepseek, structured=deepseek_json, evaluator=None):
    planfile=root/"states.json"
    if not planfile.exists(): dump(planfile,select(tree,20261129))
    plan=read(planfile)
    comparisons=[]
    total=0
    for i,state in enumerate(plan["states"]):
        for method in ("ar","multi_ar"):
            results=[]; dirs=[]
            for repeat in range(2):
                path=root/f"state-{i+1}-{method}-rep-{repeat+1}"
                dirs.append(path)
                dump(root/"status.json",dict(status="running",trial=path.name,finished_slots=total))
                result=trial(tree/state["checkpoint"],state,path,method,plan["first_id"]+total,
                             plan["span"],plan["K"],plain,structured,evaluator)
                results.append(result)
                total+=len(result["samples"])
            comparisons.append(dict(state=i+1,method=method,**compare(results,dirs)))
            dump(root/"comparisons.json",comparisons)
    dump(root/"status.json",dict(status="complete",finished_slots=total,trials=16))


def main():
    root=Path(sys.argv[1]).resolve()
    tree=root.parent/"tree"
    root.mkdir(exist_ok=True)
    with (root/"lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if (root/"status.json").exists() and read(root/"status.json")["status"]=="complete": return
        dump(root/"status.json",dict(status="waiting_for_complete_tree",pid=os.getpid()))
        while not (tree/"complete.json").exists():
            events=root.parent/"events.jsonl"
            if events.exists() and '"kind": "finished"' in events.read_text():
                raise RuntimeError("Upstream queue ended without a complete tree.")
            time.sleep(15)
        if read(tree/"complete.json").get("slots")!=750:
            raise RuntimeError("Upstream tree is incomplete or skipped.")
        for attempt in range(4):
            try:
                execute(root,tree)
                return
            except APIError:
                if attempt==3: raise
                traceback.print_exc()
                time.sleep(10*(2**attempt))


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        root=Path(sys.argv[1]).resolve()
        dump(root/"failure.json",dict(error=repr(exc),time=time.time()))
        traceback.print_exc()
        raise
