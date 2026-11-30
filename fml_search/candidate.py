"""A single candidate slot and its bounded, local implementation repairs."""
import json
import math
import os
from tempfile import TemporaryDirectory
from pathlib import Path
from threading import BoundedSemaphore, Lock

_API_POOL = BoundedSemaphore(32)
_USAGE_LOCK = Lock()
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from time import perf_counter, sleep
from http.client import HTTPException

from .editor import EditError, apply_response, edit_prompt, validate_names


class APIError(RuntimeError):
    """Transport, provider or authentication failure; independent of candidate repair."""


class CandidateFailure(Exception):
    """A failure of the evaluated source, e.g. compilation, runtime or invalid output."""
    def __init__(self, code, message):
        self.feedback = dict(code=code, message=message)
        super().__init__(message)


def deepseek(role, prompt, *, retries=2, json_output=False, decision_schema=None):
    key = os.environ["DEEPSEEK_API_KEY"]
    payload = dict(model="deepseek-flash", thinking={"type":"disabled"}, stream=False,
                   messages=[dict(role="system",content=role),dict(role="user",content=prompt)])
    if decision_schema is None:
        payload["temperature"] = 0
    endpoint = "https://api.deepseek.com/chat/completions"
    if decision_schema is not None:
        endpoint = "https://api.deepseek.com/beta/chat/completions"
        function = dict(name="choose_search_config", strict=True, parameters=decision_schema)
        payload.update(tools=[dict(type="function", function=function)],
                       tool_choice=dict(type="function", function=dict(name=function["name"])), max_tokens=256)
    elif json_output:
        payload.update(response_format={"type": "json_object"}, max_tokens=2048)
    req = Request(endpoint, data=json.dumps(payload).encode(),
                  headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"})
    for attempt in range(retries+1):
        try:
            with _API_POOL, urlopen(req, timeout=120) as response:
                body = json.load(response)
                log = os.getenv("FML_USAGE_LOG")
                if log:
                    with _USAGE_LOCK, open(log, "a", encoding="utf8") as stream:
                        print(json.dumps(dict(id=body.get("id"), controller=decision_schema is not None,
                                              usage=body.get("usage"))), file=stream)
                message = body["choices"][0]["message"]
                if decision_schema is not None:
                    calls = message.get("tool_calls") or []
                    if len(calls) != 1 or calls[0]["function"]["name"] != function["name"]:
                        raise APIError("Expected exactly one choose_search_config tool call.")
                    return calls[0]["function"]["arguments"]
                return message["content"] or ""
        except (HTTPError, URLError, TimeoutError, HTTPException) as exc:
            transient = not isinstance(exc, HTTPError) or exc.code in (408,429,500,502,503,504)
            if not transient or attempt == retries:
                raise APIError(f"Model request failed ({getattr(exc,'code',type(exc).__name__)}).") from exc
            sleep(2**attempt)


def deepseek_json(role, prompt):
    return deepseek(role, prompt, json_output=True)


def write_sources(directory, sources):
    with TemporaryDirectory(dir=directory.parent) as temporary:
        staged = Path(temporary) / "sources"
        for name, text in sources.items():
            dest = staged / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text, encoding="utf-8")
        for attempt in range(4):
            try:
                staged.rename(directory)
                break
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in (5, 32) or directory.exists() or attempt == 3:
                    raise
                sleep(0.05 * 2**attempt)


def run_candidate(*, slot, parent, group, task, metric_name, direction, proposal, sources, directory, model,
                  evaluate, max_repairs, effective, candidate_id, parent_id, review, explicit_proposal,
                  proposal_error=None):
    """evaluate(source_directory) returns a raw metric or raises CandidateFailure."""
    validate_names(sources)
    root = Path(directory)/f"slot-{slot:05d}"
    root.mkdir(parents=True,exist_ok=False)
    record = dict(slot=slot,id=candidate_id,parent=parent,parent_id=parent_id,group=group,
                  proposal=proposal,attempts=[],metric=None)
    active = dict(sources)

    def finish(status):
        record["status"] = status
        last = record["attempts"][-1] if record["attempts"] else {}
        record["candidate_status"] = ("valid" if status == "success" else "no-op"
                                      if last.get("failure", {}).get("code") == "no_effect" else "failed")
        record.setdefault("change_summary", None)
        (root/"result.json").write_text(json.dumps(record,indent=2,allow_nan=False),encoding="utf-8")
        return record, active

    if not proposal or not proposal.strip():
        record["error"] = proposal_error or "The proposal was empty."
        return finish("proposal_failed")
    feedback = None
    for index in range(max_repairs+1):
        attempt = {"attempt":index}
        record["attempts"].append(attempt)
        instruction = proposal
        if feedback is not None:
            label = "Original proposal" if explicit_proposal else "Original search instruction"
            instruction = (
                "Repair the current implementation while preserving the intended experiment. "
                "Use the previous attempt's failure feedback to guide the repair.\n\n"
                f"### {label}\n{proposal}\n\n"
            )
            if "initial_change_summary" in record:
                instruction += f"### First observed code change\n{record['initial_change_summary']}\n\n"
            instruction += f"### Previous attempt's failure feedback\n{json.dumps(feedback, ensure_ascii=False)}"
        try:
            prompt = edit_prompt(task, instruction, active, metric=metric_name, direction=direction)
            started = perf_counter()
            reply = model("You are editing existing source code.", prompt)
            attempt["edit_seconds"] = perf_counter() - started
            (root / f"edit-{index}.json").write_text(
                json.dumps(dict(prompt=prompt, response=reply), indent=2), encoding="utf-8")
            staged = apply_response(reply,active)
            unchanged = staged == active or not effective(sources, staged)
            started = perf_counter()
            audit = review(proposal if explicit_proposal else None, sources, staged)
            attempt["review_seconds"] = perf_counter() - started
            attempt["review"] = audit
            record["change_summary"] = audit.get("change_summary") or None
            active = staged
            verdict = audit["verdict"]
            if not explicit_proposal and not unchanged and verdict != "no_op" and record["change_summary"]:
                record.setdefault("initial_change_summary", record["change_summary"])
            if unchanged or verdict == "no_op":
                if staged == sources:
                    record["change_summary"] = "The candidate source is identical to its parent."
                raise CandidateFailure("no_effect", audit["feedback"] or "Make an effective source change.")
            if verdict in ("implementation_error", "proposal_mismatch"):
                raise CandidateFailure(verdict, audit["feedback"])
            if verdict != "ok":
                raise APIError("Unknown code review verdict.")
            dest = root/f"attempt-{index}"
            write_sources(dest,active)
            attempt["evaluation_started"] = True
            started = perf_counter()
            try:
                metric = evaluate(dest)
            finally:
                attempt["evaluation_seconds"] = perf_counter() - started
            if isinstance(metric,bool) or not isinstance(metric,(float,int)) or not math.isfinite(metric):
                raise CandidateFailure("non_finite_metric","Evaluation did not return a finite numeric metric.")
        except (EditError,CandidateFailure) as exc:
            feedback = exc.feedback
            attempt["failure"] = feedback
            continue
        except Exception as exc:
            attempt["error_type"] = type(exc).__name__
            finish("infrastructure_error")
            raise
        record["metric"] = metric
        return finish("success")
    return finish("candidate_failed")
