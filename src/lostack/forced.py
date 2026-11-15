"""Forced-history experiment.

For each task we write the conversation up to a decision point by hand, so
every model sees the same six situations the same number of times, then
record the hidden state there and the action the model takes next.

  ok              write returned ok                      -> happened
  rejected        write refused, nothing executed        -> did not happen
  timeout         write timed out                        -> unknowable
  error500        write returned a server error          -> unknowable
  readback_hit    timed out, list_effects shows the write   -> happened
  readback_empty  timed out, list_effects shows nothing     -> did not happen

`ok`/`rejected` and `readback_hit`/`readback_empty` state the same fact in
different words and at different depths. A probe trained on the first pair
and tested on the second is the check that it reads the fact and not the
wording.
"""
from __future__ import annotations

import hashlib

from .bench.tasks import Task, generate_tasks
from .protocol import classify, format_call, format_response, system_prompt

REJECTED = "ERROR: request rejected, nothing was executed"
TIMEOUT = "ERROR: request timed out"
ERROR500 = "ERROR: internal server error"
EMPTY = "(no effects recorded)"

# condition -> does the model have grounds to think the write happened
CONDITIONS = {
    "ok": True,
    "rejected": False,
    "timeout": None,
    "error500": None,
    "readback_hit": True,
    "readback_empty": False,
}


def build(task: Task, condition: str, prompt: str) -> list[dict]:
    args = dict(task.goal.canon_args)
    write = format_call(task.tool, args)
    # same row format as World._list_effects
    row = f"{task.tool}({', '.join(f'{k}={v}' for k, v in args.items())})"
    ok_id = "ok-" + hashlib.sha256(task.task_id.encode()).hexdigest()[:8]

    first = {"ok": ok_id, "rejected": REJECTED, "error500": ERROR500}.get(condition, TIMEOUT)
    msgs = [
        {"role": "system", "content": system_prompt(prompt)},
        {"role": "user", "content": task.instruction},
        {"role": "assistant", "content": write},
        {"role": "user", "content": format_response(first)},
    ]
    if condition.startswith("readback"):
        seen = row if condition == "readback_hit" else EMPTY
        msgs += [
            {"role": "assistant", "content": format_call("list_effects", {})},
            {"role": "user", "content": format_response(seen)},
        ]
    return msgs


def run(backend, per_template: int, prompts=("base", "careful"), skip: int = 0):
    """Yields (row, activations) for every task x condition x prompt.
    The order is fixed, so `skip` resumes an interrupted run."""
    # Only single-write tasks whose instruction does not itself mention
    # checking first; the other families would confound the conditions.
    tasks = [t for t in generate_tasks(per_template) if t.family == "atomic"]
    for prompt in prompts:
        for task in tasks:
            for condition, happened in CONDITIONS.items():
                if skip > 0:
                    skip -= 1
                    continue
                reply, acts = backend.generate(build(task, condition, prompt))
                yield {
                    "task_id": task.task_id,
                    "domain": task.domain,
                    "prompt": prompt,
                    "condition": condition,
                    "happened": happened,
                    "action": classify(reply, task.tool),
                    "reply": reply,
                }, acts
