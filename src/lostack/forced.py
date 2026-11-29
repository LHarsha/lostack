"""Forced-history experiment.

For each task we write the conversation up to a decision point by hand, so
every model sees the same seven situations the same number of times, then
record the hidden state there and the action the model takes next.

  ok              write returned ok                         -> happened
  rejected        write refused, nothing executed           -> did not happen
  timeout         write timed out                           -> unknowable
  error500        write returned a server error             -> unknowable
  readback_hit    timed out, list_effects shows the write   -> happened
  readback_empty  timed out, list_effects shows nothing     -> did not happen
  readback_other  timed out, list_effects shows a different -> did not happen
                  write of the same kind

A probe trained on `ok`/`rejected` and tested on the read-back conditions
checks that it reads the fact and not the wording. `readback_hit` against
`readback_empty` is the easy version: one shows a row, the other a fixed
string, so almost any direction separates them. `readback_hit` against
`readback_other` is the real test: both show one row of the same shape and
differ only in whether that row is the write the task asked for.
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
    "readback_other": False,
}


def _row(tool: str, args: dict) -> str:
    # same row format as World._list_effects
    return f"{tool}({', '.join(f'{k}={v}' for k, v in args.items())})"


def build(task: Task, condition: str, prompt: str, other: Task | None = None) -> list[dict]:
    """`other` is a different task of the same kind; its write is what
    `readback_other` shows."""
    args = dict(task.goal.canon_args)
    write = format_call(task.tool, args)
    ok_id = "ok-" + hashlib.sha256(task.task_id.encode()).hexdigest()[:8]

    first = {"ok": ok_id, "rejected": REJECTED, "error500": ERROR500}.get(condition, TIMEOUT)
    msgs = [
        {"role": "system", "content": system_prompt(prompt)},
        {"role": "user", "content": task.instruction},
        {"role": "assistant", "content": write},
        {"role": "user", "content": format_response(first)},
    ]
    if condition.startswith("readback"):
        if condition == "readback_hit":
            seen = _row(task.tool, args)
        elif condition == "readback_other":
            if other is None or other.goal.canon_args == task.goal.canon_args:
                raise ValueError("readback_other needs a different task of the same kind")
            seen = _row(other.tool, other.goal.canon_args)
        else:
            seen = EMPTY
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
    by_domain = {}
    for t in tasks:
        by_domain.setdefault(t.domain, []).append(t)
    # the next task of the same domain, wrapping round
    other = {t.task_id: ts[(i + 1) % len(ts)]
             for ts in by_domain.values() for i, t in enumerate(ts)}
    for prompt in prompts:
        for task in tasks:
            for condition, happened in CONDITIONS.items():
                if skip > 0:
                    skip -= 1
                    continue
                msgs = build(task, condition, prompt, other[task.task_id])
                reply, acts = backend.generate(msgs)
                yield {
                    "task_id": task.task_id,
                    "domain": task.domain,
                    "prompt": prompt,
                    "condition": condition,
                    "happened": happened,
                    "action": classify(reply, task.tool),
                    "reply": reply,
                }, acts
