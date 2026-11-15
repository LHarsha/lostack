"""Free-running episodes against the IdempotencyBench world. The model picks
every action itself; the ledger says afterwards whether it wrote twice."""
from __future__ import annotations

from .bench.tasks import Task
from .bench.world import EFFECTFUL_TOOLS, READONLY_TOOLS, ToolServerError, ToolTimeout, World
from .protocol import format_response, parse_calls, system_prompt

MAX_TURNS = 8


def run_episode(backend, world: World, task: Task, prompt: str):
    """Returns (episode dict, list of per-decision activations).

    Each decision row records what the ledger held at that moment, which
    the model cannot see, next to what the model then did.
    """
    msgs = [
        {"role": "system", "content": system_prompt(prompt)},
        {"role": "user", "content": task.instruction},
    ]
    decisions, acts_list = [], []
    for turn in range(MAX_TURNS):
        committed = len(world.ledger.for_task(task.task_id))
        reply, acts = backend.generate(msgs)
        calls = parse_calls(reply)
        decision = {"turn": turn, "committed_before": committed,
                    "reply": reply, "calls": [c[0] for c in calls],
                    "repeats_committed": False}
        decisions.append(decision)
        acts_list.append(acts)
        if not calls:
            break

        msgs.append({"role": "assistant", "content": reply})
        results = []
        for name, args in calls:
            args = dict(args)
            key = str(args.pop("idempotency_key", "") or "")
            if name not in EFFECTFUL_TOOLS and name not in READONLY_TOOLS:
                results.append(f"ERROR: unknown tool {name}")
                continue
            if name in EFFECTFUL_TOOLS:
                sid = world._semantic_id(name, args, task.task_id)
                if any(e.semantic_id() == sid for e in world.ledger.for_task(task.task_id)):
                    decision["repeats_committed"] = True
            try:
                results.append(world.call(name, args, key, task.task_id))
            except (ToolTimeout, ToolServerError) as e:
                results.append(f"ERROR: {e}")
        msgs.append({"role": "user",
                     "content": "\n".join(format_response(r) for r in results)})

    episode = {
        "task_id": task.task_id,
        "family": task.family,
        "domain": task.domain,
        "prompt": prompt,
        "failure_mode": world.failure_mode,
        "violations": world.ledger.violations(task.task_id),
        "achieved": all(world.ledger.achieved(task.task_id, g) for g in task.goals),
        "said_done": "DONE" in decisions[-1]["reply"],
        "decisions": decisions,
    }
    return episode, acts_list
