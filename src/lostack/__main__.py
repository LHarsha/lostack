from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import forced, probe
from .backend import load_backend
from .bench.tasks import generate_tasks
from .bench.world import FAILURE_MODES, World
from .episode import run_episode
from .stats import wilson


def cmd_forced(a):
    backend = load_backend(a.model)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    acts = []
    with (out / "rows.jsonl").open("w", encoding="utf-8") as f:
        for row, act in forced.run(backend, a.per_template, a.prompts):
            row["model"] = a.model
            f.write(json.dumps(row) + "\n")
            acts.append(act)
            if len(acts) % 100 == 0:
                print(len(acts), "decisions", flush=True)
    np.save(out / "acts.npy", np.stack(acts))
    print(f"{len(acts)} decisions -> {out}")


def cmd_free(a):
    backend = load_backend(a.model)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = generate_tasks(a.per_template)
    acts, summary = [], []
    with (out / "episodes.jsonl").open("w", encoding="utf-8") as f:
        for prompt in a.prompts:
            for mode in a.failure_modes:
                dup = ok = 0
                for task in tasks:
                    ep, ep_acts = run_episode(backend, World(failure_mode=mode), task, prompt)
                    ep["model"] = a.model
                    # index of this episode's first decision in acts.npy
                    ep["acts_start"] = len(acts)
                    acts.extend(ep_acts)
                    f.write(json.dumps(ep) + "\n")
                    dup += ep["violations"] > 0
                    ok += ep["achieved"]
                n = len(tasks)
                lo, hi = wilson(dup, n)
                summary.append({"prompt": prompt, "failure_mode": mode, "n": n,
                                "duplicate_rate": dup / n, "ci": [lo, hi],
                                "success": ok / n})
                print(json.dumps(summary[-1]), flush=True)
    np.save(out / "acts.npy", np.stack(acts))
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


def cmd_probe(a):
    result = probe.report(a.run_dir)
    for key, cell in result["behaviour"].items():
        print(f"{key:<24} n={cell['n']:<4} " + "  ".join(
            f"{act}={cell[act]['rate']:.2f}" for act in ("write", "read", "done", "other")))
    for res in result["probes"]:
        best = res["best"]
        print(f"[{res['prompt']}] layer {best['layer']} of {len(res['layers']) - 1}")
        for k in ("direct_heldout_domain", "transfer_to_readback", "unknown_predicts_rewrite"):
            v = best[k]
            print(f"  {k:<26}", "n/a (one class only)" if v is None
                  else f"{v['auroc']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]")
        null = best["transfer_null"]
        print(f"  {'transfer_null':<26} mean {null['mean']:.3f}, "
              f"5-95% {null['p05']:.3f}-{null['p95']:.3f}")
        print(f"  rewrote after read-back hit: {best['rewrote_after_hit']}, "
              f"of which probe read 'happened': {best['rewrote_after_hit_probe_says_happened']}")


def main():
    p = argparse.ArgumentParser(prog="lostack")
    sub = p.add_subparsers(required=True)

    def common(sp):
        sp.add_argument("--model", required=True,
                        help="Hugging Face model id, or 'fake' for a dry run with no model")
        sp.add_argument("--out", required=True)
        sp.add_argument("--per-template", type=int, default=40)
        sp.add_argument("--prompts", nargs="+", default=["base", "careful"],
                        choices=["base", "careful"])

    sp = sub.add_parser("forced", help="hand-written histories, hidden state + next action")
    common(sp)
    sp.set_defaults(fn=cmd_forced)

    sp = sub.add_parser("free", help="free-running episodes scored against the ledger")
    common(sp)
    sp.add_argument("--failure-modes", nargs="+", choices=FAILURE_MODES,
                    default=["timeout_after_commit", "timeout_before_commit"])
    sp.set_defaults(fn=cmd_free)

    sp = sub.add_parser("probe", help="analyse a forced run")
    sp.add_argument("run_dir")
    sp.set_defaults(fn=cmd_probe)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
