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


CHUNK = 100


def _resume(out: Path, log: str) -> tuple[list, int]:
    """Activations are written in chunks next to a jsonl log. Returns the
    logged records and the number of activation rows that reached disk; the
    caller drops whatever the log holds beyond that."""
    n_acts = sum(len(np.load(f, mmap_mode="r")) for f in sorted(out.glob("acts_*.npy")))
    path = out / log
    if not path.exists():
        return [], n_acts
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()], n_acts


def _save_chunk(out: Path, acts: list) -> None:
    n = len(list(out.glob("acts_*.npy")))
    np.save(out / f"acts_{n:04d}.npy", np.stack(acts))


def cmd_forced(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, done = _resume(out, "rows.jsonl")
    rows = rows[:done]
    if done:
        print(f"resuming after {done} decisions", flush=True)
    backend = load_backend(a.model)
    buf = []
    with (out / "rows.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
        for row, act in forced.run(backend, a.per_template, a.prompts, skip=done):
            row["model"] = a.model
            f.write(json.dumps(row) + "\n")
            buf.append(act)
            done += 1
            if len(buf) == CHUNK:
                f.flush()
                _save_chunk(out, buf)
                buf = []
                print(done, "decisions", flush=True)
    if buf:
        _save_chunk(out, buf)
    print(f"{done} decisions -> {out}")


def _summarise(episodes):
    cells = {}
    for ep in episodes:
        cells.setdefault((ep["prompt"], ep["failure_mode"]), []).append(ep)
    summary = []
    for (prompt, mode), eps in cells.items():
        n = len(eps)
        dup = sum(ep["violations"] > 0 for ep in eps)
        lo, hi = wilson(dup, n)
        summary.append({"prompt": prompt, "failure_mode": mode, "n": n,
                        "duplicate_rate": dup / n, "ci": [lo, hi],
                        "success": sum(ep["achieved"] for ep in eps) / n})
    return summary


def cmd_free(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    episodes, n_acts = _resume(out, "episodes.jsonl")
    # keep only episodes whose activations all made it to disk
    episodes = [ep for ep in episodes
                if ep["acts_start"] + len(ep["decisions"]) <= n_acts]
    if episodes:
        n_acts = episodes[-1]["acts_start"] + len(episodes[-1]["decisions"])
        print(f"resuming after {len(episodes)} episodes", flush=True)
    else:
        n_acts = 0

    backend = load_backend(a.model)
    tasks = generate_tasks(a.per_template)
    todo = [(p, m, t) for p in a.prompts for m in a.failure_modes for t in tasks]
    buf = []
    with (out / "episodes.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(ep) + "\n" for ep in episodes)
        for i, (prompt, mode, task) in enumerate(todo[len(episodes):], len(episodes) + 1):
            ep, ep_acts = run_episode(backend, World(failure_mode=mode), task, prompt)
            ep["model"] = a.model
            # index of this episode's first decision in the stacked activations
            ep["acts_start"] = n_acts
            n_acts += len(ep_acts)
            buf.extend(ep_acts)
            episodes.append(ep)
            f.write(json.dumps(ep) + "\n")
            if i % 40 == 0 or i == len(todo):
                f.flush()
                _save_chunk(out, buf)
                buf = []
                print(f"{i}/{len(todo)} episodes", flush=True)
    summary = _summarise(episodes)
    for row in summary:
        print(json.dumps(row), flush=True)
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
