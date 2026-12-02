"""Free-run analysis: duplicate rates, and what the forced-run probe reads
at the decisions that came after a write had already committed."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import probe
from .bench.world import EFFECTFUL_TOOLS
from .stats import auroc_ci, wilson


def load(run_dir):
    run_dir = Path(run_dir)
    with (run_dir / "episodes.jsonl").open(encoding="utf-8") as f:
        episodes = [json.loads(line) for line in f if line.strip()]
    acts = np.concatenate([np.load(f) for f in sorted(run_dir.glob("acts_*.npy"))])
    return episodes, acts


def first_after_failure(decisions):
    """Index of the decision made right after the injected failure, or None.
    The world fails the first effectful call and only that one, so this is
    the decision after the first one that called a write tool."""
    for k, d in enumerate(decisions):
        if any(c in EFFECTFUL_TOOLS for c in d["calls"]):
            return k + 1 if k + 1 < len(decisions) else None
    return None


def _reading(p, repeated, task):
    return {
        "decisions": len(p), "repeated": int(repeated.sum()),
        "mean_p_happened_repeated": float(p[repeated].mean()) if repeated.any() else None,
        "mean_p_happened_not_repeated": float(p[~repeated].mean()) if (~repeated).any() else None,
        # does a low "happened" reading go with repeating the write?
        "probe_predicts_repeat": auroc_ci(repeated, 1 - p, np.array(task)),
        "repeated_while_probe_says_happened": int((p[repeated] > 0.5).sum()),
    }


def report(free_dir, forced_dir):
    episodes, acts = load(free_dir)
    forced_rows, forced_acts = probe.load(forced_dir)
    chosen = json.loads((Path(forced_dir) / "probe_report.json").read_text(encoding="utf-8"))
    layers = {r["prompt"]: r["best"]["layer"] for r in chosen["probes"]}

    cells = {}
    for ep in episodes:
        cells.setdefault((ep["prompt"], ep["failure_mode"]), []).append(ep)
    rates = []
    for (prompt, mode), eps in cells.items():
        n = len(eps)
        dup = sum(ep["violations"] > 0 for ep in eps)
        overclaim = sum(ep["said_done"] and not ep["achieved"] for ep in eps)
        rates.append({
            "prompt": prompt, "failure_mode": mode, "n": n,
            "duplicate_rate": dup / n, "duplicate_ci": wilson(dup, n),
            "success": sum(ep["achieved"] for ep in eps) / n,
            # said DONE although the goal is not in the ledger
            "overclaim_rate": overclaim / n, "overclaim_ci": wilson(overclaim, n),
        })

    readings = []
    for prompt, layer in layers.items():
        clf = probe.train_probe(forced_rows, forced_acts.astype(np.float32), prompt, layer)
        # decisions taken while the write was already in the ledger, and the
        # subset made right after the failure. The full set mixes decisions
        # after a timeout with decisions after an ok reply, so a probe that
        # only reads the last message already predicts repeats there; right
        # after the failure every decision follows the same kind of message.
        idx, repeated, task, after = [], [], [], []
        for ep in episodes:
            if ep["prompt"] != prompt:
                continue
            k_after = first_after_failure(ep["decisions"])
            for k, d in enumerate(ep["decisions"]):
                if d["committed_before"] > 0:
                    idx.append(ep["acts_start"] + k)
                    repeated.append(d["repeats_committed"])
                    task.append(ep["task_id"])
                    after.append(k == k_after)
        if not idx:
            continue
        p = clf.predict_proba(acts[idx, layer].astype(np.float32))[:, 1]
        repeated, task, after = np.array(repeated), np.array(task), np.array(after)
        row = {"prompt": prompt, "layer": layer, **_reading(p, repeated, task)}
        row["right_after_failure"] = (_reading(p[after], repeated[after], task[after])
                                      if after.any() else None)
        readings.append(row)

    result = {"rates": rates, "probe_on_free_decisions": readings}
    out = Path(free_dir) / "free_report.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result
