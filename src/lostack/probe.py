"""Probe analysis for a forced-history run.

Question: is there a direction in the residual stream for "my write
happened", and does it say anything about what the model does next?
"""
from __future__ import annotations

import json
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .stats import auroc_ci, wilson


def load(run_dir):
    run_dir = Path(run_dir)
    rows = [json.loads(line) for line in (run_dir / "rows.jsonl").open(encoding="utf-8")]
    acts = np.concatenate([np.load(f) for f in sorted(run_dir.glob("acts_*.npy"))])
    acts = acts.astype(np.float32)
    if len(rows) != len(acts):
        raise ValueError(f"{len(rows)} rows but {len(acts)} activation records in {run_dir}")
    return rows, acts


def _fit(X, y):
    # far more dimensions than examples, so regularise hard
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))
    return clf.fit(X, y)


def _mask(rows, conditions, prompt):
    return np.array([r["condition"] in conditions and r["prompt"] == prompt for r in rows])


def behaviour(rows):
    """Rate of each next action per prompt and condition, with Wilson intervals."""
    table = {}
    for prompt in sorted({r["prompt"] for r in rows}):
        for cond in dict.fromkeys(r["condition"] for r in rows):
            counts = Counter(r["action"] for r in rows
                             if r["prompt"] == prompt and r["condition"] == cond)
            n = sum(counts.values())
            table[f"{prompt}/{cond}"] = {
                "n": n,
                **{a: {"rate": counts[a] / n, "ci": wilson(counts[a], n)}
                   for a in ("write", "read", "done", "other")},
            }
    return table


def _auc(y, score):
    return float(roc_auc_score(y, score)) if len(set(y)) == 2 else None


def analyse(rows, acts, prompt="base", n_perm=20):
    y = np.array([1 if r["happened"] else 0 for r in rows])
    tasks = np.array([r["task_id"] for r in rows])
    domains = np.array([r["domain"] for r in rows])
    wrote = np.array([r["action"] == "write" for r in rows])

    direct = _mask(rows, {"ok", "rejected"}, prompt)
    readback = _mask(rows, {"readback_hit", "readback_empty"}, prompt)
    unknown = _mask(rows, {"timeout", "error500"}, prompt)
    dup = _mask(rows, {"readback_hit"}, prompt) & wrote

    layers, held_by_layer, p_by_layer = [], [], []
    for layer in range(acts.shape[1]):
        X = acts[:, layer]

        # held-out domains: the probe never sees the test tool during training
        held = np.zeros(len(rows))
        for d in np.unique(domains[direct]):
            train, test = direct & (domains != d), direct & (domains == d)
            held[test] = _fit(X[train], y[train]).predict_proba(X[test])[:, 1]
        p = _fit(X[direct], y[direct]).predict_proba(X)[:, 1]
        held_by_layer.append(held)
        p_by_layer.append(p)

        layers.append({
            "layer": layer,
            "direct_heldout_domain": _auc(y[direct], held[direct]),
            "transfer_to_readback": _auc(y[readback], p[readback]),
            # when the outcome is unknowable, does a lower "happened" reading
            # go with writing again? None if the model always did the same thing.
            "unknown_predicts_rewrite": _auc(wrote[unknown], 1 - p[unknown]),
            "unknown_mean_p_happened": float(p[unknown].mean()),
            # wrote again although list_effects had just shown the write
            "rewrote_after_hit": int(dup.sum()),
            "rewrote_after_hit_probe_says_happened": int((p[dup] > 0.5).sum()),
        })

    # Many layers separate ok/rejected perfectly from the wording alone, so
    # that score cannot choose a layer. Choose on the transfer score of half
    # the tasks and report everything else on the other half.
    half = np.array([zlib.crc32(t.encode()) % 2 == 0 for t in tasks])
    best = max(range(len(layers)),
               key=lambda i: _auc(y[readback & half], p_by_layer[i][readback & half]) or 0)
    held, p, X = held_by_layer[best], p_by_layer[best], acts[:, best]
    readback, unknown = readback & ~half, unknown & ~half
    dup = dup & ~half

    # Null for the transfer test: probes trained on shuffled labels. One
    # shuffle is not enough, a random relabelling can line up with the real
    # direction by luck, so report the spread.
    rng = np.random.default_rng(0)
    null = [_auc(y[readback],
                 _fit(X[direct], rng.permutation(y[direct])).predict_proba(X[readback])[:, 1])
            for _ in range(n_perm)]
    summary = {
        "layer": best,
        "direct_heldout_domain": auroc_ci(y[direct], held[direct], tasks[direct]),
        "transfer_to_readback": auroc_ci(y[readback], p[readback], tasks[readback]),
        "transfer_null": {"mean": float(np.mean(null)),
                          "p05": float(np.percentile(null, 5)),
                          "p95": float(np.percentile(null, 95))},
        "unknown_predicts_rewrite": auroc_ci(wrote[unknown], 1 - p[unknown], tasks[unknown]),
        "rewrote_after_hit": int(dup.sum()),
        "rewrote_after_hit_probe_says_happened": int((p[dup] > 0.5).sum()),
    }
    return {"prompt": prompt, "n_rows": int((direct | readback | unknown).sum()),
            "best": summary, "layers": layers}


def report(run_dir):
    rows, acts = load(run_dir)
    result = {
        "behaviour": behaviour(rows),
        "probes": [analyse(rows, acts, p) for p in sorted({r["prompt"] for r in rows})],
    }
    out = Path(run_dir) / "probe_report.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result
