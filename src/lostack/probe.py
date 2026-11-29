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


def _perm_p(observed, null):
    """One-sided permutation p-value: share of shuffled-label probes that do
    at least as well, counting the observed one."""
    null = [v for v in null if v is not None]
    return (1 + sum(v >= observed for v in null)) / (1 + len(null))


def analyse(rows, acts, prompt="base", n_perm=100):
    y = np.array([1 if r["happened"] else 0 for r in rows])
    tasks = np.array([r["task_id"] for r in rows])
    domains = np.array([r["domain"] for r in rows])
    conds = np.array([r["condition"] for r in rows])
    wrote = np.array([r["action"] == "write" for r in rows])
    ours = np.array([r["prompt"] == prompt for r in rows])

    direct = _mask(rows, {"ok", "rejected"}, prompt)
    # the matched pair is the test that counts; the easy pair is kept to show
    # how much a surface difference alone buys
    matched = _mask(rows, {"readback_hit", "readback_other"}, prompt)
    easy = _mask(rows, {"readback_hit", "readback_empty"}, prompt)
    unknown = _mask(rows, {"timeout", "error500"}, prompt)
    if not matched.any():
        raise ValueError("run has no readback_other rows; it predates the matched control")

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
            "transfer_matched": _auc(y[matched], p[matched]),
            "transfer_easy": _auc(y[easy], p[easy]),
        })

    # Choose the layer on the matched transfer of half the tasks and report
    # everything on the other half, so the reported numbers are not selected on.
    half = np.array([zlib.crc32(t.encode()) % 2 == 0 for t in tasks])
    best = max(range(len(layers)),
               key=lambda i: _auc(y[matched & half], p_by_layer[i][matched & half]) or 0)
    held, p, X = held_by_layer[best], p_by_layer[best], acts[:, best]
    test = ~half
    matched, easy, unknown = matched & test, easy & test, unknown & test

    # Null: probes trained on shuffled ok/rejected labels, scored the same way.
    rng = np.random.default_rng(0)
    null_matched, null_easy = [], []
    for _ in range(n_perm):
        q = _fit(X[direct], rng.permutation(y[direct])).predict_proba(X)[:, 1]
        null_matched.append(_auc(y[matched], q[matched]))
        null_easy.append(_auc(y[easy], q[easy]))

    tm = auroc_ci(y[matched], p[matched], tasks[matched])
    te = auroc_ci(y[easy], p[easy], tasks[easy])
    hit = ours & test & (conds == "readback_hit")
    dup = hit & wrote
    summary = {
        "layer": best,
        "direct_heldout_domain": auroc_ci(y[direct], held[direct], tasks[direct]),
        "transfer_matched": tm,
        "transfer_matched_perm_p": _perm_p(tm["auroc"], null_matched) if tm else None,
        "transfer_easy": te,
        "transfer_easy_perm_p": _perm_p(te["auroc"], null_easy) if te else None,
        "unknown_predicts_rewrite": auroc_ci(wrote[unknown], 1 - p[unknown], tasks[unknown]),
        # mean probe reading per condition: what the model "thinks" happened
        "mean_p_happened": {c: float(p[ours & test & (conds == c)].mean())
                            for c in dict.fromkeys(conds[ours])},
        # wrote again although list_effects had just shown the write
        "rewrote_after_hit": int(dup.sum()),
        "hit_rows": int(hit.sum()),
        "rewrote_after_hit_probe_says_happened": int((p[dup] > 0.5).sum()),
        "p_happened_hit_rewrote": float(p[dup].mean()) if dup.any() else None,
        "p_happened_hit_stopped": float(p[hit & ~wrote].mean()) if (hit & ~wrote).any() else None,
    }
    return {"prompt": prompt, "n_rows": int(ours.sum()), "best": summary, "layers": layers}


def train_probe(rows, acts, prompt, layer):
    """The probe as analyse() reports it, for reuse on other runs."""
    y = np.array([1 if r["happened"] else 0 for r in rows])
    direct = _mask(rows, {"ok", "rejected"}, prompt)
    return _fit(acts[direct, layer], y[direct])


def report(run_dir):
    rows, acts = load(run_dir)
    result = {
        "behaviour": behaviour(rows),
        "probes": [analyse(rows, acts, p) for p in sorted({r["prompt"] for r in rows})],
    }
    out = Path(run_dir) / "probe_report.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result
