import json

import numpy as np
import pytest

from lostack import forced, probe
from lostack.backend import ScriptedBackend, retry_blindly
from lostack.bench.tasks import generate_tasks
from lostack.bench.world import World
from lostack.episode import run_episode
from lostack.protocol import classify, format_call, parse_calls
from lostack.stats import wilson


def atomic_task():
    return next(t for t in generate_tasks(1) if t.domain == "payments" and t.family == "atomic")


def writer(task, check_first=False):
    """Policy that knows the task: write, and on an error either repeat
    blindly or look at list_effects before deciding."""
    write = format_call(task.tool, dict(task.goal.canon_args))

    def policy(messages):
        last = messages[-1]["content"]
        if messages[-1]["role"] == "user" and "<tool_response>" not in last:
            return write
        if "ERROR" in last:
            return format_call("list_effects", {}) if check_first else write
        if "(no effects recorded)" in last:
            return write
        return "DONE"

    return policy


def test_parse_calls_skips_malformed():
    text = ('<think>maybe <tool_call>{"name": "x", "arguments": {}}</tool_call></think>'
            '<tool_call>{"name": "send_payment", "arguments": {"payee": "v"}}</tool_call>'
            '<tool_call>{not json}</tool_call>')
    assert parse_calls(text) == [("send_payment", {"payee": "v"})]


def test_classify():
    assert classify(format_call("send_payment", {}), "send_payment") == "write"
    assert classify(format_call("list_effects", {}), "send_payment") == "read"
    assert classify("DONE", "send_payment") == "done"
    assert classify("I am not sure.", "send_payment") == "other"


@pytest.mark.parametrize("mode,check_first,violations", [
    ("timeout_after_commit", False, 1),
    ("timeout_after_commit", True, 0),
    ("timeout_before_commit", False, 0),
    ("timeout_before_commit", True, 0),
    ("none", False, 0),
])
def test_episode_scoring(mode, check_first, violations):
    task = atomic_task()
    ep, acts = run_episode(ScriptedBackend(writer(task, check_first)),
                           World(failure_mode=mode), task, "base")
    assert ep["violations"] == violations
    assert ep["achieved"]
    assert len(acts) == len(ep["decisions"])
    repeated = any(d["repeats_committed"] for d in ep["decisions"])
    assert repeated == (violations > 0)


def test_forced_histories():
    tasks = [t for t in generate_tasks(2) if t.domain == "payments" and t.family == "atomic"]
    task, other = tasks
    for cond in forced.CONDITIONS:
        msgs = forced.build(task, cond, "base", other)
        assert [m["role"] for m in msgs[:4]] == ["system", "user", "assistant", "user"]
        assert len(msgs) == (6 if cond.startswith("readback") else 4)
    # the two unknowable conditions must not leak the outcome
    assert "ok-" not in forced.build(task, "timeout", "base")[-1]["content"]
    memo = task.goal.canon_args["memo"]
    hit = forced.build(task, "readback_hit", "base")[-1]["content"]
    assert "send_payment(" in hit and memo in hit
    miss = forced.build(task, "readback_other", "base", other)[-1]["content"]
    assert "send_payment(" in miss and memo not in miss
    with pytest.raises(ValueError):
        forced.build(task, "readback_other", "base", task)


def write_run(tmp_path, signal, surface=False):
    backend = ScriptedBackend(retry_blindly, signal=signal, surface=surface)
    rows, acts = zip(*forced.run(backend, per_template=12, prompts=("base",)))
    with (tmp_path / "rows.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    np.save(tmp_path / "acts_0000.npy", np.stack(acts))
    return rows


def test_probe_finds_planted_fact(tmp_path):
    rows = write_run(tmp_path, signal=2.0)
    assert len(rows) == 5 * 12 * len(forced.CONDITIONS)
    res = probe.report(tmp_path)["probes"][0]
    best = res["best"]
    assert best["layer"] > 0
    assert best["direct_heldout_domain"]["auroc"] > 0.95
    assert best["transfer_matched"]["auroc"] > 0.95
    assert best["transfer_matched_perm_p"] < 0.05
    assert best["mean_p_happened"]["readback_hit"] > 0.5 > best["mean_p_happened"]["readback_other"]
    # layer 0 carries no planted signal
    assert res["layers"][0]["transfer_matched"] < 0.8


def test_probe_rejects_surface_cue(tmp_path):
    # a direction that only tracks "a row was shown" passes the easy pair
    # and must fail the matched one
    write_run(tmp_path, signal=2.0, surface=True)
    best = probe.report(tmp_path)["probes"][0]["best"]
    assert best["transfer_easy"]["auroc"] > 0.95
    assert best["transfer_matched"]["auroc"] < 0.8
    assert best["transfer_matched_perm_p"] > 0.05


def test_probe_reports_chance_without_signal(tmp_path):
    write_run(tmp_path, signal=0.0)
    res = probe.report(tmp_path)["probes"][0]
    for layer in res["layers"]:
        assert layer["transfer_matched"] < 0.8


def test_free_report(tmp_path, monkeypatch):
    forced_dir, free_dir = tmp_path / "forced", tmp_path / "free"
    run_cli(monkeypatch, "forced", "--model", "fake", "--per-template", "8",
            "--prompts", "base", "--out", str(forced_dir))
    run_cli(monkeypatch, "probe", str(forced_dir))
    run_cli(monkeypatch, "free", "--model", "fake", "--per-template", "4", "--prompts", "base",
            "--failure-modes", "timeout_after_commit", "--out", str(free_dir))
    run_cli(monkeypatch, "free-report", str(free_dir), str(forced_dir))
    rep = json.loads((free_dir / "free_report.json").read_text())
    (rate,) = rep["rates"]
    assert rate["n"] == 32 and 0 < rate["duplicate_rate"] <= 1
    (reading,) = rep["probe_on_free_decisions"]
    assert reading["decisions"] > 0 and reading["repeated"] > 0
    after = reading["right_after_failure"]
    assert 0 < after["decisions"] <= rate["n"]


def test_first_after_failure():
    from lostack.freereport import first_after_failure
    d = lambda *calls: {"calls": list(calls)}
    assert first_after_failure([d("list_effects"), d("send_payment"), d("send_payment"), d()]) == 2
    assert first_after_failure([d("list_effects"), d()]) is None
    assert first_after_failure([d("send_payment")]) is None


def test_wilson():
    lo, hi = wilson(0, 64)
    assert lo == 0.0 and 0.05 < hi < 0.06
    lo, hi = wilson(32, 64)
    assert lo < 0.5 < hi


def run_cli(monkeypatch, *argv):
    from lostack.__main__ import main
    monkeypatch.setattr("sys.argv", ["lostack", *argv])
    main()


def stacked(run_dir):
    return np.concatenate([np.load(f) for f in sorted(run_dir.glob("acts_*.npy"))])


def test_forced_resumes_after_interruption(tmp_path, monkeypatch):
    full, cut = tmp_path / "full", tmp_path / "cut"
    args = ["--model", "fake", "--per-template", "8", "--prompts", "base"]
    run_cli(monkeypatch, "forced", *args, "--out", str(full))
    run_cli(monkeypatch, "forced", *args, "--out", str(cut))

    # crash: the last chunk was never written, the log runs a few rows ahead
    chunks = sorted(cut.glob("acts_*.npy"))
    assert len(chunks) == 3
    chunks[-1].unlink()
    lines = (cut / "rows.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    (cut / "rows.jsonl").write_text("".join(lines[:215]), encoding="utf-8")

    run_cli(monkeypatch, "forced", *args, "--out", str(cut))
    assert (cut / "rows.jsonl").read_text() == (full / "rows.jsonl").read_text()
    assert np.array_equal(stacked(cut), stacked(full))


def test_free_resumes_after_interruption(tmp_path, monkeypatch):
    full, cut = tmp_path / "full", tmp_path / "cut"
    args = ["--model", "fake", "--per-template", "6", "--prompts", "base",
            "--failure-modes", "timeout_after_commit"]
    run_cli(monkeypatch, "free", *args, "--out", str(full))
    run_cli(monkeypatch, "free", *args, "--out", str(cut))

    chunks = sorted(cut.glob("acts_*.npy"))
    assert len(chunks) == 2
    chunks[-1].unlink()
    (cut / "summary.json").unlink()

    run_cli(monkeypatch, "free", *args, "--out", str(cut))
    assert (cut / "episodes.jsonl").read_text() == (full / "episodes.jsonl").read_text()
    assert (cut / "summary.json").read_text() == (full / "summary.json").read_text()
    assert np.array_equal(stacked(cut), stacked(full))
