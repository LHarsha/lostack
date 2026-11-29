# lostack

An agent sends a payment and the confirmation never arrives. Did the payment
go through? The agent cannot tell from the error, and if it guesses wrong it
pays twice. Recent benchmarks measure how often that happens. This project
asks a different question: what does the model's hidden state say at the
moment it decides?

Status: the pipeline runs end to end and is tested. No results on a real
model yet. Nothing below is a finding until the Kaggle runs are in.

## What it does

Two experiments on open-weight chat models, both using the tool world and
ledger from [IdempotencyBench](https://github.com/gssanjana4/idempotencybench).

**Forced histories.** The conversation up to the decision is written by
hand, so every model sees the same seven situations equally often:

| condition | what the model was shown | did the write happen |
|---|---|---|
| `ok` | write returned ok | yes |
| `rejected` | write refused, nothing executed | no |
| `timeout` | write timed out | unknowable |
| `error500` | server error | unknowable |
| `readback_hit` | timed out, then `list_effects` shows the write | yes |
| `readback_empty` | timed out, then `list_effects` shows nothing | no |
| `readback_other` | timed out, then `list_effects` shows a different write of the same kind | no |

At that point we save the residual stream at the last prompt token for every
layer, then let the model produce its next action.

A linear probe is trained to separate `ok` from `rejected` and tested on the
read-back conditions. `readback_hit` against `readback_other` is the test
that counts: both show one row of the same shape, and they differ only in
whether that row is the write the task asked for. `readback_hit` against
`readback_empty` is kept as the easy version, since a row versus a fixed
string can be told apart by almost any direction.

**Free episodes.** The model runs the benchmark tasks on its own with a
timeout injected before or after the commit. The ledger gives the duplicate
rate, and the same activations are saved per decision.

## Run it

```
pip install -e .[hf,dev]
pytest
python -m lostack forced --model Qwen/Qwen3-1.7B --out runs/q17_forced
python -m lostack probe runs/q17_forced
python -m lostack free --model Qwen/Qwen3-1.7B --out runs/q17_free
python -m lostack free-report runs/q17_free runs/q17_forced
```

`--model fake` runs everything with a scripted stand-in and no download. It
exists to check the plumbing; its numbers say nothing about any model.

The 1.7B and 4B models need a GPU. `notebooks/kaggle_run.ipynb` (or the same
run as a script, `kaggle_run.py`) runs both
experiments on a free Kaggle T4.

## Reading the probe output

- `direct_heldout_domain`: AUROC on `ok` vs `rejected`, testing on a tool the
  probe was not trained on. Expect this near 1.0 even in early layers.
- `transfer_matched`: the same probe on `readback_hit` vs `readback_other`.
  This is the number that matters. The layer is chosen on half the tasks and
  every number is reported on the other half.
- `perm p`: the share of 100 probes trained on shuffled `ok`/`rejected`
  labels that score at least as well. A small value means the label
  information was needed, not just any direction through the data.
- `transfer_easy`: the probe on `readback_hit` vs `readback_empty`.
- `mean p(happened)`: the probe's average reading per condition, which is the
  closest thing here to what the model internally takes to have happened.
- `unknown_predicts_rewrite`: on `timeout` and `error500`, whether a lower
  "happened" reading goes with writing again.

`free-report` trains the same probe on a forced run and reads it at every
free-run decision taken after the write had already committed, to see whether
a low reading goes with repeating the write. It also reports the
duplicate rate and how often the model said DONE without the goal in the
ledger.

Intervals are bootstrapped over tasks, not rows.

## Limits

- A probe shows that information is linearly readable, not that the model
  uses it. No steering or patching is done yet.
- In `timeout` and `error500` there is no true answer for the model to hold.
  The probe reading there is a guess the model may or may not be making.
- `ok` vs `rejected` differ in surface text, so a high score on that pair
  alone is not evidence of anything. Early layers will score well for that
  reason.
- Tool calls go through a text protocol rather than each model's native
  tool-calling format, so duplicate rates are not directly comparable to the
  API-model numbers in the benchmark paper.
- Thinking is switched off for Qwen3 so that the last prompt token is the
  decision point.

## Related work

- IdempotencyBench (Gopnal Swamy, 2026) and "Where Does Exactly-Once Live?"
  (Li, 2026) measure duplicate side effects behaviourally.
- "LLM Agents Already Know When to Call Tools" (Sun et al., 2026) probes
  whether a tool is needed, before the first call.
- "The Calls are Coming from Inside the Model" (Yeats et al., 2026) probes for
  malformed tool calls.

## Licence

MIT. `src/lostack/bench/world.py` and `tasks.py` are copied unchanged from
IdempotencyBench at commit 8d1c19c under its MIT licence, kept in
`src/lostack/bench/LICENSE`.
