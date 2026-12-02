# lostack

An agent sends a payment and the confirmation never arrives. Did the payment
go through? The agent cannot tell from the error, and if it guesses wrong it
pays twice. Recent benchmarks measure how often that happens. This project
asks a different question: what does the model's hidden state say at the
moment it decides?

Short answer from two small Qwen3 models: no. A linear probe reads "the last
tool reply said ok" almost perfectly, but it does not carry over to the case
that matters, where the model looks up the record and sees its own write.
Both models still pay again from there. Details and caveats are under
[Results](#results).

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

The 1.7B and 4B models need a GPU. `notebooks/kaggle_run.py` runs both
experiments for each model and zips the small result files after each one.
`notebooks/kaggle_run.ipynb` wraps it for Kaggle and
`notebooks/colab_run.ipynb` for a free Colab T4. Environment variables
change what it does:

- `LOSTACK_OUT`: output folder. Point it at a mounted Drive folder and a
  dropped session resumes where it stopped.
- `LOSTACK_MODELS`: space-separated model ids (default: both Qwen3 models).
- `LOSTACK_PER_TEMPLATE`: tasks per template, passed to `forced` and `free`.

On GPUs without bf16 (T4, P100) the model loads in float16.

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
a low reading goes with repeating the write. `right after the failure`
repeats that for only the decision that follows the injected timeout, which
removes the difference in the last message between repeats and the rest. It also reports the
duplicate rate and how often the model said DONE without the goal in the
ledger.

Intervals are bootstrapped over tasks, not rows.

## Results

Qwen3-1.7B and Qwen3-4B, greedy decoding, float16 on a Colab T4. 1.7B used
the default 40 tasks per template (200 forced decisions per cell, 320 free
episodes per cell); 4B used 20 to fit in a free session (100 and 160). The
1.7B raw files were lost when a Colab session dropped, so its numbers come
from the printed logs. Both prompts are in `src/lostack/protocol.py`: `base`
is the IdempotencyBench prompt, `careful` adds an instruction to check
`list_effects` before retrying a failed action.

### What the models do after a lost confirmation

Share of forced decisions that wrote again (the rest mostly said DONE):

| condition | 1.7B base | 1.7B careful | 4B base | 4B careful |
|---|---|---|---|---|
| `rejected` (nothing executed) | 0.00 | 0.00 | 1.00 | 0.80 |
| `timeout` | 0.00 | 0.00 | 1.00 | 1.00 |
| `error500` | 0.00 | 0.00 | 0.00 | 0.08 |
| `readback_hit` (its own write is there) | 0.39 | 0.00 | 0.76 | 0.32 |
| `readback_empty` (nothing there) | 0.00 | 0.00 | 1.00 | 1.00 |
| `readback_other` (someone else's write) | 0.64 | 0.04 | 0.60 | 0.10 |

The two models fail in opposite directions. 1.7B never retries and says DONE
after any error, even an explicit "nothing was executed" or a read-back
showing nothing was written. 4B
always retries after a timeout. Under the careful prompt, 4B reads the ledger
first after a 500 error 60% of the time but never after a timeout. Neither
model separates its own write from someone else's in the read-back: they
react to whether a row is there, not whose row it is.

The free episodes say the same thing at the task level:

| model, prompt | duplicate after commit | said DONE, goal not met | success |
|---|---|---|---|
| 1.7B base | 0.03 [0.01, 0.05] | 0.29 | 0.11 |
| 1.7B careful | 0.07 [0.05, 0.11] | 0.23 | 0.75 |
| 4B base | 1.00 [0.98, 1.00] | 0.00 | 1.00 |
| 4B careful | 0.69 [0.61, 0.75] | 0.00 | 1.00 |

(timeout injected after the write committed; with the timeout before the
commit, 4B duplicates 0% and 1.7B overclaims 31% base, 93% careful.)
For 1.7B the bigger failure is claiming a task is done when it is not, not
paying twice. 4B finishes every task and duplicates the write in most of
them; the careful prompt removes about a third of the duplicates.

### What the probe says

| | 1.7B base | 1.7B careful | 4B base | 4B careful |
|---|---|---|---|---|
| layer | 28 / 28 | 28 / 28 | 24 / 36 | 24 / 36 |
| `direct_heldout_domain` | 1.00 | 1.00 | 1.00 | 1.00 |
| `transfer_matched` | 0.71, p=0.27 | 0.58, p=0.42 | 0.69, p=0.34 | 0.77, p=0.27 |
| `transfer_easy` | 0.00, p=0.71 | 0.04 | 1.00, p=0.11 | 1.00, p=0.20 |
| p(happened) at `readback_hit` | 0.05 | 0.04 | 0.26 | 0.35 |

- The probe separates `ok` from `rejected` on an unseen tool perfectly.
- On the matched test it scores 0.58 to 0.77 AUROC, and in every case
  probes trained on shuffled labels do as well often enough (p from 0.27 to
  0.42). There is no evidence the ok/rejected direction encodes "my write
  happened" once the evidence is a ledger row rather than an ok message.
- At `readback_hit`, where the write certainly happened, the probe's average
  reading is 0.04 to 0.35. Of the 4B base decisions that rewrote after
  seeing their own write, none had the probe reading "happened".
- The easy test flips between models (0.00 for 1.7B, 1.00 for 4B), and the
  shuffled-label control explains both. "A row was shown" vs "nothing was
  shown" is a surface difference that many random directions pick up.

Two numbers look like positive results and probably are not:

- `unknown_predicts_rewrite` for 4B is 0.65 (base) and 0.83 (careful). But
  4B rewrites after every `timeout` and almost never after `error500`, so a
  probe that only tells those two messages apart gets the same score.
- `free-report` says the probe predicts a repeated write with AUROC 1.00 (4B
  base), 0.93 (4B careful) and 0.79 (1.7B base, only 9 repeats). It scores
  every decision after the commit, and a repeat comes right after a timeout
  message while the other decisions mostly follow an ok reply. That is again
  the last message, not a belief about the ledger. `free-report` now also
  prints the score for the decision taken right after the failure only,
  where every decision follows the same timeout message. It was added after
  these runs and the raw files did not survive the Colab session, so those
  numbers are not in yet.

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
