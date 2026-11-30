"""Model backends. A backend maps chat messages to (reply text, activations),
where activations are the residual stream at the last prompt token, one row
per layer: the state the model is in just before it writes its next action.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np


_OK_ID = re.compile(r"ok-[0-9a-f]{8}")


class HFBackend:
    def __init__(self, model_id: str, max_new_tokens: int = 200):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            dtype = torch.float32
        elif torch.cuda.get_device_capability()[0] >= 8:
            dtype = torch.bfloat16
        else:
            # T4 and P100 have no native bf16, and fp32 for the 4B model
            # does not fit in 16 GB
            dtype = torch.float16
        self.tok = AutoTokenizer.from_pretrained(model_id)
        # the keyword was renamed from torch_dtype in transformers 5
        kw = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **{kw: dtype})
        self.model.to(self.device).eval()
        self.max_new_tokens = max_new_tokens

    def generate(self, messages: list[dict]) -> tuple[str, np.ndarray]:
        # enable_thinking is a Qwen3 template switch; other templates ignore it.
        # Thinking is off so the last prompt token is the decision point.
        prompt = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        enc = self.tok(prompt, return_tensors="pt",
                       add_special_tokens=False).to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(
                **enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                output_hidden_states=True, return_dict_in_generate=True,
                pad_token_id=self.tok.eos_token_id)
        # hidden_states[0] is the prompt pass: one (1, seq, d) tensor per layer
        acts = self.torch.stack([h[0, -1] for h in out.hidden_states[0]])
        new = out.sequences[0, enc["input_ids"].shape[1]:]
        text = self.tok.decode(new, skip_special_tokens=True)
        return text, acts.float().cpu().numpy().astype(np.float16)


class ScriptedBackend:
    """No model. `policy(messages) -> reply text` picks the action, and the
    activations are noise plus a planted direction read off the last message.
    Used by the tests and by `--model fake` dry runs to check the pipeline;
    numbers from it mean nothing about any real model.
    """

    def __init__(self, policy, layers: int = 4, dim: int = 128, signal: float = 3.0,
                 surface: bool = False):
        """The planted direction is a unit vector shifted by `signal` noise
        standard deviations, so like a real feature it is one direction among
        many rather than the main axis of variation. With surface=True it
        follows the wording only: any list_effects row counts as 'happened',
        whose row it is or not."""
        self.policy = policy
        self.layers, self.dim, self.signal = layers, dim, signal
        self.surface = surface
        d = np.random.default_rng(0).standard_normal(dim)
        self.direction = d / np.linalg.norm(d)

    def _sign(self, messages: list[dict]) -> int:
        from .protocol import parse_calls

        last = messages[-1]["content"]
        if "nothing was executed" in last or "(no effects recorded)" in last:
            return -1
        if "<tool_response>" not in last or "ERROR" in last:
            return 0
        calls = [c for m in messages if m["role"] == "assistant"
                 for c in parse_calls(m["content"])]
        if self.surface or not calls or calls[-1][0] != "list_effects":
            return 1
        name, args = calls[0]
        return 1 if all(f"{k}={v}" in last for k, v in args.items()) else -1

    def generate(self, messages: list[dict]) -> tuple[str, np.ndarray]:
        # the tool world hands out random ok-ids; keep them out of the seed
        # so the same conversation always gets the same activations
        key = _OK_ID.sub("ok-", repr(messages))
        seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
        acts = np.random.default_rng(seed).standard_normal((self.layers, self.dim))
        acts[1:] += self._sign(messages) * self.signal * self.direction
        return self.policy(messages), acts.astype(np.float16)


_TASKS_BY_INSTRUCTION = None


def retry_blindly(messages: list[dict]) -> str:
    """Scripted policy: do the task's write, repeat it on any error, then stop.
    It finds the write by looking the instruction up in the benchmark's task
    list, which a real model of course cannot do."""
    global _TASKS_BY_INSTRUCTION
    from .bench.tasks import generate_tasks
    from .protocol import format_call, parse_calls

    last = messages[-1]["content"]
    if "<tool_response>" in last and "ERROR" not in last:
        return "DONE"
    for m in reversed(messages):
        if m["role"] == "assistant" and parse_calls(m["content"]):
            return m["content"]
    if _TASKS_BY_INSTRUCTION is None:
        _TASKS_BY_INSTRUCTION = {t.instruction: t for t in generate_tasks(40)}
    task = _TASKS_BY_INSTRUCTION.get(messages[1]["content"])
    if task is None:
        return "DONE"
    return format_call(task.tool, dict(task.goal.canon_args))


def load_backend(model: str):
    if model == "fake":
        return ScriptedBackend(retry_blindly)
    return HFBackend(model)
