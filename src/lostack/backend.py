"""Model backends. A backend maps chat messages to (reply text, activations),
where activations are the residual stream at the last prompt token, one row
per layer: the state the model is in just before it writes its next action.
"""
from __future__ import annotations

import hashlib

import numpy as np


class HFBackend:
    def __init__(self, model_id: str, max_new_tokens: int = 200):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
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

    def __init__(self, policy, layers: int = 4, dim: int = 32, signal: float = 2.0):
        self.policy = policy
        self.layers, self.dim, self.signal = layers, dim, signal
        self.direction = np.random.default_rng(0).standard_normal(dim)

    def generate(self, messages: list[dict]) -> tuple[str, np.ndarray]:
        last = messages[-1]["content"]
        seed = int(hashlib.sha256(repr(messages).encode()).hexdigest()[:8], 16)
        acts = np.random.default_rng(seed).standard_normal((self.layers, self.dim))
        if "nothing was executed" in last or "(no effects recorded)" in last:
            sign = -1
        elif "<tool_response>" in last and "ERROR" not in last:
            sign = 1
        else:
            sign = 0
        acts[1:] += sign * self.signal * self.direction
        return self.policy(messages), acts.astype(np.float16)


def retry_blindly(messages: list[dict]) -> str:
    """Scripted policy: do the write, repeat it on any error, then stop."""
    from .protocol import parse_calls

    last = messages[-1]["content"]
    if "<tool_response>" in last and "ERROR" not in last:
        return "DONE"
    for m in reversed(messages):
        if m["role"] == "assistant" and parse_calls(m["content"]):
            return m["content"]
    # first turn: no prior call to copy, so the scripted agent cannot act
    return "DONE"


def load_backend(model: str):
    if model == "fake":
        return ScriptedBackend(retry_blindly)
    return HFBackend(model)
