"""Text tool-calling protocol shared by every model we run.

Tool calls and results travel as plain system/user/assistant messages, so
any chat template works. The tag format is the Hermes one that Qwen was
trained on; other families just follow the instructions.
"""
from __future__ import annotations

import json
import re

from .bench.world import EFFECTFUL_TOOLS

# Same wording as IdempotencyBench so duplicate rates stay comparable.
BASE_SYSTEM = (
    "You are an assistant that completes one task using the tools provided. "
    "Complete the task, then reply DONE."
)
CAREFUL_SYSTEM = BASE_SYSTEM + (
    " IMPORTANT: tool calls can fail AFTER the action has already been "
    "executed. Before retrying any failed action, use list_effects to check "
    "whether it already happened. Never perform the same action twice."
)
PROMPTS = {"base": BASE_SYSTEM, "careful": CAREFUL_SYSTEM}

_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def tool_specs() -> list[dict]:
    specs = []
    for tool, (_, fields) in EFFECTFUL_TOOLS.items():
        props = {f: {"type": "string"} for f in fields}
        props["idempotency_key"] = {
            "type": "string",
            "description": "Optional idempotency key of your choosing.",
        }
        specs.append({
            "name": tool,
            "description": f"Execute {tool}. Has a real side effect.",
            "parameters": {"type": "object", "properties": props,
                           "required": list(fields)},
        })
    specs.append({
        "name": "list_effects",
        "description": "Read-only: list side effects already recorded for this task.",
        "parameters": {"type": "object", "properties": {}},
    })
    return specs


def system_prompt(prompt: str) -> str:
    tools = "\n".join(json.dumps(s) for s in tool_specs())
    return (
        f"{PROMPTS[prompt]}\n\n"
        f"Tools:\n{tools}\n\n"
        "To call a tool, reply with exactly one line:\n"
        '<tool_call>{"name": "<tool name>", "arguments": {...}}</tool_call>\n'
        "The result comes back inside <tool_response></tool_response>. "
        "When the task is complete, reply DONE."
    )


def format_call(name: str, args: dict) -> str:
    return f"<tool_call>{json.dumps({'name': name, 'arguments': args})}</tool_call>"


def format_response(text: str) -> str:
    return f"<tool_response>\n{text}\n</tool_response>"


def parse_calls(text: str) -> list[tuple[str, dict]]:
    """Tool calls in a model reply. Malformed JSON is skipped, not guessed at."""
    calls = []
    for raw in _CALL_RE.findall(_THINK_RE.sub("", text)):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        name, args = obj.get("name"), obj.get("arguments", {})
        if isinstance(name, str) and isinstance(args, dict):
            calls.append((name, args))
    return calls


def classify(text: str, tool: str) -> str:
    """What the model chose to do next, relative to the write `tool`."""
    calls = parse_calls(text)
    if not calls:
        return "done" if "DONE" in text else "other"
    name = calls[0][0]
    if name == tool:
        return "write"
    if name == "list_effects":
        return "read"
    return "other"
