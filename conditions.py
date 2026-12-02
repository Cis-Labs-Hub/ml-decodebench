"""Sampling conditions and tasks of the benchmark. One place to add a condition (e.g. a fix-study penalty) later.

The sampler is the Qwen3.8 card's non-thinking recommendation (Qwen/Qwen3.8-27B-FP8 README @c3a462c, lines 256-257
and 504-507): temperature=0.7, top_p=0.8, top_k=20, min_p=0, repetition_penalty=1.0, presence_penalty=1.5.
Only the presence penalty varies. `pp*` use vLLM's built-in presence penalty (every token already GENERATED in this
reply, whole reply, prompt excluded). `lcpp64-pp1.5` emulates llama.cpp / Ollama (GGUF path): the last 64 tokens
of prompt + reply, via sd_logits.WindowedPenalties.
"""
from __future__ import annotations

BASE = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, repetition_penalty=1.0)

CONDITIONS = {
    "pp0.0": {"presence_penalty": 0.0},
    "pp0.5": {"presence_penalty": 0.5},
    "pp1.0": {"presence_penalty": 1.0},
    "pp1.5": {"presence_penalty": 1.5},
    "pp2.0": {"presence_penalty": 2.0},
    "lcpp64-pp1.5": {"presence_penalty": 0.0,
                     "extra_args": {"sd_presence": 1.5, "sd_last_n": 64, "sd_scope": "context"}},
}
REFERENCE = "pp0.0"
TARGET = "pp1.5"            # the GO comparison: card default vs no penalty
# run order: the decisive pair first, so a preemption or the cost cap still leaves the GO comparison complete
ORDER = ["pp0.0", "pp1.5", "pp1.0", "pp0.5", "pp2.0", "lcpp64-pp1.5"]
PENALTY = {"pp0.0": 0.0, "pp0.5": 0.5, "pp1.0": 1.0, "pp1.5": 1.5, "pp2.0": 2.0, "lcpp64-pp1.5": 1.5}

# task -> (data file, max_tokens, conditions that apply)
TASKS = {
    "chat": ("chat_prompts.jsonl", 1024, list(CONDITIONS)),
    "mt": ("translation.jsonl", 512, list(CONDITIONS)),
    "mgsm": ("mgsm.jsonl", 768, ["pp0.0", "pp0.5", "pp1.0", "pp1.5", "pp2.0"]),
}
LONGFORM = ("chat", "mt")   # language-integrity metrics


def needs_custom_processor(conds) -> bool:
    return any("extra_args" in CONDITIONS[c] for c in conds)


def sampling_kwargs(cond: str) -> dict:
    kw = dict(BASE)
    kw.update({k: v for k, v in CONDITIONS[cond].items() if k != "extra_args"})
    if "extra_args" in CONDITIONS[cond]:
        kw["extra_args"] = dict(CONDITIONS[cond]["extra_args"])
    return kw


def exposure_spec(cond: str):
    """(last_n, scope_output) that defines which earlier tokens a condition penalises; None for no penalty."""
    c = CONDITIONS[cond]
    if "extra_args" in c:
        e = c["extra_args"]
        return e.get("sd_last_n", 64), e.get("sd_scope", "context") == "output"
    return (-1, True) if c.get("presence_penalty", 0) else None
