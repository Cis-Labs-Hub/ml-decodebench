"""Custom penalty processors for vLLM 0.34 (Model Runner V2 logits-processor interface), configured per request
through SamplingParams.extra_args. Loaded by run_gen.py as LLM(logits_processors=["sd_logits:WindowedPenalties"]);
this directory must be on PYTHONPATH of the engine-core process (run_probe.sh exports it).

WindowedPenalties reproduces llama.cpp's penalties sampler (src/llama-sampler.cpp, llama_sampler_penalties_apply,
llama.cpp v1.1.0 @1715275), which Ollama's GGUF path also uses:
    for every token id with count c >= 1 in the window:
        logit = logit * r if logit <= 0 else logit / r          (repeat penalty r, applied once)
        logit -= c * frequency + presence                        (presence applied once)
    window = the last `last_n` tokens of the CONTEXT: llama-server feeds the prompt tokens to the sampler
    (tools/server/server-context.cpp init_sampler), so early in a reply the window is mostly prompt.
extra_args (all optional; the processor is inactive unless sd_presence, sd_frequency or sd_repeat is set):
    sd_presence  float  (0.0)     sd_frequency float (0.0)     sd_repeat float (1.0)
    sd_last_n    int    (64; -1 = whole window scope)
    sd_scope     "context" (prompt + output, llama.cpp/Ollama) | "output" (generated tokens only, as vLLM)
Built-in vLLM penalties run first (sampler.py pipeline: logit bias, penalties, bad words, custom processors), so a
condition that uses this processor sets presence_penalty=0 in SamplingParams.

Fix-study hook (not built): a variant that exempts sub-word continuation tokens or penalises word / n-gram presence
is a new class here (or a new sd_* key with a vocabulary mask built in __init__ from the tokenizer, as the upstream
DRY example resolves its sequence breakers) plus one entry in conditions.py.

Same assumptions as vLLM's own DRY example (examples/features/logits_processor/dry.py @v0.34.0): no speculative
decoding (refused), ctx.seq_lens_upper_bound_np is exact without it, and req_states.all_token_ids.gpu holds every
committed token up to that length when apply() runs (post_update writes sampled tokens on device in stream order).
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.sample.logits_processor import LogitsContext, LogitsProcessor, LogitsProcRequestState

if TYPE_CHECKING:
    from vllm.config import VllmConfig

KEYS = {"sd_presence": 0.0, "sd_frequency": 0.0, "sd_repeat": 1.0, "sd_last_n": 64, "sd_scope": "context"}


def _args(sp: SamplingParams) -> dict:
    extra = sp.extra_args or {}
    return {k: (d if extra.get(k) is None else extra[k]) for k, d in KEYS.items()}


def window_bounds(cur_len, prompt_len, last_n, scope_output):
    """[lo, cur_len) of the penalty window per row (numpy, vectorised). Shared with metrics.py's exposure count."""
    cur_len = np.asarray(cur_len, np.int64)
    start = np.where(np.asarray(scope_output, bool), np.asarray(prompt_len, np.int64), 0)
    last_n = np.asarray(last_n, np.int64)
    lo = np.where(last_n < 0, start, np.maximum(start, cur_len - last_n))
    return np.minimum(lo, cur_len)


class WindowedPenalties(LogitsProcessor):
    def __init__(self, vllm_config: "VllmConfig", req_states: LogitsProcRequestState):
        if vllm_config.speculative_config is not None:
            raise ValueError("WindowedPenalties does not support speculative decoding")
        self.req_states = req_states
        self.device = req_states.device
        n = req_states.max_num_reqs
        self.on = np.zeros(n, bool)
        self.presence = np.zeros(n, np.float32)
        self.frequency = np.zeros(n, np.float32)
        self.repeat = np.ones(n, np.float32)
        self.last_n = np.full(n, 64, np.int64)
        self.scope_output = np.zeros(n, bool)

    @classmethod
    def validate_params(cls, sp: SamplingParams) -> None:
        extra = sp.extra_args or {}
        unknown = sorted(k for k in extra if k.startswith("sd_") and k not in KEYS)
        if unknown:
            raise ValueError(f"unknown sd_* extra_args {unknown}; supported: {sorted(KEYS)}")
        a = _args(sp)
        for k in ("sd_presence", "sd_frequency", "sd_repeat"):
            v = a[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f"{k} must be a finite number, got {v!r}")
        if a["sd_repeat"] <= 0:
            raise ValueError("sd_repeat must be > 0")
        if isinstance(a["sd_last_n"], bool) or not isinstance(a["sd_last_n"], int) or a["sd_last_n"] < -1:
            raise ValueError("sd_last_n must be an int >= -1")
        if a["sd_scope"] not in ("context", "output"):
            raise ValueError("sd_scope must be 'context' or 'output'")

    def add_request(self, req_idx: int, sp: SamplingParams) -> bool:
        a = _args(sp)
        on = (a["sd_presence"] != 0 or a["sd_frequency"] != 0 or a["sd_repeat"] != 1.0) and a["sd_last_n"] != 0
        self.on[req_idx] = on
        self.presence[req_idx] = a["sd_presence"]
        self.frequency[req_idx] = a["sd_frequency"]
        self.repeat[req_idx] = a["sd_repeat"]
        self.last_n[req_idx] = a["sd_last_n"]
        self.scope_output[req_idx] = a["sd_scope"] == "output"
        return False  # only shifts / scales logits, never leaves -inf

    def apply(self, logits, ctx: LogitsContext):
        import torch
        from vllm.utils.torch_utils import async_tensor_h2d

        reqs_all = ctx.idx_mapping_np
        rows = np.flatnonzero(self.on[reqs_all])
        if rows.size == 0:
            return logits
        if logits.shape[0] != reqs_all.shape[0]:
            raise RuntimeError("WindowedPenalties received draft-expanded logits")
        reqs = reqs_all[rows]
        cur = ctx.seq_lens_upper_bound_np[rows].astype(np.int64)
        lo = window_bounds(cur, self.req_states.prompt_len.np[reqs], self.last_n[reqs], self.scope_output[reqs])
        wlen = cur - lo
        keep = wlen > 0
        if not keep.any():
            return logits
        rows, reqs, cur, wlen = rows[keep], reqs[keep], cur[keep], wlen[keep]
        n = int(wlen.max())
        dev = self.device
        rows_t = async_tensor_h2d(rows.astype(np.int64), dev)
        reqs_t = async_tensor_h2d(reqs.astype(np.int64), dev)
        cur_t = async_tensor_h2d(cur, dev)
        wlen_t = async_tensor_h2d(wlen, dev)
        j = torch.arange(n, device=dev)
        idx = (cur_t[:, None] - n + j[None, :]).clamp(min=0)  # right-aligned window
        win = self.req_states.all_token_ids.gpu[reqs_t[:, None], idx].long()
        valid = (j[None, :] >= (n - wlen_t)[:, None]).to(torch.float32)
        vocab = logits.shape[1]
        win = win.clamp(max=vocab - 1)
        counts = torch.zeros(len(rows), vocab, dtype=torch.float32, device=dev)
        counts.scatter_add_(1, win, valid)
        present = counts > 0
        sub = logits[rows_t]
        rep = async_tensor_h2d(self.repeat[reqs], dev)[:, None]
        scale = torch.where(present, rep, torch.ones_like(rep))
        sub = torch.where(sub <= 0, sub * scale, sub / scale)
        sub = sub - async_tensor_h2d(self.frequency[reqs], dev)[:, None] * counts
        sub = sub - async_tensor_h2d(self.presence[reqs], dev)[:, None] * present.to(torch.float32)
        logits[rows_t] = sub
        return logits


def reference_penalties(logits_row, context_ids, prompt_len, presence=0.0, frequency=0.0, repeat=1.0, last_n=64,
                        scope="context"):
    """Plain-numpy reference of the same rule for one row (used by test_cpu.py against the torch path)."""
    out = np.array(logits_row, np.float32, copy=True)
    cur = len(context_ids)
    lo = int(window_bounds([cur], [prompt_len], [last_n], [scope == "output"])[0])
    counts = {}
    for t in context_ids[lo:cur]:
        counts[t] = counts.get(t, 0) + 1
    for t, c in counts.items():
        out[t] = out[t] * repeat if out[t] <= 0 else out[t] / repeat
        out[t] -= c * frequency + presence
    return out
