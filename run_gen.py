"""Generate (and re-score) every (task, condition) of ML-DecodeBench with vLLM's offline LLM API.

  python run_gen.py --model Qwen/Qwen3.8-27B-FP8 --revision c3a462cc3d38cf351f3b26cbd763469eeb74ef81 \
      --data data --work work --out results [--tasks chat,mt,mgsm] [--conds pp0.0,pp1.5,...] [--langs en,zh --limit 4]

Stages, each one file and skipped when present (reruns resume after a preemption):
  prepare  work/inputs_<task>.jsonl     chat template (thinking off) token ids per input, once
  gen      results/gen/<task>__<cond>.parquet
           2 samples per input with the card's non-thinking sampler; only the presence penalty differs between
           conditions. The sampling seed depends on (input, sample index) only, so conditions share their random
           numbers (common random numbers: a penalised and an unpenalised sample are identical up to the first token
           the penalty changes). Columns: id item lang task kind cond k seed prompt_len out_ids text n_tok finish
           gen_lp. gen_lp = log-prob of each sampled token under the RAW model distribution (vLLM's default
           logprobs_mode=raw_logprobs: before penalty, temperature and top-k/p), a free cross-check of `score`.
  score    results/score/<task>__<cond>.parquet
           teacher-forced re-scoring of prompt + reply with prompt_logprobs (no penalty, no sampling transform):
           lp[t] = log p_model(reply token t | prompt, reply[:t]) and top1[t] = was it the model's argmax.
Order: for each condition in conditions.ORDER, generate every task, then score them, so the decisive pair
(pp0.0, pp1.5) completes first. After every gen stage an ETA for the remaining gen stages is printed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
QB = HERE / "quantbench"  # modules shared with ML-QuantBench (copied unchanged from ml-quantbench)
sys.path.insert(0, str(HERE))
sys.path.append(str(QB))  # after HERE: quantbench also has an analyze.py
import conditions as C  # noqa: E402

TAG = "[sd]"


def load(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_parquet(rows, path: Path):
    import pandas as pd
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    pd.DataFrame(rows).to_parquet(tmp, index=False)
    os.replace(tmp, path)


def seed_of(item_id: str, k: int) -> int:
    return int(hashlib.sha1(f"{item_id}:{k}".encode()).hexdigest()[:8], 16) % (2**31)


# ----------------------------------------------------------------------------- prepare
def select(rows, langs, limit):
    out, seen = [], {}
    for r in rows:
        if langs and r["lang"] not in langs:
            continue
        seen[r["lang"]] = seen.get(r["lang"], 0) + 1
        if not limit or seen[r["lang"]] <= limit:
            out.append(r)
    return out


def prepare(a, tasks):
    from prepare import MGSM_SUFFIX, chat_ids  # quantbench: chat template with enable_thinking=False
    key = {"model": a.model, "revision": a.revision, "langs": a.langs, "limit": a.limit}
    pj = a.work / "prepare.json"
    if pj.exists():
        old = json.loads(pj.read_text())
        if {k: old.get(k) for k in key} != key:
            sys.exit(f"{TAG} {pj} was built with {old}, not {key}: use another --work")
    todo = [t for t in tasks if not (a.work / f"inputs_{t}.jsonl").exists()]
    if not todo:
        return
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    a.work.mkdir(parents=True, exist_ok=True)
    stats = json.loads(pj.read_text()).get("rows", {}) if pj.exists() else {}
    for t in todo:
        fname, max_tok, _ = C.TASKS[t]
        rows = select(load(a.data / fname), a.langs, a.limit)
        n_drop = 0
        with open(a.work / f"inputs_{t}.tmp", "w", encoding="utf-8") as f:
            for r in rows:
                text = r["question"] + MGSM_SUFFIX if t == "mgsm" else r["prompt"]
                ids = chat_ids(tok, text, thinking=False)
                if len(ids) + max_tok > a.max_model_len:
                    n_drop += 1
                    continue
                f.write(json.dumps({"id": r["id"], "item": r.get("item") or r["id"],
                                    "lang": r["lang"], "task": t, "kind": r.get("kind") or r.get("domain") or t,
                                    "ids": ids, "reference": r.get("reference"), "gold": r.get("answer_number")},
                                   ensure_ascii=False) + "\n")
        os.replace(a.work / f"inputs_{t}.tmp", a.work / f"inputs_{t}.jsonl")
        stats[t] = {"rows": len(rows) - n_drop, "dropped_too_long": n_drop}
        print(f"{TAG} prepare {t}: {stats[t]}", flush=True)
    pj.write_text(json.dumps({**key, "rows": stats, "template_tail": tok.decode(ids[-12:])}, indent=1))


# ----------------------------------------------------------------------------- engine
def make_llm(a, conds):
    from vllm import LLM
    kw = dict(model=a.model, revision=a.revision, tokenizer=a.model, tokenizer_revision=a.revision,
              trust_remote_code=False, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem,
              max_num_seqs=a.max_num_seqs, max_num_batched_tokens=a.max_batched_tokens, seed=0, max_logprobs=20,
              # quantbench settings that work for Qwen3.8 on vLLM 0.34: text only; prefix caching off (on the hybrid
              # Gated-DeltaNet model it switches the recurrent-state cache mode)
              limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0}, enable_prefix_caching=False)
    if C.needs_custom_processor(conds):
        kw["logits_processors"] = ["sd_logits:WindowedPenalties"]  # needs HERE on PYTHONPATH (engine core process)
    if a.extra:
        kw.update(json.loads(a.extra))
    return LLM(**kw)


def tp(ids):
    from vllm.inputs import TokensPrompt
    return TokensPrompt(prompt_token_ids=ids)


def run_gen(llm, a, task, cond, out: Path):
    from vllm import SamplingParams
    items = load(a.work / f"inputs_{task}.jsonl")
    max_tok = C.TASKS[task][1]
    kw = C.sampling_kwargs(cond)
    reqs, sps, meta = [], [], []
    for r in items:
        for k in range(a.seeds):
            s = seed_of(r["id"], k)
            reqs.append(tp(r["ids"]))
            sps.append(SamplingParams(**kw, max_tokens=max_tok, seed=s, logprobs=0))
            meta.append((r, k, s))
    t0 = time.time()
    outs = llm.generate(reqs, sps, use_tqdm=True)
    secs = time.time() - t0
    rows, ntok = [], 0
    for (r, k, s), o in zip(meta, outs):
        c = o.outputs[0]
        ids = list(map(int, c.token_ids))
        lps = []
        for t, d in zip(ids, c.logprobs or []):
            lps.append(float(d[t].logprob) if d is not None and t in d else float("nan"))
        ntok += len(ids)
        rows.append({"id": r["id"], "item": r["item"], "lang": r["lang"], "task": task, "kind": r["kind"],
                     "cond": cond, "k": k, "seed": s, "prompt_len": len(r["ids"]), "out_ids": ids, "text": c.text,
                     "n_tok": len(ids), "finish": str(c.finish_reason), "gen_lp": lps})
    write_parquet(rows, out)
    return {"requests": len(rows), "gen_tokens": ntok, "seconds": round(secs, 1),
            "tok_per_s": round(ntok / max(secs, 1e-9), 1), "s_per_req": secs / max(len(rows), 1)}


def run_score(llm, a, task, cond, out: Path):
    import pandas as pd
    from vllm import SamplingParams
    g = pd.read_parquet(a.out / "gen" / f"{task}__{cond}.parquet")
    prompts = {r["id"]: r["ids"] for r in load(a.work / f"inputs_{task}.jsonl")}
    seqs = []
    for r in g.itertuples():
        out_ids = list(r.out_ids)
        if not out_ids:
            continue
        seqs.append((r.id, r.k, len(prompts[r.id]), prompts[r.id] + out_ids))
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1, detokenize=False)
    t0 = time.time()
    outs = llm.generate([tp(s[3]) for s in seqs], sp, use_tqdm=True)
    secs = time.time() - t0
    rows = []
    for (i, k, pl_len, ids), o in zip(seqs, outs):
        pl = o.prompt_logprobs
        lps, top1 = [], []
        for t in range(pl_len, len(ids)):
            d = pl[t] or {}
            tok = ids[t]
            lps.append(float(d[tok].logprob) if tok in d else float("nan"))
            top1.append(bool(tok in d and d[tok].rank == 1))
        rows.append({"id": i, "k": int(k), "lp": lps, "top1": top1})
    write_parquet(rows, out)
    return {"sequences": len(rows), "tokens": sum(len(s[3]) for s in seqs), "seconds": round(secs, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B-FP8")
    ap.add_argument("--revision", default="c3a462cc3d38cf351f3b26cbd763469eeb74ef81")
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--work", type=Path, default=HERE / "work")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--tasks", default="chat,mt,mgsm")
    ap.add_argument("--conds", default=",".join(C.ORDER))
    ap.add_argument("--stages", default="gen,score")
    ap.add_argument("--langs", default="", help="comma list; empty = all 30")
    ap.add_argument("--limit", type=int, default=0, help="inputs per language and task (smoke)")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--max-batched-tokens", type=int, default=8192)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--extra", default=None, help="JSON dict of extra vllm.LLM kwargs")
    a = ap.parse_args()
    a.langs = [l for l in a.langs.split(",") if l]
    tasks = [t for t in a.tasks.split(",") if t]
    conds = [c for c in C.ORDER if c in a.conds.split(",")]
    stages = a.stages.split(",")
    unknown = set(a.conds.split(",")) - set(C.CONDITIONS)
    if unknown:
        sys.exit(f"{TAG} unknown conditions {unknown}")
    prepare(a, tasks)
    if stages == ["prepare"]:
        return
    plan = [(c, t) for c in conds for t in tasks if c in C.TASKS[t][2]]
    gen_p = lambda c, t: a.out / "gen" / f"{t}__{c}.parquet"
    sc_p = lambda c, t: a.out / "score" / f"{t}__{c}.parquet"
    todo = [(c, t) for c, t in plan if ("gen" in stages and not gen_p(c, t).exists())
            or ("score" in stages and not sc_p(c, t).exists())]
    if not todo:
        print(f"{TAG} nothing to do", flush=True)
        return
    t0 = time.time()
    llm = make_llm(a, conds)
    mp = a.out / "meta.json"
    meta = json.loads(mp.read_text()) if mp.exists() else {"timing": {}}
    meta["timing"]["load_s"] = round(time.time() - t0, 1)
    n_inputs = {t: sum(1 for _ in open(a.work / f"inputs_{t}.jsonl")) for t in tasks}
    s_per_req = {}

    def save_meta():
        import torch
        import vllm
        meta.update({"model": a.model, "revision": a.revision, "runtime": f"vllm {vllm.__version__}",
                     "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "seeds": a.seeds,
                     "conditions": {c: C.sampling_kwargs(c) for c in conds},
                     "args": {k: str(v) for k, v in vars(a).items()}})
        mp.write_text(json.dumps(meta, indent=1))

    for c in conds:
        for t in tasks:
            if c not in C.TASKS[t][2] or "gen" not in stages or gen_p(c, t).exists():
                continue
            print(f"=== [{time.strftime('%F %T')}] gen {t} {c}", flush=True)
            r = run_gen(llm, a, t, c, gen_p(c, t))
            s_per_req.setdefault(t, r.pop("s_per_req"))
            meta["timing"][f"gen:{t}:{c}"] = r
            print(f"{TAG} gen {t} {c}: {r}", flush=True)
            rest = [(c2, t2) for c2, t2 in plan if not gen_p(c2, t2).exists()]
            eta = sum(n_inputs[t2] * a.seeds * s_per_req[t2] for _, t2 in rest if t2 in s_per_req)
            unk = sorted({t2 for _, t2 in rest if t2 not in s_per_req})
            print(f"{TAG} ETA remaining gen stages ~{eta / 60:.0f} min{' + unmeasured ' + str(unk) if unk else ''}",
                  flush=True)
            save_meta()
        for t in tasks:
            if c not in C.TASKS[t][2] or "score" not in stages or sc_p(c, t).exists() or not gen_p(c, t).exists():
                continue
            print(f"=== [{time.strftime('%F %T')}] score {t} {c}", flush=True)
            r = run_score(llm, a, t, c, sc_p(c, t))
            meta["timing"][f"score:{t}:{c}"] = r
            print(f"{TAG} score {t} {c}: {r}", flush=True)
            save_meta()
    save_meta()


if __name__ == "__main__":
    main()
