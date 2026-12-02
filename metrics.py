"""Per-response metrics for ML-DecodeBench (CPU; runs on the GPU machine after generation, or anywhere with the
results tarball + work/inputs_*.jsonl).

  python metrics.py --results results --work work        # writes results/metrics/<task>__<cond>.parquet

Per response:
  n_tok, n_chars, finish_len (stopped by max_tokens)
  gen_lp_mean    mean raw-model log-prob of the sampled tokens, reported by the sampler (vLLM raw_logprobs)
  lp_mean, top1  teacher-forced re-scoring without penalty (results/score): mean log-prob per reply token and the
                 share of reply tokens that were the model's argmax  ->  metric (c), off-distribution pressure
  exp_vllm       share of reply tokens already present EARLIER IN THE REPLY when generated (vLLM's presence rule)
  exp_lcpp64     share present in the previous 64 tokens of prompt + reply (llama.cpp / Ollama rule)  -> metric (d)
  chrf           sentence chrF++ (sacrebleu CHRF(word_order=2)) against the human reference        (task mt)
  correct        MGSM answer (quantbench's parse_answer) equals the gold number; the parsed answer itself is not
                 stored, so the published metrics do not reveal MGSM's answer key                  (task mgsm)
  language integrity (tasks chat, mt): code blocks and inline code removed, whitespace collapsed; GlotLID on up to
  three windows of the remaining prose (start / middle / end: <= 400 characters from each third; replies under 180
  characters get one window, under 60 none). ok_<pos> = window labelled as the prompt language (quantbench lid.py
  rule: accepted ISO 639-3 codes or, for distinctive scripts, any label in that script); None when undetermined
  (und/zxx or top probability < 0.5). lid_fail = any determinable window not in the language.
  foreign = share of letters (Unicode L*/M*) outside the language's expected script(s); han = share that are Han
  ideographs (Qwen's typical drift target) for languages other than Chinese and Japanese.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
QB = HERE / "quantbench"  # modules shared with ML-QuantBench (copied unchanged from ml-quantbench)
sys.path.insert(0, str(HERE))
sys.path.append(str(QB))  # after HERE: quantbench also has an analyze.py
from langs import INFO  # noqa: E402
from lid import CODE, determinable, in_language  # noqa: E402  (quantbench: GlotLID rules)
from qb_vllm import parse_answer  # noqa: E402

W, MINW = 400, 60

# ----------------------------------------------------------------------------- scripts
_RANGES = [
    ("Latn", [(0x41, 0x5A), (0x61, 0x7A), (0xAA, 0xAA), (0xBA, 0xBA), (0xC0, 0x24F), (0x1E00, 0x1EFF), (0x2C60, 0x2C7F),
              (0xA720, 0xA7FF), (0xFF21, 0xFF3A), (0xFF41, 0xFF5A)]),
    ("Grek", [(0x370, 0x3FF), (0x1F00, 0x1FFF)]),
    ("Cyrl", [(0x400, 0x52F), (0x1C80, 0x1C8F), (0x2DE0, 0x2DFF), (0xA640, 0xA69F)]),
    ("Hebr", [(0x590, 0x5FF), (0xFB1D, 0xFB4F)]),
    ("Arab", [(0x600, 0x6FF), (0x750, 0x77F), (0x870, 0x8FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)]),
    ("Deva", [(0x900, 0x97F), (0xA8E0, 0xA8FF)]),
    ("Beng", [(0x980, 0x9FF)]),
    ("Taml", [(0xB80, 0xBFF)]),
    ("Telu", [(0xC00, 0xC7F)]),
    ("Thai", [(0xE00, 0xE7F)]),
    ("Hang", [(0x1100, 0x11FF), (0x3130, 0x318F), (0xA960, 0xA97F), (0xAC00, 0xD7AF), (0xD7B0, 0xD7FF)]),
    ("Hira", [(0x3040, 0x309F)]),
    ("Kana", [(0x30A0, 0x30FF), (0x31F0, 0x31FF), (0xFF66, 0xFF9F)]),
    ("Hani", [(0x2E80, 0x2FDF), (0x3005, 0x3007), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF),
              (0x20000, 0x323AF)]),
]
_BOUNDS = sorted((lo, hi, s) for s, rs in _RANGES for lo, hi in rs)
_STARTS = [b[0] for b in _BOUNDS]
EXPECTED = {"Latn": {"Latn"}, "Hans": {"Hani"}, "Jpan": {"Hani", "Hira", "Kana"}, "Hang": {"Hang"}}


def script_of(ch: str) -> str:
    import bisect
    cp = ord(ch)
    i = bisect.bisect_right(_STARTS, cp) - 1
    if i >= 0 and _BOUNDS[i][0] <= cp <= _BOUNDS[i][1]:
        return _BOUNDS[i][2]
    return "Other"


def expected_scripts(lang: str) -> set:
    s = INFO[lang]["script"]
    return EXPECTED.get(s, {s})


def strip_code(text: str) -> str:
    return re.sub(r"\s+", " ", CODE.sub(" ", text or "")).strip()


def script_shares(text: str, lang: str):
    """(foreign, han): shares of letters outside the expected scripts / that are Han. NaN without letters."""
    exp = expected_scripts(lang)
    n = foreign = han = 0
    prev = None
    for ch in strip_code(text):
        cat = unicodedata.category(ch)
        if cat[0] == "L":
            s = script_of(ch)
        elif cat[0] == "M" and prev is not None:  # combining marks belong to the base letter's script
            s = prev
        else:
            prev = None
            continue
        prev = s
        n += 1
        foreign += s not in exp
        han += s == "Hani"
    if n == 0:
        return math.nan, math.nan
    return foreign / n, (han / n if lang not in ("zh", "ja") else 0.0)


# ----------------------------------------------------------------------------- language ID by position
def windows(text: str):
    p = strip_code(text)
    L = len(p)
    if L < MINW:
        return []
    if L < 3 * MINW:
        return [("start", p[:W])]
    w = min(L // 3, W)
    mid = L // 2
    return [("start", p[:w]), ("middle", p[mid - w // 2: mid - w // 2 + w]), ("end", p[L - w:])]


class GlotLID:
    def __init__(self):
        from lid import load_model  # downloads cis-lmu/glotlid model_v3.bin @e9592e0 anonymously
        self.model = load_model()

    def __call__(self, t: str):
        res = self.model.f.predict(t, 1, 0.0, "strict")  # low-level call: fasttext's wrapper breaks under numpy 2
        if not res:
            return "und", 0.0
        prob, label = res[0]
        return label.replace("__label__", ""), float(prob)


def integrity(text: str, lang: str, predict):
    out = {"ok_start": None, "ok_middle": None, "ok_end": None, "lab_start": None, "lab_middle": None, "lab_end": None}
    fail, undet = False, False
    for pos, t in windows(text):
        label, prob = predict(t)
        out[f"lab_{pos}"] = label
        if not determinable(label, prob):
            undet = True
            continue
        ok = in_language(label, lang)
        out[f"ok_{pos}"] = ok
        fail |= not ok
    out["lid_fail"] = fail
    out["lid_undet"] = undet
    out["n_windows"] = len(windows(text))
    return out


# ----------------------------------------------------------------------------- tokens
def exposure(prompt_ids, out_ids, last_n: int, scope_output: bool) -> float:
    """Share of reply tokens that were inside the penalty window when generated (the penalised share)."""
    if len(out_ids) == 0:
        return math.nan
    ctx = list(prompt_ids) + list(out_ids)
    P = len(prompt_ids)
    hits = 0
    if last_n < 0 and scope_output:
        seen = set()
        for t in out_ids:
            hits += t in seen
            seen.add(t)
        return hits / len(out_ids)
    from collections import Counter
    start = P if scope_output else 0
    lo = max(start, P - last_n) if last_n >= 0 else start
    win = Counter(ctx[lo:P])
    for i, t in enumerate(out_ids):
        cur = P + i
        hits += win.get(t, 0) > 0
        win[t] += 1
        new_lo = max(start, cur + 1 - last_n) if last_n >= 0 else start
        while lo < new_lo:
            win[ctx[lo]] -= 1
            lo += 1
    return hits / len(out_ids)


def chrf_scorer():
    from sacrebleu.metrics import CHRF
    m = CHRF(word_order=2)
    return lambda hyp, ref: m.sentence_score(hyp, [ref]).score


def response_metrics(g: pd.DataFrame, inputs: dict, score: pd.DataFrame | None, predict=None, chrf=None):
    sc = {}
    if score is not None:
        for r in score.itertuples():
            lp = np.asarray(r.lp, float)
            ok = np.isfinite(lp)
            sc[(r.id, int(r.k))] = (float(lp[ok].mean()) if ok.any() else math.nan, int(ok.sum()),
                                    float(np.asarray(r.top1, bool)[ok].mean()) if ok.any() else math.nan)
    rows = []
    for r in g.itertuples():
        inp = inputs[r.id]
        out_ids = list(r.out_ids)
        glp = np.asarray(r.gen_lp, float)
        row = {"id": r.id, "item": r.item, "lang": r.lang, "task": r.task, "kind": r.kind, "cond": r.cond,
               "k": int(r.k), "n_tok": int(r.n_tok), "n_chars": len(r.text), "finish_len": r.finish == "length",
               "gen_lp_mean": float(np.nanmean(glp)) if np.isfinite(glp).any() else math.nan,
               "exp_vllm": exposure(inp["ids"], out_ids, -1, True),
               "exp_lcpp64": exposure(inp["ids"], out_ids, 64, False)}
        s = sc.get((r.id, int(r.k)))
        row["lp_mean"], row["lp_n"], row["top1"] = s if s else (math.nan, 0, math.nan)
        if r.task == "mt" and chrf is not None:
            row["chrf"] = chrf(r.text.strip(), inp["reference"])
        if r.task == "mgsm":
            p = parse_answer(r.text)
            row["correct"] = p is not None and abs(p - float(inp["gold"])) < 1e-6
        if r.task in ("chat", "mt"):
            row["foreign"], row["han"] = script_shares(r.text, r.lang)
            if predict is not None:
                row.update(integrity(r.text, r.lang, predict))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--no-lid", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    gens = sorted((a.results / "gen").glob("*__*.parquet"))
    todo = [f for f in gens if a.force or not (a.results / "metrics" / f.name).exists()
            or (a.results / "metrics" / f.name).stat().st_mtime < max(
                f.stat().st_mtime, (a.results / "score" / f.name).stat().st_mtime
                if (a.results / "score" / f.name).exists() else 0)]
    if not todo:
        print("[metrics] nothing to do")
        return
    predict = None if a.no_lid else GlotLID()
    try:
        chrf = chrf_scorer()
    except ImportError:
        chrf = None
        print("[metrics] sacrebleu missing: chrF++ column left out", flush=True)
    inputs = {}
    for f in todo:
        task = f.stem.split("__")[0]
        if task not in inputs:
            with open(a.work / f"inputs_{task}.jsonl", encoding="utf-8") as fh:
                inputs[task] = {r["id"]: r for r in map(json.loads, fh)}
        sp = a.results / "score" / f.name
        m = response_metrics(pd.read_parquet(f), inputs[task], pd.read_parquet(sp) if sp.exists() else None,
                             predict, chrf)
        (a.results / "metrics").mkdir(exist_ok=True)
        m.to_parquet(a.results / "metrics" / f.name, index=False)
        msg = f"[metrics] {f.stem}: {len(m)} rows"
        if "lid_fail" in m:
            msg += f", lid_fail {100 * m.lid_fail.mean():.1f}%"
        if "chrf" in m:
            msg += f", chrF++ {m.chrf.mean():.1f}"
        if "correct" in m:
            msg += f", acc {100 * m.correct.mean():.1f}%"
        print(msg + f", exp_vllm {m.exp_vllm.mean():.2f}, finish_len {100 * m.finish_len.mean():.1f}%", flush=True)


if __name__ == "__main__":
    main()
