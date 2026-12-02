"""Analysis of ML-DecodeBench: per-language paired effects of the presence penalty, and the GO verdict.

  python analyze.py --results results --out results/report        # tables.md + summary.json

Input: results/metrics/<task>__<cond>.parquet (metrics.py). Every effect is a PAIRED difference against pp0.0 on the
same inputs: per item (chat prompt, WMT24++ segment, MGSM problem) the mean over its samples (2 seeds) under the
condition minus the same under pp0.0, then a 95% percentile bootstrap over items (B=2,000, seed 0).
  d_chrf      chrF++ change (points), task mt                         loss = -d_chrf
  d_acc       MGSM accuracy change (points)
  d_fail      change in the share of long-form replies (chat + mt) with a window that left the prompt language (pts)
  d_foreign   change in the share of letters outside the expected script(s), long-form (pts)
  d_lp        change in mean log-prob per reply token under the UNPENALISED model (nats/token): off-distribution push
  d_len       change in reply length (%, tokens); trunc = share of replies stopped by max_tokens
  exp_*       mechanism: share of reply tokens that were already present when generated (pp0.0 replies = how much of
              natural text the rule would hit; vLLM rule and llama.cpp last-64 rule)
GO (target pp1.5 vs pp0.0), the pre-registered criteria plus one stated interpretation:
  A. >= 5 languages with chrF++ loss >= 2x the English loss, loss > 0, and CIs not overlapping (loss CI low end above
     English's loss CI high end); or
  B. >= 5 languages whose share of long-form replies with an integrity failure rises by >= 5 points (CI low end > 0)
     while English rises by <= 1 point. Interpretation: the criterion ">= 5% of long-form responses" is read as the
     EXCESS over the same language at pp0.0, so LID noise present without the penalty is not counted; the literal
     absolute count (rate at pp1.5 >= 5%, English <= 1%) is reported next to it.
  NO-GO: no language's chrF++ loss or integrity change has a CI disjoint from English's. Anything else: MIXED.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
QB = HERE / "quantbench"  # modules shared with ML-QuantBench (copied unchanged from ml-quantbench)
sys.path.insert(0, str(HERE))
sys.path.append(str(QB))  # after HERE: quantbench also has an analyze.py
import conditions as C  # noqa: E402
from langs import CODES, INFO  # noqa: E402

B, RNG_SEED = 2000, 0
NAN3 = (math.nan, math.nan, math.nan)


def load_metrics(results: Path) -> pd.DataFrame:
    fs = sorted((results / "metrics").glob("*__*.parquet"))
    if not fs:
        sys.exit(f"no metrics in {results / 'metrics'}")
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)


def boot_mean(x, rng, b=B):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return NAN3
    idx = rng.integers(0, len(x), size=(b, len(x)))
    return (float(x.mean()), *map(float, np.percentile(x[idx].mean(1), [2.5, 97.5])))


def item_means(df: pd.DataFrame, col: str) -> pd.Series:
    """mean over samples per (task, lang, item); None/NaN samples ignored."""
    v = pd.to_numeric(df[col], errors="coerce").astype(float)
    return v.groupby([df.task, df.lang, df.item]).mean()


def paired(M, cond, col, tasks, lang, rng, scale=1.0):
    a = M[(M.cond == cond) & M.task.isin(tasks) & (M.lang == lang)]
    r = M[(M.cond == C.REFERENCE) & M.task.isin(tasks) & (M.lang == lang)]
    if a.empty or r.empty or col not in M:
        return NAN3, math.nan, math.nan
    ia, ir = item_means(a, col), item_means(r, col)
    j = ia.index.intersection(ir.index)
    d = (ia[j] - ir[j]).values * scale
    return boot_mean(d, rng), float(np.nanmean(ia[j].values)) * scale, float(np.nanmean(ir[j].values)) * scale


def rate(M, cond, col, tasks, lang, scale=100.0):
    x = M[(M.cond == cond) & M.task.isin(tasks) & (M.lang == lang)]
    if x.empty or col not in x:
        return math.nan
    v = pd.to_numeric(x[col], errors="coerce").astype(float)
    return float(v.mean()) * scale if v.notna().any() else math.nan


def per_language(M: pd.DataFrame, cond: str, rng) -> dict:
    out = {}
    have = set(M.lang)
    for lang in [l for l in CODES if l in have]:
        r = {}
        r["d_chrf"], r["chrf"], r["chrf_ref"] = paired(M, cond, "chrf", ["mt"], lang, rng)
        r["d_acc"], r["acc"], r["acc_ref"] = paired(M, cond, "correct", ["mgsm"], lang, rng, 100)
        r["d_fail"], r["fail"], r["fail_ref"] = paired(M, cond, "lid_fail", list(C.LONGFORM), lang, rng, 100)
        r["d_foreign"], r["foreign"], r["foreign_ref"] = paired(M, cond, "foreign", list(C.LONGFORM), lang, rng, 100)
        r["d_han"], _, _ = paired(M, cond, "han", list(C.LONGFORM), lang, rng, 100)
        r["d_lp"], r["lp"], r["lp_ref"] = paired(M, cond, "lp_mean", ["chat", "mt", "mgsm"], lang, rng)
        r["d_lp_chat"], _, _ = paired(M, cond, "lp_mean", ["chat"], lang, rng)
        ln, l1, l0 = paired(M, cond, "n_tok", ["chat", "mt", "mgsm"], lang, rng)
        r["d_len_pct"] = tuple(100 * x / l0 for x in ln) if l0 and np.isfinite(l0) else NAN3
        r["trunc"] = rate(M, cond, "finish_len", ["chat", "mt", "mgsm"], lang)
        r["trunc_ref"] = rate(M, C.REFERENCE, "finish_len", ["chat", "mt", "mgsm"], lang)
        r["exp_vllm_ref"] = rate(M, C.REFERENCE, "exp_vllm", list(C.LONGFORM), lang, 1)
        r["exp_lcpp64_ref"] = rate(M, C.REFERENCE, "exp_lcpp64", list(C.LONGFORM), lang, 1)
        r["exp_vllm"] = rate(M, cond, "exp_vllm", list(C.LONGFORM), lang, 1)
        for pos in ("start", "middle", "end"):
            if f"fail_{pos}" in M:
                r[f"fail_{pos}"] = rate(M, cond, f"fail_{pos}", list(C.LONGFORM), lang)
                r[f"fail_{pos}_ref"] = rate(M, C.REFERENCE, f"fail_{pos}", list(C.LONGFORM), lang)
        out[lang] = r
    return out


def disjoint(a, b):
    return np.isfinite(a[1]) and np.isfinite(b[1]) and (a[1] > b[2] or b[1] > a[2])


def verdict(per: dict) -> dict:
    en = per.get("en")
    res = {"target": C.TARGET, "reference": C.REFERENCE}
    if en is None:
        res["verdict"] = "UNDEFINED (no English rows)"
        return res
    loss = lambda d: (-d[0], -d[2], -d[1])  # (point, lo, hi) of the loss
    en_loss = loss(en["d_chrf"])
    a_langs, b_langs, b_abs, differs, floor1 = [], [], [], [], []
    for lang, r in per.items():
        if lang == "en":
            continue
        L = loss(r["d_chrf"])
        if np.isfinite(L[0]) and np.isfinite(en_loss[0]):
            if L[0] > 0 and L[0] >= 2 * en_loss[0] and L[1] > en_loss[2]:
                a_langs.append(lang)
                if L[0] >= 1.0:
                    floor1.append(lang)
            if disjoint(L, en_loss):
                differs.append(lang)
        f = r["d_fail"]
        if np.isfinite(f[0]):
            if f[0] >= 5 and f[1] > 0:
                b_langs.append(lang)
            if disjoint(f, en["d_fail"]) and lang not in differs:
                differs.append(lang)
        if np.isfinite(r["fail"]) and r["fail"] >= 5:
            b_abs.append(lang)
    en_int_ok = np.isfinite(en["d_fail"][0]) and en["d_fail"][0] <= 1
    en_abs_ok = np.isfinite(en["fail"]) and en["fail"] <= 1
    go_a, go_b = len(a_langs) >= 5, len(b_langs) >= 5 and en_int_ok
    res.update({
        "A_chrf_langs": a_langs, "A_chrf_langs_with_loss_ge_1pt": floor1, "english_chrf_loss": en_loss,
        "B_integrity_langs": b_langs, "english_d_fail_pts": en["d_fail"], "english_integrity_ok": bool(en_int_ok),
        "B_literal_abs_rate_langs": b_abs, "english_fail_rate_at_target": en["fail"],
        "B_literal_english_ok": bool(en_abs_ok), "langs_differing_from_english": differs,
        "GO_A": bool(go_a), "GO_B": bool(go_b),
        "verdict": "GO" if (go_a or go_b) else ("NO-GO" if not differs else "MIXED"),
    })
    return res


def spearman(x, y):
    x, y = pd.Series(x, dtype=float), pd.Series(y, dtype=float)
    ok = x.notna() & y.notna()
    if ok.sum() < 4 or x[ok].nunique() < 2 or y[ok].nunique() < 2:
        return math.nan, int(ok.sum())
    return float(x[ok].rank().corr(y[ok].rank())), int(ok.sum())


def mechanism(per: dict) -> dict:
    langs = [l for l in per if l != "en"]
    ex = [per[l]["exp_vllm_ref"] for l in langs]
    out = {}
    for name, f in (("chrf_loss", lambda r: -r["d_chrf"][0]), ("d_fail", lambda r: r["d_fail"][0]),
                    ("d_foreign", lambda r: r["d_foreign"][0]), ("d_lp", lambda r: -r["d_lp"][0])):
        rho, n = spearman(ex, [f(per[l]) for l in langs])
        out[f"spearman_exposure_vs_{name}"] = {"rho": rho, "n_langs": n}
    return out


def engine_check(M: pd.DataFrame) -> dict:
    x = M[["gen_lp_mean", "lp_mean"]].dropna()
    if x.empty:
        return {}
    d = (x.gen_lp_mean - x.lp_mean).abs()
    return {"n": len(x), "median_abs_diff": float(d.median()), "p99_abs_diff": float(d.quantile(0.99))}


# ----------------------------------------------------------------------------- rendering
def f3(v, nd=1):
    if v is None or not np.isfinite(v[0]):
        return "–"
    return f"{v[0]:+.{nd}f} [{v[1]:+.{nd}f}, {v[2]:+.{nd}f}]"


def f1(v, nd=1, sign=False):
    if v is None or not np.isfinite(v):
        return "–"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def name(l):
    return f"{INFO[l]['name']} (`{l}`)"


def render(per_cond: dict, ver: dict, mech: dict, eng: dict, conds: list) -> str:
    T = C.TARGET
    per = per_cond.get(T, {})
    L = ["# ML-DecodeBench: presence penalty vs language", ""]
    L += [f"## Verdict: **{ver.get('verdict')}** ({T} vs {C.REFERENCE})", ""]
    if "A_chrf_langs" in ver:
        L += [f"- A (chrF++ loss >= 2x English, CIs disjoint): {len(ver['A_chrf_langs'])} languages "
              f"{ver['A_chrf_langs']}; of these with loss >= 1 point: {ver['A_chrf_langs_with_loss_ge_1pt']}. "
              f"English loss {f3(ver['english_chrf_loss'], 2)}.",
              f"- B (integrity failures +>= 5 pts, CI > 0; English <= +1 pt): {len(ver['B_integrity_langs'])} languages "
              f"{ver['B_integrity_langs']}; English {f3(ver['english_d_fail_pts'])} pts "
              f"({'ok' if ver['english_integrity_ok'] else 'NOT ok'}).",
              f"- B literal (absolute rate at {T} >= 5%): {ver['B_literal_abs_rate_langs']}; English "
              f"{f1(ver['english_fail_rate_at_target'])}% ({'<= 1%' if ver['B_literal_english_ok'] else '> 1%'}).",
              f"- Languages whose chrF++ loss or integrity change differs from English beyond the CIs: "
              f"{ver['langs_differing_from_english']}", ""]
    L += ["Mechanism (Spearman across non-English languages, exposure = share of pp0.0 reply tokens already present):",
          ""] + [f"- {k}: rho {f1(v['rho'], 2)} (n={v['n_langs']})" for k, v in mech.items()] + [""]
    if eng:
        L += [f"Engine check: |gen-time raw log-prob - re-scored log-prob| per reply, median {eng['median_abs_diff']:.4f}, "
              f"p99 {eng['p99_abs_diff']:.4f} nats/token (n={eng['n']}).", ""]
    L += [f"## Per language, {T} vs {C.REFERENCE} (95% paired bootstrap CI)", "",
          "| Language | exposure vLLM / lcpp64 | ΔchrF++ | loss ÷ en | Δ integrity fail (pts) | fail % 0 → 1.5 | "
          "Δ foreign script (pts) | Δ MGSM (pts) | Δ log-prob (nats/tok) | Δ length % | trunc % 0 → 1.5 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    en_loss = -per["en"]["d_chrf"][0] if "en" in per else math.nan
    for l, r in per.items():
        ratio = (-r["d_chrf"][0] / en_loss) if np.isfinite(en_loss) and en_loss > 0 else math.nan
        L.append(f"| {name(l)} | {f1(r['exp_vllm_ref'], 2)} / {f1(r['exp_lcpp64_ref'], 2)} | {f3(r['d_chrf'])} | "
                 f"{f1(ratio)} | {f3(r['d_fail'])} | {f1(r['fail_ref'])} → {f1(r['fail'])} | {f3(r['d_foreign'], 2)} | "
                 f"{f3(r['d_acc'])} | {f3(r['d_lp'], 3)} | {f3(r['d_len_pct'])} | {f1(r['trunc_ref'])} → {f1(r['trunc'])} |")
    pens = [c for c in conds if c.startswith("pp") and c != C.REFERENCE]
    for metric, label, nd in (("d_chrf", "ΔchrF++", 1), ("d_fail", "Δ integrity fail (pts)", 1),
                              ("d_acc", "Δ MGSM accuracy (pts)", 1), ("d_lp", "Δ log-prob (nats/token)", 3)):
        L += ["", f"## Dose response: {label} vs {C.REFERENCE}", "",
              "| Language | " + " | ".join(pens) + " |", "|---|" + "---:|" * len(pens)]
        for l in per:
            L.append(f"| {name(l)} | " + " | ".join(f1(per_cond[c][l][metric][0], nd, True)
                                                     if l in per_cond.get(c, {}) else "–" for c in pens) + " |")
    L += ["", f"## Drift by position in the reply: integrity failure % per window, {C.REFERENCE} → {T}", "",
          "| Language | start | middle | end |", "|---|---:|---:|---:|"]
    for l, r in per.items():
        L.append(f"| {name(l)} | " + " | ".join(f"{f1(r.get(f'fail_{p}_ref'))} → {f1(r.get(f'fail_{p}'))}"
                                                for p in ("start", "middle", "end")) + " |")
    if "lcpp64-pp1.5" in per_cond:
        w = per_cond["lcpp64-pp1.5"]
        L += ["", "## Engine rule: vLLM (whole reply) vs llama.cpp/Ollama (last 64 tokens incl. prompt), both 1.5", "",
              "| Language | ΔchrF++ vLLM / lcpp64 | Δ fail vLLM / lcpp64 | Δ log-prob vLLM / lcpp64 |",
              "|---|---:|---:|---:|"]
        for l, r in per.items():
            if l in w:
                L.append(f"| {name(l)} | {f1(r['d_chrf'][0], 1, True)} / {f1(w[l]['d_chrf'][0], 1, True)} | "
                         f"{f1(r['d_fail'][0], 1, True)} / {f1(w[l]['d_fail'][0], 1, True)} | "
                         f"{f1(r['d_lp'][0], 3, True)} / {f1(w[l]['d_lp'][0], 3, True)} |")
    return "\n".join(L) + "\n"


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def analyze(M: pd.DataFrame):
    conds = [c for c in C.ORDER if c in set(M.cond) and c != C.REFERENCE]
    for pos in ("start", "middle", "end"):  # window-level failure: NaN when the window is missing or undetermined
        if f"ok_{pos}" in M:
            M[f"fail_{pos}"] = M[f"ok_{pos}"].map(lambda v: math.nan if v is None or (isinstance(v, float) and
                                                                                     math.isnan(v)) else float(not v))
    per_cond = {}
    for c in conds:
        per_cond[c] = per_language(M, c, np.random.default_rng(RNG_SEED))
    per = per_cond.get(C.TARGET, {})
    ver = verdict(per) if per else {"verdict": f"UNDEFINED (no {C.TARGET} rows)"}
    return per_cond, ver, mechanism(per) if per else {}, engine_check(M), conds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    M = load_metrics(a.results)
    per_cond, ver, mech, eng, conds = analyze(M)
    a.out.mkdir(parents=True, exist_ok=True)
    md = render(per_cond, ver, mech, eng, conds)
    (a.out / "tables.md").write_text(md)
    counts = M.groupby(["task", "cond"]).size().unstack(fill_value=0).to_dict()
    (a.out / "summary.json").write_text(json.dumps(jsonable(
        {"verdict": ver, "mechanism": mech, "engine_check": eng, "rows": counts, "per_condition": per_cond}), indent=1))
    print(md.split("\n## Per language")[0])


if __name__ == "__main__":
    main()
