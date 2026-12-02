"""Derived tables of ML-DecodeBench from results/report/summary.json (written by analyze.py).

  python export_tables.py [--summary results/report/summary.json] [--readme README.md]
  python export_tables.py --check          # README.md blocks equal results/readme_tables.md

Writes
  results/per_language.csv     one row per (condition, language): every paired effect with its 95% interval, levels
  results/readme_tables.md     the generated blocks of README.md
  --readme FILE                rewrites the <!-- BEGIN GENERATED: x --> ... <!-- END GENERATED: x --> blocks in place
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE / "quantbench"))
import conditions as C  # noqa: E402
from langs import CODES, INFO  # noqa: E402

DOSES = ["pp0.5", "pp1.0", "pp1.5", "pp2.0"]
LCPP = "lcpp64-pp1.5"


def fin(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def sg(x, nd=1):
    return "–" if not fin(x) else f"{x:+.{nd}f}".replace("-", "−")


def ci(v, nd=1):
    if not v or not fin(v[0]):
        return "–"
    return f"{sg(v[0], nd)} [{sg(v[1], nd)}, {sg(v[2], nd)}]"


def name(l):
    return INFO[l]["name"]


def render(S):
    pc, mech, ver, eng = S["per_condition"], S["mechanism"], S["verdict"], S.get("engine_check", {})
    T = pc[C.TARGET]
    langs = [l for l in CODES if l in T]
    non = [l for l in langs if l != "en"]
    blocks = {}

    d = {l: T[l]["d_chrf"][0] for l in langs if fin(T[l]["d_chrf"][0])}
    lo = min(d, key=d.get)
    hi = max(d, key=d.get)
    F = [f"- At a presence penalty of 1.5, the chrF++ change against no penalty ranges from {sg(d[lo])} ({name(lo)}) "
         f"to {sg(d[hi])} ({name(hi)}); English {ci(T['en']['d_chrf'], 2)}."]
    differ = ver.get("langs_differing_from_english", [])
    if differ:
        F.append(f"- {len(differ)} languages differ from English beyond the 95% intervals in chrF++ change or "
                 f"language-integrity change: {', '.join(name(l) for l in differ)}.")
    else:
        F.append("- No language's chrF++ change or language-integrity change differs from English's beyond the 95% "
                 "intervals.")
    lp = {l: T[l]["d_lp"][0] for l in langs if fin(T[l]["d_lp"][0])}
    worst = sorted(non, key=lambda l: lp.get(l, 0))[:2]
    F.append(f"- Log-probability of the penalised replies under the unpenalised model falls most in "
             + " and ".join(f"{name(l)} ({sg(lp[l], 3)} nats per token)" for l in worst)
             + f", against {sg(lp['en'], 3)} in English. Across the 29 non-English languages this shift follows the "
               f"share of reply tokens a language repeats (Spearman "
               f"{mech['spearman_exposure_vs_d_lp']['rho']:.2f}); the chrF++ loss does not (Spearman "
               f"{mech['spearman_exposure_vs_chrf_loss']['rho']:.2f}).")
    acc = [(T[l]["acc_ref"], T[l]["acc"]) for l in langs if fin(T[l].get("acc")) and fin(T[l].get("acc_ref"))]
    if acc:
        F.append(f"- MGSM accuracy, mean over {len(acc)} languages: {sum(a for a, _ in acc) / len(acc):.1f} without "
                 f"penalty, {sum(b for _, b in acc) / len(acc):.1f} at 1.5.")
    if LCPP in pc:
        w = {l: pc[LCPP][l]["d_chrf"][0] for l in langs if l in pc[LCPP] and fin(pc[LCPP][l]["d_chrf"][0])}
        F.append(f"- The llama.cpp rule (presence 1.5 over the last 64 tokens of context, prompt included) gives chrF++ "
                 f"changes from {sg(min(w.values()))} to {sg(max(w.values()))}.")
    if eng:
        F.append(f"- Engine check: the log-probabilities vLLM reports while sampling and the teacher-forced rescoring "
                 f"differ by a median of {eng['median_abs_diff']:.4f} nats per token over {eng['n']:,} replies.")
    blocks["findings"] = "\n".join(F)

    L = ["| language | repeated tokens, vLLM rule | repeated tokens, llama.cpp rule | ΔchrF++ | Δ off-language replies (pts) "
         "| Δ log-prob (nats/token) | Δ MGSM (pts) | ΔchrF++, llama.cpp rule |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for l in langs:
        r = T[l]
        w = pc.get(LCPP, {}).get(l, {})
        L.append(f"| {name(l)} (`{l}`) | {r['exp_vllm_ref']:.2f} | {r['exp_lcpp64_ref']:.2f} | {ci(r['d_chrf'])} | "
                 f"{ci(r['d_fail'])} | {ci(r['d_lp'], 3)} | {ci(r['d_acc'])} | {sg((w.get('d_chrf') or [None])[0])} |")
    blocks["per_language"] = "\n".join(L)

    L = ["| language | " + " | ".join(c.replace("pp", "") for c in DOSES) + " |", "|---|" + "---:|" * len(DOSES)]
    for l in langs:
        L.append(f"| {name(l)} | " + " | ".join(sg(pc[c][l]["d_chrf"][0]) if l in pc.get(c, {}) else "–"
                                                for c in DOSES) + " |")
    blocks["dose_response"] = "\n".join(L)
    return blocks


def per_language_rows(S):
    rows = []
    for c, per in S["per_condition"].items():
        for l, r in per.items():
            row = {"condition": c, "presence_penalty": C.PENALTY.get(c),
                   "rule": "llama.cpp (last 64 context tokens)" if "extra_args" in C.CONDITIONS[c] else "vLLM (whole reply)",
                   "lang": l, "lang_name": name(l)}
            for k, v in r.items():
                if isinstance(v, list):
                    row[k], row[f"{k}_lo"], row[f"{k}_hi"] = v
                else:
                    row[k] = v
            rows.append(row)
    return rows


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else (round(v, 6) if isinstance(v, float) else v)) for k, v in r.items()})


def blocks_md(blocks):
    return "\n\n".join(f"<!-- BEGIN GENERATED: {k} -->\n{v}\n<!-- END GENERATED: {k} -->" for k, v in blocks.items()) + "\n"


def parse_blocks(text):
    return {k: v.strip("\n") for k, v in
            re.findall(r"<!-- BEGIN GENERATED: (\w+) -->(.*?)<!-- END GENERATED: \1 -->", text, re.S)}


def update_readme(readme: Path, blocks):
    text = readme.read_text(encoding="utf-8")
    for k, v in blocks.items():
        pat = re.compile(rf"<!-- BEGIN GENERATED: {k} -->.*?<!-- END GENERATED: {k} -->", re.S)
        if not pat.search(text):
            raise SystemExit(f"{readme}: no generated block '{k}'")
        text = pat.sub(lambda _: f"<!-- BEGIN GENERATED: {k} -->\n{v}\n<!-- END GENERATED: {k} -->", text)
    readme.write_text(text, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, default=HERE / "results" / "report" / "summary.json")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--readme", type=Path)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        want = parse_blocks((a.out / "readme_tables.md").read_text(encoding="utf-8"))
        have = parse_blocks((a.readme or HERE / "README.md").read_text(encoding="utf-8"))
        bad = [k for k in want if have.get(k) != want[k]]
        print("README tables match results/readme_tables.md" if not bad else f"README blocks differ: {bad}")
        sys.exit(1 if bad else 0)
    S = json.loads(a.summary.read_text())
    blocks = render(S)
    write_csv(a.out / "per_language.csv", per_language_rows(S))
    (a.out / "readme_tables.md").write_text(blocks_md(blocks), encoding="utf-8")
    if a.readme:
        update_readme(a.readme, blocks)
    print(f"[export] {a.out / 'per_language.csv'}, {a.out / 'readme_tables.md'}")


if __name__ == "__main__":
    main()
