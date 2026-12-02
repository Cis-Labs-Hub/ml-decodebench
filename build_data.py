"""Build the ML-DecodeBench input sets (text only, pinned revisions, deterministic). CPU only.

  file                 what                                                       source (licence)
  chat_prompts.jsonl   the 25 ML-QuantBench chat prompts per language (30 langs),  copied from ML-QuantBench's data/
                       verified against that set's data_stats.json sha256          (Apache-2.0 sources, see there)
  mgsm.jsonl           MGSM, 250 problems x 11 languages                          copied from quantbench (CC-BY-SA-4.0)
  translation.jsonl    100 WMT24++ paragraphs, the SAME English sources for       google/wmt24pp @fd7405c (Apache-2.0)
                       every language: English -> X for the 29 non-English
                       languages (reference = the human post-edited target);
                       the English row is German -> English on the same items
                       (source = the German post-edit, reference = the English
                       original), so English also has an output-side score

Segment choice: not a bad source, not the canary, English source 250-1,000 characters, not already used as a
chat prompt (task 1), present in all 29 pairs, and the longest human reference over all 30 languages at most
MAX_REF_TOK tokens under the Qwen3.8 tokenizer (so a faithful translation fits max_tokens=512 with headroom in every
script). Then a seeded hash order, at most 3 segments per document, first N_MT.

Usage:  python build_data.py --quantbench-data ../ml-quantbench/data   # writes data/*.jsonl + data/data_stats.json
        python build_data.py --quantbench-data ../ml-quantbench/data --check   # rebuild into a temp dir, compare sha256
The ML-QuantBench files are verified against quantbench/data_stats.json (the sha256 of its pinned build).
Downloads are anonymous (token=False); set SD_CACHE to keep them out of the default HF cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
QB = HERE / "quantbench"  # modules shared with ML-QuantBench (copied unchanged from ml-quantbench)
sys.path.append(str(QB))  # after HERE: quantbench also has an analyze.py
from langs import CODES, INFO  # noqa: E402

SEED = "mlsamplebench-v1"  # selection hash from the working name; kept so the pinned data (sha256) does not change
WMT = ("google/wmt24pp", "fd7405c06494bc66a57b25f55d217a72f96e60dc", "apache-2.0")
QB_DATA = HERE.parent / "ml-quantbench" / "data"   # overridden by --quantbench-data
TOKENIZER = ("Qwen/Qwen3.8-27B-FP8", "c3a462cc3d38cf351f3b26cbd763469eeb74ef81")
N_MT, PER_DOC, MIN_CH, MAX_CH, MAX_REF_TOK = 100, 3, 250, 1000, 400
TRANS_TEMPLATE = "Translate the following text from {src} into {tgt}. Reply with the translation only.\n\n{text}"


def _h(x) -> str:
    return hashlib.sha1(f"{SEED}:{x}".encode()).hexdigest()


def _jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _dl(filename):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(WMT[0], filename, repo_type="dataset", revision=WMT[1], token=False,
                           cache_dir=os.environ.get("SD_CACHE"))


def tokenizer():
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    p = snapshot_download(TOKENIZER[0], revision=TOKENIZER[1], token=False, cache_dir=os.environ.get("SD_CACHE"),
                          allow_patterns=["tokenizer*", "vocab.json", "merges.txt", "*.jinja", "config.json"])
    return AutoTokenizer.from_pretrained(p)


def copy_quantbench(out: Path):
    """chat_prompts + mgsm from ML-QuantBench, byte-identical to its pinned build."""
    stats = json.loads((QB / "data_stats.json").read_text())
    for name in ("chat_prompts", "mgsm"):
        src = QB_DATA / f"{name}.jsonl"
        if not src.exists():
            sys.exit(f"missing {src}: build it with ml-quantbench's build_data.py, or pass --quantbench-data")
        got = hashlib.sha256(src.read_bytes()).hexdigest()
        want = stats["files"][name]["sha256"]
        if got != want:
            sys.exit(f"{src} sha256 {got} != quantbench data_stats.json {want}")
        shutil.copyfile(src, out / f"{name}.jsonl")
    return stats


def build_translation(chat_rows):
    tok = tokenizer()
    pairs = {l: (INFO[l]["wmt"] or "de_DE") for l in CODES}
    tables, bad = {}, set()
    for l in CODES:
        if l == "en":
            continue
        rows = _jsonl(_dl(f"en-{pairs[l]}.jsonl"))
        t = {}
        for r in rows:
            k = (r["document_id"], int(r["segment_id"]))
            if str(r["is_bad_source"]) == "True" or r["domain"] == "canary":
                bad.add(k)
            t[k] = (r["source"], r["target"], r["domain"])
        tables[l] = t
    de = tables["de"]
    in_chat = "\n".join(r["prompt"] for r in chat_rows)
    cand = []
    for k, (src, _, dom) in de.items():
        if k in bad or not (MIN_CH <= len(src) <= MAX_CH) or src in in_chat:
            continue
        if not all(k in tables[l] and tables[l][k][1].strip() for l in tables):
            continue
        if any(tables[l][k][0] != src for l in tables):  # same English source text in every pair
            continue
        cand.append(k)
    cand.sort(key=lambda k: _h(f"mt:{k[0]}:{k[1]}"))
    picked, per_doc, ref_tok = [], Counter(), {}
    for k in cand:
        if per_doc[k[0]] >= PER_DOC:
            continue
        refs = [de[k][0]] + [tables[l][k][1] for l in tables]
        n = max(len(tok(t, add_special_tokens=False)["input_ids"]) for t in refs)
        if n > MAX_REF_TOK:
            continue
        picked.append(k)
        ref_tok[k] = n
        per_doc[k[0]] += 1
        if len(picked) == N_MT:
            break
    if len(picked) < N_MT:
        sys.exit(f"only {len(picked)} segments pass the filters")
    out = []
    for l in CODES:
        for k in picked:
            src_en, _, dom = de[k]
            if l == "en":
                src_text, ref, src_name = de[k][1], src_en, "German"
            else:
                src_text, ref, src_name = src_en, tables[l][k][1], "English"
            out.append({"id": f"{l}-mt-{k[0]}:{k[1]}", "lang": l, "item": f"{k[0]}:{k[1]}", "domain": dom,
                        "direction": f"{'de' if l == 'en' else 'en'}->{l}",
                        "prompt": TRANS_TEMPLATE.format(src=src_name, tgt=INFO[l]["name"], text=src_text),
                        "reference": ref, "max_ref_tokens_all_langs": ref_tok[k],
                        "source": WMT[0], "source_pair": f"en-{pairs[l]}", "source_revision": WMT[1],
                        "license": WMT[2]})
    return out


def write(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    qb_stats = copy_quantbench(out)
    chat = _jsonl(out / "chat_prompts.jsonl")
    sets = {"translation": build_translation(chat)}
    for name, rows in sets.items():
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"seed": SEED, "wmt24pp": dict(zip(("repo", "revision", "license"), WMT)),
             "tokenizer_for_length_filter": dict(zip(("repo", "revision"), TOKENIZER)),
             "filters": {"n": N_MT, "per_doc": PER_DOC, "en_chars": [MIN_CH, MAX_CH], "max_ref_tokens": MAX_REF_TOK},
             "reused_from_quantbench": {k: qb_stats["sources"][k] for k in ("mgsm", "aya", "wmt")},
             "files": {}}
    for name in ("chat_prompts", "mgsm", "translation"):
        p = out / f"{name}.jsonl"
        rows = _jsonl(p)
        extra = Counter(r.get("domain") or r.get("kind") or "" for r in rows)
        stats["files"][name] = {"rows": len(rows), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                                "per_lang": dict(Counter(r["lang"] for r in rows)), "per_kind": dict(extra)}
    tr = _jsonl(out / "translation.jsonl")
    stats["files"]["translation"]["max_ref_tokens_median"] = sorted(r["max_ref_tokens_all_langs"] for r in tr)[len(tr) // 2]
    (out / "data_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "data")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--quantbench-data", type=Path, default=None,
                    help="data/ directory of a built ML-QuantBench checkout (default ../ml-quantbench/data)")
    a = ap.parse_args()
    if a.quantbench_data:
        globals()["QB_DATA"] = a.quantbench_data
    if a.check:
        old = json.loads((a.out / "data_stats.json").read_text())
        with tempfile.TemporaryDirectory() as t:
            new = write(Path(t))
        bad = [k for k in old["files"] if old["files"][k]["sha256"] != new["files"][k]["sha256"]]
        print("identical" if not bad else f"DIFFERENT: {bad}")
        sys.exit(1 if bad else 0)
    s = write(a.out)
    for k, v in s["files"].items():
        print(f"{k:13s} {v['rows']:6d} rows  langs={len(v['per_lang'])}  {v['per_kind']}")


if __name__ == "__main__":
    main()
