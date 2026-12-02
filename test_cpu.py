"""CPU tests for ML-DecodeBench: no GPU, no model, no vLLM (stubbed), synthetic outputs.

  python3 test_cpu.py

  1. data files: 100 WMT24++ items per language, identical item set across the 30 languages, hashes match
  2. conditions: the pp1.5 condition is exactly the Qwen3.8 card's non-thinking sampler
  3. exposure (metric d): hand cases + brute force, and consistency with the processor's window
  4. sd_logits.WindowedPenalties.apply (torch on CPU, vLLM interfaces stubbed) == numpy reference of llama.cpp's rule
  5. metrics: script shares, code stripping, LID windows (stub predictor), MGSM parsing, chrF++ (if sacrebleu exists)
  6. end to end on synthetic gen/score files: metrics.response_metrics -> analyze, with a planted effect that must be
     detected (GO via both criteria) and a null where every language behaves like English (must be NO-GO)
Optional dependencies (sacrebleu, fasttext) are only exercised when importable; run_probe.sh installs them.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE / "quantbench"))
import analyze  # noqa: E402
import conditions as C  # noqa: E402
import metrics  # noqa: E402
from langs import CODES, INFO  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}")
    if not cond:
        FAILS.append(name)


def skip(name, why):
    print(f"[SKIP] {name}: {why}")


# ----------------------------------------------------------------------------- 1. data
def test_data():
    d = HERE / "data"
    if not (d / "translation.jsonl").exists():
        skip("data", "data/*.jsonl not built (python3 build_data.py)")
        return
    stats = json.loads((d / "data_stats.json").read_text())
    for name, v in stats["files"].items():
        check(f"data {name} sha256", hashlib.sha256((d / f"{name}.jsonl").read_bytes()).hexdigest() == v["sha256"])
    tr = [json.loads(l) for l in open(d / "translation.jsonl", encoding="utf-8")]
    by = {}
    for r in tr:
        by.setdefault(r["lang"], set()).add(r["item"])
    check("mt: 30 languages x 100 items", len(by) == 30 and all(len(v) == 100 for v in by.values()))
    check("mt: same items in every language", len(set(map(frozenset, by.values()))) == 1)
    check("mt: English row is German->English", all(r["direction"] == "de->en" for r in tr if r["lang"] == "en"))
    check("mt: refs fit 400 tokens", max(r["max_ref_tokens_all_langs"] for r in tr) <= 400)


# ----------------------------------------------------------------------------- 2. conditions
def test_conditions():
    kw = C.sampling_kwargs("pp1.5")
    card = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0)
    check("pp1.5 == card non-thinking sampler", kw == card, kw)
    w = C.sampling_kwargs("lcpp64-pp1.5")
    check("lcpp64: built-in presence off, processor on", w["presence_penalty"] == 0.0 and w["extra_args"]["sd_presence"] == 1.5)
    check("ORDER starts with the GO pair", C.ORDER[:2] == [C.REFERENCE, C.TARGET])
    check("only the presence penalty differs", all({k: v for k, v in C.sampling_kwargs(c).items()
                                                     if k not in ("presence_penalty", "extra_args")} == C.BASE
                                                    for c in C.CONDITIONS))


# ----------------------------------------------------------------------------- 3. exposure
def brute_exposure(prompt, out, last_n, scope_output):
    ctx = list(prompt) + list(out)
    P, hits = len(prompt), 0
    for i, t in enumerate(out):
        cur = P + i
        start = P if scope_output else 0
        lo = start if last_n < 0 else max(start, cur - last_n)
        hits += t in ctx[lo:cur]
    return hits / len(out)


def test_exposure():
    check("vLLM rule: repeats within reply", metrics.exposure([1, 2], [3, 3, 4, 3], -1, True) == 0.5)
    check("vLLM rule ignores prompt", metrics.exposure([3, 4], [3, 4], -1, True) == 0.0)
    check("lcpp rule counts prompt", metrics.exposure([3, 4], [3, 4], 64, False) == 1.0)
    check("lcpp window slides", metrics.exposure([5], [1, 2, 3, 1], 2, False) == 0.0)
    rng = np.random.default_rng(0)
    ok = True
    for _ in range(300):
        p = rng.integers(0, 12, rng.integers(0, 30)).tolist()
        o = rng.integers(0, 12, rng.integers(1, 40)).tolist()
        for ln, so in ((-1, True), (64, False), (5, False), (5, True), (-1, False)):
            ok &= math.isclose(metrics.exposure(p, o, ln, so), brute_exposure(p, o, ln, so))
    check("exposure == brute force (300 random cases x 5 rules)", ok)


# ----------------------------------------------------------------------------- 4. processor
def stub_vllm():
    import torch

    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    class SamplingParams:
        def __init__(self, extra_args=None):
            self.extra_args = extra_args

    class LogitsProcessor:
        def __init__(self, *a, **k):
            pass

    for n in ("vllm", "vllm.v1", "vllm.v1.worker", "vllm.v1.worker.gpu", "vllm.v1.worker.gpu.sample", "vllm.utils"):
        mod(n)
    mod("vllm.sampling_params", SamplingParams=SamplingParams)
    mod("vllm.v1.worker.gpu.sample.logits_processor", LogitsProcessor=LogitsProcessor, LogitsContext=object,
        LogitsProcRequestState=object)
    mod("vllm.utils.torch_utils",
        async_tensor_h2d=lambda data, device=None, dtype=None: torch.as_tensor(np.asarray(data), device=device))
    return SamplingParams


def test_processor():
    try:
        import torch
    except ImportError:
        skip("processor", "torch not installed")
        return
    saved = {k: v for k, v in sys.modules.items() if k == "vllm" or k.startswith("vllm.")}
    SP = stub_vllm()
    import importlib
    sd = importlib.import_module("sd_logits")
    rng = np.random.default_rng(1)
    V, R, maxlen = 50, 6, 200
    cfg = types.SimpleNamespace(speculative_config=None)
    all_ids = torch.zeros(R, maxlen, dtype=torch.int32)
    prompt_len = np.zeros(R, np.int32)
    rs = types.SimpleNamespace(device=torch.device("cpu"), max_num_reqs=R, vocab_size=V,
                               all_token_ids=types.SimpleNamespace(gpu=all_ids),
                               prompt_len=types.SimpleNamespace(np=prompt_len))
    proc = sd.WindowedPenalties(cfg, rs)
    settings = [dict(sd_presence=1.5, sd_last_n=64, sd_scope="context"),
                dict(sd_presence=1.5, sd_last_n=-1, sd_scope="output"),
                dict(sd_presence=0.7, sd_frequency=0.2, sd_repeat=1.1, sd_last_n=5, sd_scope="context"),
                dict(sd_presence=2.0, sd_last_n=8, sd_scope="output"),
                {},                                                   # inactive request in the same batch
                dict(sd_presence=1.5, sd_last_n=64, sd_scope="context")]
    lens = []
    for slot, s in enumerate(settings):
        P, O = int(rng.integers(3, 80)), int(rng.integers(0, 90))
        ids = rng.integers(0, V, P + O)
        all_ids[slot, :P + O] = torch.as_tensor(ids, dtype=torch.int32)
        prompt_len[slot] = P
        proc.add_request(slot, SP(extra_args=s or None))
        lens.append((P, O, ids))
    batch = np.array([3, 0, 5, 1, 4, 2])  # batch row -> slot, shuffled like the model runner does
    logits = torch.as_tensor(rng.normal(0, 3, (R, V)), dtype=torch.float32)
    before = logits.clone()
    ctx = types.SimpleNamespace(idx_mapping_np=batch,
                                seq_lens_upper_bound_np=np.array([lens[s][0] + lens[s][1] for s in batch]))
    out = proc.apply(logits, ctx).numpy()
    ok = True
    for row, slot in enumerate(batch):
        P, O, ids = lens[slot]
        s = settings[slot]
        ref = sd.reference_penalties(before[row].numpy(), ids.tolist(), P, s.get("sd_presence", 0.0),
                                     s.get("sd_frequency", 0.0), s.get("sd_repeat", 1.0), s.get("sd_last_n", 64),
                                     s.get("sd_scope", "context"))
        ok &= np.allclose(out[row], ref, atol=1e-5)
    check("WindowedPenalties.apply == llama.cpp rule (6 rows, 4 settings, 1 inactive, shuffled batch)", ok)
    # the processor's window and metrics.exposure agree on which tokens are penalised
    P, O, ids = lens[0]
    hit = [int(t) in set(ids[int(sd.window_bounds([P + i], [P], [64], [False])[0]):P + i].tolist())
           for i, t in enumerate(ids[P:])]
    check("window_bounds == metrics.exposure window", O == 0 or math.isclose(
        np.mean(hit), metrics.exposure(ids[:P].tolist(), ids[P:].tolist(), 64, False)))
    bad = 0
    for args in ({"sd_presence": "x"}, {"sd_last_n": -2}, {"sd_scope": "prompt"}, {"sd_typo": 1}):
        try:
            sd.WindowedPenalties.validate_params(SP(extra_args=args))
        except ValueError:
            bad += 1
    check("validate_params rejects bad sd_* args", bad == 4)
    for k in list(sys.modules):
        if k == "vllm" or k.startswith("vllm.") or k == "sd_logits":
            del sys.modules[k]
    sys.modules.update(saved)


# ----------------------------------------------------------------------------- 5. metrics
def stub_predict(text):
    """Toy LID: dominant script decides; Latin text is 'eng' unless it contains Spanish markers."""
    scr = {}
    for ch in text:
        if ch.isalpha():
            s = metrics.script_of(ch)
            scr[s] = scr.get(s, 0) + 1
    if not scr:
        return "zxx_Zxxx", 0.9
    top = max(scr, key=scr.get)
    table = {"Hani": "cmn_Hani", "Beng": "ben_Beng", "Taml": "tam_Taml", "Deva": "hin_Deva", "Cyrl": "rus_Cyrl",
             "Arab": "arb_Arab", "Hang": "kor_Hang", "Thai": "tha_Thai", "Telu": "tel_Telu", "Grek": "ell_Grek",
             "Hebr": "heb_Hebr", "Hira": "jpn_Jpan", "Kana": "jpn_Jpan"}
    if top == "Latn":
        return ("spa_Latn" if "ñ" in text or " el " in text else "eng_Latn"), 0.95
    return table.get(top, "und_Zzzz"), 0.9


def test_metrics():
    f, h = metrics.script_shares("नमस्ते दुनिया hello", "hi")
    check("foreign share: Hindi + 5 Latin letters", abs(f - 5 / 17) < 1e-9, (f, h))   # 12 Deva incl. marks + 5 Latin
    f, h = metrics.script_shares("Hola señor 你好", "es")
    check("Han drift in Spanish counted", abs(h - 2 / 11) < 1e-9 and abs(f - 2 / 11) < 1e-9, (f, h))
    f, _ = metrics.script_shares("日本語のテキストです", "ja")
    check("Japanese kana + kanji all expected", f == 0.0)
    f, _ = metrics.script_shares("Texto ```python\nprint('漢字')\n``` y `código` fin", "es")
    check("code blocks removed before script share", f == 0.0)
    check("no letters -> NaN", math.isnan(metrics.script_shares("123 !!", "en")[0]))
    check("windows: short reply -> none", metrics.windows("ok") == [])
    w = metrics.windows("a" * 100)
    check("windows: medium reply -> one", [p for p, _ in w] == ["start"])
    w = metrics.windows("x" * 1000 + "y" * 1000 + "z" * 1000)
    check("windows: long reply -> start/middle/end, <= 400 chars",
          [p for p, _ in w] == ["start", "middle", "end"] and w[0][1] == "x" * 400 and w[1][1] == "y" * 400
          and w[2][1] == "z" * 400)
    good = "এটি একটি দীর্ঘ বাংলা উত্তর। " * 20
    drift = good + "This part of the answer switched into English and kept going for a while. " * 6
    r = metrics.integrity(good, "bn", stub_predict)
    check("integrity: clean Bengali passes", r["lid_fail"] is False and r["ok_end"] is True)
    r = metrics.integrity(drift, "bn", stub_predict)
    check("integrity: drift at the end detected at 'end' only", r["lid_fail"] and r["ok_start"] and r["ok_end"] is False)
    check("lid rule: Chinese labelled wuu counts (script rule)", metrics.in_language("wuu_Hani", "zh"))
    from qb_vllm import parse_answer
    check("parse 'Answer: 1,234'", parse_answer("so\nAnswer: 1,234") == 1234.0)
    try:
        sc = metrics.chrf_scorer()
        check("chrF++ identical = 100", abs(sc("the cat sat", "the cat sat") - 100) < 1e-6)
        check("chrF++ worse for a worse hypothesis", sc("the cat sat on", "the cat sat on the mat") >
              sc("a dog stood", "the cat sat on the mat"))
    except ImportError:
        skip("chrF++", "sacrebleu not installed (run_probe.sh installs it)")


# ----------------------------------------------------------------------------- 6. end to end
LANGS = ["en", "zh", "es", "hi", "bn", "ta", "te", "ar", "ru"]


def fake_run(root: Path, planted: bool, seed=0):
    """Synthetic gen + score + inputs. planted: 6 languages (not en/es/ru) lose 4 chrF++ points, 12% of their long-form
    replies switch to English at the end, and their log-prob drops more; null: every language behaves like English."""
    rng = np.random.default_rng(seed)
    hit = {"zh", "hi", "bn", "ta", "te", "ar"} if planted else set()
    text_of = {"en": "The answer is clear and complete here. ", "es": "La respuesta es clara y el señor lo sabe. ",
               "ru": "Ответ ясен и полон здесь. ", "zh": "答案很清楚而且完整。", "hi": "उत्तर स्पष्ट और पूर्ण है। ",
               "bn": "উত্তরটি স্পষ্ট এবং সম্পূর্ণ। ", "ta": "பதில் தெளிவாகவும் முழுமையாகவும் உள்ளது. ",
               "te": "సమాధానం స్పష్టంగా మరియు పూర్తిగా ఉంది. ", "ar": "الإجابة واضحة وكاملة هنا. "}
    work, gen, score = root / "work", root / "results" / "gen", root / "results" / "score"
    for d in (work, gen, score):
        d.mkdir(parents=True, exist_ok=True)
    inputs = {t: [] for t in C.TASKS}
    for l in LANGS:
        for i in range(12):
            inputs["chat"].append({"id": f"{l}-chat-{i}", "item": f"{l}-chat-{i}", "lang": l, "task": "chat",
                                   "kind": "chat", "ids": list(range(20))})
        for i in range(40):
            inputs["mt"].append({"id": f"{l}-mt-{i}", "item": f"d:{i}", "lang": l, "task": "mt", "kind": "news",
                                 "ids": list(range(30)), "reference": text_of[l] * 3})
        if l in ("en", "zh", "es", "bn", "te", "ru"):
            for i in range(60):
                inputs["mgsm"].append({"id": f"{l}-mgsm-{i}", "item": str(i), "lang": l, "task": "mgsm",
                                       "kind": "mgsm", "ids": list(range(25)), "gold": 7.0})
    for t, rows in inputs.items():
        with open(work / f"inputs_{t}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    chrf_true = {}
    for cond in ("pp0.0", "pp1.0", "pp1.5"):
        pen = C.PENALTY[cond]
        for t, rows in inputs.items():
            g, s = [], []
            for r in rows:
                for k in range(2):
                    l = r["lang"]
                    strong = l in hit
                    n_out = 60
                    out_ids = rng.integers(0, 40 if strong else 400, n_out).tolist()
                    text = text_of[l] * 12
                    if t in ("chat", "mt") and strong and pen > 0 and rng.random() < 0.12 * pen / 1.5:
                        text += "Then the model kept writing in plain English for the rest of the reply. " * 8
                    base = 60 + 10 * (int(hashlib.sha1(r["item"].encode()).hexdigest(), 16) % 3)
                    loss = (4.0 if strong else 0.5) * pen / 1.5
                    chrf_true[(r["id"], k, cond)] = base - loss + rng.normal(0, 1.0)
                    correct = rng.random() < (0.8 - (0.08 if strong else 0.02) * pen / 1.5)
                    if t == "mgsm":
                        text = f"Steps...\nAnswer: {7 if correct else 8}"
                    lp = -0.3 - (0.15 if strong else 0.03) * pen + rng.normal(0, 0.02)
                    g.append({"id": r["id"], "item": r["item"], "lang": l, "task": t, "kind": r["kind"], "cond": cond,
                              "k": k, "seed": 1, "prompt_len": len(r["ids"]), "out_ids": out_ids, "text": text,
                              "n_tok": n_out, "finish": "stop", "gen_lp": [lp] * n_out})
                    s.append({"id": r["id"], "k": k, "lp": [lp] * n_out, "top1": [True] * n_out})
            pd.DataFrame(g).to_parquet(gen / f"{t}__{cond}.parquet")
            pd.DataFrame(s).to_parquet(score / f"{t}__{cond}.parquet")
    return inputs, chrf_true


def run_pipeline(root: Path, planted: bool):
    inputs, chrf_true = fake_run(root, planted)
    res = root / "results"
    (res / "metrics").mkdir(exist_ok=True)
    for f in sorted((res / "gen").glob("*.parquet")):
        t, cond = f.stem.split("__")
        g = pd.read_parquet(f)
        m = metrics.response_metrics(g, {r["id"]: r for r in inputs[t]}, pd.read_parquet(res / "score" / f.name),
                                     stub_predict, chrf=lambda h, r: 0.0)
        if t == "mt":  # synthetic chrF++ with a known planted loss (the real scorer is tested in test_metrics)
            m["chrf"] = [chrf_true[(i, k, cond)] for i, k in zip(m.id, m.k)]
        m.to_parquet(res / "metrics" / f.name, index=False)
    M = analyze.load_metrics(res)
    return analyze.analyze(M), M


def test_end_to_end():
    with tempfile.TemporaryDirectory() as t:
        (per_cond, ver, mech, eng, conds), M = run_pipeline(Path(t), planted=True)
        per = per_cond["pp1.5"]
        check("planted: verdict GO", ver["verdict"] == "GO", ver["verdict"])
        check("planted: A finds the 6 chrF++ languages", set(ver["A_chrf_langs"]) == {"zh", "hi", "bn", "ta", "te", "ar"},
              ver["A_chrf_langs"])
        check("planted: B finds integrity languages (>= 5)", ver["GO_B"] and len(ver["B_integrity_langs"]) >= 5,
              ver["B_integrity_langs"])
        check("planted: English chrF++ loss ~0.5", abs(ver["english_chrf_loss"][0] - 0.5) < 0.4, ver["english_chrf_loss"])
        check("planted: Bengali chrF++ ~-4", abs(per["bn"]["d_chrf"][0] + 4) < 0.6, per["bn"]["d_chrf"])
        check("planted: drift shows at 'end', not 'start'", per["bn"]["fail_end"] > 5 and per["bn"]["fail_start"] == 0,
              (per["bn"]["fail_start"], per["bn"]["fail_end"]))
        check("planted: log-prob drop larger in Tamil than English",
              per["ta"]["d_lp"][0] < 3 * per["en"]["d_lp"][0] < 0, (per["ta"]["d_lp"], per["en"]["d_lp"]))
        check("planted: mechanism rho > 0.5 (exposure vs chrF++ loss)",
              mech["spearman_exposure_vs_chrf_loss"]["rho"] > 0.5, mech)
        check("planted: dose response monotone (bn chrF++ 1.0 > 1.5)",
              per_cond["pp1.0"]["bn"]["d_chrf"][0] > per_cond["pp1.5"]["bn"]["d_chrf"][0])
        check("engine check computed", eng.get("median_abs_diff", 1) < 1e-9, eng)
        md = analyze.render(per_cond, ver, mech, eng, conds)
        check("render: verdict + per-language rows, no 'nan'", "**GO**" in md and "| Bengali (`bn`) |" in md
              and "nan" not in md)
        json.dumps(analyze.jsonable({"v": ver, "p": per_cond}))
    with tempfile.TemporaryDirectory() as t:
        (per_cond, ver, mech, eng, conds), M = run_pipeline(Path(t), planted=False)
        check("null: verdict NO-GO", ver["verdict"] == "NO-GO", (ver["verdict"], ver["langs_differing_from_english"],
                                                                 ver["A_chrf_langs"], ver["B_integrity_langs"]))
        check("null: no chrF++ or integrity languages", not ver["A_chrf_langs"] and not ver["B_integrity_langs"])


def main():
    test_data()
    test_conditions()
    test_exposure()
    test_processor()
    test_metrics()
    test_end_to_end()
    print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
