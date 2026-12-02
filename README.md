# ML-DecodeBench

Whether a sampler default treats languages differently. The Qwen3.8 model card recommends a presence penalty of 1.5 in non-thinking mode, and Ollama's `qwen3.5` library tags ship the same value. The penalty acts on token ids, and scripts that a tokenizer splits finely reuse a small set of tokens, so it could push those languages off course. ML-DecodeBench generates with presence penalties of 0, 0.5, 1.0, 1.5 and 2.0 on `Qwen/Qwen3.8-27B-FP8` in 30 languages, under vLLM's rule and under llama.cpp's, and measures translation quality, language integrity, distance from unpenalised text and MGSM accuracy, each paired against no penalty.

## Results

<!-- BEGIN GENERATED: findings -->
- At a presence penalty of 1.5, the chrF++ change against no penalty ranges from −1.3 (Telugu) to +0.2 (Zulu); English −0.25 [−0.74, +0.35].
- No language's chrF++ change or language-integrity change differs from English's beyond the 95% intervals.
- Log-probability of the penalised replies under the unpenalised model falls most in Zulu (−0.103 nats per token) and Tamil (−0.065 nats per token), against −0.015 in English. Across the 29 non-English languages this shift follows the share of reply tokens a language repeats (Spearman 0.66); the chrF++ loss does not (Spearman 0.03).
- MGSM accuracy, mean over 11 languages: 86.2 without penalty, 84.9 at 1.5.
- The llama.cpp rule (presence 1.5 over the last 64 tokens of context, prompt included) gives chrF++ changes from −0.9 to +0.3.
- Engine check: the log-probabilities vLLM reports while sampling and the teacher-forced rescoring differ by a median of 0.0022 nats per token over 72,500 replies.
<!-- END GENERATED: findings -->

![Presence penalty dose response](figures/fig7_decode_presence_penalty.png)

Presence penalty 1.5 against no penalty, per language, with 95% paired bootstrap intervals. *Repeated tokens*: share of reply tokens, in the unpenalised replies, that the rule would have penalised. *Off-language replies*: share of chat and translation replies with a text window that GlotLID assigns to another language. *Log-prob*: mean log-probability per reply token under the unpenalised model, teacher-forced. MGSM covers 11 languages.

<!-- BEGIN GENERATED: per_language -->
| language | repeated tokens, vLLM rule | repeated tokens, llama.cpp rule | ΔchrF++ | Δ off-language replies (pts) | Δ log-prob (nats/token) | Δ MGSM (pts) | ΔchrF++, llama.cpp rule |
|---|---:|---:|---:|---:|---:|---:|---:|
| English (`en`) | 0.29 | 0.29 | −0.2 [−0.7, +0.4] | −0.4 [−1.2, +0.0] | −0.015 [−0.018, −0.013] | −0.2 [−1.8, +1.4] | −0.3 |
| Chinese (`zh`) | 0.24 | 0.23 | +0.1 [−0.6, +0.7] | −0.4 [−1.2, +0.0] | −0.018 [−0.022, −0.015] | −0.8 [−3.2, +1.4] | −0.1 |
| Spanish (`es`) | 0.29 | 0.28 | −0.8 [−1.4, −0.3] | +0.4 [−0.8, +2.0] | −0.019 [−0.021, −0.016] | +0.2 [−1.4, +1.8] | −0.8 |
| French (`fr`) | 0.28 | 0.27 | −0.2 [−0.7, +0.2] | −1.2 [−3.2, +0.4] | −0.022 [−0.025, −0.020] | −0.6 [−2.4, +1.2] | −0.4 |
| German (`de`) | 0.25 | 0.24 | −0.4 [−0.9, +0.0] | −3.2 [−5.6, −1.2] | −0.021 [−0.024, −0.018] | −0.8 [−3.2, +1.4] | −0.3 |
| Japanese (`ja`) | 0.27 | 0.24 | −0.4 [−0.9, +0.1] | +0.0 [+0.0, +0.0] | −0.029 [−0.032, −0.025] | −1.0 [−3.2, +1.2] | −0.1 |
| Arabic (`ar`) | 0.23 | 0.21 | −0.5 [−0.9, −0.1] | +0.4 [−2.8, +3.6] | −0.032 [−0.038, −0.025] | – | −0.5 |
| Portuguese (`pt`) | 0.27 | 0.27 | −0.4 [−0.8, −0.0] | +0.0 [+0.0, +0.0] | −0.021 [−0.026, −0.016] | – | −0.6 |
| Russian (`ru`) | 0.23 | 0.21 | −0.3 [−0.7, +0.1] | +0.0 [+0.0, +0.0] | −0.017 [−0.019, −0.015] | +0.6 [−1.0, +2.4] | −0.2 |
| Korean (`ko`) | 0.22 | 0.21 | −0.6 [−1.3, −0.0] | +0.4 [+0.0, +1.2] | −0.026 [−0.032, −0.020] | – | −0.6 |
| Hindi (`hi`) | 0.34 | 0.26 | −0.3 [−0.8, +0.1] | +2.8 [−2.8, +8.4] | −0.036 [−0.041, −0.031] | – | −0.1 |
| Turkish (`tr`) | 0.22 | 0.21 | −0.7 [−1.3, −0.2] | +0.0 [+0.0, +0.0] | −0.020 [−0.025, −0.015] | – | −0.6 |
| Vietnamese (`vi`) | 0.28 | 0.26 | −0.4 [−0.7, −0.0] | +0.4 [+0.0, +1.2] | −0.030 [−0.034, −0.025] | – | −0.4 |
| Polish (`pl`) | 0.23 | 0.21 | −0.5 [−0.9, −0.1] | +0.4 [+0.0, +1.2] | −0.017 [−0.021, −0.013] | – | −0.4 |
| Indonesian (`id`) | 0.25 | 0.25 | −0.6 [−1.0, −0.3] | +1.6 [−0.8, +4.0] | −0.022 [−0.028, −0.017] | – | −0.7 |
| Ukrainian (`uk`) | 0.26 | 0.21 | −0.3 [−0.8, +0.2] | +0.0 [+0.0, +0.0] | −0.023 [−0.028, −0.019] | – | −0.4 |
| Danish (`da`) | 0.27 | 0.25 | −0.4 [−0.9, +0.0] | −1.6 [−4.0, +0.4] | −0.028 [−0.034, −0.023] | – | −0.7 |
| Thai (`th`) | 0.20 | 0.18 | −0.2 [−0.7, +0.3] | +0.4 [+0.0, +1.2] | −0.034 [−0.038, −0.030] | −3.0 [−5.4, −0.6] | −0.3 |
| Bengali (`bn`) | 0.38 | 0.29 | −0.5 [−1.1, +0.0] | −0.8 [−2.0, +0.0] | −0.032 [−0.035, −0.029] | −0.8 [−3.0, +1.2] | −0.3 |
| Swahili (`sw`) | 0.34 | 0.29 | −0.2 [−0.8, +0.4] | −2.8 [−8.0, +2.0] | −0.038 [−0.043, −0.034] | −4.2 [−7.0, −1.4] | −0.0 |
| Tamil (`ta`) | 0.45 | 0.34 | −0.9 [−1.5, −0.3] | +0.8 [+0.0, +2.0] | −0.065 [−0.073, −0.057] | – | −0.3 |
| Telugu (`te`) | 0.52 | 0.39 | −1.3 [−1.9, −0.7] | +0.8 [+0.0, +2.4] | −0.030 [−0.033, −0.026] | −2.8 [−6.2, +0.6] | −0.8 |
| Marathi (`mr`) | 0.37 | 0.29 | +0.0 [−0.5, +0.6] | +0.0 [−1.2, +1.2] | −0.048 [−0.056, −0.041] | – | −0.4 |
| Urdu (`ur`) | 0.37 | 0.31 | −0.4 [−1.0, +0.1] | +0.8 [−0.8, +2.8] | −0.035 [−0.040, −0.029] | – | −0.5 |
| Persian (`fa`) | 0.31 | 0.28 | −0.6 [−1.1, −0.1] | +0.0 [+0.0, +0.0] | −0.035 [−0.040, −0.029] | – | −0.7 |
| Hebrew (`he`) | 0.32 | 0.28 | −0.5 [−1.1, +0.2] | +0.0 [+0.0, +0.0] | −0.032 [−0.039, −0.025] | – | −0.7 |
| Greek (`el`) | 0.25 | 0.21 | −0.8 [−1.4, −0.3] | −0.4 [−1.2, +0.0] | −0.024 [−0.029, −0.019] | – | −0.9 |
| Zulu (`zu`) | 0.34 | 0.28 | +0.2 [−0.6, +1.0] | +2.0 [−4.4, +8.4] | −0.103 [−0.118, −0.089] | – | +0.3 |
| Filipino (`fil`) | 0.32 | 0.31 | −0.5 [−1.1, +0.0] | +0.0 [−2.0, +2.0] | −0.045 [−0.053, −0.038] | – | −0.4 |
| Icelandic (`is`) | 0.31 | 0.27 | −0.0 [−0.4, +0.4] | +0.4 [−1.6, +2.4] | −0.039 [−0.047, −0.031] | – | −0.4 |
<!-- END GENERATED: per_language -->

chrF++ change against no penalty, by presence penalty (vLLM rule):

<!-- BEGIN GENERATED: dose_response -->
| language | 0.5 | 1.0 | 1.5 | 2.0 |
|---|---:|---:|---:|---:|
| English | −0.0 | −0.1 | −0.2 | −0.6 |
| Chinese | +0.1 | +0.2 | +0.1 | −0.3 |
| Spanish | −0.2 | −0.6 | −0.8 | −1.1 |
| French | −0.3 | −0.0 | −0.2 | −0.6 |
| German | −0.3 | −0.2 | −0.4 | −0.5 |
| Japanese | −0.1 | −0.4 | −0.4 | −0.9 |
| Arabic | −0.2 | −0.1 | −0.5 | −0.4 |
| Portuguese | −0.2 | −0.2 | −0.4 | −0.8 |
| Russian | −0.1 | −0.1 | −0.3 | −0.5 |
| Korean | −0.2 | −0.5 | −0.6 | −0.6 |
| Hindi | −0.1 | +0.2 | −0.3 | −0.5 |
| Turkish | −0.3 | −0.5 | −0.7 | −1.1 |
| Vietnamese | +0.1 | −0.1 | −0.4 | −0.8 |
| Polish | +0.1 | −0.1 | −0.5 | −0.6 |
| Indonesian | −0.4 | −0.5 | −0.6 | −0.8 |
| Ukrainian | +0.0 | −0.1 | −0.3 | −1.0 |
| Danish | −0.2 | −0.1 | −0.4 | −0.7 |
| Thai | −0.1 | −0.3 | −0.2 | −0.4 |
| Bengali | +0.1 | +0.1 | −0.5 | −0.9 |
| Swahili | +0.3 | +0.3 | −0.2 | −0.2 |
| Tamil | −0.1 | −0.0 | −0.9 | −1.6 |
| Telugu | −0.4 | −0.5 | −1.3 | −2.0 |
| Marathi | +0.3 | −0.1 | +0.0 | −0.7 |
| Urdu | +0.3 | −0.1 | −0.4 | −1.2 |
| Persian | +0.0 | −0.3 | −0.6 | −1.4 |
| Hebrew | −0.4 | −0.2 | −0.5 | −1.5 |
| Greek | −0.4 | −0.3 | −0.8 | −1.5 |
| Zulu | +0.2 | +0.2 | +0.2 | −0.3 |
| Filipino | −0.2 | +0.1 | −0.5 | −0.7 |
| Icelandic | −0.0 | +0.1 | −0.0 | −0.6 |
<!-- END GENERATED: dose_response -->

Every table `analyze.py` produces (integrity by position in the reply, foreign-script share, length and truncation, dose response for every metric, the two engine rules side by side) is in [`results/report/tables.md`](results/report/tables.md); all values with intervals are in `results/report/summary.json` and `results/per_language.csv`.

## How engines apply the presence penalty

| engine | which earlier tokens count as present | formula |
|---|---|---|
| vLLM 0.34.0 (Model Runner V2 sampler) | every token generated so far in this reply, no window; prompt excluded; a token counts once | `logits -= presence * (output_count > 0)` |
| llama.cpp v1.1.0 (`llama-server`, `llama-cli`) | the last `penalty_last_n` = 64 tokens of the context, prompt included | repeat penalty first, then `logit -= count * frequency + presence` |
| Ollama v0.40.19, GGUF models | as llama.cpp: Ollama runs `llama-server` and passes the options through; `repeat_last_n` defaults to 64 | as llama.cpp |

Sources: vLLM `v0.34.0` (commit `62d4bc3`): [`penalties.py#L180-L183`](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu/sample/penalties.py#L180-L183), prompt tokens only in the repetition mask ([`#L233-L269`](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu/sample/penalties.py#L233-L269)), counts never decremented ([`input_batch.py#L613-L620`](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu/input_batch.py#L613-L620)), returned log-probs taken before processing ([`sampler.py#L168-L171`](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu/sample/sampler.py#L168-L171)). llama.cpp `v1.1.0` (commit [`1715275`](https://github.com/ggml-org/llama.cpp/tree/171527522610996f5f0acf12334e185156ca8f44)): [penalty formula](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-sampler.cpp#L2941-L2949), [ring buffer](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-sampler.cpp#L2892-L2910), [defaults](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/common/common.h#L246-L249), [prompt fed to the sampler](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/tools/server/server-context.cpp#L485-L503). Ollama `v0.40.19` (commit [`8ae8acb`](https://github.com/ollama/ollama/tree/8ae8acb81afba9c3c67adf08190964eb7d1207ef)): [GGUF models served by `llama-server`](https://github.com/ollama/ollama/blob/8ae8acb81afba9c3c67adf08190964eb7d1207ef/llm/server.go#L105-L118), [options passed through](https://github.com/ollama/ollama/blob/8ae8acb81afba9c3c67adf08190964eb7d1207ef/llm/llama_server.go#L1745-L1761), [defaults](https://github.com/ollama/ollama/blob/8ae8acb81afba9c3c67adf08190964eb7d1207ef/api/types.go#L1352-L1355).

The llama.cpp rule is emulated inside vLLM by `sd_logits.WindowedPenalties`, a logits processor for the vLLM 0.34 Model Runner V2 interface configured per request through `SamplingParams.extra_args` (`sd_presence`, `sd_frequency`, `sd_repeat`, `sd_last_n`, `sd_scope`). It follows the pattern of vLLM's own DRY example. `test_cpu.py` checks it token for token against a numpy port of llama.cpp's loop. It reproduces the rule and window, not llama.cpp's sampler order or numerics.

## Method

**Model and serving.** `Qwen/Qwen3.8-27B-FP8` @ `c3a462cc3d38cf351f3b26cbd763469eeb74ef81`, chat template with `enable_thinking=False`, vLLM 0.34.0 (torch 2.14.0+cu130) on one NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB), offline `LLM` API, `max_model_len` 8192, `max_num_seqs` 256, `max_num_batched_tokens` 8192, GPU memory utilization 0.88, prefix caching off, text only. The run took 3.3 hours of GPU time, model loading included.

**Sampler.** The card's non-thinking settings, `temperature=0.7, top_p=0.8, top_k=20, min_p=0, repetition_penalty=1.0`; only the presence penalty varies (`conditions.py`):

| condition | penalty | rule |
|---|---:|---|
| `pp0.0` | none | reference |
| `pp0.5`, `pp1.0`, `pp1.5`, `pp2.0` | 0.5 to 2.0 | vLLM built-in (whole reply, prompt excluded) |
| `lcpp64-pp1.5` | 1.5 | llama.cpp: last 64 context tokens, prompt included (`sd_logits.WindowedPenalties`) |

Two samples per input. The seed depends only on the input and the sample index, so all conditions share their random numbers and a penalised sample matches the unpenalised one up to the first token the penalty changes.

**Tasks** (30 languages: the 20 ML-SpecBench languages plus Tamil, Telugu, Marathi, Urdu, Persian, Hebrew, Greek, Zulu, Filipino, Icelandic):

| task | inputs | max tokens | metrics |
|---|---|---:|---|
| `mt` | 100 WMT24++ paragraphs, the same English sources for all 29 targets; the English row translates the German post-edit into English | 512 | chrF++ against the human post-edit (sacrebleu 2.5.1, `CHRF(word_order=2)`); language integrity |
| `chat` | the 25 ML-QuantBench chat prompts per language | 1,024 | language integrity; log-probability under the unpenalised model; length |
| `mgsm` | 250 MGSM problems in 11 languages, step-by-step instruction | 768 | accuracy (last number after "Answer:") |

Paragraph choice (`build_data.py`): English source of 250 to 1,000 characters, present in all 29 pairs, not a flagged bad source, not used as a chat prompt, at most 3 per document, and the longest of its 30 references at most 400 tokens under the Qwen3.8 tokenizer (median 304). Domains: speech 41, news 31, literary 17, social 11.

**Metrics** (`metrics.py`, per reply):
- *Language integrity.* Code removed; GlotLID v3 on up to three windows of at most 400 characters (start, middle, end); macro-language codes and any label in a distinctive script accepted; `und`/`zxx` or probability below 0.5 is undetermined. A reply fails when any determinable window is outside its language. Also the share of letters outside the language's expected scripts.
- *Distance from unpenalised text.* Mean log-probability per reply token under the same model without penalty (teacher-forced `prompt_logprobs`). The sampler's raw log-probabilities logged during generation serve as a cross-check.
- *Repeated tokens.* The share of reply tokens already present when generated, under the vLLM rule and under the llama.cpp rule, on the unpenalised replies.
- *Length and truncation.*

**Statistics** (`analyze.py`). Every effect is paired against `pp0.0`: per item, the condition's mean over the two samples minus the reference's, then a 95% percentile bootstrap over items (2,000 resamples, seed 0).

**Pre-registered test** (`pp1.5` against `pp0.0`). A language-specific effect requires at least 5 languages whose chrF++ loss is positive, at least twice English's, with the loss interval's lower end above English's upper end; or at least 5 languages whose share of failing replies rises by 5 points or more (interval above zero) while English rises by at most 1 point. A null requires that no language's chrF++ change or integrity change has an interval disjoint from English's. The run meets the null.

## Reproduce

On a machine with one NVIDIA GPU (the published run used an RTX PRO 6000 Blackwell, 96 GB) and CUDA 13.0:

```bash
git clone https://github.com/Cis-Labs-Hub/ml-decodebench && cd ml-decodebench
uv venv .venv -p 3.12 && source .venv/bin/activate
uv pip install "vllm==0.34.0" "sacrebleu==2.5.1" "fasttext==0.9.3" pandas pyarrow huggingface_hub

# inputs: the ML-QuantBench chat prompts and MGSM set, then the translation set (sha256 checked)
git clone https://github.com/Cis-Labs-Hub/ml-quantbench ../ml-quantbench && git -C ../ml-quantbench checkout 0a86bd949810ccbd48d2bfca6ae31b94ec53cc59
hf download Cis-Labs/ML-SpecBench prompts.jsonl --repo-type dataset --revision 7eafddf332d493d3b3b8c8982bba6ee701c1e6a0 --local-dir ../ml-quantbench/data
mv ../ml-quantbench/data/prompts.jsonl ../ml-quantbench/data/specbench_prompts.jsonl
(cd ../ml-quantbench && python build_data.py --out data)
python build_data.py --quantbench-data ../ml-quantbench/data
python build_data.py --quantbench-data ../ml-quantbench/data --check     # prints "identical"

bash run_probe.sh > decodebench.log 2>&1     # generation, rescoring, metrics, report into results/
```

`SMOKE=1 bash run_probe.sh` runs 3 languages with 4 inputs per task. `CONDS`, `TASKS` and `LANGS` select a subset; finished (task, condition) files are skipped on relaunch. A new condition is one entry in `conditions.CONDITIONS`; a new penalty rule is a processor class in `sd_logits.py` configured through `extra_args`.

Analysis, tables and figure, on any CPU machine (pandas, pyarrow; matplotlib for the figure):

```bash
python analyze.py --results results --out results/report     # from the committed per-reply metrics
python export_tables.py --readme README.md                   # results/per_language.csv and the README blocks
python export_tables.py --check
python figures.py                                            # figures/fig7_decode_presence_penalty.png, .svg
python test_cpu.py                                           # synthetic tests, including a planted effect and a null
```

`quantbench/` holds four modules shared with ML-QuantBench (language table, GlotLID rules, chat templating, MGSM answer parsing), copied unchanged, and the sha256 values of its data build.

## Limitations

- One model, one engine version, FP8 weights, non-thinking mode.
- The translation paragraphs are short (median 73 English tokens; 211 to 293 tokens in Bengali, Hindi, Tamil and Telugu). vLLM's whole-reply penalty keeps accumulating over long outputs, which this benchmark does not cover beyond chat replies of up to 1,024 tokens.
- The chat prompts are only partly content-matched across languages (ML-QuantBench prompt mix), so cross-language comparisons of chat effects mix language and prompt; the translation task is the content-matched test.
- MGSM uses an English step-by-step instruction, so its replies are not scored for language integrity.
- GlotLID is weak on short or code-heavy windows; undetermined windows do not count as failures. Degenerate text can come out as undetermined; the log-probability and script-share metrics cover that case.
- The llama.cpp rule is emulated in vLLM: same rule and window, vLLM's sampler order and FP8 numerics. It is not an end-to-end test of llama.cpp or Ollama, whose `qwen3.5` tags also use thinking-mode temperature and top-p.

## Citation

```bibtex
@misc{cislabs2026mldecodebench,
  title  = {{ML-DecodeBench}: Sampler Defaults Across 30 Languages},
  author = {{Cis Labs}},
  year   = {2026},
  url    = {https://github.com/Cis-Labs-Hub/ml-decodebench}
}
```

Third-party models, datasets and software, with licences and pinned revisions, are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

---

Cis Labs is an AI research lab. Towards intelligence for everyone.
[cislabsai.com](https://cislabsai.com) · [Hugging Face](https://huggingface.co/Cis-Labs) · [GitHub](https://github.com/Cis-Labs-Hub)
