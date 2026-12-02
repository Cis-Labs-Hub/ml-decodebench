# Third-party notices

The code in this repository is released under Apache-2.0 (see `LICENSE`). It downloads, but does not redistribute,
the models, datasets and software below. Revisions are the ones used for the published results. Licences are as stated
on each model or dataset card at the pinned revision, or in the software repository's licence file.

## Models

| model | revision | licence | role |
|---|---|---|---|
| [`Qwen/Qwen3.8-27B-FP8`](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) | `c3a462cc3d38cf351f3b26cbd763469eeb74ef81` | Apache-2.0 | generation and rescoring; its tokenizer filters the translation paragraphs by length |
| [`cis-lmu/glotlid`](https://huggingface.co/cis-lmu/glotlid) `model_v3.bin` | `e9592e0a9bc3b6f2a946de94faaa188d1dd6f522` | Apache-2.0 plus notices (see the repository's LICENSE) | language identification of replies |

## Data (`build_data.py`)

`data/*.jsonl` are rebuilt from these releases and are not part of this repository. Every row records its source,
item id, dataset revision and licence.

| dataset | revision | licence | used for |
|---|---|---|---|
| [`google/wmt24pp`](https://huggingface.co/datasets/google/wmt24pp) | `fd7405c06494bc66a57b25f55d217a72f96e60dc` | Apache-2.0 | 100 translation paragraphs and their human post-edited references in 30 languages |
| [`juletxara/mgsm`](https://huggingface.co/datasets/juletxara/mgsm) | `b2f13d426afe3be8d69a7e739b36724db8b66bbc` | CC-BY-SA-4.0 (GSM8K, from which MGSM is translated: MIT) | 250 problems in 11 languages, via the ML-QuantBench build |
| ML-QuantBench chat prompts ([`Cis-Labs-Hub/ml-quantbench`](https://github.com/Cis-Labs-Hub/ml-quantbench), sha256 `3ba64272…`) | | per row; see below | 25 chat prompts per language |

The chat prompts come from [`CohereLabs/m-ArenaHard`](https://huggingface.co/datasets/CohereLabs/m-ArenaHard) @
`ab393a96cd0b134a1acfa96e080af31e5e73a393` (Apache-2.0; translations of arena-hard-auto v0.1 prompts, Apache-2.0),
[`CohereLabs/aya_evaluation_suite`](https://huggingface.co/datasets/CohereLabs/aya_evaluation_suite) @
`e69f652e99144bf9e5019caa6c940fa1e9a24ba3` (Apache-2.0; its Dolly subsets derive from
[`databricks/databricks-dolly-15k`](https://huggingface.co/datasets/databricks/databricks-dolly-15k), CC-BY-SA-3.0),
[`CohereLabs/Global-MMLU`](https://huggingface.co/datasets/CohereLabs/Global-MMLU) @
`0e619dbeb34206cd48705a1a0ea7fb21cae09993` (Apache-2.0; MMLU: MIT) and WMT24++.

## Software

| software | version | licence | use |
|---|---|---|---|
| [vLLM](https://github.com/vllm-project/vllm) | 0.34.0 (commit `62d4bc3`) | Apache-2.0 | generation, rescoring, logits-processor interface |
| [sacreBLEU](https://github.com/mjpost/sacrebleu) | 2.5.1 | Apache-2.0 | chrF++ |
| [fastText](https://github.com/facebookresearch/fastText) | 0.9.3 | MIT | runs the GlotLID model |
| [PyTorch](https://github.com/pytorch/pytorch) | 2.14.0+cu130 (installed with vLLM) | BSD-style (see its LICENSE) | runtime; `sd_logits.py` |
| [Transformers](https://github.com/huggingface/transformers), [huggingface_hub](https://github.com/huggingface/huggingface_hub) | as installed with vLLM 0.34.0 | Apache-2.0 | tokenizer and chat template, downloads |
| [NumPy](https://github.com/numpy/numpy), [pandas](https://github.com/pandas-dev/pandas), [PyArrow](https://github.com/apache/arrow), [Matplotlib](https://github.com/matplotlib/matplotlib) | as installed | BSD-3-Clause / BSD-3-Clause / Apache-2.0 / Matplotlib licence (PSF-based) | analysis, tables, figure |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | v1.1.0 (commit `1715275`), source only | MIT | penalty rule reproduced by `sd_logits.WindowedPenalties`; not run |
| [Ollama](https://github.com/ollama/ollama) | v0.40.19 (commit `8ae8acb`), source only | MIT | option handling read from source; not run |
