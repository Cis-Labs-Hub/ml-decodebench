#!/bin/bash
# ML-DecodeBench chain on one GPU machine (vLLM 0.34.0 in the active environment or $VENV, Qwen/Qwen3.8-27B-FP8
# @c3a462c downloaded on first use). Run it from a copy of this repository with data/*.jsonl built (build_data.py).
#
#   bash run_probe.sh >> decodebench.log 2>&1                 # full run
#   SMOKE=1 bash run_probe.sh >> decodebench_smoke.log 2>&1   # 3 languages x 4 inputs per task, pp0.0 + pp1.5
#                                                             # (+ the lcpp64 processor condition, to exercise it)
# Resumable: every (task, condition) is one file, skipped when present; rerun after an interruption to continue.
# Markers: "=== [time] stage", STAGE_FAILED <stage> (the chain still salvages metrics, report and tarball),
# ALL_DONE (nothing failed) or FINISHED_WITH_FAILURES [...].
# Overrides: CONDS, TASKS, LANGS, LIMIT, GEN_TIMEOUT (s), SD_EXTRA (JSON vllm.LLM kwargs), MAX_NUM_SEQS, VENV, CUDA_HOME.
set -o pipefail
SD=${SD:-$(cd "$(dirname "$(readlink -f "$0")")" && pwd)}
cd "$SD" || { echo "STAGE_FAILED cd $SD"; exit 1; }
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.0}
export PATH=$CUDA_HOME/bin:$HOME/.local/bin:$PATH
export HF_XET_HIGH_PERFORMANCE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$SD${PYTHONPATH:+:$PYTHONPATH}"   # sd_logits must import in vLLM's engine-core process
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate" || { echo "STAGE_FAILED venv"; exit 1; }; fi

MODEL=Qwen/Qwen3.8-27B-FP8
REV=c3a462cc3d38cf351f3b26cbd763469eeb74ef81
CONDS=${CONDS:-pp0.0,pp1.5,pp1.0,pp0.5,pp2.0,lcpp64-pp1.5}
TASKS=${TASKS:-chat,mt,mgsm}
LANGS=${LANGS:-}
LIMIT=${LIMIT:-0}
R=$SD/results; W=$SD/work; GEN_TIMEOUT=${GEN_TIMEOUT:-19800}
if [ "$SMOKE" = 1 ]; then
  CONDS=${SMOKE_CONDS:-pp0.0,pp1.5,lcpp64-pp1.5}; LANGS=en,zh,bn; LIMIT=4
  R=$SD/results_smoke; W=$SD/work_smoke; GEN_TIMEOUT=2700
fi
stamp(){ echo "=== [$(date '+%F %T')] $*"; }
FAILED=""
fail(){ echo "STAGE_FAILED $1"; FAILED="$FAILED $1"; }

stamp "start smoke=${SMOKE:-0} conds=$CONDS tasks=$TASKS langs=${LANGS:-all} limit=$LIMIT"
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.version.cuda)"
python -c "import vllm, sys; sys.exit(0 if vllm.__version__.startswith('0.34.0') else 1)" \
  || { fail "vllm-version (need 0.34.0)"; exit 1; }

stamp "deps"
# pandas / pyarrow are not part of a plain vLLM install
python -c "import sacrebleu, fasttext, pandas, pyarrow" 2>/dev/null || uv pip install -q "sacrebleu==2.5.1" "fasttext==0.9.3" pandas pyarrow 2>&1 | tail -2 \
  || pip install -q "sacrebleu==2.5.1" "fasttext==0.9.3" pandas pyarrow 2>&1 | tail -2
python -c "import sacrebleu, fasttext, pandas, pyarrow; print('sacrebleu', sacrebleu.__version__)" || fail deps

stamp "test_cpu"
python test_cpu.py | tail -n 3 || { fail test_cpu; exit 1; }
for f in chat_prompts mgsm translation; do [ -s data/$f.jsonl ] || { fail "data/$f.jsonl missing"; exit 1; }; done

stamp "gen+score"
timeout "$GEN_TIMEOUT" python run_gen.py --model "$MODEL" --revision "$REV" --data data --work "$W" --out "$R" \
  --tasks "$TASKS" --conds "$CONDS" --langs "$LANGS" --limit "$LIMIT" --max-num-seqs "${MAX_NUM_SEQS:-256}" \
  ${SD_EXTRA:+--extra "$SD_EXTRA"} || fail "gen rc=$?"
pkill -9 -f EngineCore 2>/dev/null; sleep 3
nvidia-smi --query-gpu=memory.used --format=csv,noheader

stamp "metrics"
python metrics.py --results "$R" --work "$W" || fail metrics

stamp "analyze"
python analyze.py --results "$R" --out "$R/report" | tail -n 30 || fail analyze

stamp "tarball"
cp "$W"/prepare.json "$R"/ 2>/dev/null
tar czf "$SD/$(basename "$R").tgz" --exclude "*.tmp*" -C "$SD" "$(basename "$R")" "$(basename "$W")" && \
  ls -la "$SD/$(basename "$R").tgz" || fail tarball
if [ -z "$FAILED" ]; then stamp "ALL_DONE"; else stamp "FINISHED_WITH_FAILURES [${FAILED# }]"; fi
