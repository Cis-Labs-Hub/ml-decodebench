# Results

| file | contents |
|---|---|
| `metrics/<task>__<condition>.parquet` | one row per reply (2 samples per input): length, truncation, raw and rescored log-probability, repeated-token shares under both rules, chrF++ (`mt`), MGSM correctness (`mgsm`; the parsed answer is not stored), GlotLID labels and integrity per window and foreign-script share (`chat`, `mt`). No reply text. |
| `report/tables.md`, `report/summary.json` | every table and value of `analyze.py`, computed from `metrics/` |
| `per_language.csv` | flat export of `report/summary.json`, one row per condition and language (`export_tables.py`) |
| `readme_tables.md` | the generated blocks of the main README (`export_tables.py --check` compares them) |
| `meta.json`, `prepare.json` | run settings, software versions, GPU, timings, input counts |

`python analyze.py --results results --out results/report` regenerates the report from `metrics/`; `tables.md` is
reproduced byte for byte, and the Spearman values in `summary.json` agree to within 1e-15 across pandas versions.
Generated text and token ids (`gen/`, `score/`) are not included.
