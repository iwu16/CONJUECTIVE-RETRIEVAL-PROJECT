# interventions/: attention hooks, retrieval heads and the experiment runner

Run every script from the repository root. GPU jobs have a matching `.sbatch` file.

## Reusable tools

| File | What it does |
| --- | --- |
| `hooks.py` | Adds a bias δ to chosen key positions' pre-softmax scores in chosen heads, at chosen query positions, and renormalizes. Also output scaling. Pure tensor functions, unit-tested in `test_hooks.py`. |
| `util.py` | Repository paths, model loading, prompt loading, head-list loading. |
| `select_heads.py` | Retrieval-head score on our prompts: the fraction of correctly answered prompts in which a head's strongest attention at the answer position is on the target value. |
| `mask_heads.py` | Masking test: zeroes a head set's output at the answer position and compares the drop in margin with layer-matched random sets. |
| `heads.py` | Layer-matched random head sets. |
| `diag_heads.py` | Does a head pick a record by its key, or by position (first, last, nearest record)? |
| `diag_semantic_similarity.py` | Within a prompt, does the model prefer distractors whose noun is closer in embedding space to the target's? |
| `validate.py` | Checks the hook against the real model on GPU (scores reproduce attention, achieved sink weight, untouched positions). |
| `benchmark.py` | Throughput per dtype and batch size, and how much bfloat16 moves the measured effects. Rerun before using bfloat16 for larger models. |
| `run.py` | The course project's intervention runner (δ sweep, random heads, non-sink tokens, output scaling, distractor positive control, patching, perplexity). `--parts` selects what to run. |

## Head sets

`head_sets/<model>_final.json`: the course project's retrieval heads (Qwen2.5-1.5B: 18; Llama-3.2-1B: 14). Rule: strongest
attention on the target value in more than 50% of correctly answered low-similarity calibration prompts (N = 8), and the
set must beat all 20 random sets in the masking test.

## Course-project results

`results/` holds the summaries of the sink-intervention experiments, and `figures/` the paper figures
(`figures/make_figures.py` redraws them from `results/final_exp2_agg.json`). The raw parquet files stay on the cluster.
The `analyze_*.py` and `aggregate_final.py` scripts produced these summaries from the raw files.
