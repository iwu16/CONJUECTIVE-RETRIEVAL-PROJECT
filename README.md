# Conjunctive Interference in In-Context Retrieval

Anne Christiono, Peyton Li, Maureen Zhang, Isabella Wu (MIT).

Language models retrieve a record from their context reliably when one word of its key appears in no other record,
but much less reliably when the key is unique only as a combination of words. With the target `blue falcon`:

| Distractors | Example | Qwen2.5-1.5B accuracy |
| --- | --- | --- |
| all share the modifier (`falcon` is unique) | `blue cat`, `blue pear`, ... | no interference, N = 16–40 |
| all share the noun (`blue` is unique) | `red falcon`, `tall falcon`, ... | 93–97%, N = 16–40 |
| some share each word (neither is unique) | `blue cat`, `red falcon`, ... | 60% at N = 16, 38% at N = 40 |

These numbers come from the calibration runs of our course project. A model that scores each record by adding a fixed
weight per matching word predicts that the mixed design is no harder than the harder of the two pure designs, so the
data rule out additive matching. This project tests which non-additive account explains the effect, how general it
is across models and formats, and where in the model it arises.

The hypotheses, cells and decision rules are fixed in [`conj/PREREG.md`](conj/PREREG.md).

## Repository layout

| Directory | Contents |
| --- | --- |
| `conj/` | Pre-registration, design cells (`designs.json`), the candidate accounts as statistical models, power simulations, threshold derivation and frozen predictions for realistic formats. |
| `data/` | Prompt generator (`generate.py`), vocabulary, and the calibration used to choose N. |
| `heads/` | Sink identification, needle-in-a-haystack retrieval scores, and attention capture at the answer position (`exp1_capture.py`). |
| `interventions/` | Attention hooks (add a bias to chosen positions' pre-softmax scores in chosen heads), the experiment runner, task-based retrieval-head selection and masking, head diagnostics, and the final head sets. |
| `analysis/` | Metrics, paired bootstrap statistics, equivalence tests, plots, perplexity and unit tests. |

`data/`, `heads/`, `interventions/` and `analysis/` each have their own README.

### Carried over from the course project

The course project ("Attention Sinks and Interference in In-Context Retrieval") asked whether attention sinks cause or
mitigate retrieval interference. They do not: retrieval heads move attention from the target to the distractors, and
weakening or removing the sink leaves interference unchanged. Its code and results are kept because the new
experiments reuse the same prompts, retrieval heads and hooks, and the sink intervention serves as a baseline.

- Final retrieval heads: `interventions/head_sets/{qwen2.5-1.5b,llama-3.2-1b}_final.json` (18 and 14 heads).
- Sinks and needle heads: `heads/results/<model>/`.
- Calibration: `data/calibration/llama-3.2-1b/` (the Qwen calibration predictions are on the cluster).
- Sink-intervention results and figures: `interventions/results/`, `interventions/figures/`.
- Full history: the course repository, `maureennz/64610-attention-sink-interference`.

## Setup

```bash
pip install -r requirements.txt
```

TransformerLens 4.x is required. Llama models are gated on Hugging Face, so set `HF_TOKEN` with access to them.
The course experiments ran in float32 on a single NVIDIA L40S (48 GB); the `.sbatch` files are the SLURM jobs used on
the MIT Engaging cluster. New models must first be added to `MODELS` in `heads/common.py`, with a pinned revision.

API keys for hosted models go in environment variables or a git-ignored `.env` file, never in the repository.

## Running

Run from the repository root. Prompt files are not committed; they regenerate exactly from the seed.

```bash
# Prompts in the course design (mixed lexical distractors, matched twins, N = 8)
python data/generate.py --model qwen2.5-1.5b --split eval --n-records 8 --pairs 200 \
    --lex-share mixed --low-partner matched --sem-share-modifier

# Calibration grid: unmodified accuracy and margins for N = 4-32 (generator's default design)
sbatch data/run_calibration.sbatch qwen2.5-1.5b
# The same for another design, in its own copy of the repo
sbatch interventions/run_calibration_grid.sbatch <copy_dir> "8 12 16 24" --lex-share mixed --low-partner matched

# Sinks and needle heads for a model
sbatch heads/run_heads.sbatch qwen2.5-1.5b

# Task-based retrieval heads, then the masking test against 20 random head sets
sbatch interventions/run_select_heads.sbatch --model qwen2.5-1.5b \
    --prompts data/prompts/qwen2.5-1.5b/calib_N8.jsonl --conditions low --threshold 0.5 \
    --out interventions/head_sets/qwen2.5-1.5b_final.json
python interventions/mask_heads.py --model qwen2.5-1.5b --prompts data/prompts/qwen2.5-1.5b/calib_N8.jsonl \
    --heads interventions/head_sets/qwen2.5-1.5b_final.json --n-random 20 --out <dir>
```

The generator does not yet build the designed cells in `conj/designs.json`. Its requirements are in Section 2.2 of
`conj/PREREG.md`: explicit counts (k_m, k_n, k_0), a random order of distractor types, a type label for every
record, and the logit of every record's value in the prediction files.

## Tests

```bash
cd analysis && python -m pytest -q
cd interventions && python -m pytest -q test_hooks.py
python -m pytest -q conj/test_hypotheses.py
```

## Conventions

- Work on personal branches and open a pull request into `main`.
- Paper drafts live in Overleaf, not in this repository (`*.tex`, `paper/` and `drafts/` are git-ignored).
- Log every run with its job ID, configuration and git commit.

## License

MIT. See `LICENSE`.
