# Pre-registration: conjunctive interference in in-context retrieval

This document fixes the hypotheses, experimental design, analyses and decision rules before any data from the designed experiments are collected. It will be committed with a timestamp before the first run. After that, any change is recorded under [Deviations](#deviations) with the date and the reason.

Code referenced below is in this folder:

| File | Contents |
|---|---|
| `designs.json` | The cells for Experiment 1 (`cells`) and Experiment 2 (`experiment_2_cells`), and the number of pairs per cell |
| `hypotheses.py` | The three accounts as statistical models, model fitting and comparison, accuracy contrasts, and the logit-gap invariance test |
| `simulate.py` | Model recovery and power for the accuracy analyses |
| `sim_invariance.py` | Power for the logit-gap invariance test |
| `thresholds.py` | Derivation of the decision thresholds from simulated predictions |
| `transfer.py` | Frozen predictions for the realistic formats, and their scoring |
| `test_hypotheses.py` | Unit tests for the analysis code (`python -m pytest conj/test_hypotheses.py`) |

## 1. Research question

Each record in a prompt has a two-word key, a modifier followed by a noun (for example, "blue falcon"). We ask what makes retrieval of a target record fail when other records share words with its key. There are three candidate answers:

1. The model scores each record by adding a fixed weight for each matching word.
2. The weight of a word decreases with the number of records that contain it.
3. Retrieval succeeds when at least one word of the target key appears in no other record, and fails otherwise.

## 2. Experimental design

### 2.1 Cells

A prompt contains N records: the target and N − 1 distractors. Each distractor is one of three types:

| Type | Definition | Count in a prompt |
|---|---|---|
| Modifier-sharing | Same modifier as the target, different noun | k_m |
| Noun-sharing | Same noun as the target, different modifier | k_n |
| Unrelated | Shares neither word with the target | k_0 |

with k_m + k_n + k_0 = N − 1. The number of records that contain the target's modifier is f_m = 1 + k_m, and the number that contain its noun is f_n = 1 + k_n. A cell is one combination (N, k_m, k_n, k_0).

Experiment 1 uses the 28 cells listed in `designs.json`: 15 with N = 8 and 13 with N = 16. They are grouped as follows (cells shown as (k_m, k_n, k_0)):

| Group | Cells at N = 8 | Cells at N = 16 | Purpose |
|---|---|---|---|
| Pure | (7, 0, 0), (0, 7, 0) | (15, 0, 0), (0, 15, 0) | All distractors share the same word; the other target word is unique |
| Balanced mixed | (4, 3, 0), (3, 4, 0) | (8, 7, 0), (7, 8, 0) | No target word is unique |
| Lopsided | (6, 1, 0), (1, 6, 0), (5, 2, 0), (2, 5, 0) | (14, 1, 0), (1, 14, 0), (12, 3, 0), (3, 12, 0) | No target word is unique, but one is rare |
| Diluted, with a unique word | (1, 0, 6), (0, 1, 6), (3, 0, 4), (0, 3, 4) | (1, 0, 14), (0, 1, 14) | Few sharing distractors; one target word is unique |
| Diluted, without a unique word | (1, 1, 5), (2, 2, 3) | (1, 1, 13), (4, 4, 7) | Few sharing distractors; no target word is unique |
| Unrelated only | (0, 0, 7) | (0, 0, 15) | Baseline: the low-similarity twin |

Experiment 2 measures accuracy as a function of N ∈ {4, 8, 16, 32, 48} for three designs:
- pure, (0, N − 1, 0);
- balanced mixed;
- lopsided, (N − 2, 1, 0).

These are the 14 cells under `experiment_2_cells` in `designs.json`. At N = 4 the balanced mixed and lopsided designs are the same cell, (2, 1, 0).

### 2.2 Requirements on the prompt generator

1. **The same pairs are used in every cell.** A pair fixes the target key, the record values, the filler text, the target's position and the record positions. Across cells, only the distractor keys change. Every comparison between cells is therefore within pairs.
2. **The order of distractor types across record positions is random,** with a fixed seed per pair.
3. **Each prediction file records:**
   - N, k_m, k_n and k_0;
   - the type of every record (`target`, `mod`, `noun` or `none`);
   - the logit of every record's value token, in record order (`candidate_logits`). The analysis in Section 5 cannot be run without these logits.
4. **Each pair also has a no-distractor prompt,** as in the course project.

## 3. Hypotheses

Let p be the probability that the target's value receives the highest logit among the record values.

**Additive account.** Each record's score is a · [modifier matches] + b · [noun matches], and the model's choice follows a softmax over records. Then

  logit p = −log( k_m e^(−b) + k_n e^(−a) + k_0 e^(−a−b) ).

It has two free parameters, a and b.

**Distinctiveness account.** As in the additive account, but the word weights decrease with frequency: the modifier's weight is a · f_m^(−g) and the noun's weight is b · f_n^(−g). It has three free parameters. Setting g = 0 recovers the additive account.

Because the power law is one choice among several, we also pre-register an inverse-document-frequency form. Here the modifier's weight is a · log((N + 1) / f_m) / log(N + 1), and likewise for the noun. It has two free parameters. We report whether any conclusion depends on which form is used, and conclusions about "the distinctiveness account" refer to both forms unless stated otherwise.

**Unique-word account.** Accuracy depends only on whether a target word is unique:

  logit p = β_u if k_m = 0 or k_n = 0,
  logit p = β_c + β_N log(N − 1) otherwise.

It has three free parameters.

All three are implemented in `hypotheses.py`.

**Preliminary evidence.** We fitted the three accounts to the course-project accuracies for Qwen2.5-1.5B (100 pairs per cell).
- The additive account cannot fit the "first" and "mixed" designs together. For (15, 0, 0) at N = 16 it predicts 0.55 against an observed 0.99.
- The distinctiveness account predicts 0.86 for the mixed design at N = 8, against an observed 0.71.
- The unique-word account fits best. The log-likelihoods are:
  - unique-word: −521;
  - distinctiveness, power-law form: −553;
  - additive: −581;
  - distinctiveness, inverse-document-frequency form: −672.

The course-project design was not built to separate the accounts, so we treat this as motivation, not as a test.

## 4. Outcomes

**Primary outcome: candidate accuracy.** A prompt is counted as correct when the target's value has the highest logit among the record values (`logit_margin > 0`). This is the quantity the three accounts predict.

**Secondary outcomes:**
- the logit margin;
- accuracy over the full vocabulary;
- intrusion type: whether the highest-scoring wrong record shares the modifier, shares the noun, or is unrelated;
- the logit gaps defined in Section 5.

## 5. Analyses and decision rules

Unless stated otherwise, confidence intervals are 95% percentile bootstrap intervals with 10,000 resamples of pairs, and resampling keeps each pair's prompts together across cells. Equivalence is assessed with 90% confidence intervals.

### 5.1 Test 1: replication of the mixed-design deficit

**Comparison.** Accuracy in the balanced mixed cell (4, 3, 0) minus accuracy in the pure cell (0, 7, 0), at N = 8.

**Criterion.** The effect is replicated in a model if the deficit is at least 15 accuracy points and its confidence interval excludes 0, after Holm correction across models.

**Go/no-go.** The project continues only if the effect is replicated in at least three models, including at least one with 7 billion or more parameters.

### 5.2 Test 2: does a unique word matter when sharing is sparse?

**Comparison.** Accuracy in (1, 1, 5) minus accuracy in (1, 0, 6), at N = 8. The two cells differ only in whether a single distractor shares the target's noun.

**Predictions.**
- The additive and distinctiveness accounts both predict a difference near 0.
- The unique-word account predicts a large drop, because the target loses its unique word.

**Decision rule.**
- **Support for the unique-word account:** the drop is at least 14 points and its confidence interval lies below 0.
- **Evidence against it:** the 90% confidence interval lies within ±14 points.

The derivation of the 14-point threshold is given in Section 6.

### 5.3 Test 3 (secondary): is a rare word nearly as good as a unique one?

**Comparison.** Accuracy in (14, 1, 0) minus accuracy in (8, 7, 0), at N = 16. In both cells no target word is unique, but in the first the noun appears in only two records.

**Predictions.**
- The distinctiveness account predicts a positive difference.
- The unique-word account predicts a difference near 0.
- The additive account predicts a negative difference.

**Decision rule.**
- **Against the additive account:** the confidence interval lies above 0.

Simulations (Section 6) show this test cannot separate the distinctiveness and unique-word accounts at any sample size we can run. Their predictions (about +10 and 0 points) overlap even at 400 pairs per cell. Test 3 is therefore reported as secondary evidence, and the choice between those two accounts rests on Test 2, Test 4 and the model comparison.

### 5.4 Model comparison

We fit each account by maximum likelihood and report:
- the Akaike information criterion;
- the leave-one-cell-out predictive log-likelihood, where each cell is predicted from a fit to the remaining cells.

**Rule.** One account is preferred over another when the bootstrap confidence interval for the difference in leave-one-cell-out log-likelihood excludes 0.

**If nothing separates the two leading accounts:** if neither the unique-word nor the distinctiveness account is preferred, and Tests 2 and 4 are both inconclusive, we report per-cell accuracy as a function of min(f_m, f_n) and of f_m · f_n without claiming either account.

**Go/no-go.** The second criterion is met if Test 2 or Test 4 reaches a decision in at least two of the three Experiment 1 models.

### 5.5 Test 4: context invariance of logit gaps

**Logic.** Suppose every record has a fixed score and the model chooses by softmax. Then the target's logit advantage over a given record does not depend on which other records are present. This is the independence-of-irrelevant-alternatives property of softmax choice. This test asks whether it holds.

**Outcome.** For each prompt and each distractor type t ∈ {mod, noun, none}, the logit gap is

  gap_t = (logit of the target's value) − (mean logit of the values of type-t records).

It is undefined when the prompt contains no record of type t.

**Model.** A linear regression of gap_t on:
- log f_m and log f_n;
- an indicator that no target word is unique (k_m > 0 and k_n > 0);
- an indicator for N = 16;

with a fixed effect for each pair and pair-bootstrap confidence intervals (2,000 resamples). Implemented as `invariance_test` in `hypotheses.py`.

**Scale.** Thresholds are expressed relative to G_t, the mean of gap_t over cells in which a target word is unique.

**Predictions:**

| Quantity | Additive | Distinctiveness | Unique-word |
|---|---|---|---|
| Own-count slope (gap_mod on log f_m; gap_noun on log f_n) | 0 | 0 | 0 |
| Cross slope (gap_mod on log f_n; gap_noun on log f_m) | 0 | negative | 0 |
| Step when no target word is unique | 0 | small | large, similar for all three gaps |

**Decision rules.** The derivation of each threshold is given in Section 6.
- **Unique-word account supported:** the step is at most −0.25 · G_t for all three gaps, each with a confidence interval below 0.
- **Distinctiveness account supported:**
  - the step is greater than −0.25 · G_t;
  - both cross slopes have confidence intervals below 0.
- **Additive account supported:**
  - the step is greater than −0.25 · G_t;
  - both cross slopes have 90% confidence intervals within ±0.08 · G_t.
- **All three accounts rejected:** an own-count slope with a confidence interval excluding 0 and a magnitude of at least 0.08 · G_t. That would mean records sharing a word compete with each other directly.

**Limitations.**
- Output logits are not attention scores, so this test concerns the model's effective scores for records, not any particular attention head.
- The pair fixed effects absorb noise shared within a prompt, but not noise shared within a cell.

### 5.6 Test 5: zero-shot prediction for realistic formats

The realistic formats (people's names, code identifiers, product tables) use the same distractor structure. For names, that means distractors sharing the first name, distractors sharing the last name, and unrelated names.

**Procedure:**
1. After Experiment 1 is complete for a model, fit the three accounts to its synthetic data. Write their predicted accuracy for every realistic-format cell with `transfer.py freeze`.
2. The output file contains a hash of the predictions. It is committed before any realistic-format prompt is run on that model.
3. `transfer.py score` refuses to score predictions whose hash does not match.

**Two variants are scored:**
- **Strict:** the frozen predictions without modification.
- **Anchored:** all predictions are shifted by one constant on the logit scale, so that the balanced mixed cell (8, 4, 3, 0) matches its observed accuracy. This allows for a uniform difference in difficulty between formats. The anchor cell is excluded when this variant is scored.

**Metrics.** For each account and format:
- the Pearson correlation between predicted and observed cell accuracy;
- the mean absolute error, weighted by the number of prompts per cell;
- the log-likelihood of the realistic-format data under the frozen parameters.

**Criterion.** An account transfers to a format if all of the following hold:
- the anchored correlation is at least 0.8;
- the anchored mean absolute error is at most 10 points;
- its log-likelihood is the highest of the three accounts.

We report that the fitted account transfers if it does so for at least two of the three formats in at least two models. Results for every format are reported, including those that fail.

## 6. Sample size and derivation of thresholds

### 6.1 Procedure

Each account was fitted to the course-project accuracies for Qwen2.5-1.5B and then used to simulate the cells a test needs. As in the real design, the same pairs appear in every cell, and each pair has its own difficulty offset (standard deviation 1 on the logit scale). The two code files are:
- `thresholds.py`: 500 replications per account and sample size for Tests 1–3, and 50 for the Test 4 step;
- `sim_invariance.py`: 20 replications for the Test 4 slopes.

**How a threshold is chosen.** A threshold is *valid* if both of these hold:
- the account it is meant to detect crosses it in at least 95% of replications;
- every other account crosses it in at most 5%.

Where a range of thresholds is valid, we use its midpoint, which leaves the most room on both sides. Where no threshold is valid, the test cannot decide between those accounts and is not used to choose between them.

### 6.2 Predicted estimates

Test estimates in accuracy points: mean, then the 2.5th and 97.5th percentiles across 500 replications at 400 pairs per cell.

| Account | Test 1 | Test 2 | Test 3 |
|---|---|---|---|
| Additive | −19.8 [−23.8, −15.4] | −0.2 [−3.8, +3.6] | −10.5 [−17.0, −4.4] |
| Distinctiveness, power-law form | −14.7 [−18.8, −11.0] | −2.0 [−4.5, +0.2] | +9.8 [+3.9, +15.2] |
| Distinctiveness, inverse-document-frequency form | −32.7 [−37.5, −28.2] | −0.9 [−2.0, 0.0] | +15.9 [+9.5, +22.4] |
| Unique-word | −28.5 [−33.1, −23.9] | −28.4 [−33.5, −23.2] | −0.2 [−6.3, +5.5] |

### 6.3 Thresholds

**Test 1 (15 points).** Every account predicts a deficit, so Test 1 checks that the effect exists, not which account explains it. The 15-point threshold is not derived from the simulations. It is the smallest effect the team judged worth building a paper on.

**Test 2 (14 points).**
- At 400 pairs per cell, valid thresholds run from 4.5 to 24 points. The range is 5.5 to 22.5 at 200 pairs and 6.5 to 21 at 100.
- The midpoint at 400 pairs is 14 points.

**Test 3 (no threshold between the distinctiveness and unique-word accounts).**
- No threshold is valid at 100, 200, 300 or 400 pairs per cell.
- The sign alone separates the additive account from both forms of the distinctiveness account at 300 pairs or more.

**Test 4 (step: −0.25 · G_t; cross-slope equivalence: ±0.08 · G_t).** Ranges below are the minimum and maximum across replications.
- **Step:** the step divided by G_t was
  - −0.43 to −0.55 for every gap under the unique-word account;
  - between −0.10 and +0.09 under the three other accounts.

  The cut −0.25 lies near the midpoint of the gap between these ranges.
- **Cross slopes:** under the power-law distinctiveness account they were −0.16 · G_t per unit of log frequency. The equivalence band of ±0.08 · G_t is half that predicted slope.

### 6.4 Power of Test 4

At 100 pairs per cell (20 replications):
- **Distinctiveness account:** the cross slopes (−0.63 to −0.85) had confidence intervals below 0 in 20 of 20 replications.
- **Unique-word account:** the step (−2.84 to −2.90) had a confidence interval below 0 in 20 of 20 replications.
- **Additive account:** all slopes stayed within ±0.04.

Results at 200 pairs per cell were the same.

### 6.5 Chosen sample size

**400 pairs per cell.**
- **Requirements:** Test 2 and Test 4 already decide at 100 pairs per cell. Separating the additive account from the distinctiveness account with Test 3 requires at least 300.
- **Cost:** with pairs shared across cells, Experiment 1 needs 28 × 400 = 11,200 forward passes of 1,000 tokens per model. That is under an hour on one GPU for the models up to 8 billion parameters.

### 6.6 Model comparison

Simulated with `simulate.py` at 400 pairs per cell, 20 replications per account. The table shows how often each account had the highest leave-one-cell-out log-likelihood.

| True account | Additive | Distinctiveness, power law | Distinctiveness, inverse document frequency | Unique-word |
|---|---|---|---|---|
| Additive | 18 | 2 | 0 | 0 |
| Distinctiveness, power law | 0 | 20 | 0 | 0 |
| Distinctiveness, inverse document frequency | 0 | 0 | 20 | 0 |
| Unique-word | 0 | 0 | 0 | 20 |

The two errors under the additive account are expected. The power-law distinctiveness account contains the additive account as a special case (g = 0), so with an extra parameter it occasionally fits slightly better by chance.

### 6.7 Assumptions behind the simulations

The thresholds, power and sample size above depend on the following assumptions. Each is listed with what we did about it, and what remains open.

1. **Calibration data.**
   - **What we did:** the accounts were calibrated to course-project accuracies for Qwen2.5-1.5B. The Llama-3.2-1B accuracies for the mixed design (0.76, 0.75, 0.66 and 0.45 at N = 8, 12, 16 and 24) were checked against the raw prediction files in `data/calibration/llama-3.2-1b/`.
   - **Partly checked against raw Qwen results** (200 pairs per condition, in `heads/results/qwen2.5-1.5b/`):
     - "first" design at N = 8: 0.97 (`exp1_lexfirst-random_N8`);
     - low-similarity twins: 0.98–1.00;
     - mixed design at N = 8: 0.73 (`exp1`), against 0.71 in the notes.

     These are all within 3 points of the values used, which were 0.99 for the "first" design at N = 16 and 0.99 for the low-similarity twins.
   - **Open:** the Qwen values for the "second" design (all N) and for the mixed design at N = 12–40 have not been checked against raw files.
   - **Action before freezing:** check these against the raw Qwen calibration predictions, and rerun `thresholds.py` and `simulate.py` if any value differs by more than 3 points.
2. **Per-pair difficulty.**
   - **What we did:** the simulations give each pair a difficulty offset with standard deviation 1 on the logit scale. This value was estimated, not chosen: in the Llama calibration data, the covariance of the logit margin between the low-similarity and high-similarity prompts of the same pair implies a shared per-pair standard deviation of 1.0–1.4 logits at N = 8–24, and 0.8–1.0 when estimated from the no-distractor prompts.
   - **Sensitivity:** we reran `thresholds.py` at standard deviations of 0.5 and 2 (400 pairs per cell, 500 replications).
     - Test 2: valid thresholds were 3.5–23.5 points at 0.5 and 6.5–24 points at 2. Both ranges contain 14.
     - Test 4: the step ratios were unchanged.
     - Test 3: it gained a single valid threshold (6 points) at 0.5 and none at 2, which confirms its secondary status.
   - **Action before freezing:** re-estimate the standard deviation from the pilot as the random-intercept standard deviation of a mixed-effects logistic model, then rerun the simulations. Pilot prompts are excluded from all confirmatory analyses.
3. **The unique-word account's prediction for Test 4.** As stated in Section 3, this account describes accuracy only. To predict logit gaps, we assumed that when no target word is unique, all distractor types gain on the target by the same amount. Other versions are possible, for example one in which only distractors sharing the less frequent word gain. If Test 4 shows a step that differs between distractor types, we report it as evidence for such a version, not as a failure of the test.
4. **Noise in record logits.** The Test 4 simulation adds independent noise of unit scale to each record's logit. Expressing thresholds relative to G_t removes the dependence on scale, but not on correlation between records. Noise correlated within a cell would make the confidence intervals too narrow. We will check for this by comparing the pair-bootstrap intervals with intervals from resampling cells.
5. **The set of accounts.** A threshold is valid only with respect to the four accounts simulated. If the model's behaviour matches none of them, the error rates in Section 6.3 do not apply. The model comparison and the "all three accounts rejected" rule in Test 4 are the safeguards for this case.
6. **Criteria not derived from simulation.** These are judgements and are labelled as such:
   - the 15-point threshold in Test 1;
   - the criteria in Test 5: correlation of at least 0.8, error of at most 10 points, two of three formats in two models;
   - the choice of the anchor cell in Test 5.
7. **Bootstrap for the model comparison.** The confidence interval for the difference in leave-one-cell-out log-likelihood resamples pairs without refitting the models, so it may be somewhat too narrow. We will report a refitting bootstrap (200 resamples) for the final comparison.
8. **Code and materials.**
   - **Unit tests** (`test_hypotheses.py`) check that:
     - each account's formula equals a direct softmax over records;
     - the power-law distinctiveness account reduces to the additive account at g = 0;
     - the unique-word step works as specified;
     - fitting recovers known parameters;
     - the paired contrast is computed correctly.
   - **Vocabulary:** `data/vocab.json` has 70 modifiers, 300 nouns (60 in each of 5 categories) and 100 values. The largest prompt, N = 48, needs at most 47 extra modifiers, 47 extra nouns and 48 values, so every cell can be built.
   - **Open:** a review of the analysis code by a second team member.

## 7. Exclusions

- **Prompts:** none are excluded.
- **Models:** a model is excluded only if its candidate accuracy on the unrelated-only cell at N = 8 is below 0.90, because interference cannot be measured when the model fails the task without it.

## Deviations

None yet.
