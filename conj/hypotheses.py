"""Competing accounts of conjunctive interference, fit to per-prompt correctness.

A prompt is described by N and the distractor split (k_m, k_n, k_0): distractors sharing only the
target's modifier, only its noun, or neither. Records containing the target's modifier: f_m = 1 + k_m;
its noun: f_n = 1 + k_n.

  additive  p(target) = softmax over records with score a*[mod match] + b*[noun match]
  distinct  same, but word weights shrink with frequency: a*f_m^-g, b*f_n^-g   (g = 0 is additive)
  distinct_idf  same, with inverse-document-frequency weights: a*log((N+1)/f_m)/log(N+1), likewise b
  unique    step: logit p = bu if a target word is unique, else bc + bN*log(N-1)
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_expit, logsumexp

CELL = ["N", "k_m", "k_n", "k_0"]


def _log(x):
    with np.errstate(divide="ignore"):
        return np.log(np.asarray(x, float))


def word_weights(name, t, c):
    """Weights of the target's modifier and noun in each cell."""
    a, b = np.exp(t[0]), np.exp(t[1])
    fm, fn = 1.0 + np.asarray(c.k_m, float), 1.0 + np.asarray(c.k_n, float)
    if name == "distinct":
        return a * fm ** -t[2], b * fn ** -t[2]
    if name == "distinct_idf":
        n = np.asarray(c.N, float) + 1
        return a * np.log(n / fm) / np.log(n), b * np.log(n / fn) / np.log(n)
    return a + 0 * fm, b + 0 * fn


def choice_logit(name, t, c):
    """logit p(target) when each distractor competes with weight exp(-score gap)."""
    wa, wb = word_weights(name, t, c)
    return -logsumexp(np.stack([_log(c.k_m) - wb, _log(c.k_n) - wa, _log(c.k_0) - wa - wb]), axis=0)


def unique_word(km, kn):
    return (np.asarray(km) == 0) | (np.asarray(kn) == 0)


MODELS = {
    "additive": (2, lambda t, c: choice_logit("additive", t, c)),
    "distinct": (3, lambda t, c: choice_logit("distinct", t, c)),
    "distinct_idf": (2, lambda t, c: choice_logit("distinct_idf", t, c)),
    "unique": (3, lambda t, c: np.where(unique_word(c.k_m, c.k_n), t[0], t[1] + t[2] * _log(c.N - 1))),
}
STARTS = {"additive": [[1.5, 1.5], [0.5, 2.5], [2.5, 0.5]],
          "distinct": [[1.5, 1.5, 0.0], [2.0, 2.0, 0.5], [3.0, 3.0, 1.0]],
          "distinct_idf": [[1.5, 1.5], [2.5, 2.5], [1.0, 3.0]],
          "unique": [[3.0, 1.0, 0.0], [2.0, 2.0, -0.5]]}


def loglik(name, theta, cells, y):
    z = MODELS[name][1](theta, cells)
    return np.where(y, log_expit(z), log_expit(-z))


def fit(name, df, y="correct"):
    """Maximum-likelihood fit; best of a few starts."""
    cells, obs = df[CELL].reset_index(drop=True), df[y].to_numpy(bool)
    best = min((minimize(lambda t: -loglik(name, t, cells, obs).sum(), s, method="Nelder-Mead",
                         options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-8}) for s in STARTS[name]),
               key=lambda r: r.fun)
    return best.x, -best.fun


def predict(name, theta, cells):
    return 1 / (1 + np.exp(-MODELS[name][1](theta, cells.reset_index(drop=True))))


def compare(df, y="correct", b=2000, seed=0):
    """AIC and leave-one-cell-out log-likelihood per model, with pair-bootstrap CIs on LOCO differences."""
    keys = df[CELL].apply(tuple, axis=1)
    held = pd.DataFrame(index=df.index, columns=list(MODELS), dtype=float)
    out = {}
    for name, (k, _) in MODELS.items():
        theta, ll = fit(name, df, y)
        out[name] = {"aic": 2 * k - 2 * ll, "theta": np.round(theta, 3).tolist()}
        for cell in keys.unique():
            test = keys == cell
            t, _ = fit(name, df[~test], y)
            held.loc[test, name] = loglik(name, t, df.loc[test, CELL].reset_index(drop=True),
                                          df.loc[test, y].to_numpy(bool))
    pair_sums = held.groupby(df["pair_id"]).sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pair_sums), (b, len(pair_sums)))
    for name in MODELS:
        out[name]["loco"] = float(held[name].sum())
    names = list(MODELS)
    diffs = {}
    for i, m1 in enumerate(names):
        for m2 in names[i + 1:]:
            d = (pair_sums[m1] - pair_sums[m2]).to_numpy()
            boot = d[idx].sum(1)
            diffs[f"{m1}-{m2}"] = (float(d.sum()), *np.percentile(boot, [2.5, 97.5]).round(1))
    return out, diffs


def contrast(df, cell_a, cell_b, y="correct", b=10_000, seed=0, alpha=0.05):
    """acc(cell_a) - acc(cell_b) with a (1-alpha) bootstrap CI; paired by pair_id when the cells share pairs."""
    pick = lambda c: df[(df[CELL] == pd.Series(c, index=CELL)).all(1)].set_index("pair_id")[y].astype(float)
    a, bb = pick(cell_a), pick(cell_b)
    rng = np.random.default_rng(seed)
    shared = a.index.intersection(bb.index)
    if len(shared) == len(a) == len(bb):
        d = (a - bb.loc[a.index]).to_numpy()
        boot = d[rng.integers(0, len(d), (b, len(d)))].mean(1)
    else:
        av, bv = a.to_numpy(), bb.to_numpy()
        boot = av[rng.integers(0, len(av), (b, len(av)))].mean(1) - bv[rng.integers(0, len(bv), (b, len(bv)))].mean(1)
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(a.mean() - bb.mean()), float(lo), float(hi)


# ---- #1 context invariance of target-vs-distractor logit gaps ----
TYPES = ("mod", "noun", "none")


def score_gaps(name, theta, cells):
    """Per cell, target score minus the score of each distractor type under an account."""
    cells = cells.reset_index(drop=True)
    if name == "unique":
        d = np.asarray(MODELS["unique"][1](theta, cells)) + _log(cells.N - 1)
        return pd.DataFrame({t: d for t in TYPES})
    wa, wb = word_weights(name, theta, cells)
    return pd.DataFrame({"mod": wb, "noun": wa, "none": wa + wb})


def gaps_from_logits(df):
    """gap_<type> = target logit - mean logit of that distractor type (NaN if the type is absent)."""
    out = {}
    for t in TYPES:
        out[f"gap_{t}"] = [z[ty.index("target")] - np.mean([v for v, s in zip(z, ty) if s == t])
                           if t in ty else np.nan for z, ty in zip(df.candidate_logits, df.record_types)]
    return df.assign(**out)


def invariance_design(df):
    return pd.DataFrame({"log_fm": np.log1p(df.k_m), "log_fn": np.log1p(df.k_n),
                         "no_unique": (~unique_word(df.k_m, df.k_n)).astype(float),
                         "N16": (df.N == 16).astype(float)}, index=df.index)


def invariance_test(df, b=2000, seed=0, alpha=0.05):
    """OLS of each gap on cell composition with pair fixed effects; pair-bootstrap CIs.

    Fixed scores (additive): every slope 0. distinct: gap_mod falls with log_fn, gap_noun with log_fm.
    unique: every gap drops with no_unique.
    """
    rng = np.random.default_rng(seed)
    pairs = df.pair_id.unique()
    boot_idx = [rng.choice(pairs, len(pairs)) for _ in range(b)]
    out = {}
    for t in TYPES:
        d = df[df[f"gap_{t}"].notna()]
        X = invariance_design(d)
        X = X.loc[:, X.std() > 0]
        by_pair = {p: g.index for p, g in d.groupby("pair_id")}

        def coef(pair_list):
            rows, keys = [], []
            for k, p in enumerate(pair_list):
                if p in by_pair:
                    rows.append(by_pair[p]); keys += [k] * len(by_pair[p])
            idx = np.concatenate(rows)
            y, x = d.loc[idx, f"gap_{t}"].to_numpy(), X.loc[idx].to_numpy()
            keys = np.asarray(keys)
            # demean within (resampled) pair
            cnt = np.bincount(keys)
            ym = np.bincount(keys, y) / np.maximum(cnt, 1)
            xm = np.stack([np.bincount(keys, x[:, j]) / np.maximum(cnt, 1) for j in range(x.shape[1])], 1)
            return np.linalg.lstsq(x - xm[keys], y - ym[keys], rcond=None)[0]

        est = coef(pairs)
        boot = np.array([coef(p) for p in boot_idx])
        lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
        out[t] = pd.DataFrame({"est": est, "lo": lo, "hi": hi}, index=X.columns).round(3)
    return out
