import itertools

import numpy as np
import pandas as pd
from scipy.special import softmax

from hypotheses import CELL, MODELS, contrast, fit, predict, score_gaps, unique_word
from simulate import simulate

CELLS = pd.DataFrame([(8, 4, 3, 0), (8, 0, 7, 0), (8, 1, 1, 5), (16, 14, 1, 0), (8, 0, 0, 7)], columns=CELL)


def test_choice_logit_matches_softmax():
    theta = np.array([0.7, 1.2, 0.4])
    for name in ("additive", "distinct", "distinct_idf"):
        p = predict(name, theta[:MODELS[name][0]], CELLS)
        gaps = score_gaps(name, theta[:MODELS[name][0]], CELLS)
        for i, c in CELLS.iterrows():
            scores = [0.0] + [-gaps.loc[i, t] for t, k in (("mod", c.k_m), ("noun", c.k_n), ("none", c.k_0)) for _ in range(k)]
            assert np.isclose(p[i], softmax(scores)[0])


def test_distinct_nests_additive():
    t = np.array([0.5, 1.5])
    assert np.allclose(predict("additive", t, CELLS), predict("distinct", np.r_[t, 0.0], CELLS))


def test_unique_word_and_step():
    assert list(unique_word(CELLS.k_m, CELLS.k_n)) == [False, True, False, False, True]
    p = predict("unique", np.array([3.0, 1.0, 0.0]), CELLS)
    assert np.allclose(p[[1, 4]], 1 / (1 + np.exp(-3))) and np.allclose(p[[0, 2]], 1 / (1 + np.exp(-1)))


def test_fit_recovers_parameters():
    rng = np.random.default_rng(0)
    cells = [dict(zip(CELL, c)) for c in itertools.product([8], range(8), range(8), [0]) if sum(c[1:3]) == 7]
    cells += [dict(N=8, k_m=1, k_n=1, k_0=5), dict(N=8, k_m=1, k_n=0, k_0=6), dict(N=8, k_m=0, k_n=0, k_0=7)]
    truth = np.array([np.log(2.0), np.log(3.0)])
    df = simulate("additive", truth, cells, 3000, 0.0, rng)
    est, _ = fit("additive", df)
    assert np.allclose(est, truth, atol=0.1)


def test_paired_contrast():
    df = pd.DataFrame({"N": 8, "k_m": [1] * 4 + [1] * 4, "k_n": [1] * 4 + [0] * 4, "k_0": [5] * 4 + [6] * 4,
                       "pair_id": list(range(4)) * 2, "correct": [0, 1, 0, 1, 1, 1, 1, 1]})
    est, lo, hi = contrast(df, (8, 1, 1, 5), (8, 1, 0, 6), b=500)
    assert np.isclose(est, -0.5) and lo <= est <= hi
