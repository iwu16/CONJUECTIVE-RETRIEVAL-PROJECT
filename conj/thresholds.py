"""Derive decision thresholds from what each account predicts.

For each test, simulate many replications under each account (calibrated to the course numbers)
and report the distribution of the estimate. A threshold is placed where the accounts separate:
it is valid when the account it is meant to detect crosses it in at least 95% of replications and
every other account crosses it in at most 5%.

  python conj/thresholds.py --pairs 100 200 300 --reps 500
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hypotheses import CELL, MODELS, fit, invariance_test, unique_word
from sim_invariance import simulate_logits
from simulate import course_frame, simulate

HERE = Path(__file__).resolve().parent
TESTS = {"Test 2": ((8, 1, 1, 5), (8, 1, 0, 6)), "Test 3": ((16, 14, 1, 0), (16, 8, 7, 0)),
         "Test 1": ((8, 4, 3, 0), (8, 0, 7, 0))}


def contrast_draws(truths, pairs, reps, sd, rng):
    """Paired accuracy difference (points) for each test, account and replication."""
    cells = [dict(zip(CELL, c)) for t in TESTS.values() for c in t]
    out = {(t, m): [] for t in TESTS for m in truths}
    for m, theta in truths.items():
        for _ in range(reps):
            df = simulate(m, theta, cells, pairs, sd, rng)
            acc = {tuple(k): g.sort_values("pair_id").correct.to_numpy(float) for k, g in df.groupby(CELL)}
            for t, (a, b) in TESTS.items():
                out[t, m].append(100 * (acc[a] - acc[b]).mean())
    return {k: np.array(v) for k, v in out.items()}


def valid_cuts(draws, targets, sign, grid):
    """Cuts c such that every target account passes (sign*est >= c) in >= 95% and every other in <= 5%."""
    ok = []
    for c in grid:
        hit = min(np.mean(sign * draws[m] >= c) for m in targets)
        false = max(np.mean(sign * d >= c) for m, d in draws.items() if m not in targets)
        if hit >= .95 and false <= .05:
            ok.append(c)
    return ok


def invariance_ratios(truths, pairs, reps, sd, rng):
    """Step for 'no unique word' as a fraction of the mean gap in unique-word cells, per gap type."""
    cells = json.loads((HERE / "designs.json").read_text())["cells"]
    out = {m: [] for m in truths}
    for m, theta in truths.items():
        for _ in range(reps):
            df = simulate_logits(m, theta, cells, pairs, sd, rng)
            res = invariance_test(df, b=20)
            u = unique_word(df.k_m, df.k_n)
            out[m].append({t: res[t].loc["no_unique", "est"] / df.loc[u, f"gap_{t}"].mean() for t in res})
    return {m: pd.DataFrame(v) for m, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, nargs="+", default=[100, 200, 300])
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--inv-reps", type=int, default=50)
    ap.add_argument("--sd", type=float, default=1.0)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    truths = {m: fit(m, course_frame())[0] for m in MODELS}

    for pairs in args.pairs:
        print(f"\n=== {pairs} pairs per cell, {args.reps} replications ===")
        draws = contrast_draws(truths, pairs, args.reps, args.sd, rng)
        for t in TESTS:
            print(f"{t}: estimate in points, mean [2.5th, 97.5th percentile]")
            for m in truths:
                d = draws[t, m]
                print(f"  {m:13s} {d.mean():+6.1f} [{np.percentile(d, 2.5):+6.1f}, {np.percentile(d, 97.5):+6.1f}]")
        grid = np.arange(1, 40.5, 0.5)
        sub = lambda t: {m: v for (tt, m), v in draws.items() if tt == t}
        for t, target, sign, label in (("Test 2", ["unique"], -1, "drop"),
                                       ("Test 3", ["distinct", "distinct_idf"], 1, "gain")):
            ok = valid_cuts(sub(t), target, sign, grid)
            print(f"{t}: valid cuts on the {label} for detecting {target}: "
                  + (f"{ok[0]:.1f} to {ok[-1]:.1f} points" if ok else "none"))

    print(f"\n=== Test 4 step / gap ratio, {args.pairs[0]} pairs per cell, {args.inv_reps} replications ===")
    ratios = invariance_ratios(truths, args.pairs[0], args.inv_reps, args.sd, rng)
    for m, r in ratios.items():
        print(f"  {m:13s} " + "  ".join(f"{t}: {r[t].mean():+.3f} [{r[t].min():+.3f}, {r[t].max():+.3f}]"
                                         for t in r.columns))


if __name__ == "__main__":
    main()
