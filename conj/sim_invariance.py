"""Power of the logit-gap invariance test (#1) under each account, calibrated to the course numbers.

Record logits are score + Gumbel noise, so argmax choice probabilities equal each account's softmax.
  python conj/sim_invariance.py --pairs 100 200 --reps 20
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hypotheses import MODELS, fit, gaps_from_logits, invariance_test, score_gaps
from simulate import course_frame

HERE = Path(__file__).resolve().parent


def simulate_logits(name, theta, cells, pairs, sd, rng):
    cells = pd.DataFrame(cells)
    gaps = score_gaps(name, theta, cells)
    rows = []
    for i, c in cells.iterrows():
        types = ["target"] + ["mod"] * c.k_m + ["noun"] * c.k_n + ["none"] * c.k_0
        base = np.array([0.0] + [-gaps.loc[i, t] for t in types[1:]])
        for p in range(pairs):
            z = base + rng.gumbel(size=len(base))
            rows.append(dict(N=c.N, k_m=c.k_m, k_n=c.k_n, k_0=c.k_0, pair_id=p, record_types=types,
                             candidate_logits=z.tolist(), correct=bool(z.argmax() == 0)))
    df = pd.DataFrame(rows)
    shift = rng.normal(0, sd, pairs)
    df["candidate_logits"] = [[v + (shift[p] if k == 0 else 0) for k, v in enumerate(z)]
                              for p, z in zip(df.pair_id, df.candidate_logits)]
    return gaps_from_logits(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, nargs="+", default=[100, 200])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--sd", type=float, default=1.0)
    args = ap.parse_args()
    cells = json.loads((HERE / "designs.json").read_text())["cells"]
    course = course_frame()
    truths = {n: fit(n, course)[0] for n in MODELS}
    rng = np.random.default_rng(0)
    for pairs in args.pairs:
        print(f"=== {pairs} pairs per cell, {args.reps} reps: mean slope (share CI<0 / CI>0) ===")
        for name, theta in truths.items():
            res = [invariance_test(simulate_logits(name, theta, cells, pairs, args.sd, rng), b=300)
                   for _ in range(args.reps)]
            print(f"  truth={name}")
            for t in res[0]:
                cols = {k: f"{np.mean([r[t].loc[k, 'est'] for r in res]):+.2f} "
                           f"({np.mean([r[t].loc[k, 'hi'] < 0 for r in res]):.2f}/"
                           f"{np.mean([r[t].loc[k, 'lo'] > 0 for r in res]):.2f})" for k in res[0][t].index}
                print(f"    gap_{t:5s} " + "  ".join(f"{k} {v}" for k, v in cols.items()))

if __name__ == "__main__":
    main()
