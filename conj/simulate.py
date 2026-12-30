"""Model recovery and power for the E1 design, before any real data.

Each account is calibrated to the course-project Qwen2.5-1.5B accuracies, then used to simulate
the cells in designs.json (with per-pair difficulty noise). We check that the fits pick the true
account and how often the pre-registered contrasts come out right.

  python conj/simulate.py --pairs 100 200 300 --reps 50
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from hypotheses import CELL, MODELS, compare, contrast, fit, predict

HERE = Path(__file__).resolve().parent
# Course-project Qwen2.5-1.5B (100 pairs per cell): first / second / mixed and the low twins.
COURSE = [(8, 4, 3, 0, .71), (12, 6, 5, 0, .61), (16, 8, 7, 0, .60), (24, 12, 11, 0, .57), (32, 16, 15, 0, .53),
          (40, 20, 19, 0, .38), (16, 15, 0, 0, .99), (16, 0, 15, 0, .95), (24, 0, 23, 0, .97), (32, 0, 31, 0, .95),
          (40, 0, 39, 0, .93)] + [(n, 0, 0, n - 1, .99) for n in (8, 16, 24, 32, 40)]
CONTRASTS = {"Test 1 mixed - pure (N=8)": ((8, 4, 3, 0), (8, 0, 7, 0)),
             "Test 2 no unique - unique, sparse (N=8)": ((8, 1, 1, 5), (8, 1, 0, 6)),
             "Test 3 lopsided - mixed (N=16)": ((16, 14, 1, 0), (16, 8, 7, 0)),
             "lopsided - mixed (N=8)": ((8, 6, 1, 0), (8, 4, 3, 0))}


def course_frame(n=100):
    rows = []
    for N, km, kn, k0, acc in COURSE:
        k = round(acc * n)
        rows += [dict(N=N, k_m=km, k_n=kn, k_0=k0, correct=i < k) for i in range(n)]
    return pd.DataFrame(rows)


def simulate(name, theta, cells, pairs, sd, rng):
    """Pairs are shared across cells: each pair gets one difficulty offset on the logit scale."""
    cells = pd.DataFrame(cells)
    p = np.asarray(predict(name, theta, cells))
    offset = rng.normal(0, sd, pairs)
    z = logit(np.clip(p, 1e-6, 1 - 1e-6))[:, None] + offset[None, :]
    y = rng.random(z.shape) < expit(z)
    return pd.DataFrame({**{c: np.repeat(cells[c].to_numpy(), pairs) for c in CELL},
                         "pair_id": np.tile(np.arange(pairs), len(cells)), "correct": y.ravel()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, nargs="+", default=[100, 200, 300])
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--sd", type=float, default=1.0, help="per-pair logit noise")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cells = json.loads((HERE / "designs.json").read_text())["cells"]
    course = course_frame()
    truths = {}
    print("calibration to course numbers (N, k_m, k_n, k_0: observed / fitted):")
    for name in MODELS:
        theta, ll = fit(name, course)
        truths[name] = theta
        fitted = predict(name, theta, pd.DataFrame([c[:4] for c in COURSE], columns=CELL))
        print(f"  {name:9s} loglik {ll:7.1f}  " +
              " ".join(f"{c[:4]}:{c[4]:.2f}/{f:.2f}" for c, f in zip(COURSE[:8], fitted[:8])))

    print("\npredicted accuracy in key cells under each calibrated account:")
    key = pd.DataFrame(sorted({c for pair in CONTRASTS.values() for c in pair}), columns=CELL)
    print(key.assign(**{n: predict(n, t, key).round(2) for n, t in truths.items()}).to_string(index=False))

    rng = np.random.default_rng(args.seed)
    for pairs in args.pairs:
        print(f"\n=== {pairs} pairs per cell, {args.reps} reps ===")
        for true_name, theta in truths.items():
            wins, hits = {m: 0 for m in MODELS}, {c: [] for c in CONTRASTS}
            for _ in range(args.reps):
                df = simulate(true_name, theta, cells, pairs, args.sd, rng)
                res, _ = compare(df, b=200)
                wins[max(res, key=lambda m: res[m]["loco"])] += 1
                for cname, (a, b) in CONTRASTS.items():
                    hits[cname].append(contrast(df, a, b, b=1000))
            print(f"  truth={true_name:9s} LOCO winner: {wins}")
            for cname, r in hits.items():
                r = np.array(r)
                sig = np.mean((r[:, 1] > 0) | (r[:, 2] < 0))
                eq10 = np.mean((r[:, 1] > -.10) & (r[:, 2] < .10))
                print(f"     {cname:38s} mean {r[:, 0].mean():+.3f}  CI excl. 0: {sig:.2f}  within +-10pt: {eq10:.2f}")


if __name__ == "__main__":
    main()
