"""#3: fit on synthetic cells, freeze predictions for the realistic formats, score them later.

  python conj/transfer.py freeze --synthetic preds/qwen_E1.jsonl --cells conj/realistic_cells.json --out conj/frozen/qwen.json
  python conj/transfer.py score  --frozen conj/frozen/qwen.json --realistic preds/qwen_names.jsonl

Commit the frozen file before any realistic run; `score` refuses predictions whose hash does not match.
"""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from hypotheses import CELL, MODELS, fit, loglik, predict


def load(path):
    df = pd.read_json(path, lines=True)
    df = df[df.N > 1]  # drop nodist rows
    return df.assign(correct=df.logit_margin > 0)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def freeze(args):
    df = load(args.synthetic)
    cells = pd.DataFrame(json.load(open(args.cells))["cells"])
    out = {"synthetic": args.synthetic, "models": {}}
    for name in MODELS:
        theta, ll = fit(name, df)
        out["models"][name] = {"theta": theta.tolist(), "loglik": ll,
                               "pred": dict(zip(cells[CELL].astype(int).astype(str).agg(",".join, axis=1),
                                                predict(name, theta, cells[CELL]).round(4).tolist()))}
    out["hash"] = digest(out["models"])
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"froze {len(cells)} cells x {len(MODELS)} accounts -> {args.out} (hash {out['hash']})")


def score(args):
    frozen = json.load(open(args.frozen))
    assert digest(frozen["models"]) == frozen["hash"], "frozen predictions were edited after freezing"
    df = load(args.realistic)
    key = df[CELL].astype(int).astype(str).agg(",".join, axis=1)
    obs = df.groupby(key).correct.agg(["mean", "size"])
    anchor = args.anchor
    for name, m in frozen["models"].items():
        theta = np.array(m["theta"])
        p = np.array([m["pred"][k] for k in obs.index])
        ll_strict = loglik(name, theta, df[CELL].reset_index(drop=True), df.correct.to_numpy()).sum()
        # One-parameter recalibration: shift every cell on the logit scale so the anchor cell matches.
        shift = logit(np.clip(obs.loc[anchor, "mean"], .005, .995)) - logit(m["pred"][anchor]) if anchor in obs.index else 0.0
        p_cal = expit(logit(np.clip(p, 1e-4, 1 - 1e-4)) + shift)
        rest = obs.index != anchor
        for label, q, keep in (("strict", p, np.ones(len(obs), bool)), ("anchored", p_cal, rest)):
            o = obs[keep]
            r = np.corrcoef(q[keep], o["mean"])[0, 1] if keep.sum() > 2 else np.nan
            mae = np.average(np.abs(q[keep] - o["mean"]), weights=o["size"])
            print(f"{name:9s} {label:8s} r={r:+.2f}  MAE={100 * mae:4.1f} pts" +
                  (f"  held-out loglik={ll_strict:.1f}" if label == "strict" else f"  shift={shift:+.2f}"))
    print("\nper cell (observed vs strict predictions):")
    print(obs.assign(**{n: [m["pred"][k] for k in obs.index] for n, m in frozen["models"].items()}).round(3))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--synthetic", required=True)
    f.add_argument("--cells", required=True)
    f.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--frozen", required=True)
    s.add_argument("--realistic", required=True)
    s.add_argument("--anchor", default="8,4,3,0", help="cell matched by the anchored variant, then left out of its scores")
    args = ap.parse_args()
    {"freeze": freeze, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
