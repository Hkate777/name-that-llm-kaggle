#!/usr/bin/env python3
"""Bootstrap confidence intervals and MDE for classification metrics.

Methodology ported from GF-creator-code/twintrace-agentstats (paired
percentile bootstrap CIs, power / MDE via normal approximation). No new
claimed numbers here: run it on YOUR out-of-fold predictions, the output
only reports what your data actually supports.

Usage:
    # single model: 95% CI for balanced accuracy
    python tools/bootstrap_ci.py --pred preds.csv --ycol y_true --pcol pred_v30

    # paired comparison of two models on the same rows
    python tools/bootstrap_ci.py --pred preds.csv --ycol y_true --pcol pred_v30 --pcol2 pred_v29

Input CSV: one row per out-of-fold sample, columns y_true / pred model(s).
"""

import argparse
import csv
import math
import random


def read_rows(path, ycol, pcols):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append((r[ycol].strip(), *[r[p].strip() for p in pcols]))
    if not rows:
        raise SystemExit("input has no rows")
    return rows


def balanced_accuracy(pairs):
    """pairs: list of (y_true, y_pred). Mean of per-class recall."""
    by_class = {}
    for y, p in pairs:
        by_class.setdefault(y, [0, 0])
        by_class[y][1] += 1
        if y == p:
            by_class[y][0] += 1
    recalls = [c / n for c, n in by_class.values() if n > 0]
    if not recalls:
        raise SystemExit("no classes found")
    return sum(recalls) / len(recalls)


def paired_diff(pairs):
    """Per-row correct indicators diff for model A minus model B.
    pairs rows: (y, predA, predB)."""
    return [1.0 if (y == a) else 0.0 for y, a, _ in pairs], \
           [1.0 if (y == b) else 0.0 for y, _, b in pairs]


def percentile_ci(vals, iters, seed, lo=2.5, hi=97.5):
    rng = random.Random(seed)
    n = len(vals)
    stats = []
    for _ in range(iters):
        sample = [vals[rng.randrange(n)] for _ in range(n)]
        stats.append(sum(sample) / n)
    stats.sort()
    return stats[math.floor(lo / 100 * (iters - 1))], stats[math.ceil(hi / 100 * (iters - 1))]


def bootstrap_metric_ci(rows, ycol_idx, pred_idx, iters, seed, metric="balanced_accuracy"):
    """Resample row indices; compute balanced accuracy on resampled rows."""
    rng = random.Random(seed)
    n = len(rows)
    stats = []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        pairs = [(rows[i][ycol_idx], rows[i][pred_idx]) for i in idx]
        stats.append(balanced_accuracy(pairs))
    stats.sort()
    return stats[math.floor(2.5 / 100 * (iters - 1))], \
           stats[math.ceil(97.5 / 100 * (iters - 1))], \
           sum(stats) / len(stats)


def mde_paired(se_diff, alpha=0.05, power=0.80):
    """Smallest true mean diff detectable with given power (normal approx)."""
    z_a = 1.959964  # two-sided alpha=0.05
    z_p = 0.841621  # power=0.80
    return (z_a + z_p) * se_diff


def se_of_diff(rows, iters, seed):
    """Bootstrap SE of per-row correct-indicator mean diff (A - B)."""
    a_ind, b_ind = paired_diff(rows)
    n = len(a_ind)
    rng = random.Random(seed + 1)
    diffs = []
    for _ in range(iters):
        sa = sb = 0.0
        for _ in range(n):
            i = rng.randrange(n)
            sa += a_ind[i]
            sb += b_ind[i]
        diffs.append((sa - sb) / n)
    mean = sum(diffs) / len(diffs)
    var = sum((d - mean) ** 2 for d in diffs) / (len(diffs) - 1)
    return math.sqrt(max(var, 0.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="CSV with y_true and prediction columns")
    ap.add_argument("--ycol", default="y_true")
    ap.add_argument("--pcol", required=True, help="primary model prediction column")
    ap.add_argument("--pcol2", help="optional second model for paired comparison")
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    pcols = [args.pcol] + ([args.pcol2] if args.pcol2 else [])
    rows = read_rows(args.pred, args.ycol, pcols)

    point = balanced_accuracy([(r[0], r[1]) for r in rows])
    lo, hi, _ = bootstrap_metric_ci(rows, 0, 1, args.iters, args.seed)
    print(f"n = {len(rows)} rows, metric = balanced accuracy, iters = {args.iters}")
    print(f"point estimate      : {point:.4f}")
    print(f"95% CI (percentile) : [{lo:.4f}, {hi:.4f}]")
    print(f"CI width            : {hi - lo:.4f}")

    if args.pcol2:
        a_ind, b_ind = paired_diff(rows)
        obs = sum(a - b for a, b in zip(a_ind, b_ind)) / len(a_ind)
        se = se_of_diff(rows, args.iters, args.seed)
        # percentile CI for the diff
        rng = random.Random(args.seed + 2)
        n = len(a_ind)
        stats = []
        for _ in range(args.iters):
            s = 0.0
            for _ in range(n):
                i = rng.randrange(n)
                s += a_ind[i] - b_ind[i]
            stats.append(s / n)
        stats.sort()
        dlo, dhi = stats[math.floor(2.5 / 100 * (args.iters - 1))], \
                   stats[math.ceil(97.5 / 100 * (args.iters - 1))]
        print(f"\npaired diff ({args.pcol} - {args.pcol2}):")
        print(f"observed diff       : {obs:+.4f}")
        print(f"95% CI (percentile) : [{dlo:+.4f}, {dhi:+.4f}]")
        print(f"bootstrap SE        : {se:.4f}")
        print(f"MDE (80% power)     : {mde_paired(se):.4f}")
        print("-> improvements smaller than MDE are indistinguishable from noise at n=%d" % n)


if __name__ == "__main__":
    main()
