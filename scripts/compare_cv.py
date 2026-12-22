"""
Paired comparison of model variants across block cross-validation folds.

Reads <root>/fold<k>/<model>/metrics.json (and the shuffled-control root),
pairs runs by fold, and reports for each comparison the mean difference with
a 95% t confidence interval, a paired t-test, a Wilcoxon signed-rank test, and
Holm-adjusted p-values across all comparisons of a metric.

Usage:
    python scripts/compare_cv.py --root outputs/v3_blockcv \
        --shuffled-root outputs/v3_blockcv_shuffled
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

METRICS = [
    ("mean_sam_deg",         "Test recon SAM (deg)", -1),
    ("spatial_coherence",    "Spatial coherence",    +1),
    ("silhouette_score",     "Silhouette",           +1),
    ("davies_bouldin_index", "Davies-Bouldin",       -1),
]

DIRS = {
    "PooledAttn":  "pooledattnfusion",
    "NoTAGCL":     "gc_suae_notagcl",
    "SpatialDec":  "gc_suae_spatialdec_notagcl",
    "IIRSOnly":    "gc_suae_iirsonly_spatialdec",
    "IIRSOnlyAE":  "gc_suae_iirsonly_spatialae",
    "EarlyFusion": "gc_suae_earlyfusion_spatialdec",
}

# (label, model A, model B, question). A positive "better" value favours A.
COMPARISONS = [
    ("SpatialDec vs IIRSOnly",  "SpatialDec", "IIRSOnly",
     "does DEM/FeO fusion help, all else equal?"),
    ("EarlyFusion vs IIRSOnly", "EarlyFusion", "IIRSOnly",
     "does a second fusion design (input stacking) help?"),
    ("SpatialDec vs Shuffled",  "SpatialDec", "Shuffled",
     "is the gain from aux information rather than extra layers?"),
    ("IIRSOnly vs PooledAttn",  "IIRSOnly",   "PooledAttn",
     "what does the spatial decoder alone buy over the best baseline?"),
    ("SpatialDec vs PooledAttn", "SpatialDec", "PooledAttn",
     "full model against the best baseline"),
    ("SpatialDec vs NoTAGCL",   "SpatialDec", "NoTAGCL",
     "the decoder fix itself"),
    ("IIRSOnly vs IIRSOnlyAE",  "IIRSOnly",   "IIRSOnlyAE",
     "what does the LMM constraint cost against the same head unconstrained?"),
    ("IIRSOnlyAE vs PooledAttn", "IIRSOnlyAE", "PooledAttn",
     "how much of the gain is removing the bottleneck alone?"),
]


def load(root, subdir):
    out = {}
    for d in sorted(glob.glob(os.path.join(root, "fold*"))):
        f = os.path.join(d, subdir, "metrics.json")
        if os.path.exists(f):
            out[int(os.path.basename(d)[4:])] = json.load(open(f))
    return out


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--shuffled-root", default=None)
    args = ap.parse_args()

    runs = {m: load(args.root, d) for m, d in DIRS.items()}
    runs = {m: r for m, r in runs.items() if r}
    if args.shuffled_root:
        runs["Shuffled"] = load(args.shuffled_root, DIRS["SpatialDec"])

    folds = sorted(set.intersection(*(set(r) for r in runs.values() if r)))
    if not folds:
        sys.exit("no fold has results for every model")
    print(f"folds with complete results: {folds} (n={len(folds)})")
    splits = {runs[m][k].get("sam_eval_split") for m in runs for k in folds}
    print(f"recon SAM measured on: {splits}\n")

    print("Per-model mean ± sd over folds")
    for key, name, _ in METRICS:
        cells = []
        for m in runs:
            v = np.array([runs[m][k][key] for k in folds])
            cells.append(f"{m} {v.mean():.3f}±{v.std(ddof=1):.3f}")
        print(f"  {name:22s} " + " | ".join(cells))

    for key, name, sign in METRICS:
        print(f"\n{name}  (better = {'lower' if sign < 0 else 'higher'})")
        rows, ps = [], []
        for label, a, b, q in COMPARISONS:
            if a not in runs or b not in runs:
                continue
            va = np.array([runs[a][k][key] for k in folds])
            vb = np.array([runs[b][k][key] for k in folds])
            diff = sign * (va - vb)          # positive = A better
            n = len(diff)
            se = diff.std(ddof=1) / np.sqrt(n)
            half = stats.t.ppf(0.975, n - 1) * se
            p_t = stats.ttest_rel(va, vb).pvalue
            p_w = stats.wilcoxon(va, vb).pvalue if np.any(va != vb) else 1.0
            wins = int((diff > 0).sum())
            rows.append((label, diff.mean(), half, p_t, p_w, wins, n, q))
            ps.append(p_t)
        for (label, m, half, p_t, p_w, wins, n, q), p_h in zip(rows, holm(np.array(ps))):
            verdict = "A better" if (p_h < 0.05 and m > 0) else ("B better" if (p_h < 0.05 and m < 0) else "no clear difference")
            print(f"  {label:26s} A-better by {m:+.3f} [95% CI {m - half:+.3f}, {m + half:+.3f}]  "
                  f"t p={p_t:.4f} Holm p={p_h:.4f} Wilcoxon p={p_w:.4f}  A wins {wins}/{n}  -> {verdict}")
            print(f"  {'':26s} ({q})")


if __name__ == "__main__":
    main()
