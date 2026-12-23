"""
Paired comparison of model variants across block cross-validation folds.

Reads <root>/fold<k>/<model>/metrics.json (and the shuffled-control root),
pairs runs by fold, and reports for each comparison the mean difference with
a 95% confidence interval, a paired test, a Wilcoxon signed-rank test, and
Holm-adjusted p-values across the comparisons of a metric.

The folds share most of their training data, so their differences are not
independent and a plain paired t-test is anti-conservative. The interval and
the paired test therefore use the corrected resampled t-test of Nadeau and
Bengio (2003), which inflates the variance by (1/k + n_test/n_train). The
test/train ratio is taken from the split itself when --config is given.

Usage:
    python scripts/compare_cv.py --root results/block_cv \
        --shuffled-root results/block_cv_shuffled --config configs/ablation.yaml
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
    ("mean_mse",             "Test recon MSE",       -1),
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
    "IIRSOnlyNoAux": "gc_suae_iirsonly_spatialdec_noaux",
}

# (label, model A, model B, question). A positive "better" value favours A.
COMPARISONS = [
    ("SpatialDec vs IIRSOnly",  "SpatialDec", "IIRSOnly",
     "does DEM/FeO fusion help, all else equal?"),
    ("EarlyFusion vs IIRSOnly", "EarlyFusion", "IIRSOnly",
     "does a second fusion design (input stacking) help?"),
    ("SpatialDec vs Shuffled",  "SpatialDec", "Shuffled",
     "is the gain from aux information rather than extra layers?"),
    ("SpatialDec vs NoTAGCL",   "SpatialDec", "NoTAGCL",
     "spatial decoder against the pooled decoder, same fusion"),
    ("IIRSOnly vs IIRSOnlyAE",  "IIRSOnly",   "IIRSOnlyAE",
     "what does the LMM constraint cost against the same head unconstrained?"),
    ("IIRSOnly vs IIRSOnlyNoAux", "IIRSOnly", "IIRSOnlyNoAux",
     "do the FeO/elevation prediction heads change reconstruction?"),
]


def test_train_ratio(config_path, folds):
    """Mean n_test/n_train over the given folds, from the block split itself."""
    import yaml
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from data.dataset import block_split_indices, dataset_from_config
    d = yaml.safe_load(open(config_path))["data"]
    ds = dataset_from_config(d)
    r = []
    for k in folds:
        tr, _, te, _ = block_split_indices(ds.indices, ds.patch_size, seed=k,
                                           n_blocks=d.get("n_blocks", 10), fold=k)
        r.append(len(te) / len(tr))
    return float(np.mean(r))


def corrected_ttest(diff, ratio):
    """Nadeau-Bengio corrected resampled t: (mean, CI half-width, two-sided p)."""
    n = len(diff)
    var = diff.var(ddof=1) * (1.0 / n + ratio)
    if var == 0:
        return diff.mean(), 0.0, 1.0
    t = diff.mean() / np.sqrt(var)
    half = stats.t.ppf(0.975, n - 1) * np.sqrt(var)
    return diff.mean(), half, float(2 * stats.t.sf(abs(t), n - 1))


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


def fmt(key):
    """MSE sits near 1e-4, so fixed three decimals would print it as zero."""
    return ".3e" if key == "mean_mse" else ".3f"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--shuffled-root", default=None)
    ap.add_argument("--config", default=None,
                    help="config used for training; gives the exact test/train ratio")
    ap.add_argument("--test-train-ratio", type=float, default=None,
                    help="n_test/n_train for the corrected t-test if --config is not given")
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
    print(f"recon SAM measured on: {splits}")
    if args.config:
        ratio = test_train_ratio(args.config, folds)
    elif args.test_train_ratio is not None:
        ratio = args.test_train_ratio
    else:
        sys.exit("give --config or --test-train-ratio for the corrected t-test")
    print(f"corrected resampled t-test, n_test/n_train = {ratio:.4f}\n")

    print("Per-model mean ± sd over folds")
    for key, name, _ in METRICS:
        f = fmt(key)
        cells = []
        for m in runs:
            v = np.array([runs[m][k][key] for k in folds])
            cells.append(f"{m} {v.mean():{f}}±{v.std(ddof=1):{f}}")
        print(f"  {name:22s} " + " | ".join(cells))

    for key, name, sign in METRICS:
        f = "+" + fmt(key)
        print(f"\n{name}  (better = {'lower' if sign < 0 else 'higher'})")
        rows, ps = [], []
        for label, a, b, q in COMPARISONS:
            if a not in runs or b not in runs:
                continue
            va = np.array([runs[a][k][key] for k in folds])
            vb = np.array([runs[b][k][key] for k in folds])
            diff = sign * (va - vb)          # positive = A better
            n = len(diff)
            _, half, p_t = corrected_ttest(diff, ratio)
            p_w = stats.wilcoxon(va, vb).pvalue if np.any(va != vb) else 1.0
            wins = int((diff > 0).sum())
            rows.append((label, diff.mean(), half, p_t, p_w, wins, n, q))
            ps.append(p_t)
        for (label, m, half, p_t, p_w, wins, n, q), p_h in zip(rows, holm(np.array(ps))):
            verdict = "A better" if (p_h < 0.05 and m > 0) else ("B better" if (p_h < 0.05 and m < 0) else "no clear difference")
            print(f"  {label:26s} A-better by {m:{f}} [95% CI {m - half:{f}}, {m + half:{f}}]  "
                  f"corr. t p={p_t:.4f} Holm p={p_h:.4f} Wilcoxon p={p_w:.4f}  A wins {wins}/{n}  -> {verdict}")
            print(f"  {'':26s} ({q})")


if __name__ == "__main__":
    main()
