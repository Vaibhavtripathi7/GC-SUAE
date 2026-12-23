"""
Classical unmixing baselines under the same block cross-validation as the
neural models.

For each fold, VCA (Nascimento and Bioucas-Dias, 2005) extracts K endmembers
from the training-block pixels, FCLS (non-negative, sum-to-one least squares)
unmixes every held-out test patch with them, and reconstruction SAM is
measured with the same metric, batching and normalised data as
run_ablation.py.

VCA picks the most extreme pixels, so on raw IIRS data it returns shadowed,
clipped and noisy pixels as endmembers, and its random projections make one
run unreliable. Before extraction, pixels in the lowest and highest q% of
mean reflectance and the highest q% of rank-K PCA residual are set aside;
for each q in SCREEN_LEVELS, VCA runs N_RUNS times, and the endmember set with
the lowest FCLS reconstruction SAM on a sample of training pixels is kept.
The test block plays no part in either choice.

Alongside it, "pca" is the training mean plus the first K-1 principal
components, fitted on the same training pixels. K endmembers under the
sum-to-one constraint span a (K-1)-dimensional affine subspace, so this is the
best least-squares reconstruction any K-endmember linear mixture can reach.

Each writes <root>/fold<k>/<name>/metrics.json. The paired comparisons
against the neural models go to <root>/classical_baselines.txt, as their own
Holm family, so comparison.txt is unchanged. Intervals and p-values use the
corrected resampled t-test (Nadeau and Bengio, 2003), as in compare_cv.py.

Usage:
    python scripts/run_classical_baselines.py --root outputs/v3_blockcv
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy import stats
from scipy.optimize import nnls
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data.dataset import block_split_indices, dataset_from_config  # noqa: E402
from utils.evaluation import compute_sam_reconstruction  # noqa: E402


def estimate_snr(Y, y_mean, x_proj):
    L, N = Y.shape
    p = x_proj.shape[0]
    p_y = np.sum(Y ** 2) / N
    p_x = np.sum(x_proj ** 2) / N + np.sum(y_mean ** 2)
    return 10 * np.log10((p_x - p / L * p_y) / (p_y - p_x))


def vca(Y, R, rng):
    """Vertex component analysis. Y is (bands, pixels); returns (bands, R)."""
    L, N = Y.shape
    y_mean = Y.mean(axis=1, keepdims=True)
    Y0 = Y - y_mean
    Ud = np.linalg.svd(Y0 @ Y0.T / N)[0][:, :R]
    x_proj = Ud.T @ Y0
    snr = estimate_snr(Y, y_mean, x_proj)

    if snr < 15 + 10 * np.log10(R):
        # Low SNR: project onto the (R-1)-dim affine subspace through the mean.
        d = R - 1
        Yp = Ud[:, :d] @ x_proj[:d] + y_mean
        x = x_proj[:d]
        c = np.sqrt(np.max(np.sum(x ** 2, axis=0)))
        y = np.vstack([x, c * np.ones((1, N))])
    else:
        # High SNR: projective projection onto the R-dim signal subspace.
        Ud = np.linalg.svd(Y @ Y.T / N)[0][:, :R]
        x = Ud.T @ Y
        Yp = Ud @ x
        u = x.mean(axis=1, keepdims=True)
        y = x / np.sum(x * u, axis=0, keepdims=True)

    idx = np.zeros(R, dtype=int)
    A = np.zeros((R, R))
    A[-1, 0] = 1
    for i in range(R):
        w = rng.random((R, 1))
        f = w - A @ np.linalg.pinv(A) @ w
        f /= np.linalg.norm(f)
        idx[i] = np.argmax(np.abs(f.T @ y))
        A[:, i] = y[:, idx[i]]
    return Yp[:, idx], float(snr)


SCREEN_LEVELS = (0.0, 1.0, 2.0, 5.0)
N_RUNS = 20


def fcls(E, Y, delta=1e3):
    """Fully constrained least squares. E (bands, K), Y (bands, pixels) -> (K, pixels)."""
    K = E.shape[1]
    E_aug = np.vstack([E, delta * np.ones((1, K))])
    out = np.empty((K, Y.shape[1]))
    for j in range(Y.shape[1]):
        out[:, j] = nnls(E_aug, np.append(Y[:, j], delta))[0]
    return out


def block_pixels(subset):
    """Unique pixels of a set of patches, as (bands, pixels)."""
    ds = subset.dataset
    rows = []
    seen = np.zeros((ds.H, ds.W), dtype=bool)
    ps = ds.patch_size
    for i in subset.indices:
        r, c = ds.indices[i]
        new = ~seen[r:r + ps, c:c + ps]
        seen[r:r + ps, c:c + ps] = True
        patch = ds[i]["iirs"].numpy()            # (B, ps, ps), normalised
        rows.append(patch[:, new])
    return np.concatenate(rows, axis=1)


def screen(Y, q, K):
    """Drop the q% darkest, q% brightest and q% worst-fitting (rank-K PCA residual) pixels."""
    if q == 0:
        return Y
    b = Y.mean(axis=0)
    m = Y.mean(axis=1, keepdims=True)
    U = np.linalg.svd(Y - m, full_matrices=False)[0][:, :K]
    res = np.linalg.norm((Y - m) - U @ (U.T @ (Y - m)), axis=0)
    keep = ((b > np.percentile(b, q)) & (b < np.percentile(b, 100 - q))
            & (res < np.percentile(res, 100 - q)))
    return Y[:, keep]


def sam_deg(E, Y):
    X = E @ fcls(E, Y)
    cos = (X * Y).sum(0) / (np.linalg.norm(X, axis=0) * np.linalg.norm(Y, axis=0) + 1e-12)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))).mean())


def select_vca(Y, K, n_check, rng):
    """Best VCA endmember set over screening levels and runs, by training-pixel SAM."""
    check = Y[:, rng.choice(Y.shape[1], size=min(n_check, Y.shape[1]), replace=False)]
    best = (np.inf, None, None, None)
    for q in SCREEN_LEVELS:
        Yq = screen(Y, q, K)
        for _ in range(N_RUNS):
            E, snr = vca(Yq, K, rng)
            err = sam_deg(E, check)
            if err < best[0]:
                best = (err, E, q, snr)
    err, E, q, snr = best
    return E, {"train_sam_deg": round(err, 3), "screen_pct": q, "vca_snr_db": round(snr, 2),
               "vca_runs_per_level": N_RUNS, "screen_levels": list(SCREEN_LEVELS)}


class LinearReconstructor(torch.nn.Module):
    """Wraps a per-pixel linear reconstruction so compute_sam_reconstruction can score it."""

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, batch):
        x = batch["iirs"].cpu().numpy()          # (b, B, H, W)
        b, B, H, W = x.shape
        Y = x.transpose(1, 0, 2, 3).reshape(B, -1)
        R = self.fn(Y).reshape(B, b, H, W).transpose(1, 0, 2, 3)
        return torch.from_numpy(np.ascontiguousarray(R, dtype=np.float32)), None


def run_fold(dataset, fold, K, n_fit, n_check, root):
    tr, va, te, _ = block_split_indices(dataset.indices, dataset.patch_size, seed=fold, fold=fold)
    train_ds, test_ds = Subset(dataset, tr), Subset(dataset, te)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False)
    rng = np.random.default_rng(fold)

    Ytr = block_pixels(train_ds)
    # rng also drives the VCA projections and the check sample, so a fold is reproducible
    sub = rng.choice(Ytr.shape[1], size=min(n_fit, Ytr.shape[1]), replace=False)
    Ytr = Ytr[:, sub]

    E, vca_info = select_vca(Ytr, K, n_check, rng)

    mean_tr = Ytr.mean(axis=1, keepdims=True)
    U = np.linalg.svd(Ytr - mean_tr, full_matrices=False)[0][:, :K - 1]

    methods = {
        "vca_fcls": (lambda Y: E @ fcls(E, Y), vca_info),
        "pca":      (lambda Y: mean_tr + U @ (U.T @ (Y - mean_tr)), {"n_components": K - 1}),
    }
    out = {}
    for name, (fn, extra) in methods.items():
        m = compute_sam_reconstruction(LinearReconstructor(fn), test_loader, torch.device("cpu"))
        m.update(extra, n_endmembers=K, sam_eval_split="test", fold=fold,
                 n_train_patches=len(tr), n_test_patches=len(te))
        d = os.path.join(root, f"fold{fold}", name)
        os.makedirs(d, exist_ok=True)
        json.dump(m, open(os.path.join(d, "metrics.json"), "w"), indent=2)
        out[name] = m["mean_sam_deg"]
    print(f"[fold {fold}] train={len(tr)} test={len(te)}  "
          + "  ".join(f"{k} {v:.3f}" for k, v in out.items()), flush=True)


def holm(p):
    order, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


def summarise(root, folds):
    def load(sub, key):
        return np.array([json.load(open(os.path.join(root, f"fold{k}", sub, "metrics.json")))[key]
                         for k in folds])

    subs = {
        "VCA+FCLS":   "vca_fcls",
        "PCA":        "pca",
        "IIRSOnly":   "gc_suae_iirsonly_spatialdec",
        "SpatialDec": "gc_suae_spatialdec_notagcl",
        "IIRSOnlyAE": "gc_suae_iirsonly_spatialae",
        "PooledAttn": "pooledattnfusion",
    }
    pairs = [("IIRSOnly", "VCA+FCLS"), ("SpatialDec", "VCA+FCLS"),
             ("IIRSOnlyAE", "VCA+FCLS"), ("IIRSOnlyAE", "PCA"), ("VCA+FCLS", "PCA")]
    ratio = np.mean([
        (lambda m: m["n_test_patches"] / m["n_train_patches"])(
            json.load(open(os.path.join(root, f"fold{k}", "pca", "metrics.json"))))
        for k in folds])

    lines = []
    for key, label, fmt in (("mean_sam_deg", "SAM (deg)", "{:+.3f}"),
                            ("mean_mse", "MSE", "{:+.3e}")):
        models = {m: load(sub, key) for m, sub in subs.items()}
        f = fmt.replace("+", "")
        lines.append(f"Held-out test {label}, {len(folds)} block-CV folds, mean ± sd")
        lines += [f"  {m:22s} {f.format(v.mean())} ± {f.format(v.std(ddof=1))}"
                  for m, v in models.items()]
        lines.append(f"Paired differences in {label} (positive = A lower), "
                     f"corrected resampled t-test (n_test/n_train = {ratio:.4f}), "
                     "Holm over these comparisons")
        rows, ps = [], []
        for a, b in pairs:
            d = models[b] - models[a]
            n = len(d)
            var = d.var(ddof=1) * (1.0 / n + ratio)
            half = stats.t.ppf(0.975, n - 1) * np.sqrt(var)
            p = float(2 * stats.t.sf(abs(d.mean()) / np.sqrt(var), n - 1))
            rows.append((a, b, d.mean(), half, p, stats.wilcoxon(d).pvalue, int((d > 0).sum()), n))
            ps.append(p)
        for (a, b, m, half, p, pw, wins, n), ph in zip(rows, holm(np.array(ps))):
            lines.append(f"  {a:10s} vs {b:9s} {fmt.format(m)} [{fmt.format(m - half)}, "
                         f"{fmt.format(m + half)}]  corr. t p={p:.4f} Holm p={ph:.4f} "
                         f"Wilcoxon p={pw:.4f}  A wins {wins}/{n}")
        lines.append("")
    text = "\n".join(lines)
    print("\n" + text)
    open(os.path.join(root, "classical_baselines.txt"), "w").write(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ablation.yaml")
    ap.add_argument("--root", required=True)
    ap.add_argument("--folds", default="0-9")
    ap.add_argument("--n-endmembers", type=int, default=6)
    ap.add_argument("--n-fit", type=int, default=200_000,
                    help="training pixels sampled for VCA and PCA")
    ap.add_argument("--n-check", type=int, default=3000,
                    help="training pixels used to choose among VCA runs")
    args = ap.parse_args()

    import yaml
    data_cfg = yaml.safe_load(open(args.config))["data"]
    dataset = dataset_from_config(data_cfg)
    lo, hi = (int(x) for x in args.folds.split("-"))
    folds = list(range(lo, hi + 1))
    for k in folds:
        run_fold(dataset, k, args.n_endmembers, args.n_fit, args.n_check, args.root)
    summarise(args.root, folds)


if __name__ == "__main__":
    main()
