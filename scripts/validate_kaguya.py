"""
Validate per-pixel LMM abundances against Kaguya MI mineral maps.

For each block-CV fold k, the fold's IIRS-only LMM model (which never sees
DEM, FeO or any Kaguya product) produces abundance maps for the whole scene.
A linear model with intercept is fitted from per-pixel features to each
Kaguya mineral map (plagioclase, olivine, orthopyroxene, clinopyroxene) on
pixels of the fold's training blocks and scored (R^2) on pixels of its test
block. Features compared:

    abundances   the model's n_minerals abundance maps
    pca          the same number of principal components of the input
                 spectra (PCA fitted on training pixels): an assumption-free
                 summary of equal dimension
    spectrum     all input bands: a linear ceiling

Kaguya windows come from scripts/fetch_kaguya_minerals.py; IIRS pixel
coordinates from the IIRS *_d_loc_*_ard.img location cube.

Usage:
    python scripts/validate_kaguya.py --config configs/ablation.yaml \
        --loc data/raw/ch2_iir_..._d_loc_d18_ard.img \
        --kaguya-dir data/processed/kaguya --cv-root outputs/v3_blockcv
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import yaml
from scipy import stats
from scipy.ndimage import map_coordinates
from torch.utils.data import DataLoader

from data.dataset import LunarMultimodalDataset, block_split_indices
from models.architectures import build_model

MINERALS = ["PlagioclasePercent", "OlivinePercent", "OrthopyroxenePercent", "ClinopyroxenePercent"]
MODEL_DIR = "gc_suae_iirsonly_spatialdec"


def read_loc(path, lines, samples):
    cube = np.fromfile(path, dtype="<f4").reshape(4, lines, samples)
    return cube[0], cube[1]          # longitude, latitude (deg)


def kaguya_on_iirs(npz_path, lon, lat):
    """Bilinearly sample a Kaguya lon/lat window at each IIRS pixel centre."""
    k = np.load(npz_path)
    a, west, north, px = k["data"], float(k["west"]), float(k["north"]), float(k["px"])
    a = np.where(a > -1e30, a, np.nan)
    col = (lon - west) / px - 0.5
    row = (north - lat) / px - 0.5
    out = map_coordinates(np.nan_to_num(a, nan=0.0), [row.ravel(), col.ravel()], order=1, mode="constant", cval=np.nan)
    bad = map_coordinates(np.isnan(a).astype(np.float32), [row.ravel(), col.ravel()], order=1, mode="constant", cval=1.0)
    out[bad > 0] = np.nan
    return out.reshape(lon.shape)


def footprint(indices, idx, ps, shape):
    m = np.zeros(shape, dtype=bool)
    for i in idx:
        r, c = indices[i]
        m[r:r + ps, c:c + ps] = True
    return m


def r2(y, yhat):
    return 1.0 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def fit_score(Xtr, ytr, Xte, yte):
    A = np.c_[Xtr, np.ones(len(Xtr))]
    w, *_ = np.linalg.lstsq(A, ytr, rcond=None)
    return r2(yte, np.c_[Xte, np.ones(len(Xte))] @ w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--loc", required=True)
    ap.add_argument("--kaguya-dir", required=True)
    ap.add_argument("--cv-root", required=True)
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--max-train-pixels", type=int, default=200_000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--coarse", type=int, default=16,
                    help="Cell size (IIRS pixels) for the within-region test.")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    d = cfg["data"]
    ds = LunarMultimodalDataset(
        d["iirs_hdr"], d["iirs_qub"], d["dem_path"], d["feo_path"], band_start=0,
        band_end=d.get("n_bands", 86), patch_size=d["patch_size"], stride=d["stride"],
        min_valid_fraction=d.get("min_valid_fraction", 1.0),
        pixel_size_m=tuple(d["pixel_size_m"]), feo_max_valid=d.get("feo_max_valid"),
    )
    H, W, ps = ds.H, ds.W, ds.patch_size
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=2)

    # Normalised input spectra on the scene grid (identical in overlapping patches).
    n_bands = d.get("n_bands", 86)
    spec = np.zeros((H, W, n_bands), dtype=np.float32)
    covered = np.zeros((H, W), dtype=bool)
    i = 0
    for b in loader:
        x = b["iirs"].numpy()
        for j in range(len(x)):
            r, c = ds.indices[i]
            spec[r:r + ps, c:c + ps] = x[j].transpose(1, 2, 0)
            covered[r:r + ps, c:c + ps] = True
            i += 1

    lon, lat = read_loc(args.loc, H, W)
    kag = {m: kaguya_on_iirs(os.path.join(args.kaguya_dir, f"{m}.npz"), lon, lat) for m in MINERALS}
    print(f"[Kaguya] sampled at {covered.sum()} covered IIRS pixels")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = {"n_bands": n_bands, "latent_dim": 128, "patch_size": ps, "n_minerals": 6,
            "d_model": 256, "n_heads": 8, "spatial_decoder": True, "use_aux": False}
    rng = np.random.default_rng(0)
    res = {f: {m: [] for m in MINERALS} for f in ("abundances", "pca", "spectrum")}
    # Within-region test: cells of args.coarse x args.coarse pixels inside the
    # fold's test block, 5-fold random CV of the linear map. The LMM model
    # never saw these pixels; fitting inside one region sidesteps calibration
    # offsets between Kaguya orbit strips that break transfer across regions.
    win = {f: {m: [] for m in MINERALS} for f in ("abundances", "pca", "spectrum")}

    for k in range(args.folds):
        model = build_model("GC_SUAE", base).to(device).eval()
        ck = torch.load(os.path.join(args.cv_root, f"fold{k}", MODEL_DIR, "best_model.pth"),
                        map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"])

        ab = np.zeros((H, W, 6), dtype=np.float32)
        cnt = np.zeros((H, W), dtype=np.float32)
        i = 0
        with torch.no_grad():
            for b in loader:
                b = {kk: v.to(device) if isinstance(v, torch.Tensor) else v for kk, v in b.items()}
                a = model(b)["abundances"].cpu().numpy()
                for j in range(len(a)):
                    r, c = ds.indices[i]
                    ab[r:r + ps, c:c + ps] += a[j].transpose(1, 2, 0)
                    cnt[r:r + ps, c:c + ps] += 1
                    i += 1
        ab /= np.maximum(cnt, 1)[..., None]

        tr, _, te, _ = block_split_indices(ds.indices, ps, seed=k, n_blocks=d.get("n_blocks", 10), fold=k)
        m_tr = footprint(ds.indices, tr, ps, (H, W))
        m_te = footprint(ds.indices, te, ps, (H, W)) & ~m_tr
        ok = np.all([np.isfinite(kag[m]) for m in MINERALS], axis=0)
        p_tr = np.flatnonzero((m_tr & ok).ravel())
        p_te = np.flatnonzero((m_te & ok).ravel())
        if len(p_tr) > args.max_train_pixels:
            p_tr = rng.choice(p_tr, args.max_train_pixels, replace=False)

        S = spec.reshape(-1, n_bands)
        mu = S[p_tr].mean(0)
        _, _, Vt = np.linalg.svd(S[p_tr] - mu, full_matrices=False)
        P = (S - mu) @ Vt[:6].T
        feats = {"abundances": ab.reshape(-1, 6), "pca": P, "spectrum": S}

        line = []
        for m in MINERALS:
            y = kag[m].ravel()
            for f, X in feats.items():
                res[f][m].append(fit_score(X[p_tr], y[p_tr], X[p_te], y[p_te]))
            line.append(f"{m[:4]} ab {res['abundances'][m][-1]:.3f} pca {res['pca'][m][-1]:.3f} "
                        f"spec {res['spectrum'][m][-1]:.3f}")
        print(f"fold {k} (test px {len(p_te)}): " + " | ".join(line), flush=True)

        f = args.coarse
        rows_te = np.flatnonzero(m_te.any(axis=1))
        r0, r1 = rows_te.min(), rows_te.max() + 1
        hh, ww = ((r1 - r0) // f) * f, (W // f) * f
        def cells(a):
            a = a[r0:r0 + hh, :ww].reshape(hh // f, f, ww // f, f, -1)
            return a.mean(axis=(1, 3)).reshape(-1, a.shape[-1])
        cmask = cells((m_te & ok)[..., None].astype(np.float32))[:, 0] == 1.0
        cf = {name: cells(X.reshape(H, W, -1))[cmask] for name, X in feats.items()}
        folds5 = rng.permutation(cmask.sum()) % 5
        for m in MINERALS:
            y = cells(np.nan_to_num(kag[m])[..., None])[cmask, 0]
            for name, X in cf.items():
                sc = []
                for g in range(5):
                    trm, tem = folds5 != g, folds5 == g
                    sc.append(fit_score(X[trm], y[trm], X[tem], y[tem]))
                win[name][m].append(float(np.mean(sc)))

    print("\nHeld-out R^2 of Kaguya mineral maps (mean ± sd over folds)")
    summary = {}
    for m in MINERALS + ["mean"]:
        if m == "mean":
            v = {f: np.mean([res[f][mm] for mm in MINERALS], axis=0) for f in res}
        else:
            v = {f: np.array(res[f][m]) for f in res}
        diff = v["abundances"] - v["pca"]
        p = stats.ttest_rel(v["abundances"], v["pca"]).pvalue
        pw = stats.wilcoxon(v["abundances"], v["pca"]).pvalue
        n = len(diff)
        half = stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n)
        print(f"  {m:22s} abundances {v['abundances'].mean():.3f}±{v['abundances'].std(ddof=1):.3f}  "
              f"pca {v['pca'].mean():.3f}±{v['pca'].std(ddof=1):.3f}  "
              f"spectrum {v['spectrum'].mean():.3f}±{v['spectrum'].std(ddof=1):.3f}  "
              f"ab-pca {diff.mean():+.3f} [{diff.mean() - half:+.3f}, {diff.mean() + half:+.3f}] "
              f"t p={p:.4f} W p={pw:.4f} ab wins {(diff > 0).sum()}/{n}")
        summary[m] = {f: v[f].tolist() for f in v}
    print(f"\nWithin-region R^2 on {args.coarse}x{args.coarse}-pixel cells of each held-out block "
          "(5-fold CV inside the block; mean ± sd over folds)")
    for m in MINERALS + ["mean"]:
        if m == "mean":
            v = {f: np.mean([win[f][mm] for mm in MINERALS], axis=0) for f in win}
        else:
            v = {f: np.array(win[f][m]) for f in win}
        diff = v["abundances"] - v["pca"]
        n = len(diff)
        half = stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n)
        print(f"  {m:22s} abundances {v['abundances'].mean():.3f}±{v['abundances'].std(ddof=1):.3f}  "
              f"pca {v['pca'].mean():.3f}±{v['pca'].std(ddof=1):.3f}  "
              f"spectrum {v['spectrum'].mean():.3f}±{v['spectrum'].std(ddof=1):.3f}  "
              f"ab-pca {diff.mean():+.3f} [{diff.mean() - half:+.3f}, {diff.mean() + half:+.3f}] "
              f"t p={stats.ttest_rel(v['abundances'], v['pca']).pvalue:.4f} "
              f"W p={stats.wilcoxon(v['abundances'], v['pca']).pvalue:.4f} ab wins {(diff > 0).sum()}/{n}")
        summary["within_" + m] = {f: v[f].tolist() for f in v}
    if args.out:
        json.dump(summary, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
