"""
Re-score saved block-CV checkpoints on their held-out test block.

Earlier versions of compute_sam_reconstruction rounded the test MSE to six
decimals, which leaves only two significant figures at the error levels these
models reach. This script reloads every best_model.pth, recomputes the test
SAM and MSE at full precision, checks the SAM against the value already in
metrics.json, and writes the full-precision values back.

Usage:
    python scripts/rescore_checkpoints.py --config configs/ablation.yaml \
        --root outputs/v4_blockcv --shuffled-root outputs/v4_blockcv_shuffled
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import yaml
from torch.utils.data import DataLoader, Subset

from data.dataset import block_split_indices, dataset_from_config
from models.architectures import build_model
from utils.evaluation import compute_sam_reconstruction

# A stored SAM was rounded to 0.001 deg; anything beyond rounding plus GPU
# non-determinism means the checkpoint is not the model that was scored.
SAM_TOLERANCE_DEG = 0.002


def build(model_cfg, data_cfg):
    name = model_cfg["name"]
    return build_model("GC_SUAE" if name.startswith("GC_SUAE") else name, {
        "n_bands":    data_cfg.get("n_bands", 86),
        "latent_dim": model_cfg.get("latent_dim", 64),
        "patch_size": data_cfg.get("patch_size", 64),
        "n_minerals": 6,
        "d_model":    256,
        "n_heads":    8,
        "spatial_decoder": model_cfg.get("spatial_decoder", False),
        "use_aux":    model_cfg.get("use_aux", True),
        "lmm":        model_cfg.get("lmm", True),
        "fusion":     model_cfg.get("fusion", "attention"),
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ablation.yaml")
    ap.add_argument("--root", required=True)
    ap.add_argument("--shuffled-root")
    ap.add_argument("--folds", type=int, default=10)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    data_cfg = cfg["data"]
    by_dir = {m["name"].lower(): m for m in cfg["models"].values()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    roots = [(args.root, False)]
    if args.shuffled_root:
        roots.append((args.shuffled_root, True))

    real = dataset_from_config(data_cfg)
    worst, n = 0.0, 0
    for root, shuffled in roots:
        for k in range(args.folds):
            ds = dataset_from_config(data_cfg, shuffle_aux_seed=k) if shuffled else real
            _, _, te, _ = block_split_indices(ds.indices, ds.patch_size, seed=k,
                                              n_blocks=data_cfg.get("n_blocks", 10), fold=k)
            loader = DataLoader(Subset(ds, te), batch_size=4, shuffle=False)
            fold_dir = os.path.join(root, f"fold{k}")
            for d in sorted(os.listdir(fold_dir)):
                ckpt = os.path.join(fold_dir, d, "best_model.pth")
                mpath = os.path.join(fold_dir, d, "metrics.json")
                if d not in by_dir or not os.path.exists(ckpt):
                    continue
                model = build(by_dir[d], data_cfg).to(device)
                state = torch.load(ckpt, map_location=device, weights_only=False)
                model.load_state_dict(state["model_state"])
                got = compute_sam_reconstruction(model, loader, device)

                metrics = json.load(open(mpath))
                diff = abs(got["mean_sam_deg"] - metrics["mean_sam_deg"])
                if diff > SAM_TOLERANCE_DEG:
                    sys.exit(f"{mpath}: SAM {got['mean_sam_deg']:.4f} does not match "
                             f"stored {metrics['mean_sam_deg']:.3f}")
                worst, n = max(worst, diff), n + 1
                metrics.update(got, sam_mse_rescored=True)
                json.dump(metrics, open(mpath, "w"), indent=2)
                print(f"{os.path.basename(root):22s} fold{k} {d:34s} "
                      f"SAM {got['mean_sam_deg']:.4f}  MSE {got['mean_mse']:.4e}", flush=True)

    print(f"\nrescored {n} checkpoints; largest SAM change {worst:.4f} deg")


if __name__ == "__main__":
    main()
