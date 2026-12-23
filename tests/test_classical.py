"""Checks for the VCA + FCLS baseline on synthetic linear mixtures."""

import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from run_classical_baselines import LinearReconstructor, fcls, select_vca, vca  # noqa: E402

from utils.evaluation import compute_sam_reconstruction  # noqa: E402


def angles_deg(A, B):
    """Per-column spectral angle between matched columns of A and B."""
    cos = (A * B).sum(0) / (np.linalg.norm(A, axis=0) * np.linalg.norm(B, axis=0))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def synthetic(K=6, L=86, N=20000, seed=0, pure=True):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, L)
    E = np.stack([0.3 + 0.2 * np.sin(2 * np.pi * (k + 1) * t / 3 + k) + 0.1 * k / K
                  for k in range(K)], axis=1)
    A = rng.dirichlet(np.full(K, 0.5), size=N).T
    if pure:
        A[:, :K] = np.eye(K)            # one pure pixel per endmember, as VCA assumes
    return E, A, E @ A


def test_vca_recovers_endmembers_from_pure_pixels():
    E, _, Y = synthetic()
    E_hat, _ = vca(Y, 6, np.random.default_rng(0))
    # match each true endmember to its closest estimate
    cos = (E.T @ E_hat) / np.outer(np.linalg.norm(E, axis=0), np.linalg.norm(E_hat, axis=0))
    assert sorted(cos.argmax(1)) == list(range(6)), "two endmembers mapped to the same estimate"
    assert angles_deg(E, E_hat[:, cos.argmax(1)]).max() < 0.5


def test_vca_low_snr_branch_still_finds_every_endmember():
    E, _, Y = synthetic()
    Y = Y + np.random.default_rng(1).normal(0, 0.05, Y.shape)
    E_hat, snr = vca(Y, 6, np.random.default_rng(0))
    assert snr < 15 + 10 * np.log10(6)
    cos = (E.T @ E_hat) / np.outer(np.linalg.norm(E, axis=0), np.linalg.norm(E_hat, axis=0))
    assert sorted(cos.argmax(1)) == list(range(6))
    assert angles_deg(E, E_hat[:, cos.argmax(1)]).max() < 5


def test_fcls_abundances_are_constrained_and_exact():
    E, A, Y = synthetic(N=500)
    A_hat = fcls(E, Y)
    assert (A_hat >= 0).all()
    assert np.allclose(A_hat.sum(0), 1, atol=1e-4)
    assert np.abs(A_hat - A).max() < 1e-3


def test_fcls_satisfies_constraints_on_data_outside_the_simplex():
    E, _, Y = synthetic(N=200)
    Y = Y + np.random.default_rng(1).normal(0, 0.05, Y.shape)
    A_hat = fcls(E, Y)
    assert (A_hat >= 0).all()
    assert np.allclose(A_hat.sum(0), 1, atol=1e-4)


class _Patches(Dataset):
    def __init__(self, X):
        self.X = X

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return {"iirs": torch.from_numpy(self.X[i])}


def test_wrapper_scores_like_the_neural_models():
    rng = np.random.default_rng(0)
    X = rng.random((6, 86, 8, 8)).astype(np.float32)
    loader = DataLoader(_Patches(X), batch_size=4)
    exact = compute_sam_reconstruction(LinearReconstructor(lambda Y: Y), loader, torch.device("cpu"))
    assert exact["mean_sam_deg"] < 0.1
    flat = compute_sam_reconstruction(
        LinearReconstructor(lambda Y: np.ones_like(Y)), loader, torch.device("cpu"))
    # against a flat spectrum the angle is the spectrum's angle to the ones vector
    Y = X.transpose(1, 0, 2, 3).reshape(86, -1)
    expected = angles_deg(Y, np.ones_like(Y)).mean()
    # six patches in batches of four: a plain per-pixel mean, whatever the batching
    assert abs(flat["mean_sam_deg"] - expected) < 1e-3


def test_screened_selection_ignores_outlier_pixels():
    E, _, Y = synthetic()
    rng = np.random.default_rng(2)
    Y = Y + rng.normal(0, 0.01, Y.shape)
    # a small cluster of spiky, near-black pixels like the IIRS shadow artefacts
    junk = np.abs(rng.normal(0, 0.05, (Y.shape[0], 40))) * (rng.random((Y.shape[0], 40)) < 0.1) * 10
    Y = np.concatenate([Y, junk], axis=1)
    E_hat, info = select_vca(Y, 6, 2000, np.random.default_rng(0))
    assert info["screen_pct"] > 0
    cos = (E.T @ E_hat) / np.outer(np.linalg.norm(E, axis=0), np.linalg.norm(E_hat, axis=0))
    assert sorted(cos.argmax(1)) == list(range(6))
    assert angles_deg(E, E_hat[:, cos.argmax(1)]).max() < 3
