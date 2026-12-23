"""
Multimodal lunar patch dataset: Chandrayaan-2 IIRS reflectance with TMC-2 DEM
(plus Sobel slope/aspect) and Kaguya MI FeO, using per-modality percentile
normalization and strided patch extraction.
"""

import os
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
import spectral.io.envi as envi
import torch
from scipy.ndimage import distance_transform_edt, sobel
from torch.utils.data import Dataset

warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)


class LunarMultimodalDataset(Dataset):
    """
    Multimodal patch dataset for Chandrayaan-2 IIRS + TMC-2 DEM + Kaguya MI FeO.

    Each sample is a dict:
        {
            'iirs':   (n_bands, patch_size, patch_size)  float32 reflectance
            'dem':    (1, patch_size, patch_size)         float32 normalized elevation
            'feo':    (1, patch_size, patch_size)         float32 normalized FeO wt%
            'slope':  (1, patch_size, patch_size)         float32 terrain slope (deg, normalized)
            'aspect': (2, patch_size, patch_size)         float32 sin/cos of terrain aspect
            'feo_mean':  scalar float  - patch-mean FeO in wt% for TAGCL pair construction
            'slope_mean': scalar float - patch-mean slope in degrees for TAGCL
            'patch_idx': int           - unique patch index for pairing
        }
    """

    def __init__(
        self,
        iirs_hdr: str,
        iirs_qub: str,
        dem_path: str,
        feo_path: str,
        band_start: int = 0,
        band_end: int = 86,
        patch_size: int = 64,
        stride: int = 32,
        normalize: bool = True,
        subsample_frac: float = 0.1,  # fraction used for global stats
        min_valid_fraction: float = 1.0,  # drop patches with less valid coverage
        pixel_size_m: Tuple[float, float] = (79.8, 94.0),  # (along-track, cross-track)
        feo_max_valid: Optional[float] = None,  # FeO values >= this are treated as nodata
        shuffle_aux_seed: Optional[int] = None,  # control: permute DEM/FeO patches across the set
        iirs_scale: Optional[float] = None,  # divide reflectance by this; None = percentile min-max
        valid_cols: Optional[Tuple[int, int]] = None,  # [first, last+1) columns with real geometry
    ):
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride
        self.band_start = band_start
        self.band_end = band_end
        self.n_bands = band_end - band_start
        self.iirs_scale = iirs_scale
        self.min_valid_fraction = min_valid_fraction
        self.pixel_size_m = tuple(pixel_size_m)

        # Load IIRS (memory-mapped for large files)
        print("[Dataset] Opening IIRS memory map...")
        self._iirs_lib = envi.open(iirs_hdr, image=iirs_qub)
        self._iirs_mmap = self._iirs_lib.open_memmap(writable=False)
        self.H, self.W, self.B = self._iirs_mmap.shape
        print(f"[Dataset] IIRS shape: {self.H}×{self.W}×{self.B} bands")

        # Load DEM and FeO. Nodata pixels (from the raster's nodata tag, NaN, or
        # int16 fill values) are excluded from statistics and from patches;
        # they were previously treated as real values, which put the 2nd
        # percentile of the DEM at -32768.
        self.dem_data, dem_valid = self._read_raster(dem_path, "DEM")
        self.feo_data, feo_valid = self._read_raster(feo_path, "FeO")
        if feo_max_valid is not None:
            # The Kaguya MI mosaic fills its coverage gaps with a constant
            # (21.94 wt%); those pixels are not abundance measurements.
            sat = feo_valid & (self.feo_data >= feo_max_valid)
            feo_valid &= ~sat
            print(f"[Dataset] FeO >= {feo_max_valid} masked: {100*sat.mean():.1f}% of pixels")
        self.feo_valid = feo_valid
        for name, arr in (("DEM", self.dem_data), ("FeO", self.feo_data)):
            if arr.shape != (self.H, self.W):
                raise ValueError(f"{name} shape {arr.shape} does not match IIRS grid "
                                 f"{(self.H, self.W)}; run scripts/register_aux.py")
        self.valid_mask = dem_valid & feo_valid
        # The IIRS location cube repeats one pixel position across the first
        # and last ~20 columns of every row, so DEM and FeO registered with it
        # are constant there and do not match the spectra. Exclude them.
        if valid_cols is not None:
            col_ok = np.zeros(self.W, dtype=bool)
            col_ok[valid_cols[0]:valid_cols[1]] = True
            self.valid_mask &= col_ok[None, :]

        # Compute terrain slope (degrees) and aspect from DEM
        # Sobel gradient as fixed physics-based feature (not learned). The
        # Sobel kernel sums to 8x the central difference, so dividing by
        # 8 * pixel size gives dz/dx in m/m. Nodata is filled from the nearest
        # valid pixel first so the gradient does not see a cliff at the boundary.
        dem_filled = self._fill_nearest(self.dem_data, dem_valid)
        dy_m, dx_m = self.pixel_size_m
        dzdx = sobel(dem_filled, axis=1) / (8.0 * dx_m)
        dzdy = sobel(dem_filled, axis=0) / (8.0 * dy_m)
        self.slope_data = np.degrees(np.arctan(np.hypot(dzdx, dzdy))).astype(np.float32)
        # Aspect as the gradient direction in the image frame (not a compass
        # azimuth); fed to the model as sin and cos so it has no wrap-around.
        self.aspect_data = np.arctan2(dzdy, dzdx).astype(np.float32)
        self.dem_data = dem_filled
        self.feo_data = self._fill_nearest(self.feo_data, feo_valid)

        # Compute valid patch indices, keeping only patches whose DEM and FeO
        # coverage meets min_valid_fraction.
        self.indices: List[Tuple[int, int]] = []
        n_candidates = 0
        c_lo = valid_cols[0] if valid_cols is not None else 0
        c_hi = valid_cols[1] - patch_size + 1 if valid_cols is not None else self.W - patch_size
        for r in range(0, self.H - patch_size, stride):
            for c in range(c_lo, c_hi, stride):
                n_candidates += 1
                frac = self.valid_mask[r:r+patch_size, c:c+patch_size].mean()
                if frac >= self.min_valid_fraction:
                    self.indices.append((r, c))
        print(f"[Dataset] Total patches: {len(self.indices)} "
              f"(of {n_candidates} candidates; {100*self.valid_mask.mean():.1f}% of "
              f"pixels valid in DEM∩FeO)")

        # Modality-shuffle control: each IIRS patch is paired with the DEM/FeO
        # of another, randomly chosen patch that shares no pixel with it. The
        # auxiliary inputs keep their marginal distribution but carry no
        # information about the spectra they are paired with.
        self.aux_perm = None
        if shuffle_aux_seed is not None:
            rng = np.random.default_rng(shuffle_aux_seed)
            self.aux_perm = nonoverlapping_permutation(self.indices, patch_size, rng)
            print(f"[Dataset] CONTROL: auxiliary patches permuted (seed {shuffle_aux_seed})")

        # Global normalization stats (computed on subsample)
        if normalize:
            self._compute_normalization_stats(subsample_frac)
        else:
            # Identity transform
            self.iirs_min, self.iirs_max = 0.0, 1.0
            self.dem_min, self.dem_max = 0.0, 1.0
            self.feo_min, self.feo_max = 0.0, 1.0
            self.slope_min, self.slope_max = 0.0, 1.0

    @staticmethod
    def _read_raster(path: str, name: str) -> Tuple[np.ndarray, np.ndarray]:
        """Read band 1 as float32 with a validity mask (nodata tag, NaN, int16 fill)."""
        with rasterio.open(path) as src:
            data = src.read(1).astype(np.float32)
            nodata = src.nodata
        valid = np.isfinite(data)
        if nodata is not None and np.isfinite(nodata):
            valid &= data != np.float32(nodata)
        valid &= data > -30000  # int16 fill written without a nodata tag
        print(f"[Dataset] {name} shape: {data.shape} | valid: {100*valid.mean():.1f}%")
        return data, valid

    @staticmethod
    def _fill_nearest(data: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """Replace invalid pixels with the value of the nearest valid pixel."""
        if valid.all():
            return data
        if not valid.any():
            return np.zeros_like(data)
        idx = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        return data[tuple(idx)].astype(np.float32)

    def _compute_normalization_stats(self, frac: float):
        """
        Compute global normalization statistics using percentile clipping
        (2nd-98th percentile) to avoid outlier sensitivity.
        """
        print("[Dataset] Computing normalization statistics (this may take a moment)...")

        if self.iirs_scale is not None:
            # A fixed scale keeps spectral shape and spectral angles unchanged.
            self.iirs_min, self.iirs_max = 0.0, float(self.iirs_scale)
        else:
            step = max(1, int(1.0 / frac))
            iirs_sub = np.nan_to_num(
                self._iirs_mmap[::step, ::step, self.band_start:self.band_end]
            ).astype(np.float32)
            self.iirs_min = float(np.percentile(iirs_sub, 2))
            self.iirs_max = float(np.percentile(iirs_sub, 98))

        m = self.valid_mask
        self.dem_min = float(np.percentile(self.dem_data[m], 2))
        self.dem_max = float(np.percentile(self.dem_data[m], 98))

        self.feo_min = float(np.percentile(self.feo_data[m], 2))
        self.feo_max = float(np.percentile(self.feo_data[m], 98))

        self.slope_min = float(np.percentile(self.slope_data[m], 2))
        self.slope_max = float(np.percentile(self.slope_data[m], 98))

        print(
            f"[Dataset] IIRS: [{self.iirs_min:.4f}, {self.iirs_max:.4f}] | "
            f"DEM: [{self.dem_min:.2f}, {self.dem_max:.2f}] | "
            f"FeO: [{self.feo_min:.4f}, {self.feo_max:.4f}]"
        )

    def _normalize(self, x: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
        if vmax > vmin:
            return np.clip((x - vmin) / (vmax - vmin + 1e-8), 0.0, 1.0)
        return np.zeros_like(x)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        r, c = self.indices[idx]
        ps = self.patch_size

        # IIRS patch
        iirs_raw = np.array(
            self._iirs_mmap[r:r+ps, c:c+ps, self.band_start:self.band_end],
            dtype=np.float32
        )
        iirs_raw = np.nan_to_num(iirs_raw).transpose(2, 0, 1)  # (B, H, W)
        iirs = self._normalize(iirs_raw, self.iirs_min, self.iirs_max)

        # Auxiliary modalities come from a different patch under the shuffle control
        if self.aux_perm is not None:
            r, c = self.indices[self.aux_perm[idx]]

        # DEM patch
        dem_raw = np.nan_to_num(self.dem_data[r:r+ps, c:c+ps])
        dem = self._normalize(dem_raw, self.dem_min, self.dem_max)[None]  # (1,H,W)

        # FeO patch (invalid pixels were filled from the nearest valid one)
        feo_raw = self.feo_data[r:r+ps, c:c+ps]
        feo_ok  = self.feo_valid[r:r+ps, c:c+ps]
        feo = self._normalize(feo_raw, self.feo_min, self.feo_max)[None]  # (1,H,W)

        # Slope + Aspect patches
        slope_raw = np.nan_to_num(self.slope_data[r:r+ps, c:c+ps])
        slope = self._normalize(slope_raw, self.slope_min, self.slope_max)[None]

        aspect_raw = np.nan_to_num(self.aspect_data[r:r+ps, c:c+ps])
        # sin and cos of the angle, each mapped from [-1, 1] to [0, 1]
        aspect = ((np.stack([np.sin(aspect_raw), np.cos(aspect_raw)]) + 1.0) / 2.0).astype(np.float32)

        # Scalar stats for TAGCL pair construction
        # Use raw (physical) units for proximity thresholds
        feo_mean = float(feo_raw[feo_ok].mean()) if feo_ok.any() else float(feo_raw.mean())
        slope_mean = float(np.nanmean(slope_raw))

        return {
            "iirs":       torch.from_numpy(iirs),
            "dem":        torch.from_numpy(dem),
            "feo":        torch.from_numpy(feo.astype(np.float32)),
            "slope":      torch.from_numpy(slope.astype(np.float32)),
            "aspect":     torch.from_numpy(aspect),
            "feo_mean":   torch.tensor(feo_mean, dtype=torch.float32),
            "slope_mean": torch.tensor(slope_mean, dtype=torch.float32),
            "patch_idx":  torch.tensor(idx, dtype=torch.long),
        }

    @property
    def spatial_grid(self) -> Tuple[int, int]:
        """(n_rows, n_cols) of the candidate patch grid."""
        rows = sorted({r for r, _ in self.indices})
        cols = sorted({c for _, c in self.indices})
        return len(rows), len(cols)

class EndmemberLibrary:
    """
    Loads and manages the RELAB/USGS reference endmember spectra for
    6 dominant lunar minerals, resampled to IIRS band positions.

    Minerals:
        0 - low-Ca pyroxene (orthopyroxene)
        1 - high-Ca pyroxene (clinopyroxene)
        2 - olivine
        3 - plagioclase feldspar
        4 - ilmenite
        5 - Mg-spinel
    """

    MINERAL_NAMES = [
        "Low-Ca Pyroxene",
        "High-Ca Pyroxene",
        "Olivine",
        "Plagioclase",
        "Ilmenite",
        "Mg-Spinel",
    ]

    def __init__(self, endmember_path: str, band_start: int = 0, band_end: int = 86):
        """
        Args:
            endmember_path: Path to .npy file of shape (6, n_bands_original)
                            containing RELAB spectra resampled to IIRS wavelengths.
            n_bands: Number of IIRS bands used (should match dataset).
        """
        if not os.path.exists(endmember_path):
            raise FileNotFoundError(
                f"Endmember library not found at {endmember_path}. "
                "See scripts/prepare_endmembers.py to generate from RELAB data."
            )
        data = np.load(endmember_path)[:, band_start:band_end]  # (6, n_bands)
        assert data.shape[0] == 6, f"Expected 6 endmembers, got {data.shape[0]}"

        # L2-normalize each endmember spectrum
        norms = np.linalg.norm(data, axis=1, keepdims=True)
        self.spectra = (data / (norms + 1e-8)).astype(np.float32)  # (6, n_bands)
        self.n_minerals = 6

    def as_tensor(self) -> torch.Tensor:
        """Returns endmember matrix as tensor (6, n_bands)."""
        return torch.from_numpy(self.spectra)

    def identify(
        self, cluster_spectra: np.ndarray, sam_threshold: float = 0.15
    ) -> List[Optional[int]]:
        """
        Identifies each cluster's dominant mineral via SAM distance to endmembers.

        Args:
            cluster_spectra: (n_clusters, n_bands) mean spectra per cluster.
            sam_threshold: SAM distance (radians) cutoff. Above this = unidentified.

        Returns:
            List of mineral indices (or None if unidentified) for each cluster.
        """
        n_clusters = cluster_spectra.shape[0]
        assignments = []
        for i in range(n_clusters):
            spec = cluster_spectra[i]
            spec_norm = spec / (np.linalg.norm(spec) + 1e-8)
            sams = []
            for em in self.spectra:
                cos = np.clip(np.dot(spec_norm, em), -1.0, 1.0)
                sams.append(np.arccos(cos))
            best_idx = int(np.argmin(sams))
            assignments.append(best_idx if sams[best_idx] < sam_threshold else None)
        return assignments


def nonoverlapping_permutation(indices, patch_size: int, rng: np.random.Generator) -> np.ndarray:
    """
    Random permutation p of the patches such that patch p[i] shares no pixel
    with patch i (and so p has no fixed points). Starts from a random
    permutation and repairs each violating position by swapping with a random
    position until both swapped entries are valid.
    """
    coords = np.asarray(indices)
    n = len(coords)

    def ok(i, j):
        dr, dc = np.abs(coords[i] - coords[j])
        return dr >= patch_size or dc >= patch_size

    p = rng.permutation(n)
    for _ in range(100):
        bad = [i for i in range(n) if not ok(i, p[i])]
        if not bad:
            return p
        for i in bad:
            for j in rng.permutation(n):
                if ok(i, p[j]) and ok(j, p[i]):
                    p[i], p[j] = p[j], p[i]
                    break
    raise RuntimeError("could not build a non-overlapping permutation")


def block_split_indices(
    coords,
    patch_size: int,
    seed: int,
    n_blocks: int = 10,
    n_val_blocks: int = 1,
    n_test_blocks: int = 1,
    fold: Optional[int] = None,
) -> Tuple[List[int], List[int], List[int], int]:
    """
    Spatially blocked train/val/test split for overlapping patches.

    With stride < patch_size a random split puts patches that share pixels
    on both sides of the split, so held-out scores partly measure memorised
    pixels. Here the scene is cut along rows into n_blocks contiguous blocks
    of roughly equal patch count, whole blocks are assigned to val and test
    (chosen by seed), and every train patch whose rows come within
    patch_size of a held-out patch is dropped, as is every val patch that
    overlaps a test patch. No two patches in different splits share a pixel.

    fold=k gives block cross-validation: block k is the test block and the
    block halfway round the scene is the val block, so running
    k = 0..n_blocks-1 tests every patch exactly once.

    Returns (train_idx, val_idx, test_idx, n_dropped), indices into coords.
    """
    coords = np.asarray(coords)
    rows = coords[:, 0]
    uniq, counts = np.unique(rows, return_counts=True)
    # Assign whole patch rows to blocks so a block boundary never splits a row.
    edges = np.searchsorted(np.cumsum(counts), np.linspace(0, counts.sum(), n_blocks + 1)[1:-1])
    row_block = np.zeros(len(uniq), dtype=int)
    for e in edges:
        row_block[e + 1:] += 1
    block_of = row_block[np.searchsorted(uniq, rows)]

    if fold is not None:
        test_blocks = {fold % n_blocks}
        val_blocks  = {(fold + n_blocks // 2) % n_blocks}
    else:
        order = np.random.default_rng(seed).permutation(n_blocks)
        test_blocks = set(order[:n_test_blocks].tolist())
        val_blocks  = set(order[n_test_blocks:n_test_blocks + n_val_blocks].tolist())

    test = np.where(np.isin(block_of, list(test_blocks)))[0]
    val  = np.where(np.isin(block_of, list(val_blocks)))[0]
    train = np.where(~np.isin(block_of, list(test_blocks | val_blocks)))[0]

    def near(idx, ref):
        if len(ref) == 0 or len(idx) == 0:
            return np.zeros(len(idx), dtype=bool)
        d = np.abs(rows[idx][:, None] - rows[ref][None, :])
        return (d < patch_size).any(axis=1)

    n0 = len(train) + len(val)
    val   = val[~near(val, test)]
    train = train[~near(train, np.concatenate([val, test]))]
    return train.tolist(), val.tolist(), test.tolist(), n0 - len(train) - len(val)


def dataset_from_config(d: dict, **overrides) -> "LunarMultimodalDataset":
    """Build the dataset from the 'data' section of a config, so every script
    uses the same band window, scaling, masks and pixel size."""
    band_start = d.get("band_start", 0)
    kw = dict(
        iirs_hdr=d["iirs_hdr"], iirs_qub=d["iirs_qub"],
        dem_path=d["dem_path"], feo_path=d["feo_path"],
        band_start=band_start, band_end=band_start + d.get("n_bands", 86),
        patch_size=d.get("patch_size", 64), stride=d.get("stride", 32),
        min_valid_fraction=d.get("min_valid_fraction", 1.0),
        pixel_size_m=tuple(d.get("pixel_size_m", (79.8, 94.0))),
        feo_max_valid=d.get("feo_max_valid"),
        iirs_scale=d.get("iirs_scale"),
        valid_cols=tuple(d["valid_cols"]) if d.get("valid_cols") else None,
    )
    kw.update(overrides)
    return LunarMultimodalDataset(**kw)
