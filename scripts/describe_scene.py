"""
Print the facts about the scene that the paper's data section quotes: grid,
band range, pixel spacing, the repeated edge columns of the location cube,
the spectral checks behind the band window, FeO and elevation coverage, and
the extent of the patches.

Usage:
    python scripts/describe_scene.py --config configs/ablation.yaml \
        --loc data/raw/ch2_iir_ndi_20200703T1535029218_d_loc_d18_ard.img
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import yaml

from data.dataset import dataset_from_config
from scripts.register_aux import read_loc

MOON_RADIUS_M = 1737400.0


def great_circle(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = (np.radians(a) for a in (lon1, lat1, lon2, lat2))
    h = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * MOON_RADIUS_M * np.arcsin(np.sqrt(h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ablation.yaml")
    ap.add_argument("--loc", required=True)
    args = ap.parse_args()

    d = yaml.safe_load(open(args.config))["data"]
    ds = dataset_from_config(d)
    wl = np.array([float(w) for w in ds._iirs_lib.bands.centers])
    cube = ds._iirs_mmap
    H, W, B = cube.shape
    print(f"\ngrid {H} x {W}, {B} bands, {wl[0]:.1f}-{wl[-1]:.1f} nm")

    loc = read_loc(args.loc)
    lon, lat = loc["Longitude"], loc["Latitude"]
    print(f"strip lon {lon.min():.2f}..{lon.max():.2f} E, lat {lat.min():.2f}..{lat.max():.2f}")
    same_left = [c for c in range(W) if np.array_equal(lon[:, c], lon[:, 20])
                 and np.array_equal(lat[:, c], lat[:, 20])]
    same_right = [c for c in range(W) if np.array_equal(lon[:, c], lon[:, 229])
                  and np.array_equal(lat[:, c], lat[:, 229])]
    print(f"columns with the position of column 20: {min(same_left)}-{max(same_left)}; "
          f"of column 229: {min(same_right)}-{max(same_right)}")

    c0, c1 = d["valid_cols"]
    cross = great_circle(lon[:, c0:c1 - 1], lat[:, c0:c1 - 1], lon[:, c0 + 1:c1], lat[:, c0 + 1:c1])
    along = great_circle(lon[:-1, c0:c1], lat[:-1, c0:c1], lon[1:, c0:c1], lat[1:, c0:c1])
    print(f"median spacing over columns {c0}-{c1 - 1}: along track {np.median(along):.1f} m, "
          f"across track {np.median(cross):.1f} m")

    b0, nb = d["band_start"], d["n_bands"]
    print(f"band window: bands {b0}-{b0 + nb - 1}, {wl[b0]:.1f}-{wl[b0 + nb - 1]:.1f} nm, "
          f"mean step {np.diff(wl[b0:b0 + nb]).mean():.1f} nm")

    ps = ds.patch_size
    covered = np.zeros((H, W), bool)
    for r, c in ds.indices:
        covered[r:r + ps, c:c + ps] = True
    rows = np.flatnonzero(covered.any(axis=1))
    print(f"patches {len(ds.indices)}, covered pixels {covered.sum()}, rows {rows[0]}-{rows[-1]}, "
          f"lat {lat[covered].min():.2f}..{lat[covered].max():.2f}, "
          f"lon {lon[covered].min():.2f}..{lon[covered].max():.2f}")

    def band(nm):
        i = int(np.argmin(np.abs(wl - nm)))
        return wl[i], np.asarray(cube[:, :, i], dtype=np.float64)[covered]

    (w712, r712), (w914, r914) = band(712), band(914)
    print(f"R({w712:.1f}) > R({w914:.1f}) in {100 * np.mean(r712 > r914):.1f}% of covered pixels, "
          f"median ratio {np.median(r712 / r914):.2f}")
    (wa, ra), (wb, rb) = band(2195), band(2549)
    print(f"median reflectance rises {100 * (np.median(rb) / np.median(ra) - 1):.0f}% "
          f"from {wa:.1f} to {wb:.1f} nm")
    vmax = max(float(np.asarray(cube[:, :, i])[covered].max()) for i in range(b0, b0 + nb))
    print(f"largest reflectance in the band window over covered pixels {vmax:.3f}")

    feo, _ = ds._read_raster(d["feo_path"], "FeO")
    fill = feo >= d["feo_max_valid"]
    print(f"FeO {np.nanmin(feo):.2f}-{np.nanmax(feo):.2f} wt%, "
          f"at the fill value {100 * fill.mean():.1f}%, mean of the rest {np.nanmean(feo[~fill]):.2f}")
    _, dem_valid = ds._read_raster(d["dem_path"], "DEM")
    print(f"elevation valid for {100 * dem_valid.mean():.1f}% of the strip")


if __name__ == "__main__":
    main()
