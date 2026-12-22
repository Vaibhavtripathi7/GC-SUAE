"""
Fetch the IIRS scene window of the Kaguya MI mineral maps (Lemelin et al.,
USGS Astrogeology, 512 ppd, 50N-50S) without downloading the 38 GB mosaics.

The mosaics are uncompressed strip BigTIFFs, one image row per strip. GDAL's
/vsicurl/ reader fetches whole rows for a window read, so this reads the strip
offset table once and then requests only the window's byte range from each
row, in parallel. The window is taken from the IIRS location cube with a
small margin. Output: one .npz per product with the array (fractions, not
percent, despite the product names) and its west/north edge and pixel size.

Usage:
    python scripts/fetch_kaguya_minerals.py \
        --loc data/raw/ch2_iir_..._d_loc_d18_ard.img --out data/processed/kaguya
"""
import argparse
import os
import struct
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

BASE = "https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/Lunar_MI_mineral_maps/"

def get(url, a, b, tries=5):
    for t in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b-1}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                d = r.read()
            if len(d) == b - a:
                return d
        except Exception:
            time.sleep(1 + t)
    raise RuntimeError(f"range {a}-{b} failed")

def strip_offsets(url):
    h = get(url, 0, 16)
    bo = "<" if h[:2] == b"II" else ">"
    big = struct.unpack(bo + "H", h[2:4])[0] == 43
    assert big, "expected BigTIFF"
    ifd = struct.unpack(bo + "Q", h[8:16])[0]
    n = struct.unpack(bo + "Q", get(url, ifd, ifd + 8))[0]
    ent = get(url, ifd + 8, ifd + 8 + n * 20)
    tags = {}
    for i in range(n):
        tag, typ, cnt = struct.unpack(bo + "HHQ", ent[i*20:i*20+12])
        tags[tag] = (typ, cnt, ent[i*20+12:i*20+20])
    W = struct.unpack(bo + ("I" if tags[256][0] == 4 else "H"), tags[256][2][: 4 if tags[256][0] == 4 else 2])[0]
    typ, cnt, val = tags[273]
    size = {4: 4, 16: 8}[typ]
    off = struct.unpack(bo + "Q", val)[0]
    arr = np.frombuffer(get(url, off, off + cnt * size), dtype=(bo + ("u4" if size == 4 else "u8")))
    assert tags[259][2][:2] in (struct.pack(bo + "H", 1),), "compressed"
    return W, arr.astype(np.int64), bo

def read_window(name, lon0, lon1, lat0, lat1, ppd=512):
    url = BASE + name
    W, offs, bo = strip_offsets(url)
    c0, c1 = int(np.floor((lon0 + 180) * ppd)), int(np.ceil((lon1 + 180) * ppd))
    r0, r1 = int(np.floor((50 - lat1) * ppd)), int(np.ceil((50 - lat0) * ppd))
    rows = range(r0, r1)
    with ThreadPoolExecutor(48) as ex:
        data = list(ex.map(lambda r: get(url, offs[r] + c0 * 4, offs[r] + c1 * 4), rows))
    a = np.frombuffer(b"".join(data), dtype=bo + "f4").reshape(len(rows), c1 - c0).astype(np.float32)
    # transform of the window: west edge, north edge, pixel size in degrees
    return a, (-180 + c0 / ppd, 50 - r0 / ppd, 1.0 / ppd)

PRODUCTS = ["PlagioclasePercent", "OlivinePercent", "OrthopyroxenePercent", "ClinopyroxenePercent",
            "FeOWeightPercent", "OpticalMaturityIndex"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loc", required=True, help="IIRS *_d_loc_*_ard.img (ENVI, 4 bands, float32 LE)")
    ap.add_argument("--lines", type=int, default=5622)
    ap.add_argument("--samples", type=int, default=250)
    ap.add_argument("--margin-deg", type=float, default=0.1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cube = np.fromfile(args.loc, dtype="<f4").reshape(4, args.lines, args.samples)
    lon, lat = cube[0], cube[1]
    m = args.margin_deg
    lon0, lon1, lat0, lat1 = lon.min() - m, lon.max() + m, lat.min() - m, lat.max() + m
    os.makedirs(args.out, exist_ok=True)
    print(f"window lon {lon0:.3f}..{lon1:.3f}  lat {lat0:.3f}..{lat1:.3f}")
    for p in PRODUCTS:
        t = time.time()
        a, (west, north, px) = read_window(f"Lunar_Kaguya_MIMap_MineralDeconv_{p}_50N50S.tif",
                                           lon0, lon1, lat0, lat1)
        np.savez_compressed(os.path.join(args.out, f"{p}.npz"), data=a, west=west, north=north, px=px)
        ok = a > -1e30
        print(f"{p:22s} {a.shape} {time.time() - t:5.1f}s valid {ok.mean() * 100:5.1f}% "
              f"range {a[ok].min():.2f}..{a[ok].max():.2f}", flush=True)


if __name__ == "__main__":
    main()
