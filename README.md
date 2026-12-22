# GC-SUAE

### Does multimodal fusion help unsupervised lunar mineral unmixing? A controlled study on Chandrayaan-2 IIRS data

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)
![License](https://img.shields.io/badge/License-MIT-green)
![Platform](https://img.shields.io/badge/Platform-Linux-lightgrey)

GC-SUAE (Geologically Constrained Spectral Unmixing Autoencoder) is an unsupervised autoencoder with a Linear Mixing Model decoder. It fuses Chandrayaan-2 IIRS reflectance with TMC-2 terrain and a Kaguya Multiband Imager FeO map through spatial cross-attention. This repository holds the model, the controls needed to test whether that fusion helps, and the leak-free evaluation that answers the question.

**Short answer: on this scene, it does not.** Under 10-fold spatial block cross-validation:

- Attention fusion, early fusion, no fusion and fusion with shuffled auxiliary inputs all reconstruct held-out spectra equally well.
- Fusion makes the latent clusters more spatially coherent, but only because the clusters start following the FeO and terrain maps. The shuffled control removes the gain without changing reconstruction.
- The real improvement over the first version comes from the decoder: reading the fused feature map instead of a pooled 128-d vector lowers held-out spectral angle by 2.4°, in every fold.
- The physical LMM constraint costs 0.6°, and classical VCA + FCLS still reconstructs held-out spectra better than the constrained network.


## Background

Mapping lunar mineral composition from orbit is harder than it looks. Each pixel in a hyperspectral image captures a mixture of minerals, but the spectrum you measure is not purely a function of what minerals are present. It also depends on how steep the terrain is, how badly the surface has been weathered by micrometeorites and solar wind, and whether thermal emission is contaminating the longer wavelengths.

The idea behind GC-SUAE was to give the network more than spectra: TMC-2 terrain (elevation, slope, aspect) and an orbital FeO map. Steep crater walls can expose subsurface material, flat maria host pyroxene- and ilmenite-bearing basalts, and iron abundance tracks ferrous minerals. Rather than collapsing these auxiliary signals into one global vector, GC-SUAE fuses them through spatial cross-attention, so local context at crater rims, slope transitions and compositional boundaries is kept rather than averaged away.

Whether that context actually helps unsupervised unmixing is an empirical question, and it is less obvious than it looks. Orbital FeO maps are themselves derived from reflectance, so the spectra may already contain their information. That is what this study tests.


## How this project changed

The first version of this repository reported that GC-SUAE and pooled-attention fusion beat unimodal and naive-fusion baselines on clustering scores (Silhouette, Davies-Bouldin). Those runs used a random split of overlapping patches, and no control told apart "fusion helps unmixing" from "the latent space copies the auxiliary maps".

When I re-ran everything with spatial block cross-validation, a no-fusion control and a shuffled-input control, the conclusion reversed. The original numbers are kept in `results/ablation_results.json` for the record. Everything below comes from the controlled runs.

What changed between the two versions:

- **Registration.** The auxiliary rasters are now placed per pixel from the IIRS location cube (`scripts/register_aux.py`). This replaces the old lon/lat rectangle fit in `scripts/preprocess_data.py`.
- **FeO source.** The FeO map is the Kaguya MI product (Lemelin et al.), with its coverage-gap fill value masked.
- **Split.** Patches of 64 px at a stride of 32 overlap their neighbours, so a random split puts the same pixels in training and test data. Block cross-validation shares none.
- **Controls.** No fusion, early fusion, shuffled auxiliary inputs, an unconstrained decoder and classical VCA + FCLS, all trained and scored the same way.
- **Decoder.** A spatial mode for the LMM decoder, and endmembers initialised from k-means of training spectra.
- **TAGCL**, the terrain-aware contrastive loss of the first version, is still in `losses/tagcl.py` but is switched off in every run reported here.


## Results

One Chandrayaan-2 IIRS strip of the southern near-side (24.8°S–39.6°S, 16.0°E–17.0°E), 452 patches of 64 × 64 pixels, 10 spatial block cross-validation folds. Every network was trained for 100 epochs with the same optimiser and schedule, seeded by fold.

### Held-out reconstruction and latent clusters

| Model | Fusion | Decoder | Params | Test SAM (°) ↓ | Coherence ↑ | Silhouette ↑ | DB ↓ |
|:---|:---|:---|:---:|:---:|:---:|:---:|:---:|
| PCA, 6 components | – | linear | – | **1.97 ± 0.39** | – | – | – |
| VCA + FCLS | – | linear, fixed endmembers | – | 3.48 ± 0.69 | – | – | – |
| Pooled-vector attention | pooled vectors | unconstrained, from z | 2.9M | 7.56 ± 1.19 | 0.504 | 0.364 | 0.847 |
| GC-SUAE, pooled decoder | attention | LMM, from z | 16.8M | 6.70 ± 1.25 | 0.466 | 0.189 | 1.520 |
| GC-SUAE | attention | LMM, spatial | 8.3M | 4.28 ± 0.72 | 0.686 | 0.394 | 0.855 |
| ↳ shuffled auxiliary inputs | attention | LMM, spatial | 8.3M | 4.28 ± 0.72 | 0.128 | 0.405 | 0.860 |
| Early fusion | input stacking | LMM, spatial | 7.1M | 4.34 ± 0.73 | 0.714 | 0.431 | 0.761 |
| No fusion (IIRS only) | none | LMM, spatial | 7.1M | 4.27 ± 0.71 | 0.617 | 0.399 | 0.776 |
| No fusion, unconstrained | none | unconstrained, spatial | 7.2M | 3.66 ± 0.47 | 0.650 | 0.406 | 0.817 |

Test SAM is the mean spectral angle on the held-out block, mean ± sd over folds. The cluster scores come from k-means (k = 10) on the latents of all patches, so they describe the learned representation rather than held-out performance. Coherence is the share of neighbouring patches in the same cluster; chance is about 0.1.

![Held-out test SAM per fold](./docs/results_sam.png)

### Paired comparisons (held-out SAM, first minus second)

| Comparison | ΔSAM (°) [95% CI] | Holm p | First better |
|:---|:---:|:---:|:---:|
| Attention fusion − no fusion | +0.01 [−0.10, +0.11] | 1.00 | 9/10 |
| Early fusion − no fusion | +0.07 [−0.09, +0.22] | 1.00 | 5/10 |
| Attention fusion − shuffled | 0.00 [−0.03, +0.03] | 1.00 | 3/10 |
| Spatial − pooled LMM decoder | −2.42 [−2.84, −2.00] | < 0.001 | 10/10 |
| LMM − unconstrained decoder | +0.61 [+0.40, +0.82] | < 0.001 | 0/10 |
| No-fusion LMM network − VCA + FCLS | +0.79 [+0.21, +1.36] | 0.036 | 1/10 |
| No-fusion unconstrained − VCA + FCLS | +0.18 [−0.39, +0.74] | 0.50 | 2/10 |

Attention fusion is lower than no fusion in nine folds, but by a median of 0.02°, and higher by 0.42° in the tenth. Any effect is at most a few hundredths of a degree.

### What the clustering scores measure

Fusion raises spatial coherence (no fusion 0.617, attention 0.686, early 0.714). Shuffling the auxiliary inputs drops it to 0.128, close to chance, while held-out reconstruction does not move. The auxiliary heads train the latent vector to predict the FeO and elevation maps, so the clusters follow whatever maps the model is given. **A clustering score alone cannot show that fusion improves mineral mapping**, so any fusion study in this setting should report a shuffled-input control.

### Agreement with Kaguya mineral maps

The no-fusion model's abundances were compared with the Kaguya MI plagioclase, olivine, orthopyroxene and clinopyroxene maps at 610,304 pixels, using linear models scored on held-out pixels:

| Features | Across regions, mean R² | Within region, 1.3 km cells, mean R² |
|:---|:---:|:---:|
| 6 LMM abundances | −0.58 | 0.18 |
| 6 principal components | −0.48 | 0.29 |
| All 86 bands | −0.17 | 0.17 |

No linear relation learned on the training blocks transfers to the test block, not even from the full spectrum. Within a region, the abundances carry less Kaguya-related information than six principal components of the same spectra (PCA better in 9/10 folds). Kaguya MI has nine bands, and its mineral maps come from a Hapke-model lookup constrained by FeO, so it can support a coarse comparison but is not pixel-level ground truth for this strip.

### Limitations

One IIRS strip, one number of endmembers (K = 6) and the linear mixing model. The scene is moderately iron-rich with limited relief, so fusion could behave differently over sharp mare–highland contacts. VCA's heaviest screening level was picked in 8 of 10 folds, so it may do slightly better with stronger screening.


## Model

![GC-SUAE architecture](./docs/architecture.png)

**Encoders.** The IIRS encoder applies a 1 × 1 convolution as its stem, mixing spectral bands at each pixel before any spatial processing, followed by two residual stages with max pooling, giving a 256 × 16 × 16 feature map. Terrain (elevation, slope, aspect) and FeO each have a lightweight encoder projected to the same shape.

**Spatial cross-attention.** Two modules fuse terrain, then FeO, into the IIRS features. IIRS features are the query and the auxiliary features the key and value, over all 256 positions, with 8 heads, a learned positional embedding on query and key, and group normalisation. The residual connection adds terrain context to spectral identity rather than replacing it.

**LMM decoder.** Abundances are non-negative through softplus and sum to one through exact L1 normalisation, by construction rather than as a soft penalty. Endmember spectra are kept in [0, 1] through a sigmoid, initialised from k-means of the training spectra and trained with a ten times higher learning rate. The reconstruction is the abundance-weighted sum of endmembers at every pixel. In the pooled mode the decoder reads the 128-d latent vector; in the spatial mode it reads the fused feature map directly.

**Auxiliary heads** decode FeO and elevation from the latent vector. They are kept in every variant, including no fusion, so input fusion is the only thing that differs between the fusion variants.

**Loss.** MSE + 0.1 SAM + 0.05 elevation MSE + 0.1 FeO MSE + 0.2 LMM penalty (0 for the unconstrained head).

**Training.** AdamW (lr 1e-4, weight decay 1e-5), 5 warm-up epochs then cosine decay, batch 4 with 4-step gradient accumulation, gradient clipping at 1.0, mixed precision, 100 epochs, best validation-loss checkpoint. All runs fit on a 6 GB laptop GPU (RTX 4050).


## Evaluation protocol

**Spatial block cross-validation.** The strip is cut along its rows into 10 contiguous blocks with roughly equal patch counts. In fold k, block k is the test block and block (k + 5) mod 10 the validation block. Training patches within one patch length of a held-out patch are dropped, as are validation patches that overlap the test block, so no pixel is shared between splits. Each fold has 340–354 training, 42–51 validation and 42–51 test patches.

**Statistics.** Models are paired by fold: mean difference with a 95% t interval, a paired t-test, a Wilcoxon signed-rank test, and Holm-adjusted p-values within each family of comparisons.

**Classical baselines.** VCA extracts 6 endmembers from 200,000 training-block pixels and FCLS unmixes every test pixel. Run directly, VCA can pick shadowed and clipped pixels as endmembers, so the darkest, brightest and worst-fitting q% of training pixels are set aside (q ∈ {0, 1, 2, 5}) and the best of 20 runs per level is kept, chosen on training pixels only. PCA with 6 components is the best unconstrained rank-6 linear reconstruction.


## Repository structure

```
GC-SUAE/
├── configs/
│   ├── ablation.yaml                # Data settings and every model variant
│   └── gcsuae_default.yaml          # Single-model training config
├── data/
│   └── dataset.py                   # Patch dataset, block split, normalisation
├── docs/                            # README figures
├── losses/
│   └── tagcl.py                     # Combined loss (TAGCL kept, disabled in reported runs)
├── models/
│   └── architectures.py             # GC-SUAE, its variants and the baselines
├── results/
│   ├── block_cv/                    # Per-fold metrics.json and the summary reports
│   ├── block_cv_shuffled/           # Shuffled-auxiliary control, per fold
│   └── ablation_results.json        # First version's random-split run (superseded)
├── scripts/
│   ├── register_aux.py              # Per-pixel registration of DEM and FeO onto the IIRS grid
│   ├── fetch_kaguya_minerals.py     # Scene window of the Kaguya MI mineral maps
│   ├── run_ablation.py              # Train and evaluate variants (random or block split)
│   ├── compare_cv.py                # Paired statistics across folds
│   ├── run_classical_baselines.py   # VCA + FCLS and PCA under the same folds
│   ├── validate_kaguya.py           # Abundances against Kaguya mineral maps
│   ├── aggregate_seeds.py           # Mean ± sd over seeds for random-split runs
│   ├── train.py                     # Train a single model from a config
│   ├── prepare_endmembers.py        # Synthetic library used by the first version
│   └── preprocess_data.py           # First version's alignment (superseded by register_aux.py)
├── tests/                           # Unit tests: models, split, metrics, classical baselines
└── utils/
    ├── evaluation.py                # SAM, clustering metrics, spatial coherence
    └── trainer.py                   # Training loop, warm-up and cosine schedule, checkpoints
```


## Data

The raw data is not included because of its size.

- **Chandrayaan-2 IIRS reflectance** from ISRO's PRADAN portal (https://pradan.issdc.gov.in), Chandrayaan-2 → IIRS. This study uses `ch2_iir_ndi_20200703T1535029218`. Keep the `.hdr` and `.qub` reflectance cube together, and also download the location cube `*_d_loc_d18_ard.img` with its `.hdr`, which gives every pixel's longitude and latitude.
- **TMC-2 DTM** from the same portal, Chandrayaan-2 → TMC-2, as a GeoTIFF covering the IIRS strip.
- **Kaguya MI FeO** (`FeOWeightPercent`, 512 pixels per degree, Lemelin et al.) from the USGS Astrogeology Lunar MI mineral maps, cropped to the scene as a GeoTIFF. The mineral maps for the Kaguya comparison are fetched by `scripts/fetch_kaguya_minerals.py`, which reads only the scene window of the 38 GB mosaics.

Put the IIRS files under `data/raw/` and point `configs/ablation.yaml` at them.


## Installation

Python 3.10 or later:

```bash
git clone https://github.com/Vaibhavtripathi7/GC-SUAE.git
cd GC-SUAE
pip install -e ".[dev]"
python -m pytest tests/
```


## Reproducing the results

**1. Register the auxiliary rasters onto the IIRS grid.** Writes `data/processed/aligned_tmc2_dem.tif` and `aligned_elemental_map.tif`.

```bash
python scripts/register_aux.py \
    --loc data/raw/ch2_iir_ndi_20200703T1535029218_d_loc_d18_ard.img \
    --dem /path/to/tmc2_dtm.tif \
    --feo /path/to/kaguya_feo_scene.tif \
    --output_dir data/processed/
```

**2. Train every variant in each fold.** Completed models are detected from their saved checkpoints and skipped on restart.

```bash
for k in $(seq 0 9); do
  python scripts/run_ablation.py --config configs/ablation.yaml --split block --fold $k --seed $k \
    --models pooled_attn_fusion,gcsuae_no_tagcl,gcsuae_spatial_no_tagcl,gcsuae_iirs_only_spatial,gcsuae_early_spatial,gcsuae_iirs_only_spatial_ae \
    --output-dir outputs/v3_blockcv/fold$k
  python scripts/run_ablation.py --config configs/ablation.yaml --split block --fold $k --seed $k \
    --shuffle-aux --models gcsuae_spatial_no_tagcl \
    --output-dir outputs/v3_blockcv_shuffled/fold$k
done
```

**3. Classical baselines, paired statistics and the Kaguya comparison.**

```bash
python scripts/run_classical_baselines.py --root outputs/v3_blockcv
python scripts/compare_cv.py --root outputs/v3_blockcv --shuffled-root outputs/v3_blockcv_shuffled
python scripts/fetch_kaguya_minerals.py \
    --loc data/raw/ch2_iir_ndi_20200703T1535029218_d_loc_d18_ard.img --out data/processed/kaguya
python scripts/validate_kaguya.py --config configs/ablation.yaml \
    --loc data/raw/ch2_iir_ndi_20200703T1535029218_d_loc_d18_ard.img \
    --kaguya-dir data/processed/kaguya --cv-root outputs/v3_blockcv
```

The paired statistics can be recomputed from the committed metrics without any training:

```bash
python scripts/compare_cv.py --root results/block_cv --shuffled-root results/block_cv_shuffled
```


## Citation

```bibtex
@misc{tripathi2026gcsuae,
  title  = {Does Multimodal Fusion Help Unsupervised Lunar Mineral Unmixing?
            A Controlled Study on Chandrayaan-2 IIRS Data},
  author = {Tripathi, Vaibhav},
  year   = {2026},
  url    = {https://github.com/Vaibhavtripathi7/GC-SUAE}
}
```


## Acknowledgements

Chandrayaan-2 IIRS and TMC-2 data are provided by the Indian Space Research Organisation (ISRO) through the PRADAN portal. The Kaguya Multiband Imager FeO and mineral products are from JAXA's SELENE mission, processed by Lemelin et al. and distributed by the USGS Astrogeology Science Center.


## License

MIT, see [LICENSE](LICENSE).
