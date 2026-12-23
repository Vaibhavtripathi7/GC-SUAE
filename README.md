# GC-SUAE

### Does multimodal fusion help unsupervised lunar mineral unmixing? A controlled study on Chandrayaan-2 IIRS data

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)
![License](https://img.shields.io/badge/License-MIT-green)
![Platform](https://img.shields.io/badge/Platform-Linux-lightgrey)

GC-SUAE (Geologically Constrained Spectral Unmixing Autoencoder) is an unsupervised autoencoder with a Linear Mixing Model decoder. It fuses Chandrayaan-2 IIRS reflectance with TMC-2 terrain and a Kaguya Multiband Imager FeO map through spatial cross-attention. This repository holds the model, the controls needed to test whether that fusion helps, and the leak-free evaluation that answers the question.

**Short answer: on this scene, it does not.** Under 10-fold spatial block cross-validation:

- Attention fusion reconstructs held-out spectra exactly as well as no fusion: +0.007° in spectral angle (95% CI −0.013° to +0.028°, against a mean error of 0.79°). Early fusion is worse by 0.10°.
- Shuffling the auxiliary inputs across patches leaves reconstruction unchanged but drops the spatial coherence of the latent clusters from 0.70 to 0.28. Coherence follows the auxiliary maps, not the spectra.
- Feeding the decoder the fused feature map instead of a pooled 128-d vector lowers the error by 0.18°, in every fold. The LMM constraint has no measurable cost.
- The best networks are statistically indistinguishable from classical VCA + FCLS in spectral angle, and every model trails a five-component PCA reconstruction.


## Background

Mapping lunar mineral composition from orbit is harder than it looks. Each pixel in a hyperspectral image captures a mixture of minerals, but the spectrum you measure is not purely a function of what minerals are present. It also depends on how steep the terrain is, how badly the surface has been weathered by micrometeorites and solar wind, and whether thermal emission is contaminating the longer wavelengths.

The idea behind GC-SUAE was to give the network more than spectra: TMC-2 terrain (elevation, slope, aspect) and an orbital FeO map. Steep crater walls can expose subsurface material, flat maria host pyroxene- and ilmenite-bearing basalts, and iron abundance tracks ferrous minerals. Rather than collapsing these auxiliary signals into one global vector, GC-SUAE fuses them through spatial cross-attention, so local context at crater rims, slope transitions and compositional boundaries is kept rather than averaged away.

Whether that context actually helps unsupervised unmixing is an empirical question, and it is less obvious than it looks. Orbital FeO maps are themselves derived from reflectance, so the spectra may already contain their information. That is what this study tests.


## How this project changed

The first version of this repository reported that GC-SUAE and pooled-attention fusion beat unimodal and naive-fusion baselines on clustering scores (Silhouette, Davies-Bouldin). Those runs used a random split of overlapping patches, and no control told apart "fusion helps unmixing" from "the latent space copies the auxiliary maps". The original numbers are kept in `results/ablation_results.json` for the record.

The second version added block cross-validation and the controls, and the conclusion reversed. An audit of that version then found errors that made its numbers invalid, and every run was repeated after fixing them:

- **Mixed precision.** Gradients were clipped while still scaled by the AMP loss scaler, so clipping cut almost every step. They are now unscaled first.
- **Input scaling.** IIRS reflectance was min-max scaled with scene-wide extremes; it is now divided by a fixed 0.5, which clips nothing (the largest covered value is 0.307).
- **Edge columns.** Columns 0–20 and 229–249 of the location cube repeat columns 20 and 229, so the registered rasters were clamped copies there. Patches now use columns 21–228 only.
- **Band window.** The analysis uses 80 bands, 813–2145 nm, which leaves out the short-wavelength drop below 800 nm and the thermal tail at longer wavelengths.
- **Aspect.** It enters as sine and cosine instead of a raw angle that jumps at 0°/360°.
- **Fair comparisons.** Each model is re-seeded before it is built, the checkpoint is chosen on validation reconstruction error alone, the shuffled control pairs patches that share no pixel, and the Kaguya comparison uses a model that never sees an FeO or terrain product.
- **Statistics.** Folds share most of their training data, so paired tests use the corrected resampled t-test of Nadeau and Bengio.

Other changes since the first version:

- **Registration.** The auxiliary rasters are placed per pixel from the IIRS location cube (`scripts/register_aux.py`), replacing the old lon/lat rectangle fit in `scripts/preprocess_data.py`.
- **FeO source.** The FeO map is the Kaguya MI product (Lemelin et al.), with its coverage-gap fill value masked.
- **Decoder.** A spatial mode for the LMM decoder, and endmembers initialised from k-means of training spectra.
- **TAGCL**, the terrain-aware contrastive loss of the first version, and the LMM penalty term are still in `losses/tagcl.py` but are switched off in every run reported here.


## Results

One Chandrayaan-2 IIRS strip of the southern near side. 385 patches of 64 × 64 pixels cover 26.7°S–38.1°S, 16.1°E–16.9°E, scored over 10 spatial block cross-validation folds. Every network was trained for 100 epochs with the same optimiser and schedule, seeded by fold.

### Held-out reconstruction and latent clusters

| Model | Fusion | Decoder | Params | Test SAM (°) ↓ | Test MSE (10⁻⁴) ↓ | Coherence ↑ | Silhouette ↑ | DB ↓ |
|:---|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| PCA, 5 components | – | linear | – | **0.596 ± 0.145** | **0.12 ± 0.07** | – | – | – |
| VCA + FCLS | – | linear, fixed endmembers | – | 0.828 ± 0.220 | 0.44 ± 0.35 | – | – | – |
| Pooled-vector attention | pooled vectors | unconstrained, from z | 2.9M | 1.307 ± 0.200 | 5.72 ± 2.75 | 0.488 | 0.411 | 0.730 |
| GC-SUAE, pooled decoder | attention | LMM, from z | 16.8M | 0.971 ± 0.230 | 4.13 ± 1.66 | 0.757 | 0.287 | 1.133 |
| GC-SUAE | attention | LMM, spatial | 8.3M | 0.795 ± 0.175 | 1.12 ± 0.74 | 0.700 | 0.223 | 1.359 |
| ↳ shuffled auxiliary inputs | attention | LMM, spatial | 8.3M | 0.794 ± 0.157 | 1.59 ± 1.92 | 0.275 | 0.184 | 1.485 |
| Early fusion | input stacking | LMM, spatial | 7.1M | 0.893 ± 0.189 | 1.18 ± 0.54 | 0.740 | 0.259 | 1.148 |
| No fusion (IIRS only) | none | LMM, spatial | 7.1M | 0.788 ± 0.183 | 0.94 ± 0.45 | 0.690 | 0.244 | 1.234 |
| ↳ no auxiliary heads | none | LMM, spatial | 7.1M | 0.734 ± 0.155 | 0.84 ± 0.38 | 0.632 | 0.233 | 1.201 |
| No fusion, unconstrained | none | unconstrained, spatial | 7.2M | 0.837 ± 0.137 | 1.67 ± 0.97 | 0.576 | 0.270 | 1.119 |

Test SAM and MSE are measured on the held-out block, mean ± sd over folds. The cluster scores come from k-means (k = 10) on the representation each decoder reads (the fused map averaged over the patch for spatial decoders, the latent vector for pooled ones), over all patches, so they describe the learned representation rather than held-out performance. Coherence is the share of neighbouring patches in the same cluster; chance is about 0.1.

![Held-out test SAM per fold](./docs/results_sam.png)

### Paired comparisons (held-out SAM, first minus second)

Negative means the first model is better. CI and p come from the corrected resampled t-test, Holm-adjusted within each family.

| Comparison | ΔSAM (°) [95% CI] | Holm p | First lower | Holm p, MSE |
|:---|:---:|:---:|:---:|:---:|
| Attention fusion − no fusion | +0.007 [−0.013, +0.028] | 0.883 | 4/10 | 0.503 |
| Early fusion − no fusion | +0.105 [+0.076, +0.134] | < 0.001 | 0/10 | 0.315 |
| Attention fusion − shuffled | +0.001 [−0.050, +0.052] | 0.976 | 2/10 | 0.516 |
| Spatial − pooled LMM decoder | −0.176 [−0.244, −0.109] | 0.001 | 10/10 | 0.002 |
| LMM − unconstrained decoder | −0.049 [−0.103, +0.004] | 0.194 | 9/10 | 0.315 |
| With − without auxiliary heads | +0.054 [+0.020, +0.088] | 0.023 | 0/10 | 0.361 |
| No-fusion LMM network − VCA + FCLS | −0.041 [−0.137, +0.055] | 1.000 | 6/10 | 0.056 |
| No-fusion unconstrained − VCA + FCLS | +0.009 [−0.113, +0.131] | 1.000 | 3/10 | 0.056 |
| VCA + FCLS − PCA | +0.232 [+0.101, +0.363] | 0.012 | 0/10 | 0.078 |

In MSE, VCA + FCLS is lower than the networks in 9 or 10 of 10 folds, with about half the error of the no-fusion LMM network, but the difference does not survive the Holm adjustment.

### What the clustering scores measure

Attention fusion leaves spatial coherence where it is (0.700 against 0.690 without fusion). Shuffling the auxiliary inputs drops it to 0.275 while held-out reconstruction does not move. The auxiliary heads raise it from 0.632 to 0.690 in a model that sees only IIRS, and make reconstruction worse; early fusion also raises it and also makes reconstruction worse. The pooled-vector baseline has the best Silhouette and Davies-Bouldin scores and the worst reconstruction. **A clustering score alone cannot show that fusion improves mineral mapping**, so any fusion study in this setting should report a shuffled-input control.

### Agreement with Kaguya mineral maps

The abundances of a no-fusion model trained without auxiliary heads, which never sees a TMC-2 or Kaguya product, were compared with the Kaguya MI plagioclase, olivine, orthopyroxene and clinopyroxene maps at 537,600 covered pixels, using ridge models scored on held-out pixels:

| Features | Across regions, mean R² | Across regions, mean r | Within region, 16 × 16-pixel cells, mean R² |
|:---|:---:|:---:|:---:|
| 6 LMM abundances | −0.50 | 0.14 | −0.65 |
| 5 principal components | −0.46 | 0.14 | −0.50 |
| All 80 bands | −0.13 | 0.22 | −0.15 |

No linear relation learned on the training blocks transfers to the test block, nor from one part of a test block to the next, not even from the full spectrum. The correlations are positive but weak, and the abundances do no better than five principal components of the same spectra. Kaguya MI has nine bands, and its mineral maps come from a Hapke-model lookup constrained by FeO, so it is not pixel-level ground truth for this strip.

### Limitations

One IIRS strip, one number of endmembers (K = 6) and the linear mixing model. No illumination or thermal correction of our own and no solar geometry. Apart from our own variants, the only baselines are VCA + FCLS and PCA. One seed per fold, and shared rather than per-model hyperparameters. The scene may lack the sharp mare–highland contacts or rugged terrain where fusion could behave differently.


## Model

![GC-SUAE architecture](./docs/architecture.png)

**Encoders.** The IIRS encoder applies a 1 × 1 convolution as its stem, mixing the 80 spectral bands at each pixel before any spatial processing, followed by two residual stages with max pooling, giving a 256 × 16 × 16 feature map. Terrain (elevation, slope, and the sine and cosine of aspect) and FeO each have a lightweight encoder projected to the same shape.

**Spatial cross-attention.** Two modules fuse terrain, then FeO, into the IIRS features. IIRS features are the query and the auxiliary features the key and value, over all 256 positions, with 8 heads, a learned positional embedding on query and key, and group normalisation. A residual connection adds the IIRS features back after attention.

**LMM decoder.** Abundances are non-negative through softplus and sum to one through exact L1 normalisation, by construction rather than as a soft penalty. Endmember spectra are kept in [0, 1] through a sigmoid, initialised from k-means of the training spectra and trained with a ten times higher learning rate, without weight decay. The reconstruction is the abundance-weighted sum of endmembers at every pixel. In the pooled mode the decoder reads the 128-d latent vector; in the spatial mode it reads the fused feature map directly.

**Auxiliary heads** decode FeO and elevation from the latent vector. They are kept in the fusion variants and in the no-fusion model, so input fusion is the only thing that differs between those. One further no-fusion model is trained without them and is used for the Kaguya comparison.

**Loss.** MSE + 0.1 SAM + 0.05 elevation MSE + 0.1 FeO MSE (the last two are 0 without auxiliary heads).

**Training.** AdamW (lr 1e-4, weight decay 1e-5), 5 warm-up epochs then cosine decay, batch 4 with 4-step gradient accumulation, gradient clipping at 1.0 on unscaled gradients, mixed precision, 100 epochs, and the checkpoint with the lowest validation MSE. All runs fit on a 6 GB laptop GPU (RTX 4050).


## Evaluation protocol

**Spatial block cross-validation.** The strip is cut along its rows into 10 contiguous blocks with roughly equal patch counts. In fold k, block k is the test block and block (k + 5) mod 10 the validation block. Training patches within one patch length of a held-out patch are dropped, as are validation patches that overlap the test block, so no pixel is shared between splits. Each fold has 291–302 training, 35–42 validation and 35–42 test patches.

**Statistics.** Models are paired by fold. The folds share most of their training data, so the mean difference, its 95% interval and the p-value come from the corrected resampled t-test (Nadeau and Bengio, 2003), with n_test/n_train = 0.13. A Wilcoxon signed-rank test is reported as a check, and p-values are Holm-adjusted within each family of comparisons.

**Classical baselines.** VCA extracts 6 endmembers from 200,000 training-block pixels and FCLS unmixes every test pixel. Run directly, VCA can pick shadowed and clipped pixels as endmembers, so the darkest, brightest and worst-fitting q% of training pixels are set aside (q ∈ {0, 1, 2, 5}) and the best of 20 runs per level is kept, chosen on training pixels only. PCA keeps the training mean plus 5 components: six endmembers that sum to one span a five-dimensional affine subspace, so this is the best reconstruction any six-endmember linear mixture can reach.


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
│   ├── block_cv/                    # Per-fold metrics.json, training logs and the summary reports
│   ├── block_cv_shuffled/           # Shuffled-auxiliary control, per fold
│   └── ablation_results.json        # First version's random-split run (superseded)
├── scripts/
│   ├── register_aux.py              # Per-pixel registration of DEM and FeO onto the IIRS grid
│   ├── fetch_kaguya_minerals.py     # Scene window of the Kaguya MI mineral maps
│   ├── run_ablation.py              # Train and evaluate variants (random or block split)
│   ├── compare_cv.py                # Paired statistics across folds
│   ├── run_classical_baselines.py   # VCA + FCLS and PCA under the same folds
│   ├── validate_kaguya.py           # Abundances against Kaguya mineral maps
│   ├── rescore_checkpoints.py       # Re-score saved checkpoints at full precision
│   ├── describe_scene.py            # Scene facts quoted in the paper (results/scene_facts.txt)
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
    --models pooled_attn_fusion,gcsuae_no_tagcl,gcsuae_spatial_no_tagcl,gcsuae_iirs_only_spatial,gcsuae_early_spatial,gcsuae_iirs_only_spatial_ae,gcsuae_iirs_only_spatial_noaux \
    --output-dir outputs/v4_blockcv/fold$k
  python scripts/run_ablation.py --config configs/ablation.yaml --split block --fold $k --seed $k \
    --shuffle-aux --models gcsuae_spatial_no_tagcl \
    --output-dir outputs/v4_blockcv_shuffled/fold$k
done
```

**3. Classical baselines, paired statistics and the Kaguya comparison.**

```bash
python scripts/rescore_checkpoints.py --config configs/ablation.yaml \
    --root outputs/v4_blockcv --shuffled-root outputs/v4_blockcv_shuffled
python scripts/run_classical_baselines.py --config configs/ablation.yaml --root outputs/v4_blockcv
python scripts/compare_cv.py --config configs/ablation.yaml \
    --root outputs/v4_blockcv --shuffled-root outputs/v4_blockcv_shuffled
python scripts/fetch_kaguya_minerals.py \
    --loc data/raw/ch2_iir_ndi_20200703T1535029218_d_loc_d18_ard.img --out data/processed/kaguya
python scripts/validate_kaguya.py --config configs/ablation.yaml \
    --loc data/raw/ch2_iir_ndi_20200703T1535029218_d_loc_d18_ard.img \
    --kaguya-dir data/processed/kaguya --cv-root outputs/v4_blockcv \
    --out outputs/v4_blockcv/kaguya_validation.json
```

`scripts/rescore_checkpoints.py` recomputes the test SAM and MSE of every saved checkpoint at full precision and checks them against the stored values. The paired statistics can be recomputed from the committed metrics without the data or any training:

```bash
python scripts/compare_cv.py --root results/block_cv --shuffled-root results/block_cv_shuffled \
    --test-train-ratio 0.130140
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
