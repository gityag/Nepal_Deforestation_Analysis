# Phase 2a: training patch quality check

3,000 patches downloaded directly from Earth Engine (`notebooks/phase2a_export_patches.ipynb`), 0 failures. Figures: `figures/phase2_patch_qc.png`, `figures/phase2/patch_examples.png`, `figures/phase2/nepal_truecolour_2000.png`.

| Check | Result |
|:---|:---|
| Files and format | 3,000 GeoTIFFs, all 15 bands × 64 × 64 px, EPSG:32645 (UTM 45N), 30 m |
| Centre class | exactly 600 patches per GLAD class (non-forest, stable, loss, gain, disturbed) |
| Missing data | 84 patches have some NoData, 16 have more than 10% (border areas) |
| Snow and glacier | 124 patches are >25% very bright, almost all (117) non-forest patches in the high Himalaya |
| Composites | cloud-free and similar in colour in 2000 and 2020 (gallery and national 2000 map) |

## Do the labels match the imagery?

Yes. Per-pixel NDVI change (2020 − 2000) by GLAD label, from 600 patches:

| Label | Median NDVI change | IQR |
|:---|---:|:---|
| non-forest | +0.070 | +0.016 to +0.128 |
| stable forest | +0.105 | +0.063 to +0.155 |
| loss | **−0.035** | −0.143 to +0.057 |
| gain | **+0.214** | +0.156 to +0.282 |
| disturbed | +0.052 | −0.020 to +0.113 |

Loss pixels brown and gain pixels green relative to stable forest, and disturbed forest sits in between. This is the separation that v1's label (any Hansen loss since 2000) never had.

## Things to keep in mind

1. **Change pixels are still rare inside the patches**: loss 1.7%, gain 2.1%, disturbed 1.2% of all 12.3 million pixels (stable 53.3%, non-forest 41.8%). Stratifying by the centre pixel enriched them about 3× over the national share, not more. Training uses softened class weights and selects models on the mean F1 of the three change classes.
2. **Every class greens by about +0.07 to +0.10 NDVI between the dates**, even non-forest. Part of this is likely the sensor change (2000 = Landsat 5/7, 2020 = Landsat 8/9; Roy et al. 2016 document OLI vs ETM+ differences). Per-band normalisation removes a constant offset for training, but mapping 2020→2025 (both Landsat 8/9) will need care (Phase 2e).
3. **The centre pixel's label matches the file's class in 80% of patches.** GLAD is on a geographic grid and the patches on a UTM grid, so labels shift by up to a pixel in reprojection; speckled change classes move. Training uses the whole 64 × 64 label, so this matters only for the stratification count.
4. **GLAD labels are speckled**, especially for disturbed forest (see the gallery). Some disagreement between model and label will be label noise, which is why Phase 2c's independent reference sample is needed.
