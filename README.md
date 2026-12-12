# Geospatial Deep Learning for Deforestation Mapping in Nepal

### A Comparative Analysis of Deep Learning Techniques for Semantic Segmentation of Satellite Imagery

---

## Project Overview

This project implements and evaluates an end-to-end deep learning pipeline for mapping forest cover and deforestation in Nepal. Using Google Earth Engine for data acquisition and PyTorch for model development, the project undertakes a rigorous, multi-stage comparative analysis to tackle the core challenges of semantic segmentation on satellite data: **severe class imbalance** and **training instability**.

The central hypothesis is that a sophisticated model, trained with advanced techniques on multi-modal satellite data, can learn to identify historical deforestation from a single, recent satellite image, providing a powerful workflow for environmental monitoring.

- **Data Sources:** Sentinel-2 (4-band spectral) & SRTM (2-band topographic)
- **Ground Truth:** Hansen Global Forest Change Dataset (3 classes: Forest, Non-Forest, Deforested)
- **Primary Frameworks:** PyTorch, Google Earth Engine API, Albumentations

---

## The Methodological Journey: A Four-Model Comparison

This project tells a story of iterative improvement, where each model is designed to solve a weakness diagnosed in the previous one.

1.  **Baseline FCN:** A simple Fully Convolutional Network that establishes a performance baseline and reveals the critical impact of class imbalance.
2.  **Weighted FCN:** The FCN retrained with a `WeightedCrossEntropyLoss` to specifically address the model's failure to learn the rare "Deforested" class.
3.  **Stable U-Net (Topo):** A superior U-Net architecture trained on enriched, 6-channel data (spectral + topographic) and stabilized with a learning rate scheduler.
4.  **Augmented Topo-UNet (Winner):** The final model, incorporating geometric data augmentation to improve generalization and robustness.

---

## Key Results (v2: spatially blocked split, 3 seeds)

All five models were retrained on one 10 km spatially blocked split (3,498 train / 751 val / 748 test patches) with three seeds each. Values are mean ± SD over seeds, on test pixels. Deforested pixels are **0.53%** of the test set, which is what precision and PR-AUC would be for a model with no skill.

| Metric | FCN | Weighted FCN | U-Net (spectral) | U-Net + terrain | U-Net + terrain + aug |
|:---|:---:|:---:|:---:|:---:|:---:|
| Macro F1 | **0.572 ± 0.000** | 0.554 ± 0.003 | 0.561 ± 0.002 | 0.564 ± 0.004 | 0.562 ± 0.003 |
| Mean IoU | **0.502 ± 0.001** | 0.467 ± 0.005 | 0.478 ± 0.002 | 0.483 ± 0.007 | 0.480 ± 0.005 |
| Forest F1 | **0.821 ± 0.001** | 0.799 ± 0.008 | 0.801 ± 0.014 | 0.807 ± 0.004 | 0.806 ± 0.015 |
| Deforested recall | 0.00 | 0.25 ± 0.06 | **0.31 ± 0.01** | 0.27 ± 0.09 | 0.22 ± 0.02 |
| Deforested precision | n/a | 1.06% ± 0.04 | **1.20% ± 0.08** | 1.13% ± 0.17 | 0.98% ± 0.10 |
| Deforested PR-AUC | 0.89% ± 0.05 | 1.08% ± 0.14 | **1.42% ± 0.20** | 1.34% ± 0.45 | 0.96% ± 0.10 |

![Phase 0 results](figures/phase0_results.png)

**What this shows**

1. **The spatial split barely changed the scores.** v2 macro F1 is within 0.01 of v1 for every model except the weighted FCN. Only 3 of 5,000 patches fell within 1 km of a test patch: 5,000 random points across Nepal are sparse, so the v1 random split leaked little.
2. **Forest vs non-forest is learned well** (Forest F1 ≈ 0.80-0.82, PR-AUC ≈ 0.88).
3. **The Deforested class is found at only about 2× chance.** Weighted models flag 1.1-1.3 million test pixels as Deforested against about 48,000 true ones, and pay roughly 8 points of pixel accuracy (0.87 to 0.78) for 22-31% recall.
4. **Recall is lower than v1's ~0.5 because the class weights are milder** (median-frequency weight 86), not because skill was lost: precision is unchanged at about 1%.
5. **Terrain bands and augmentation do not help.** U-Net with and without elevation/slope differ by less than seed-to-seed noise; augmentation slightly lowers the Deforested scores. v1's "winner" cannot be told apart from a plain U-Net.
6. **Macro F1 is a poor selection metric here:** the unweighted FCN tops it by never predicting Deforested.

**Conclusion:** the label, not the architecture, limits the Deforested class. "Deforested" means any Hansen loss pixel since 2000, and much of that land has regrown by the 2023 image. The next phases replace it with time-series labels for loss, gain and regrowth (`notebooks/phase1_forest_story.ipynb`, `PHASE0.md`).

<details><summary>v1 results (random patch split, single run)</summary>

| Metric | Baseline FCN | Weighted FCN | Stable U-Net | Augmented U-Net |
|:---|:---:|:---:|:---:|:---:|
| Mean IoU | 0.501 | 0.433 | 0.478 | 0.471 |
| Macro F1 | 0.571 | 0.529 | 0.562 | 0.557 |
| Recall (Deforested) | 0.000 | 0.542 | 0.497 | 0.543 |
| Precision (Deforested) | 0.000 | 0.009 | 0.013 | 0.012 |

</details>

---

## Phase 1: Nepal's forest change from existing products

![Phase 1](figures/phase1_forest_story.png)

- **Net gain, 2000–2020:** GLAD shows +1,000 km² of forest (≥5 m tall), with 2.4 km² gained for every km² lost; forest went from 46.4% to 47.0% of Nepal. Mid Western is close to balanced (+0.3%).
- **Loss continues:** Hansen GFC records 613 km² of gross tree cover loss in 2001–2025, rising by about 1.8 km²/yr since 2015. The 2013–2016 dip coincides with changes in Hansen's algorithm, not a real slowdown.
- **New forest is young:** gain pixels average 10 m tall in 2020 against 17 m for stable forest, but stable forest itself grew slightly taller.
- **Labels for Phase 2:** GLAD's stable / loss / gain / disturbed classes replace the v1 label. They cover under 2% of the country, so training patches are stratified by class.

Details: `results/phase1/FINDINGS.md`. Next: `PHASE2.md`.

---

## Visual Analysis of Model Progression (v1)

The side-by-side comparison below perfectly illustrates the project's story. The Baseline FCN ignores deforestation (red). The Weighted FCN learns to see it, but its predictions are noisy. The U-Net models produce the cleanest, most spatially coherent maps, demonstrating their superior architecture.

![Prediction Example](./figures/side-by-side-comparison.png)


---

## v2: Reproducible Re-run (Phase 0)

The v1 notebook is kept as published. A cleaner pipeline now lives in `src/nepal_forest/`:

| Change | Why |
|:---|:---|
| Spatially blocked train/val/test split (10 km blocks, 1 km buffer), saved to `split.json` | Random patch splits leak neighbouring terrain into the test set and inflate scores |
| All models use the same topo patches; 4-band models select bands 0-3 | Guarantees identical test sets across experiments |
| Per-band mean/std from the training split | v1 fed raw reflectance/elevation (exps 1-3) and a 0-255 normalisation (exp 4) |
| Input NoData set to the band mean, not -100 | v1 filled inputs with the label ignore value |
| Median-frequency class weights | Inverse frequency with a 1e-6 floor gives extreme weights |
| New `unet_spectral` ablation | Separates the U-Net effect from the topography effect |
| Prevalence, PR-AUC and confusion matrix per run; 3 seeds, mean ± SD | Makes rare-class scores interpretable |
| `gee_stats.py`: loss by year, 10% and 30% canopy, no gain-minus-loss | Hansen gain stops in 2012; net change from it is invalid |

Run it in Colab (patches stay on Drive):

```bash
!git clone https://github.com/gityag/Nepal_Deforestation_Analysis.git && cd Nepal_Deforestation_Analysis
!pip install -q -r requirements.txt
!python scripts/run_experiments.py \
    --patch-dir /content/drive/MyDrive/NEPAL_DEFORESTATION/data/sat_patch_topo \
    --out /content/drive/MyDrive/NEPAL_DEFORESTATION/results/phase0 --seeds 0 1 2
```

Results are appended to `runs.csv` after every run, so an interrupted Colab session resumes where it stopped. `python tests/test_pipeline.py` checks the pipeline on synthetic patches.

Next phases (time-series trajectory labels for loss, gain and regrowth) are planned in `PHASE0.md`.

## How to Run (v1 notebook)

The entire workflow is contained within the `Nepal_deforestation_analysis.ipynb` Jupyter Notebook. The notebook is structured as a report, with master functions for training and evaluation defined upfront, followed by a series of modular experimental cells.

### Requirements:
1.  A Google account with **Google Earth Engine access**.
2.  A Google Colab environment with a **`GCP_PROJECT_ID` secret** containing a valid GEE-linked project ID.
3.  Required Python libraries are installed at the beginning of the notebook.

### Workflow Steps:
1.  **Setup & Definitions:** All master functions, classes, and imports are defined.
2.  **Foundational Analysis:** GEE is used to perform a preliminary analysis of forest change.
3.  **Data Preparation:** Scripts to export the static and topographic datasets from GEE. *(This is a time-intensive, one-time setup.)*
4.  **Model Training & Experiments:** A series of modular `Train -> Analyze` cells for each of the four experiments. Each run is fully checkpointed.
5.  **Final Analysis:** The final section loads all saved models and dynamically generates the comparison table and visualizations.

---

## Conclusion & Future Work

### Conclusion
This project successfully developed an end-to-end pipeline and demonstrated that a **U-Net architecture, enhanced with topographic data and trained with a weighted loss and data augmentation, is the most effective approach** for this challenging segmentation task. A key finding is that while these techniques dramatically improve the model's ability to **detect** deforestation (Recall), achieving high **Precision** remains a fundamental challenge for single-snapshot models due to spectral ambiguity.

### Future Work
To solve the remaining precision problem, future work should focus on providing the model with explicit temporal context:

-   **Temporal Change Detection:** Reframe the problem by providing the model with two images from different time periods (`t1` and `t2`) as a single, multi-channel input. This would allow the model to learn the direct signature of *change*, which is a much more powerful signal for deforestation than a static state.
-   **Advanced Architectures (e.g., Vision Transformer):** A Transformer-based architecture like **SegFormer** could be implemented on this temporal data. Its self-attention mechanism is ideally suited to learn the global context needed to distinguish a long, winding river from a small, isolated deforestation patch.