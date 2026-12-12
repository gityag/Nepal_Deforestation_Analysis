# Phase 2: map forest gain, loss and regrowth with honest accuracy

**Question.** Can a model trained on GLAD's 2000→2020 forest change classes map stable forest, loss, gain and disturbed forest in Nepal, how accurate is it when checked against independent reference points, and what does it show for 2020→2025, which no public product covers yet?

**Why this design.** Phase 0 showed the v1 label ("any Hansen loss since 2000") is the bottleneck. Phase 1 showed GLAD's 2000–2020 classes are consistent and separate gain from loss, but stop in 2020, and that change classes cover under 2% of Nepal, so patches must be stratified by class.

## Steps

- [x] **2a. Export 3,000 stratified training patches** (done Dec 2026: 3,000/3,000, see `results/phase2/PATCH_QC.md`) (`notebooks/phase2a_export_patches.ipynb`, Colab, Earth Engine)
  600 patch centres per GLAD class (non-forest, stable, loss, gain, disturbed). Each patch: 64 × 64 px at 30 m in UTM 45N; Landsat dry-season (Oct–Apr) median for 2000 and 2020, elevation, slope, GLAD label (15 bands).
- [ ] **2b. Train change models with spatial blocks** (`notebooks/phase2b_train_kaggle.ipynb`, `scripts/train_phase2.py`)
  Same split/normalisation code as Phase 0, 14 inputs, 5 classes. Compare: a per-pixel Random Forest on both dates (classical baseline), a U-Net on the stacked dates, and a Siamese U-Net (shared encoder per date). Report per-class F1, PR-AUC and prevalence, 3 seeds.
- [ ] **2c. You: label an independent reference sample**
  About 100 points per mapped class (500 in all), drawn at random within each class of the final map. Label each by looking at Google Earth history and Landsat time series; a second person labels 10–20% to measure agreement. This is what makes every accuracy and area number defensible.
- [ ] **2d. Estimate areas with confidence intervals**
  Error-adjusted area and user's/producer's accuracy per class from the reference sample (Olofsson et al. 2014). Do this for GLAD itself too: "how accurate is GLAD in Nepal?" is a result on its own.
- [ ] **2e. Extend to 2020→2025**
  Apply the best model to 2020 and 2025 composites. Validate a subset with the same reference protocol. This is the new product for the paper and blog post 3.

## Decisions (defaults I'll use unless you change them)

- **Label source: GLAD 2000–2020** (≥5 m height forest). Alternative: Nepal's NLCMS maps, which match the national forest definition but need a separate download.
- **Two dates (2000, 2020), not an annual series**, for the first model. Annual composites (and LandTrendr features) come in a later round if two dates aren't enough.
- **600 patches per class.** More patches cost only Earth Engine download time (minutes with `download_patches`).
- **Softened class weights** (square root of median-frequency) and **model selection on mean change-class F1** (loss, gain, disturbed), set after the smoke test showed plain weights flood the map with change.
- **2 km buffer** between test and train patches (patches are 1.92 km wide).
- **Old development regions (GAUL 2015) for reporting.** Swap in current province boundaries for a publication.

## What success looks like

- Change-class F1 clearly above Phase 0's Deforested ~0.02 (any of loss, gain, disturbed above 0.3 would already be a different project).
- Reference-sample areas with 95% confidence intervals for gain and loss, 2000–2020 and 2020–2025.

## Not in Phase 2

Driver analysis (community forests, migration) and regrowth age. Those are Phase 3.
