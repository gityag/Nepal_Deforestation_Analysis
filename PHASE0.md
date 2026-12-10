# Phase 0: make v1 reproducible

Goal: rerun the v1 experiments so their numbers can be trusted and reproduced from a clean clone, before moving to time-series regrowth labels.

## What changed

- `src/nepal_forest/data.py`: spatial block split saved to JSON, train-only band statistics, NoData fix, median-frequency weights, joint flip/rotate augmentation without Albumentations.
- `src/nepal_forest/models.py`: the v1 SimpleFCN and U-Net, same layer names, so v1 `.pth` weights still load.
- `src/nepal_forest/train.py`: seeded training, AdamW, early stopping on validation macro-F1, best checkpoint kept.
- `src/nepal_forest/metrics.py`: per-class precision, recall, F1, IoU, prevalence and average precision, plus the confusion matrix.
- `src/nepal_forest/gee_stats.py`: Hansen loss by year at any canopy threshold; no gain-minus-loss.
- `scripts/run_experiments.py`: five experiments × N seeds, resumable, writes `runs.csv` and `summary.csv`.
- `tests/test_pipeline.py`: end-to-end check on synthetic patches.
- Notebook: v2 status note at the top; FarWest table now reports gross loss only.
- Repo: `.gitignore`, `requirements.txt`.

## Checklist

- [x] Remove the committed virtualenv and `.DS_Store` from git (commands below)
- [x] Run `scripts/run_experiments.py` on the Drive topo patches (3 seeds)
- [x] Replace the README results table with `summary.csv` (mean ± SD, with Deforested prevalence)
- [x] Commit `split.json`, `band_stats.json`, `class_info.json`, `runs.csv`, `summary.csv` into `results/phase0/`
- [ ] Write blog post 1 from the before/after comparison

## Git cleanup (run on your Mac, in the repo folder)

```bash
git rm -r --cached .venv .DS_Store
git add .gitignore requirements.txt PHASE0.md README.md Nepal_deforestation_analysis.ipynb src scripts tests
git commit -m "Phase 0: reproducible pipeline, spatial split, normalisation and metrics fixes"
git push
```

The `.venv` folder stays on your disk; it just stops being tracked. Its history still holds about 300 MB of old commits; shrinking that needs a history rewrite (e.g. `git filter-repo --path .venv --invert-paths`), which is optional.

## Phase 0 outcome (Dec 2026)

Done. Results in `results/phase0/`, figure `figures/phase0_results.png`, summary in the README. Main finding: forest/non-forest is learned well, but the Deforested class is detected at only about 2× chance (precision ~1.1% vs 0.53% prevalence) under every architecture, so the label is the bottleneck.

## Next: Phase 1

Run `notebooks/phase1_forest_story.ipynb` (Earth Engine, CPU only). It writes `results/phase1/`:

- Hansen gross loss per year, nationally and by region, at 10% and 30% canopy
- GLAD 2000–2020 stable forest, loss, gain, disturbed forest and net change
- GLAD mean canopy height by class, 2000 vs 2020 (is new forest young?)
- a table for official NLCMS figures, to fill from the reports

These feed blog post 2. Phase 2 (time-series trajectory labels and a reference sample) follows.
