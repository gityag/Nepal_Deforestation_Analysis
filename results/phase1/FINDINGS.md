# Phase 1 findings: Nepal's forest change from existing products

Computed in `notebooks/phase1_forest_story.ipynb` (Earth Engine, Dec 2026). Boundary: FAO GAUL 2015 (Nepal = 147,655 km² in this layer). Figure: `figures/phase1_forest_story.png`.

## Headline numbers

| Quantity | Value | Source |
|:---|---:|:---|
| Forest 2000 (≥5 m tall) | 68,464 km² (46.4% of Nepal) | GLAD 2000–2020 |
| Forest 2020 (≥5 m tall) | 69,464 km² (47.0%) | GLAD 2000–2020 |
| Gross gain 2000–2020 | 1,738 km² | GLAD |
| Gross loss 2000–2020 | 738 km² | GLAD |
| Net change 2000–2020 | **+1,000 km² (+1.5% of 2000 forest)**; gain ÷ loss = 2.4 | GLAD |
| Disturbed or degraded (stayed forest) | 550 km² | GLAD |
| Gross tree cover loss 2001–2025 | 613 km² at ≥30% canopy; 665 km² at ≥10% | Hansen GFC v1.13 |
| Official forest + other wooded land | 45.33% (2019) → 46.08% (2022) | FRTC/ICIMOD NLCMS |

## What the data say

1. **Nepal gains more forest than it loses, in every region.** Net gain is +1.4% to +2.1% of 2000 forest in four of the five old development regions. **Mid Western is the exception**: +48 km² (+0.3%), with loss (215 km²) almost matching gain (263 km²). It also has the second-highest Hansen loss (145 km²) after Central (181 km²).
2. **2000–2020 gain is modest next to the famous "doubling".** Gain is 2.5% of 2020 forest area. Most of the rise from the 1990s figures (29% forest in 1994) happened before 2000 or reflects changing definitions and methods. The post-2000 story is "slow net gain", not "rapid regrowth".
3. **New forest is young.** GLAD gain pixels average 10 m tall in 2020, against 17 m for stable forest. Disturbed forest dropped from 16 m to 13 m.
4. **But the national forest is not getting shorter in 2000–2020.** Stable forest grew 17.0 → 17.3 m, and the area-weighted mean height of all forest rose 16.9 → 17.1 m. The World Bank's 2018–2022 decline (15.5 → 14.7 m) covers a different, shorter window with different data, so the "more forest, younger forest" framing holds only for the gain pixels, not nationally. Keep both facts; don't force the narrative.
5. **Hansen's yearly loss cannot be read as a trend across 2013–2016.** The dip to 6–12 km²/yr in 2013–2016 matches the years when the loss algorithm changed (interim model 2013–14, new method from 2015). Within the consistent 2015–2025 period loss rises by about 1.8 km²/yr (p = 0.002; 2017–2025 alone: 0.9 km²/yr, p = 0.08). 2009 and 2012 are the largest years.
6. **Canopy threshold barely matters.** 10% vs 30% canopy changes Hansen totals by 8.5%: Nepal's forest is mostly dense.
7. **Products disagree by definition, not error.** Hansen loss 2001–2020 is 486 km² vs GLAD loss 738 km² (GLAD: loss of ≥5 m vegetation by 2000-vs-2020 comparison; Hansen: stand-replacing canopy loss events). Neither is a sample-based estimate with confidence intervals.

## What this means for Phase 2

- **GLAD's 2000–2020 classes are a far better label than "any Hansen loss since 2000".** They separate stable, loss, gain and disturbed forest over one consistent period.
- **Change classes are rare** (gain 1.2%, loss 0.5%, disturbed 0.4% of the country). Random patch locations will contain almost none, which is part of why the v1 Deforested class failed. Patches must be **stratified by class**.
- Report areas from a **probability sample**, not by counting map pixels.

## Caveats

GAUL 2015 regions are the pre-2015 development regions, not today's provinces. GLAD's own map accuracy applies; we have not yet validated it in Nepal. Official NLCMS figures use Nepal's forest definition (≥10% crown cover, 0.5 ha) and include other wooded land.
