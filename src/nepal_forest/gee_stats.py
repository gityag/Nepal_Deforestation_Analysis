"""Earth Engine forest statistics without the gain/loss mixing of the original notebook.

The original FarWest table computed net change as Hansen gain minus loss.
That is invalid: the Hansen gain band covers 2000-2012 only and has not been
updated in later versions, while loss runs 2001-latest, and pixels that were
lost and then regained are counted in both layers. Net change needs a product
with consistent dates on both sides (e.g. GLAD 2000-2020 forest extent, or
Nepal's NLCMS annual maps); this module therefore reports loss only.

Requires: earthengine-api, pandas, an initialised ee session.
"""
from __future__ import annotations

import pandas as pd

HANSEN = "UMD/hansen/global_forest_change_2025_v1_13"  # v1.12 is deprecated on GEE


def _ee():
    import ee  # imported lazily so the rest of the package works without it
    return ee


def nepal_regions(level: int = 0, name: str | None = None):
    """FAO GAUL 2015 boundaries. Level 1 uses the pre-2015 development regions
    (e.g. 'Far Western'), not today's provinces; swap in official province
    boundaries for province-level reporting."""
    ee = _ee()
    fc = ee.FeatureCollection(f"FAO/GAUL/2015/level{level}").filter(ee.Filter.eq("ADM0_NAME", "Nepal"))
    if name and level >= 1:
        fc = fc.filter(ee.Filter.eq(f"ADM{level}_NAME", name))
    return fc


def loss_by_year(region, canopy_threshold: int = 30, asset: str = HANSEN, scale: int = 30,
                 first_year: int = 2001) -> pd.DataFrame:
    """Annual stand-replacing loss (km2) on pixels with canopy >= threshold in 2000.

    Run it for 30% (Hansen's common choice) and 10% (Nepal's national forest
    definition uses >10% crown cover) and report both.
    Uses one grouped reduction instead of one request per year.
    """
    ee = _ee()
    gfc = ee.Image(asset)
    forest2000 = gfc.select("treecover2000").gte(canopy_threshold)
    lossyear = gfc.select("lossyear").updateMask(forest2000.And(gfc.select("loss").eq(1)))
    area_km2 = ee.Image.pixelArea().divide(1e6)
    res = area_km2.addBands(lossyear).reduceRegion(
        reducer=ee.Reducer.sum().group(groupField=1, groupName="lossyear"),
        geometry=region.geometry(), scale=scale, maxPixels=1e13, tileScale=4).getInfo()
    rows = [{"year": 2000 + int(g["lossyear"]), "loss_km2": g["sum"]} for g in res["groups"] if g["lossyear"] >= 1]
    df = pd.DataFrame(rows).sort_values("year")
    df = df[df.year >= first_year].reset_index(drop=True)
    df["canopy_threshold"] = canopy_threshold
    return df


def forest_area_2000(region, canopy_threshold: int = 30, asset: str = HANSEN, scale: int = 30) -> float:
    """Area (km2) with tree canopy >= threshold in 2000."""
    ee = _ee()
    gfc = ee.Image(asset)
    img = gfc.select("treecover2000").gte(canopy_threshold).multiply(ee.Image.pixelArea().divide(1e6))
    return img.reduceRegion(ee.Reducer.sum(), region.geometry(), scale, maxPixels=1e13,
                            tileScale=4).getInfo()["treecover2000"]
