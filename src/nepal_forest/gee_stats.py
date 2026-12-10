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


# --------------------------------------------------------------------------
# GLAD Global Land Cover and Land Use Change 2000-2020 (Potapov et al. 2022)
# Forest = vegetation >= 5 m tall; gain and loss both span 2000-2020, so net
# change is valid here (unlike Hansen gain minus loss).
# --------------------------------------------------------------------------
GLAD = "projects/glad/GLCLU2020/"
GLAD_FOREST_TYPE = {1: "stable forest", 2: "forest loss", 3: "forest gain",
                    4: "disturbed or degraded forest"}


def _glad(name):
    """Load a GLAD layer whether it is stored as an Image or an ImageCollection."""
    ee = _ee()
    path = GLAD + name
    kind = ee.data.getAsset(path)["type"]
    return ee.ImageCollection(path).mosaic() if "COLLECTION" in kind.upper() else ee.Image(path)


def glad_forest_dynamics(region, scale: int = 30) -> pd.DataFrame:
    """Area (km2) of each GLAD forest dynamic class, 2000-2020, plus net change."""
    ee = _ee()
    ftype = _glad("Forest_type").rename("cls")
    area_km2 = ee.Image.pixelArea().divide(1e6)
    res = area_km2.addBands(ftype).reduceRegion(
        reducer=ee.Reducer.sum().group(groupField=1, groupName="cls"),
        geometry=region.geometry(), scale=scale, maxPixels=1e13, tileScale=4).getInfo()
    df = pd.DataFrame([{"class_id": int(g["cls"]), "area_km2": g["sum"]} for g in res["groups"]])
    df["class"] = df.class_id.map(GLAD_FOREST_TYPE)
    df = df.dropna(subset=["class"]).sort_values("class_id").reset_index(drop=True)
    gain = df.loc[df.class_id == 3, "area_km2"].sum(); loss = df.loc[df.class_id == 2, "area_km2"].sum()
    df.attrs["net_change_km2"] = gain - loss
    return df


def glad_height_summary(region, scale: int = 30) -> pd.DataFrame:
    """Mean canopy height (m) by forest dynamic class in 2000 and 2020.

    Tells you whether new forest is young/short and whether stable forest is
    getting taller or shorter ("more forest, younger forest").
    """
    ee = _ee()
    ftype = _glad("Forest_type").rename("cls")
    h00 = _glad("Forest_height_2000").rename("h2000")
    h20 = _glad("Forest_height_2020").rename("h2020")
    img = h00.addBands(h20).addBands(ftype)
    res = img.reduceRegion(
        reducer=ee.Reducer.mean().repeat(2).group(groupField=2, groupName="cls"),
        geometry=region.geometry(), scale=scale, maxPixels=1e13, tileScale=4).getInfo()
    rows = []
    for g in res["groups"]:
        if int(g["cls"]) in GLAD_FOREST_TYPE:
            m = g["mean"]
            rows.append({"class": GLAD_FOREST_TYPE[int(g["cls"])], "mean_height_2000_m": m[0], "mean_height_2020_m": m[1]})
    return pd.DataFrame(rows)
