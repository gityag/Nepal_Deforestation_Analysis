"""Phase 2a: export bi-temporal Landsat patches labelled with GLAD forest dynamics.

Each patch is a GeoTIFF of 64 x 64 pixels at 30 m in UTM 45N (square pixels,
unlike the v1 patches), with bands:

    0-5   Landsat dry-season median, year A: blue, green, red, nir, swir1, swir2
    6-11  Landsat dry-season median, year B: same bands
    12    SRTM elevation (m)
    13    slope (degrees)
    14    label: GLAD 2000-2020 forest dynamic class
          0 non-forest, 1 stable forest, 2 loss, 3 gain, 4 disturbed/degraded

Patch centres are drawn by stratified random sampling on the label, so the rare
change classes (gain 1.2%, loss 0.5%, disturbed 0.4% of Nepal) appear in many
patches. The read_patch() of data.py reads these files with n_inputs=14.
"""
from __future__ import annotations

GLAD_TYPE = "projects/glad/GLCLU2020/Forest_type"
BANDS = ["blue", "green", "red", "nir", "swir1", "swir2"]
CLASS_NAMES = ["non-forest", "stable forest", "loss", "gain", "disturbed"]
PATCH_PX, SCALE, CRS = 64, 30, "EPSG:32645"


def _ee():
    import ee
    return ee


def _prep(img, sr_bands):
    """Cloud/shadow mask (QA_PIXEL bits 1, 3, 4) and Collection 2 L2 scaling."""
    ee = _ee()
    qa = img.select("QA_PIXEL")
    clear = qa.bitwiseAnd(1 << 1).eq(0).And(qa.bitwiseAnd(1 << 3).eq(0)).And(qa.bitwiseAnd(1 << 4).eq(0))
    sr = img.select(sr_bands, BANDS).multiply(0.0000275).add(-0.2)
    return sr.updateMask(clear).copyProperties(img, ["system:time_start"])


def _mapper(bands):
    """One-argument function for ImageCollection.map (EE inspects the arity)."""
    return lambda im: _prep(im, bands)


def landsat_dry_composite(year: int, region):
    """Median of October-April scenes from year-1 to year+1 (Landsat 5/7/8/9, C2 L2).

    The dry season avoids monsoon cloud; three years fill Landsat 7 SLC-off gaps.
    """
    ee = _ee()
    dry = ee.Filter.Or(ee.Filter.calendarRange(10, 12, "month"), ee.Filter.calendarRange(1, 4, "month"))
    start, end = f"{year - 1}-01-01", f"{year + 1}-12-31"
    tm = ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"]
    oli = ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]
    cols = [("LANDSAT/LT05/C02/T1_L2", tm), ("LANDSAT/LE07/C02/T1_L2", tm),
            ("LANDSAT/LC08/C02/T1_L2", oli), ("LANDSAT/LC09/C02/T1_L2", oli)]
    merged = None
    for cid, bands in cols:
        c = (ee.ImageCollection(cid).filterBounds(region).filterDate(start, end).filter(dry)
             .map(_mapper(bands)))
        merged = c if merged is None else merged.merge(c)
    return merged.median().clip(region)


def glad_label():
    ee = _ee()
    asset = ee.data.getAsset(GLAD_TYPE)["type"]
    img = ee.ImageCollection(GLAD_TYPE).mosaic() if "COLLECTION" in asset.upper() else ee.Image(GLAD_TYPE)
    return img.unmask(0).rename("label").toByte()


def build_stack(region, year_a: int = 2000, year_b: int = 2020):
    ee = _ee()
    a = landsat_dry_composite(year_a, region).rename([f"{b}_{year_a}" for b in BANDS])
    b = landsat_dry_composite(year_b, region).rename([f"{b}_{year_b}" for b in BANDS])
    dem = ee.Image("USGS/SRTMGL1_003").rename("elevation")
    slope = ee.Terrain.slope(dem).rename("slope")
    return a.addBands(b).addBands(dem).addBands(slope).addBands(glad_label()).toFloat()


def stratified_points(region, n_per_class: int = 600, seed: int = 42):
    """Patch centres, n per GLAD class. Export them once (Export.table) and reuse."""
    return glad_label().stratifiedSample(
        numPoints=0, classBand="label", region=region.geometry(), scale=SCALE,
        classValues=[0, 1, 2, 3, 4], classPoints=[n_per_class] * 5,
        seed=seed, geometries=True, tileScale=8, dropNulls=True)


def patch_region(point_geom):
    """Square of 64 x 64 pixels at 30 m centred on the point, in UTM 45N."""
    half = PATCH_PX * SCALE / 2
    return point_geom.buffer(half, maxError=1, proj=CRS).bounds(maxError=1, proj=CRS)


def export_patches(stack, points_fc, folder: str = "NEPAL_PHASE2_PATCHES", prefix: str = "p2",
                   start: int = 0, limit: int | None = None):
    """Start one Drive export per point (GEE queues them). Returns the task list.

    Use start/limit to send them in batches (e.g. 1,000 at a time).
    """
    ee = _ee()
    feats = points_fc.toList(points_fc.size())
    n = points_fc.size().getInfo()
    stop = n if limit is None else min(n, start + limit)
    tasks = []
    for i in range(start, stop):
        f = ee.Feature(feats.get(i))
        t = ee.batch.Export.image.toDrive(
            image=stack, description=f"{prefix}_{i:04d}", folder=folder,
            fileNamePrefix=f"{prefix}_{i:04d}", region=patch_region(f.geometry()),
            scale=SCALE, crs=CRS, maxPixels=1e8, fileFormat="GeoTIFF")
        t.start(); tasks.append(t)
    return tasks
