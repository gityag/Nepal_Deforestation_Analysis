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

Use download_patches() (direct, minutes) rather than export_patches() (Drive
task queue, slow). File names end in _c<k>, the GLAD class at the patch centre.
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


def landsat_dry_composite(year: int, region, clip: bool = True):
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
    med = merged.median()
    return med.clip(region) if clip else med


def glad_label():
    ee = _ee()
    asset = ee.data.getAsset(GLAD_TYPE)["type"]
    img = ee.ImageCollection(GLAD_TYPE).mosaic() if "COLLECTION" in asset.upper() else ee.Image(GLAD_TYPE)
    return img.unmask(0).rename("label").toByte()


def build_stack(region, year_a: int = 2000, year_b: int = 2020):
    ee = _ee()
    a = landsat_dry_composite(year_a, region, clip=False).rename([f"{b}_{year_a}" for b in BANDS])
    b = landsat_dry_composite(year_b, region, clip=False).rename([f"{b}_{year_b}" for b in BANDS])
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


# --------------------------------------------------------------------------
# Direct download (replaces Drive exports): no task queue, no Drive folder.
# --------------------------------------------------------------------------
NODATA = -9999.0


def patch_grid(x: float, y: float):
    """computePixels grid for a 64 x 64 patch centred on UTM point (x, y), snapped to 30 m."""
    import math
    half = PATCH_PX * SCALE / 2
    x0 = math.floor((x - half) / SCALE) * SCALE
    y0 = math.ceil((y + half) / SCALE) * SCALE
    return {"dimensions": {"width": PATCH_PX, "height": PATCH_PX},
            "affineTransform": {"scaleX": SCALE, "shearX": 0, "translateX": x0,
                                "shearY": 0, "scaleY": -SCALE, "translateY": y0},
            "crsCode": CRS}


def points_utm(points_fc):
    """[(index, x, y, label)] for every point, in UTM 45N (one request)."""
    fc = points_fc.map(lambda f: f.setGeometry(f.geometry().transform(CRS, 1)))
    feats = fc.getInfo()["features"]
    return [(i, *f["geometry"]["coordinates"][:2], int(f["properties"].get("label", -1)))
            for i, f in enumerate(feats)]


def _fetch_one(stack, x, y, path, retries=3):
    import time
    import rasterio
    from rasterio.io import MemoryFile
    ee = _ee()
    req = {"expression": stack.unmask(NODATA), "fileFormat": "GEO_TIFF", "grid": patch_grid(x, y)}
    err = None
    for attempt in range(retries):
        try:
            raw = ee.data.computePixels(req)
            with MemoryFile(raw) as mf, mf.open() as src:
                data, prof = src.read(), src.profile
            prof.update(driver="GTiff", dtype="float32", nodata=NODATA, compress="deflate")
            with rasterio.open(path, "w", **prof) as dst:
                dst.write(data.astype("float32"))
            return None
        except Exception as e:  # rate limits and transient errors: back off and retry
            err = f"{type(e).__name__}: {e}"
            time.sleep(2 * (attempt + 1))
    return err


def download_patches(stack, points_fc, out_dir: str, prefix: str = "p2", workers: int = 12,
                     retries: int = 3, log=print) -> dict:
    """Download every patch as a GeoTIFF into out_dir (skips files already there).

    Returns {"ok": n, "failed": {filename: error}}; also writes out_dir/failures.json.
    """
    import json, logging, os
    from concurrent.futures import ThreadPoolExecutor, as_completed
    # EE GeoTIFFs tag 15-band files as RGB; GDAL warns once per file but reads them fine.
    logging.getLogger("rasterio._env").setLevel(logging.ERROR)
    os.makedirs(out_dir, exist_ok=True)
    jobs = []
    for i, x, y, lab in points_utm(points_fc):
        name = f"{prefix}_{i:04d}_c{lab}.tif"
        path = os.path.join(out_dir, name)
        if not os.path.exists(path):
            jobs.append((name, x, y, path))
    log(f"{len(jobs)} patches to download ({workers} at a time)")
    failed, done = {}, 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_fetch_one, stack, x, y, path, retries): name for name, x, y, path in jobs}
        for fut in as_completed(futs):
            err = fut.result(); done += 1
            if err:
                failed[futs[fut]] = err
            if done % 250 == 0 or done == len(jobs):
                log(f"  {done}/{len(jobs)} done, {len(failed)} failed")
    with open(os.path.join(out_dir, "failures.json"), "w") as fh:
        json.dump(failed, fh, indent=1)
    ok = len([f for f in os.listdir(out_dir) if f.endswith(".tif")])
    return {"ok": ok, "failed": failed}
