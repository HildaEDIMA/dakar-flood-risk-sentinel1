# Sentinel-1 change detection for the Dakar region, as run in notebook 02.
# Kept here so that notebook 03 rebuilds exactly the same maps (the Earth Engine
# project used has no asset storage, so the maps cannot be saved there).

import ee
import numpy as np
import pandas as pd

EVENTS = {
    "2020": {"rain_date": "2020-09-05", "post": ("2020-09-05", "2020-09-30"), "dry": ("2020-03-01", "2020-06-01")},
    "2026": {"rain_date": "2026-10-04", "post": ("2026-10-04", "2026-10-29"), "dry": ("2026-03-01", "2026-06-01")},
}
MIN_COVERAGE   = 0.6
MIN_DRY_SCENES = 3
DROP_DB        = -3.0
BUILT_MAX      = 0.5
MIN_PATCH_PX   = 10
SPECKLE_M      = 30
SCALE          = 10
SEED           = 42


def s1(aoi, start, end):
    aoi_area = aoi.area(100)
    return (ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterBounds(aoi).filterDate(start, end)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
            .map(lambda im: im.set("coverage",
                                   im.geometry().intersection(aoi, 100).area(100).divide(aoi_area))))


def _table(col):
    keys = ["system:time_start", "orbitProperties_pass", "relativeOrbitNumber_start", "coverage", "system:index"]
    rows = col.reduceColumns(ee.Reducer.toList(len(keys)), keys).get("list").getInfo()
    df = pd.DataFrame(rows, columns=["t", "pass", "orbit", "coverage", "id"])
    df["date"] = pd.to_datetime(df["t"], unit="ms")
    return df.drop(columns="t").sort_values("date")


def choose_pair(aoi, ev):
    post = _table(s1(aoi, *ev["post"]))
    dry = _table(s1(aoi, *ev["dry"]))
    n_dry = dry[dry["coverage"] >= MIN_COVERAGE].groupby("orbit").size()
    ok = post[post["coverage"] >= MIN_COVERAGE]
    ok = ok[ok["orbit"].map(n_dry).fillna(0) >= MIN_DRY_SCENES]
    first = ok.sort_values(["date", "coverage"], ascending=[True, False]).iloc[0]
    return {"orbit": int(first["orbit"]), "post_id": first["id"], "post_date": first["date"]}


def to_lin(db):
    return ee.Image(10).pow(db.divide(10)).rename(db.bandNames())


def to_db(lin):
    return lin.log10().multiply(10)


def despeckle(db_img):
    return to_db(to_lin(db_img).focalMedian(SPECKLE_M, "circle", "meters"))


def otsu(counts, means):
    counts, means = np.asarray(counts, float), np.asarray(means, float)
    best, t = -1.0, means[0]
    for i in range(1, len(means)):
        n_a, n_b = counts[:i].sum(), counts[i:].sum()
        if n_a == 0 or n_b == 0:
            continue
        m_a = (counts[:i] * means[:i]).sum() / n_a
        m_b = (counts[i:] * means[i:]).sum() / n_b
        between = n_a * n_b * (m_a - m_b) ** 2
        if between > best:
            best, t = between, (means[i - 1] + means[i]) / 2
    return t


def observable_mask():
    built = (ee.ImageCollection("JRC/GHSL/P2023A/GHS_BUILT_S").filterDate("2020-01-01", "2021-01-01").first()
             .select("built_surface").divide(1e4))
    return built.lt(BUILT_MAX).unmask(1)


def new_water_mask(post, ref, diff, t, drop):
    nw = post.lt(t).And(ref.gte(t)).And(diff.lte(drop))
    return nw.updateMask(nw.connectedPixelCount(MIN_PATCH_PX + 1, True).gte(MIN_PATCH_PX)).unmask(0)


def status_map(aoi, ev):
    """0 dry, 1 new water, 2 dark in dry season, 3 not observable."""
    p = choose_pair(aoi, ev)
    post = despeckle(ee.Image(f"COPERNICUS/S1_GRD/{p['post_id']}").select("VV"))
    ref = despeckle(to_db(s1(aoi, *ev["dry"])
                          .filter(ee.Filter.eq("relativeOrbitNumber_start", p["orbit"]))
                          .filter(ee.Filter.gte("coverage", MIN_COVERAGE))
                          .select("VV").map(to_lin).median()))
    jrc_water = (ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence")
                 .unmask(0).gt(50).rename("jrc_water"))
    pts = jrc_water.stratifiedSample(numPoints=3000, classBand="jrc_water", region=aoi, scale=30,
                                     seed=SEED, geometries=True)
    vv = np.array(post.sampleRegions(pts, scale=SCALE).aggregate_array("VV").getInfo())
    counts, edges = np.histogram(vv, bins=np.arange(np.floor(vv.min()), np.ceil(vv.max()) + 0.1, 0.1))
    t = float(otsu(counts, (edges[:-1] + edges[1:]) / 2))
    diff = post.subtract(ref)
    status = (ee.Image(0)
              .where(new_water_mask(post, ref, diff, t, DROP_DB), 1)
              .where(ref.lt(t), 2)
              .where(observable_mask().Not(), 3)
              .clip(aoi).rename("status"))
    return {"status": status, "threshold": t, **p}
