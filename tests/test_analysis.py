"""
Test analysis tools (including those used in :func:`tams.classify`).

- reduce data within elements ("data in contours")
- eccentricity
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from pyproj import CRS
from shapely import Point, Polygon

import tams
from tams.idealized import Blob


def make_ellipse_polygon(width, height, angle):
    if width == height:
        angle = 0  # no effect, avoid warning

    return Blob(width=width, height=height, angle=angle).polygon


@pytest.mark.parametrize(
    "wh",
    [
        (1, 1),
        (1, 0.5),
        (0.5, 1),
        (0.2, 1),
    ],
)
def test_ellipse_eccen(wh):
    w, h = wh
    p = make_ellipse_polygon(w, h, angle=45)

    b2, a2 = sorted([w, h])
    eps_expected = np.sqrt(1 - b2**2 / a2**2)

    eps = tams.eccentricity(p, method="none")

    with pytest.warns(FutureWarning, match="`calc_ellipse_eccen` has been renamed"):
        eps_deprecated = tams.calc_ellipse_eccen(p)

    assert tams.eccentricity(p) == eps_deprecated, "same func"

    if w == h:
        check = dict(abs=1e-7)
    else:
        check = dict(rel=1e-12)

    assert eps == pytest.approx(eps_expected, **check)


def test_ellipse_eccen_invalid():
    with (
        pytest.warns(
            RuntimeWarning,  # from scikit-image
            match=r"Need at least 5 data points to estimate an ellipse\.",
        ),
        pytest.warns(
            UserWarning,
            match="ellipse fitting failed for",
        ),
    ):
        res = tams.eccentricity(Polygon([]))
    assert np.isnan(res)

    with (
        pytest.warns(
            RuntimeWarning,  # from scikit-image
            match=r"Standard deviation of data is too small to estimate ellipse with meaningful precision\.",
        ),
        pytest.warns(
            UserWarning,
            match="ellipse fitting failed for",
        ),
    ):
        res = tams.eccentricity(Polygon([(0, 0)] * 5))
    assert np.isnan(res)

    # scikit-image message (not surfaced in v0.26): "Singular matrix from estimation"
    with pytest.warns(
        UserWarning,
        match="ellipse fitting failed for",
    ):
        res = tams.eccentricity(Polygon([(i, i) for i in range(10)]))
    assert np.isnan(res)


def test_ellipse_fit_blob():
    b = Blob(width=6, height=2, angle=10)
    m = tams.fit_ellipse(b.polygon, method="none")
    assert m is not None
    assert m.crs is None
    for k in ["center", "width", "height", "angle"]:
        v0 = getattr(b, k)
        v = getattr(m, k)
        assert v == pytest.approx(v0, rel=1e-12), k
    b2 = Blob.from_ellipse(m)
    assert b2.width == pytest.approx(b.width, rel=1e-12)
    assert m.to_geopandas().crs == "EPSG:4326"

    # Blob.from_ellipse also handles string/int CRS values
    ell_str_geo = tams.Ellipse(m.center, m.width, m.height, m.angle, crs="EPSG:4326")
    assert Blob.from_ellipse(ell_str_geo).width == pytest.approx(b.width, rel=1e-12)
    ell_str_proj = tams.Ellipse((0.0, 0.0), 400_000.0, 200_000.0, 10.0, crs="EPSG:6933")
    with pytest.raises(ValueError, match="Cannot create a Blob from a projected Ellipse"):
        Blob.from_ellipse(ell_str_proj)

    # Default local AEQD fit
    m_aeqd = tams.fit_ellipse(b.polygon)
    assert m_aeqd.crs is not None
    assert m_aeqd.crs.is_projected
    with pytest.raises(ValueError, match="Cannot create a Blob from a projected Ellipse"):
        Blob.from_ellipse(m_aeqd)
    gs = m_aeqd.to_geopandas()
    assert gs.crs == "EPSG:4326"
    assert gs.iat[0].is_valid
    assert gs.iat[0].symmetric_difference(b.polygon).area / b.polygon.area < 1e-2

    # Non-default crs paths: crs=None (native projected) and projected-to-projected
    gs_native = m_aeqd.to_geopandas(crs=None)
    assert gs_native.crs == m_aeqd.crs
    assert gs_native.area.iat[0] == pytest.approx(np.pi * m_aeqd.a * m_aeqd.b, rel=2e-2)
    poly_6933 = m_aeqd.to_polygon(crs="EPSG:6933")
    assert poly_6933.is_valid
    assert poly_6933.area == pytest.approx(gs_native.area.iat[0], rel=1e-2)


@pytest.mark.parametrize("lat", [0, 30, 45, 60])
def test_ellipse_physical_circle_across_latitudes(lat):
    # Construct a true physical circle of radius 200 km in local AEQD, then project to WGS 84
    aeqd = CRS.from_proj4(f"+proj=aeqd +lat_0={lat} +lon_0=10 +datum=WGS84 +units=m")
    circle_geo = gpd.GeoSeries([Point(0, 0).buffer(200_000)], crs=aeqd).to_crs("EPSG:4326").iat[0]

    ell = tams.fit_ellipse(circle_geo)
    assert ell.eccentricity < 1e-3
    assert ell.width == pytest.approx(400_000, rel=1e-3)
    assert ell.height == pytest.approx(400_000, rel=1e-3)

    # Round-trip polygon back to EPSG:4326
    poly_rt = ell.to_polygon()
    assert poly_rt.is_valid
    assert poly_rt.symmetric_difference(circle_geo).area / circle_geo.area < 1e-2

    # Planar fit exhibits latitude distortion ~ sin(lat)
    e_planar = tams.eccentricity(circle_geo, method="none")
    if lat == 0:
        assert e_planar < 0.15
    else:
        assert e_planar == pytest.approx(np.sin(np.deg2rad(lat)), abs=0.02)
    if lat >= 45:
        assert e_planar > 0.7


def test_ellipse_rotated_physical_at_midlat():
    # 400 km x 200 km ellipse rotated 30° at 45°N
    aeqd = CRS.from_proj4("+proj=aeqd +lat_0=45 +lon_0=10 +datum=WGS84 +units=m")
    ell_true = tams.Ellipse(
        center=(0.0, 0.0), width=400_000.0, height=200_000.0, angle=30.0, crs=aeqd
    )
    poly_geo = ell_true.to_polygon()

    ell_fit = tams.fit_ellipse(poly_geo)
    assert ell_fit.a == pytest.approx(200_000.0, rel=1e-3)
    assert ell_fit.b == pytest.approx(100_000.0, rel=1e-3)
    assert ell_fit.eccentricity == pytest.approx(np.sqrt(1 - 0.5**2), rel=1e-3)


def test_ellipse_antimeridian_roundtrip():
    aeqd = CRS.from_proj4("+proj=aeqd +lat_0=45 +lon_0=180 +datum=WGS84 +units=m")
    ell_true = tams.Ellipse(
        center=(0.0, 0.0), width=400_000.0, height=400_000.0, angle=0.0, crs=aeqd
    )
    poly_split = ell_true.to_polygon()
    assert poly_split.geom_type == "MultiPolygon"
    assert poly_split.is_valid
    minx, _, maxx, _ = poly_split.bounds
    assert minx >= -180.0 and maxx <= 180.0

    ell_fit = tams.fit_ellipse(poly_split)
    assert ell_fit.eccentricity < 1e-3
    assert ell_fit.width == pytest.approx(400_000.0, rel=1e-3)
    assert ell_fit.height == pytest.approx(400_000.0, rel=1e-3)

    rt = ell_fit.to_geopandas()
    assert rt.crs == "EPSG:4326"
    assert rt.iat[0].geom_type == "MultiPolygon"
    assert tams.util.area(rt).iat[0] == pytest.approx(
        tams.util.area(gpd.GeoSeries([poly_split], crs="EPSG:4326")).iat[0], rel=1e-2
    )

    # Geographic Ellipse with self.crs == target_crs still splits across ±180°
    ell_4326 = tams.fit_ellipse(poly_split, method="EPSG:4326")
    rt_4326 = ell_4326.to_polygon()
    assert rt_4326.geom_type == "MultiPolygon"
    minx4, _, maxx4, _ = rt_4326.bounds
    assert minx4 >= -180.0 and maxx4 <= 180.0


def test_ellipse_custom_and_invalid_method():
    # EPSG:6933 distorts shapes at the equator (1/cos^2(30°) = 4/3 -> e ~ 0.66)
    aeqd = CRS.from_proj4("+proj=aeqd +lat_0=0 +lon_0=0 +datum=WGS84 +units=m")
    circle = tams.Ellipse((0.0, 0.0), 400_000.0, 400_000.0, 0.0, crs=aeqd).to_polygon()
    ell_6933 = tams.fit_ellipse(circle, method="EPSG:6933")
    assert ell_6933.crs == CRS.from_user_input("EPSG:6933")
    assert ell_6933.eccentricity == pytest.approx(np.sqrt(1 - (3 / 4) ** 2), abs=0.01)

    for bad in (None, "not-a-crs", 123456789):
        with pytest.raises(ValueError, match="Invalid method"):
            tams.fit_ellipse(circle, method=bad)
        with pytest.raises(ValueError, match="Invalid method"):
            tams.eccentricity(circle, method=bad)


def test_classify_midlat_physical_circle_is_mcc():
    # Physical circle at 45°N (radius ~160 km -> area ~80k km2 >= 50k km2)
    # Planar eccentricity would be ~sin(45°) = 0.707 > 0.7 (CCC), but physical is ~0 (MCC).
    aeqd = CRS.from_proj4("+proj=aeqd +lat_0=45 +lon_0=10 +datum=WGS84 +units=m")
    poly = tams.Ellipse((0.0, 0.0), 320_000.0, 320_000.0, 0.0, crs=aeqd).to_polygon()
    area_km2 = tams.util.area(gpd.GeoSeries([poly], crs="EPSG:4326")).iat[0] / 1e6
    assert area_km2 >= 50_000

    times = pd.date_range("2020-01-01", periods=7, freq="1h")
    df = gpd.GeoDataFrame(
        {
            "geometry": [poly] * len(times),
            "time": times,
            "dtime": pd.Timedelta(hours=1),
            "area_km2": area_km2,
            "area_core_km2": 30_000.0,
            "mcs_id": 0,
        },
        crs="EPSG:4326",
    )
    out = tams.classify(df)
    assert (out["mcs_class"] == "MCC").all()


def test_data_in_contours_methods_same_result(msg_tb0):
    tb = msg_tb0
    cs235_ = tams.core._contours_to_polygons(tams.contour(tb, 235))
    cs219 = tams.core._contours_to_polygons(tams.contour(tb, 219))
    cs235 = tams.core._size_filter(cs235_, cs219)
    assert 0 < len(cs235) < len(cs235_)

    vn = "tb"
    varnames = [vn]
    x1 = tams.core._data_in_contours_sjoin(tb, cs235, varnames=varnames)
    x2 = tams.core._data_in_contours_regionmask(tb, cs235, varnames=varnames)
    assert len(x1) == len(x2)
    assert (x1[f"count_{vn}"] > 0).all()
    assert x1[f"count_{vn}"].equals(x2[f"count_{vn}"])
    # Note: With pandas v1, std's were all the same exactly, but not mean
    # With pandas v2, the opposite
    assert x1[f"mean_{vn}"].equals(x2[f"mean_{vn}"])
    dstd = x1[f"std_{vn}"] - x2[f"std_{vn}"]
    assert len(x1) - dstd.eq(0).sum() in {3, 5}
    assert dstd.abs().max() < 2e-6


def test_data_in_contours_non_xy(mpas):
    # The MPAS one has real lat/lon 1-D dim-coords, not x/y with 2-D lat/lon
    # so with `to_dataframe().reset_index(drop=True)` lat/lon were lost
    ds = mpas.isel(time=1)
    cs = tams.identify(ds.tb)[0]
    data = ds.pr
    cs_precip = tams.data_in_contours(data, cs, method="sjoin")
    assert cs_precip.mean_pr.sum() > 0
    assert (cs_precip.count_pr > 0).all()


def test_data_in_contours_raises_full_nan(mpas):
    data = mpas.isel(time=0).tb
    cs = tams.identify(mpas.isel(time=1).tb)[0]
    assert data.isnull().all()
    with pytest.raises(ValueError, match="all null"):
        tams.data_in_contours(data, cs)


def test_data_in_contours_pass_df(msg_tb0):
    tb = msg_tb0
    data_da = tb
    contours = tams.identify(tb)[0]

    data_ds = data_da.to_dataset()
    data_df = data_da.to_dataframe().reset_index(drop=True)  # drop (lat, lon) index
    data_gdf = gpd.GeoDataFrame(
        data_df,
        geometry=gpd.points_from_xy(data_df.lon, data_df.lat),
        crs="EPSG:4326",
    )

    in_contours_data_da = tams.data_in_contours(data_da, contours)
    in_contours_data_ds = tams.data_in_contours(data_ds, contours)
    in_contours_data_df = tams.data_in_contours(data_df, contours)
    in_contours_data_gdf = tams.data_in_contours(data_gdf, contours)

    results = [
        in_contours_data_da,
        in_contours_data_ds,
        in_contours_data_df,
        in_contours_data_gdf,
    ]
    for res in results:
        assert isinstance(res, pd.DataFrame), "just df with merge=False"
    for left, right in zip(results[:-1], results[1:]):
        assert left is not right
        pd.testing.assert_frame_equal(left, right)


@pytest.mark.parametrize("method", ["sjoin", "regionmask"])
def test_data_in_contours_pass_ds_multiple_vars(msg_tb0, method):
    tb = msg_tb0
    # TODO: rename to 'tb' in `tb_from_ir` (and update examples/tests)
    data = tb.rename("tb").to_dataset().assign(tb_p100=tb + 100)
    contours = tams.identify(tb)[0]

    df = tams.data_in_contours(data, contours, method=method, agg="mean")
    assert tuple(df.columns) == ("mean_tb", "mean_tb_p100")
    np.isclose(df["mean_tb_p100"].astype(float), df["mean_tb"].astype(float) + 100).all()
