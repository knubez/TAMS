"""
Test utility functions in :mod:`tams.util` and options in :mod:`tams.options`.
"""

import types

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from pyproj import CRS, Geod

import tams
from tams.idealized import Blob


def test_the_unique():
    assert tams.util.the_unique(pd.Series([42])) == 42
    assert tams.util.the_unique(pd.Series(["a", "a", "a"])) == "a"
    assert tams.util.the_unique(pd.Index([3, 3])) == 3
    assert tams.util.the_unique(pd.Series(["MCC", "MCC"], dtype="category")) == "MCC"
    assert np.isnan(tams.util.the_unique(pd.Series([np.nan, np.nan])))

    # dropna
    s_with_null = pd.Series([1.0, np.nan, 1.0])
    with pytest.raises(ValueError, match="expected 1 unique value, got 2"):
        tams.util.the_unique(s_with_null)
    assert tams.util.the_unique(s_with_null, dropna=True) == 1.0

    # empty / all-null with dropna
    with pytest.raises(ValueError, match=r"expected 1 unique value, got 0 \(empty\)"):
        tams.util.the_unique(pd.Series([], dtype=float))
    with pytest.raises(
        ValueError,
        match=r"expected 1 unique value, got 0 \(empty after dropping nulls\)",
    ):
        tams.util.the_unique(pd.Series([np.nan, np.nan]), dropna=True)

    # truncation for many unique values
    with pytest.raises(ValueError, match=r"expected 1 unique value, got 10: \[0, 1, 2\]\.\.\."):
        tams.util.the_unique(pd.Series(range(10)))

    # works in groupby.agg with dropna kwarg
    df = pd.DataFrame({"g": [0, 0, 1, 1], "v": [10.0, np.nan, 20.0, 20.0]})
    res = df.groupby("g")["v"].agg(tams.util.the_unique, dropna=True)
    assert res.tolist() == [10.0, 20.0]


def test_top_level_plot_tracked_deprecated(mocker):
    spy = mocker.patch("tams.util.plot_tracked", return_value="sentinel")
    with pytest.warns(
        FutureWarning,
        match=r"`tams\.plot_tracked` is deprecated.*Use `tams\.util\.plot_tracked` instead",
    ):
        out = tams.plot_tracked("dummy", label="none")
    assert out == "sentinel"
    spy.assert_called_once_with("dummy", label="none")


def test_geo_options():
    opts = tams.get_options()
    assert opts["area_method"] == "EPSG:6933"
    assert opts["distance_method"] == "geodesic"

    with tams.set_options(area_method="GEODESIC", distance_method=None):
        cur = tams.get_options()
        assert cur["area_method"] == "geodesic"
        assert cur["distance_method"] is None

    assert tams.get_options()["area_method"] == "EPSG:6933"
    assert tams.get_options()["distance_method"] == "geodesic"

    crs_obj = CRS.from_epsg(8857)
    with tams.set_options(area_method=crs_obj, distance_method="SPHERELY"):
        cur = tams.get_options()
        assert cur["area_method"] == crs_obj
        assert cur["distance_method"] == "spherely"

    # Integer EPSG codes accepted by pyproj.CRS.from_user_input
    with tams.set_options(area_method=6933, distance_method=32663):
        assert tams.get_options()["area_method"] == 6933
        assert tams.get_options()["distance_method"] == 32663

    # Invalid values must fail cleanly without partially mutating OPTIONS
    with pytest.raises(ValueError, match="cannot be None"):
        tams.set_options(area_method=None)
    with pytest.raises(ValueError, match="Invalid method"):
        tams.set_options(distance_method="EPSG:99999999")
    with pytest.raises(ValueError, match="Invalid method"):
        tams.set_options(area_method="EPSG:32663", distance_method="not-a-crs")
    assert tams.get_options()["area_method"] == "EPSG:6933"
    assert tams.get_options()["distance_method"] == "geodesic"


@pytest.mark.parametrize("lat", [0.0, 30.0, 45.0, 60.0])
def test_area_methods_across_latitudes(lat):
    gs = Blob(center=(10.0, lat), width=4.0).to_geopandas()
    geod = Geod(ellps="WGS84")
    expected = abs(geod.geometry_area_perimeter(gs.iloc[0])[0])

    for method in ("EPSG:6933", "EPSG:8857", "geodesic", CRS.from_epsg(6933), 6933):
        a = tams.util.area(gs, method=method).iloc[0]
        assert a == pytest.approx(expected, rel=1e-4)

    a_old = tams.util.area(gs, method="EPSG:32663").iloc[0]
    if lat == 45.0:
        assert a_old == pytest.approx(expected * 1.414, rel=1e-2)


def test_area_holes_multipolygon_and_edge_cases():
    outer = shapely.box(0.0, 0.0, 4.0, 4.0)
    hole = shapely.box(1.0, 1.0, 3.0, 3.0)
    with_hole = shapely.Polygon(outer.exterior, [hole.exterior])
    mp = shapely.MultiPolygon([shapely.box(0.0, 0.0, 2.0, 2.0), shapely.box(4.0, 0.0, 6.0, 2.0)])
    gc = shapely.GeometryCollection([shapely.Point(0, 0), shapely.box(0.0, 0.0, 2.0, 2.0)])

    gs = gpd.GeoSeries(
        [
            with_hole,
            mp,
            gc,
            None,
            shapely.Polygon(),
            shapely.Point(1.0, 1.0),
            shapely.LineString([(0.0, 0.0), (1.0, 1.0)]),
        ],
        index=["hole", "mp", "gc", "missing", "empty", "pt", "line"],
        crs="EPSG:4326",
    )

    a_6933 = tams.util.area(gs, method="EPSG:6933")
    a_geod = tams.util.area(gs, method="geodesic")

    assert list(a_6933.index) == list(gs.index)
    assert list(a_geod.index) == list(gs.index)
    # Coarse 4-vertex boxes differ slightly (~0.05%) between parallel (EPSG:6933) and geodesic edges
    assert a_geod.loc["hole"] == pytest.approx(a_6933.loc["hole"], rel=1e-3)
    assert a_geod.loc["mp"] == pytest.approx(a_6933.loc["mp"], rel=1e-3)
    assert a_geod.loc["gc"] == pytest.approx(a_6933.loc["gc"], rel=1e-3)
    # Hole cuts out ~1/4 of the 4x4 box
    full_box = tams.util.area(gpd.GeoSeries([outer], crs="EPSG:4326"), method="geodesic").iloc[0]
    assert a_geod.loc["hole"] == pytest.approx(0.75 * full_box, rel=1e-3)

    assert np.isnan(a_6933.loc["missing"]) and np.isnan(a_geod.loc["missing"])
    for key in ("empty", "pt", "line"):
        assert a_6933.loc[key] == 0.0
        assert a_geod.loc[key] == 0.0

    # Empty GeoSeries
    empty_gs = gpd.GeoSeries([], index=pd.Index([], name="i"), crs="EPSG:4326")
    for method in ("EPSG:6933", "geodesic"):
        res = tams.util.area(empty_gs, method=method)
        assert res.empty and res.dtype == np.float64 and res.index.name == "i"

    # Projected input CRS with method='geodesic' still returns geodesic area
    gs_proj = gpd.GeoSeries([outer], crs="EPSG:4326").to_crs("EPSG:3857")
    assert tams.util.area(gs_proj, method="geodesic").iloc[0] == pytest.approx(full_box, rel=1e-4)

    # Naive CRS raises ValueError for geodesic / spherely
    gs_naive = gpd.GeoSeries([outer])
    with pytest.raises(ValueError, match="must have a CRS set"):
        tams.util.area(gs_naive, method="geodesic")

    # Antimeridian-split MultiPolygon matches unsplit polygon for EPSG:6933 and geodesic
    ref_poly = Blob(center=(0.0, 20.0), width=4.0).polygon
    am_poly = tams.util.split_antimeridian(Blob(center=(180.0, 20.0), width=4.0).polygon)
    gs_ref = gpd.GeoSeries([ref_poly], crs="EPSG:4326")
    gs_am = gpd.GeoSeries([am_poly], crs="EPSG:4326")
    for method in ("EPSG:6933", "geodesic"):
        assert tams.util.area(gs_am, method=method).iloc[0] == pytest.approx(
            tams.util.area(gs_ref, method=method).iloc[0], rel=1e-5
        )


def test_area_geodesic_delegates_to_geopandas_option(monkeypatch):
    gs = Blob(center=(10.0, 20.0), width=4.0).to_geopandas()
    area_calls = 0

    class DummyOptions:
        geodesic_calculation = True

    dummy_opts = DummyOptions()
    monkeypatch.setattr(gpd, "options", dummy_opts)

    def fake_area(self):
        nonlocal area_calls
        area_calls += 1
        return pd.Series([12345.0], index=self.index, dtype="float64")

    monkeypatch.setattr(gpd.GeoSeries, "area", property(fake_area))

    # When geodesic_calculation is already True, delegates to GeoSeries.area without mutating it
    res = tams.util.area(gs, method="geodesic")
    assert area_calls == 1
    assert dummy_opts.geodesic_calculation is True
    assert res.iloc[0] == 12345.0

    # When geodesic_calculation is False, uses _geodesic_area_pyproj directly (never mutates flag)
    dummy_opts.geodesic_calculation = False
    res_fallback = tams.util.area(gs, method="geodesic")
    assert area_calls == 1
    assert dummy_opts.geodesic_calculation is False
    expected = abs(Geod(ellps="WGS84").geometry_area_perimeter(gs.iloc[0])[0])
    assert res_fallback.iloc[0] == pytest.approx(expected, rel=1e-12)


@pytest.mark.skipif(
    not hasattr(gpd.options, "geodesic_calculation"),
    reason="requires GeoPandas with `options.geodesic_calculation`",
)
def test_geodesic_area_matches_geopandas(monkeypatch):
    outer = shapely.box(0.0, 0.0, 4.0, 4.0)
    hole = shapely.box(1.0, 1.0, 3.0, 3.0)
    with_hole = shapely.Polygon(outer.exterior, [hole.exterior])
    am_blob = tams.util.split_antimeridian(Blob(center=(180.0, 30.0), width=4.0).polygon)
    gc = shapely.GeometryCollection([shapely.Point(0.0, 0.0), shapely.box(0.0, 0.0, 2.0, 2.0)])

    gs = gpd.GeoSeries(
        [
            Blob(center=(10.0, 30.0), width=4.0).polygon,
            with_hole,
            am_blob,
            gc,
            None,
            shapely.Polygon(),
            shapely.Point(1.0, 1.0),
            shapely.LineString([(0.0, 0.0), (1.0, 1.0)]),
        ],
        crs="EPSG:4326",
    )

    monkeypatch.setattr(gpd.options, "geodesic_calculation", True)
    a_gpd = tams.util.area(gs, method="geodesic")
    a_pyproj = pd.Series(tams.util._geodesic_area_pyproj(gs), index=gs.index, dtype="float64")
    pd.testing.assert_series_equal(a_pyproj, a_gpd, rtol=1e-12, atol=0.0)


def test_area_spherely(monkeypatch):
    gs = gpd.GeoSeries(
        [shapely.box(0, 0, 1, 1), None, shapely.Polygon()],
        index=["poly", "missing", "empty"],
        crs="EPSG:4326",
    )

    # Missing spherely raises RuntimeError
    monkeypatch.setitem(__import__("sys").modules, "spherely", None)
    with pytest.raises(RuntimeError, match="spherely"):
        tams.util.area(gs, method="spherely")

    # Mocked spherely receives only the valid non-empty geometry
    calls = []
    fake_spherely = types.SimpleNamespace(
        from_wkb=lambda wkb: (calls.append(len(wkb)), np.asarray(wkb, dtype=object))[1],
        area=lambda geogs: np.full(len(geogs), 42.0, dtype="float64"),
    )
    monkeypatch.setitem(__import__("sys").modules, "spherely", fake_spherely)

    res = tams.util.area(gs, method="spherely")
    assert calls == [1]
    assert res.loc["poly"] == 42.0
    assert np.isnan(res.loc["missing"])
    assert res.loc["empty"] == 0.0


def test_distance_methods():
    p1 = gpd.GeoSeries(
        [shapely.Point(0.0, 0.0), shapely.Point(178.0, 10.0), None, shapely.Point()],
        index=["eq", "am", "missing", "empty"],
        crs="EPSG:4326",
    )
    p2 = gpd.GeoSeries(
        [
            shapely.Point(10.0, 0.0),
            shapely.Point(-178.0, 10.0),
            shapely.Point(0, 0),
            shapely.Point(0, 0),
        ],
        index=["eq", "am", "missing", "empty"],
        crs="EPSG:4326",
    )
    geod = Geod(ellps="WGS84")
    _, _, d_eq = geod.inv(0.0, 0.0, 10.0, 0.0)
    _, _, d_am = geod.inv(178.0, 10.0, -178.0, 10.0)

    d = tams.util.distance(p1, p2)  # default: geodesic
    assert d.loc["eq"] == pytest.approx(d_eq, rel=1e-12)
    assert d.loc["am"] == pytest.approx(d_am, rel=1e-12)
    assert d.loc["am"] < 500_000.0  # crosses antimeridian (~438 km, not ~39,500 km)
    assert np.isnan(d.loc["missing"])
    assert np.isnan(d.loc["empty"])

    # Scalar Point as b (and empty / None scalar b across methods)
    d_scalar = tams.util.distance(p1.iloc[:2], shapely.Point(0.0, 0.0))
    assert d_scalar.loc["eq"] == pytest.approx(0.0, abs=1e-9)
    assert d_scalar.loc["am"] > 1e7
    for m in ("geodesic", "EPSG:6933"):
        assert tams.util.distance(p1.iloc[:2], shapely.Point(), method=m).isna().all()
        assert tams.util.distance(p1.iloc[:2], None, method=m).isna().all()

    # Projected input CRS (and mismatched CRS between a and b) with geodesic distance
    p1_proj = p1.iloc[:1].to_crs("EPSG:6933")
    p2_proj = p2.iloc[:1].to_crs("EPSG:3857")
    assert tams.util.distance(p1_proj, p2_proj, method="geodesic").iloc[0] == pytest.approx(
        d_eq, rel=1e-6
    )
    assert tams.util.distance(p1_proj, p2_proj.to_crs("EPSG:6933").iloc[0], method="geodesic").iloc[
        0
    ] == pytest.approx(d_eq, rel=1e-6)
    assert tams.util.distance(p1.iloc[:1], p2.iloc[:1], method=32663).iloc[0] == pytest.approx(
        p1.iloc[:1].to_crs("EPSG:32663").distance(p2.iloc[:1].to_crs("EPSG:32663")).iloc[0],
        rel=1e-12,
    )

    # distance_method=None inherits area_method
    with tams.set_options(area_method="EPSG:6933", distance_method=None):
        d_inherit = tams.util.distance(p1.iloc[:1], p2.iloc[:1])
        d_6933 = p1.iloc[:1].to_crs("EPSG:6933").distance(p2.iloc[:1].to_crs("EPSG:6933"))
        assert d_inherit.iloc[0] == pytest.approx(d_6933.iloc[0], rel=1e-12)

    # align=False with mismatched index works when lengths match, raises otherwise
    a_sub = p1.iloc[:2].set_axis([10, 20])
    b_sub = p2.iloc[:2].set_axis([100, 200])
    d_noalign = tams.util.distance(a_sub, b_sub, align=False)
    assert list(d_noalign.index) == [10, 20]
    assert d_noalign.iloc[0] == pytest.approx(d_eq, rel=1e-12)
    with pytest.raises(ValueError, match="Lengths must match"):
        tams.util.distance(a_sub, p2.iloc[:1], align=False)

    # Empty GeoSeries
    empty_gs = gpd.GeoSeries([], crs="EPSG:4326")
    assert tams.util.distance(empty_gs, empty_gs).empty

    # Non-Point geometries with geodesic raise NotImplementedError
    polys = gpd.GeoSeries([shapely.box(0, 0, 1, 1)], crs="EPSG:4326")
    with pytest.raises(NotImplementedError, match="Point geometries only"):
        tams.util.distance(polys, polys, method="geodesic")
    with pytest.raises(NotImplementedError, match="Point geometries only"):
        tams.util.distance(p1.iloc[:1], shapely.box(0, 0, 1, 1), method="geodesic")


def test_area_and_distance_method_none():
    import warnings

    box = gpd.GeoSeries(
        [shapely.box(0.0, 40.0, 3.0, 44.0), None, shapely.Polygon()],
        index=["box", "missing", "empty"],
        crs="EPSG:4326",
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        a = tams.util.area(box, method="none")
    assert not rec
    assert a.loc["box"] == pytest.approx(12.0, rel=1e-12)
    assert np.isnan(a.loc["missing"])
    assert a.loc["empty"] == 0.0

    # Also works on CRS-naive GeoSeries
    a_naive = tams.util.area(gpd.GeoSeries([shapely.box(0.0, 0.0, 2.0, 5.0)]), method="none")
    assert a_naive.iloc[0] == pytest.approx(10.0, rel=1e-12)

    p1 = gpd.GeoSeries([shapely.Point(0.0, 45.0), None], crs="EPSG:4326")
    p2 = gpd.GeoSeries([shapely.Point(3.0, 49.0), shapely.Point(0.0, 0.0)], crs="EPSG:4326")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        d = tams.util.distance(p1, p2, method="none")
        d_scalar = tams.util.distance(p1.iloc[:1], shapely.Point(3.0, 49.0), method="none")
        d_empty = tams.util.distance(p1.iloc[:1], shapely.Point(), method="none")
    assert not rec
    assert d.iloc[0] == pytest.approx(5.0, rel=1e-12)
    assert np.isnan(d.iloc[1])
    assert d_scalar.iloc[0] == pytest.approx(5.0, rel=1e-12)
    assert d_empty.isna().all()


def test_distance_spherely(monkeypatch):
    p1 = gpd.GeoSeries([shapely.Point(0, 0), None], crs="EPSG:4326")
    p2 = gpd.GeoSeries([shapely.Point(1, 0), shapely.Point(0, 0)], crs="EPSG:4326")

    monkeypatch.setitem(__import__("sys").modules, "spherely", None)
    with pytest.raises(RuntimeError, match="spherely"):
        tams.util.distance(p1, p2, method="spherely")

    fake_spherely = types.SimpleNamespace(
        from_wkb=lambda wkb: np.asarray(wkb, dtype=object) if isinstance(wkb, np.ndarray) else wkb,
        distance=lambda ga, gb: np.full(len(ga), 111_000.0, dtype="float64"),
    )
    monkeypatch.setitem(__import__("sys").modules, "spherely", fake_spherely)
    d = tams.util.distance(p1, p2, method="spherely")
    assert d.iloc[0] == 111_000.0
    assert np.isnan(d.iloc[1])

    d_scalar = tams.util.distance(p1, shapely.Point(1, 0), method="spherely")
    assert d_scalar.iloc[0] == 111_000.0
    assert np.isnan(d_scalar.iloc[1])


def test_centroid_options(monkeypatch, proj_has_ellipsoidal_eqc):
    gs = Blob(center=(10.0, 45.0), width=6.0).to_geopandas()

    # Default uses area_method (EPSG:6933), which shifts centroid slightly equatorward of 45°
    c_default = tams.util.centroid(gs)
    c_6933 = tams.util.centroid(gs, method="EPSG:6933")
    c_32663 = tams.util.centroid(gs, method="EPSG:32663")
    c_none = tams.util.centroid(gs, method="none")
    assert c_default.y.iloc[0] == pytest.approx(c_6933.y.iloc[0], rel=1e-12)
    assert c_default.y.iloc[0] < 45.0
    if proj_has_ellipsoidal_eqc:
        assert c_32663.y.iloc[0] == pytest.approx(45.0005924, abs=1e-6)
    else:
        assert c_32663.y.iloc[0] == pytest.approx(45.0, abs=1e-4)
    assert c_none.y.iloc[0] == pytest.approx(45.0, abs=1e-4)

    # Follows set_options(area_method=...)
    with tams.set_options(area_method="EPSG:32663"):
        c_opt = tams.util.centroid(gs)
        assert c_opt.y.iloc[0] == pytest.approx(c_32663.y.iloc[0], rel=1e-12)

    # area_method='geodesic' falls back to EPSG:6933
    with tams.set_options(area_method="geodesic"):
        c_geod = tams.util.centroid(gs)
        assert c_geod.y.iloc[0] == pytest.approx(c_6933.y.iloc[0], rel=1e-12)

    # area_method='spherely' delegates to spherely.centroid
    fake_spherely = types.SimpleNamespace(
        from_wkb=lambda wkb: np.asarray(wkb, dtype=object),
        centroid=lambda geogs: geogs,
        get_x=lambda geogs: np.full(len(geogs), 10.5),
        get_y=lambda geogs: np.full(len(geogs), 44.5),
    )
    monkeypatch.setitem(__import__("sys").modules, "spherely", fake_spherely)
    with tams.set_options(area_method="spherely"):
        c_sph = tams.util.centroid(gs)
        assert c_sph.crs == gs.crs
        assert c_sph.x.iloc[0] == 10.5
        assert c_sph.y.iloc[0] == 44.5

    # Antimeridian-split polygon with lon_0=180 CRS stays at ±180° (does not jump to 0°)
    # Includes British-spelled "Longitude of projection centre" (e.g. omerc +lonc=180)
    am = tams.util.split_antimeridian(Blob(center=(180.0, 30.0), width=4.0).polygon)
    gs_am = gpd.GeoSeries([am], crs="EPSG:4326")
    for crs_180 in (
        "+proj=cea +lat_ts=30 +lon_0=180 +datum=WGS84",
        "+proj=omerc +lat_0=0 +lonc=180 +alpha=45 +datum=WGS84",
    ):
        assert tams.util._crs_central_meridian(crs_180) == pytest.approx(180.0)
        c_lon180 = tams.util.centroid(gs_am, method=crs_180)
        assert abs(c_lon180.x.iloc[0]) == pytest.approx(180.0, abs=1e-2)
        assert c_lon180.y.iloc[0] == pytest.approx(30.0, abs=0.05)


def test_spherely_integration():
    pytest.importorskip("spherely")

    outer = shapely.box(0.0, 0.0, 4.0, 4.0)
    hole = shapely.box(1.0, 1.0, 3.0, 3.0)
    with_hole = shapely.Polygon(outer.exterior, [hole.exterior])
    ref_blob = Blob(center=(10.0, 30.0), width=4.0).polygon
    am_blob = tams.util.split_antimeridian(Blob(center=(180.0, 30.0), width=4.0).polygon)

    gs = gpd.GeoSeries(
        [ref_blob, am_blob, with_hole, None, shapely.Polygon()],
        index=["ref", "am", "hole", "missing", "empty"],
        crs="EPSG:4326",
    )
    a_sph = tams.util.area(gs, method="spherely")
    a_geod = tams.util.area(gs, method="geodesic")
    assert a_sph.loc["ref"] == pytest.approx(a_sph.loc["am"], rel=1e-6)
    assert a_sph.loc["ref"] == pytest.approx(a_geod.loc["ref"], rel=5e-3)
    assert a_sph.loc["hole"] == pytest.approx(a_geod.loc["hole"], rel=1e-2)
    assert np.isnan(a_sph.loc["missing"])
    assert a_sph.loc["empty"] == 0.0

    p1 = gpd.GeoSeries([shapely.Point(178.0, 10.0), None], crs="EPSG:4326")
    p2 = gpd.GeoSeries([shapely.Point(-178.0, 10.0), shapely.Point(0.0, 0.0)], crs="EPSG:4326")
    d_sph = tams.util.distance(p1, p2, method="spherely")
    d_geod = tams.util.distance(p1, p2, method="geodesic")
    assert d_sph.iloc[0] == pytest.approx(d_geod.iloc[0], rel=5e-3)
    assert np.isnan(d_sph.iloc[1])

    d_scalar = tams.util.distance(p1, shapely.Point(-178.0, 10.0), method="spherely")
    assert d_scalar.iloc[0] == pytest.approx(d_sph.iloc[0], rel=1e-12)
    assert np.isnan(d_scalar.iloc[1])

    cen = tams.util.centroid(gs, method="spherely")
    assert abs(cen.loc["am"].x) == pytest.approx(180.0, abs=1e-2)
    assert cen.loc["am"].y == pytest.approx(cen.loc["ref"].y, abs=1e-3)
    assert cen.loc["missing"] is None
    assert cen.loc["empty"].is_empty

    # Projected input CRS with spherely centroid transforms back to original CRS
    gs_proj = gpd.GeoSeries([ref_blob], crs="EPSG:4326").to_crs("EPSG:6933")
    cen_proj = tams.util.centroid(gs_proj, method="spherely")
    assert cen_proj.crs == gs_proj.crs
    assert cen_proj.to_crs("EPSG:4326").iloc[0].equals_exact(cen.loc["ref"], tolerance=1e-6)


def test_local_crs():
    crs_m = tams.util.local_crs((10, 45))
    assert isinstance(crs_m, CRS)
    assert crs_m.is_projected
    assert crs_m.coordinate_operation is not None
    assert "Azimuthal Equidistant" in crs_m.coordinate_operation.method_name

    crs_km = tams.util.local_crs((350, -20), proj="laea", units="km")
    assert crs_km.is_projected
    assert crs_km.coordinate_operation is not None
    assert "Lambert Azimuthal Equal Area" in crs_km.coordinate_operation.method_name
    params = {p.name: p.value for p in crs_km.coordinate_operation.params}
    assert params["Longitude of natural origin"] == pytest.approx(-10.0)
    assert params["Latitude of natural origin"] == pytest.approx(-20.0)
    assert crs_km.axis_info[0].unit_name == "kilometre"

    # 180 normalizes to -180
    crs_180 = tams.util.local_crs((180, 0))
    assert crs_180.coordinate_operation is not None
    params_180 = {p.name: p.value for p in crs_180.coordinate_operation.params}
    assert params_180["Longitude of natural origin"] == pytest.approx(-180.0)

    with pytest.raises(ValueError, match="latitude"):
        tams.util.local_crs((0, 95))
    with pytest.raises(ValueError, match="proj must be"):
        tams.util.local_crs((0, 0), proj="merc")
    with pytest.raises(ValueError, match="units must be"):
        tams.util.local_crs((0, 0), units="mi")


@pytest.mark.parametrize("lat", [0, 45, 60])
@pytest.mark.parametrize("proj", ["aeqd", "laea"])
def test_to_geographic_circle_roundtrip(lat, proj):
    r_km = 200.0
    local_cir = tams.shapes.make_circle((0, 0), r_km)
    geo_cir = tams.util.to_geographic(local_cir, origin=(10, lat), proj=proj, units="km")
    assert isinstance(geo_cir, shapely.Polygon)
    assert geo_cir.is_valid

    # True geodesic area matches pi * r^2
    gs = gpd.GeoSeries([geo_cir], crs="EPSG:4326")
    area_km2 = tams.util.area(gs, method="geodesic").iat[0] / 1e6
    assert area_km2 == pytest.approx(np.pi * r_km**2, rel=1e-2)

    # Ellipse fit recovers physical circularity
    ell = tams.fit_ellipse(geo_cir)
    assert ell.eccentricity < 5e-3
    assert ell.width == pytest.approx(2 * r_km * 1000, rel=5e-3)


def test_to_geographic_antimeridian_and_geometry_types():
    # Circle crossing ±180°
    cir_km = tams.shapes.make_circle((0, 0), 250.0)
    geo = tams.util.to_geographic(cir_km, origin=(180, 30), units="km")
    assert isinstance(geo, shapely.MultiPolygon)
    assert geo.is_valid
    minx, _, maxx, _ = geo.bounds
    assert minx >= -180.0 and maxx <= 180.0
    area_km2 = tams.util.area(gpd.GeoSeries([geo], crs="EPSG:4326"), method="geodesic").iat[0] / 1e6
    assert area_km2 == pytest.approx(np.pi * 250.0**2, rel=1e-2)

    # Annulus (polygon with interior hole) crossing ±180°
    donut_km = tams.shapes.make_circle((0, 0), 300.0).difference(
        tams.shapes.make_circle((0, 0), 100.0)
    )
    geo_donut = tams.util.to_geographic(donut_km, origin=(179.5, 25), units="km")
    assert isinstance(geo_donut, shapely.MultiPolygon)
    assert geo_donut.is_valid
    area_donut_km2 = (
        tams.util.area(gpd.GeoSeries([geo_donut], crs="EPSG:4326"), method="geodesic").iat[0] / 1e6
    )
    assert area_donut_km2 == pytest.approx(np.pi * (300.0**2 - 100.0**2), rel=1e-2)

    # LineString, MultiLineString, and LinearRing crossing ±180°
    line_km = tams.shapes.make_line((-200, 0), (200, 0))
    geo_line = tams.util.to_geographic(line_km, origin=(180, 20), units="km", max_segment_length=20)
    assert isinstance(geo_line, shapely.MultiLineString)
    assert geo_line.bounds[0] >= -180.0 and geo_line.bounds[2] <= 180.0

    mls_km = shapely.MultiLineString(
        [
            tams.shapes.make_line((-200, -50), (200, -50)),
            tams.shapes.make_line((-200, 50), (200, 50)),
        ]
    )
    geo_mls = tams.util.to_geographic(mls_km, origin=(180, 20), units="km", max_segment_length=20)
    assert isinstance(geo_mls, shapely.MultiLineString)
    assert len(geo_mls.geoms) == 4
    assert geo_mls.bounds[0] >= -180.0 and geo_mls.bounds[2] <= 180.0

    ring_180 = shapely.LinearRing(tams.shapes.make_circle((0, 0), 200).exterior.coords)
    geo_ring_180 = tams.util.to_geographic(ring_180, origin=(180, 20), units="km")
    assert isinstance(geo_ring_180, shapely.MultiLineString)
    assert geo_ring_180.bounds[0] >= -180.0 and geo_ring_180.bounds[2] <= 180.0

    # MultiPolygon projected across ±180°
    mp_km = shapely.MultiPolygon(
        [tams.shapes.make_circle((0, 0), 150), tams.shapes.make_circle((300, 0), 50)]
    )
    geo_mp = tams.util.to_geographic(mp_km, origin=(180, 25), units="km")
    assert isinstance(geo_mp, shapely.MultiPolygon)
    assert geo_mp.is_valid
    assert len(geo_mp.geoms) == 3
    assert geo_mp.bounds[0] >= -180.0 and geo_mp.bounds[2] <= 180.0

    # Point, MultiPoint, LinearRing (non-crossing), GeometryCollection
    crs = tams.util.local_crs((10, 45), units="km")
    pt_geo = tams.util.to_geographic(shapely.Point(0, 0), crs=crs)
    assert isinstance(pt_geo, shapely.Point)
    assert (pt_geo.x, pt_geo.y) == pytest.approx((10.0, 45.0), abs=1e-9)

    mp_geo = tams.util.to_geographic(shapely.MultiPoint([(0, 0), (100, 0)]), crs=crs)
    assert isinstance(mp_geo, shapely.MultiPoint)
    assert len(mp_geo.geoms) == 2

    ring_geo = tams.util.to_geographic(
        shapely.LinearRing(tams.shapes.make_circle((0, 0), 50).exterior.coords), crs=crs
    )
    assert isinstance(ring_geo, shapely.LinearRing)

    gc_geo = tams.util.to_geographic(
        shapely.GeometryCollection([shapely.Point(0, 0), tams.shapes.make_square((0, 0), 50)]),
        crs=crs,
    )
    assert isinstance(gc_geo, shapely.GeometryCollection)
    assert len(gc_geo.geoms) == 2


def test_to_geographic_densification_and_pole():
    # High-latitude square with vs without max_segment_length (0 and None both skip)
    sq = tams.shapes.make_square((0, 0), 1000.0)
    coarse = tams.util.to_geographic(sq, origin=(0, 70), units="km")
    coarse_zero = tams.util.to_geographic(sq, origin=(0, 70), units="km", max_segment_length=0)
    dense = tams.util.to_geographic(sq, origin=(0, 70), units="km", max_segment_length=50.0)
    assert isinstance(coarse, shapely.Polygon) and isinstance(dense, shapely.Polygon)
    assert coarse.equals_exact(coarse_zero, 1e-12)
    assert len(dense.exterior.coords) > len(coarse.exterior.coords)
    # Densified northern/southern edges curve noticeably in latitude compared to 4-vertex coarse
    assert dense.bounds[3] > coarse.bounds[3]

    # Pole-enclosing circle (raw lon/lat ring; not a valid Plate Carree polygon)
    polar = tams.util.to_geographic(
        tams.shapes.make_circle((0, 0), 200.0), origin=(0, 90), units="km"
    )
    assert isinstance(polar, shapely.Polygon)
    assert polar.bounds[1] > 87.0


def test_to_geographic_validation_and_identity():
    cir = tams.shapes.make_circle((0, 0), 1.0)
    with pytest.raises(ValueError, match="Specify exactly one"):
        tams.util.to_geographic(cir)
    with pytest.raises(ValueError, match="Specify exactly one"):
        tams.util.to_geographic(cir, origin=(0, 0), crs="EPSG:3857")
    with pytest.raises(ValueError, match="target_crs must be geographic"):
        tams.util.to_geographic(cir, origin=(0, 0), target_crs="EPSG:6933")
    for bad_len in (-1, float("nan")):
        with pytest.raises(ValueError, match="max_segment_length must be non-negative"):
            tams.util.to_geographic(cir, origin=(0, 0), max_segment_length=bad_len)

    # Same CRS (geographic) still splits polygons, lines, and collections across ±180°
    overflow = tams.shapes.make_circle((180, 0), 5.0)
    same = tams.util.to_geographic(overflow, crs="EPSG:4326")
    assert isinstance(same, shapely.MultiPolygon)
    assert same.bounds[0] >= -180.0 and same.bounds[2] <= 180.0

    same_line = tams.util.to_geographic(tams.shapes.make_line((175, 0), (185, 0)), crs="EPSG:4326")
    assert isinstance(same_line, shapely.MultiLineString)
    assert same_line.bounds[0] >= -180.0 and same_line.bounds[2] <= 180.0

    same_gc = tams.util.to_geographic(shapely.GeometryCollection([overflow]), crs="EPSG:4326")
    assert isinstance(same_gc, shapely.GeometryCollection)
    assert same_gc.bounds[0] >= -180.0 and same_gc.bounds[2] <= 180.0

    # Empty geometry
    empty = tams.util.to_geographic(shapely.Polygon(), origin=(0, 0))
    assert empty.is_empty
