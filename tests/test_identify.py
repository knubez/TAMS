"""
Test :func:`tams.identify` and related routines.
"""

import numpy as np
import pytest
import shapely
import xarray as xr

import tams


def test_contour_too_small_skipped():
    # With a few of the sample MPAS data time steps (e.g. `.isel(time=22)`)
    # the current contouring algo returns some with less than 3 points,
    # which can't make a LinearRing (it raises ValueError)

    contours = [np.array([[0, 0], [1, 1]])]
    gdf = tams.core._contour_segs_to_gdf(contours)
    assert len(contours) == 1
    assert len(gdf) == 0

    contours = [np.array([[0, 0], [1, 1], [0, 0.5]])]  # open
    gdf = tams.core._contour_segs_to_gdf(contours)
    assert len(contours) == 1
    assert len(gdf) == 0

    contours = [np.array([[0, 0], [1, 1], [0, 0.5], [0, 0]])]  # closed
    gdf = tams.core._contour_segs_to_gdf(contours)
    assert len(contours) == 1
    assert len(gdf) == 1


def test_contour(msg_tb0, caplog):
    tb = msg_tb0

    with caplog.at_level("DEBUG", logger="tams"):
        cs_closed = tams.contour(tb, 219)

    debug_msgs = [r.message for r in caplog.records if r.levelname == "DEBUG"]
    assert debug_msgs == ["skipped contours: open: 2"]

    assert set(cs_closed.geom_type) == {"LinearRing"}
    assert cs_closed.closed.all()  # our series
    assert cs_closed.is_closed.all()  # gpd property

    caplog.clear()
    with caplog.at_level("DEBUG", logger="tams"):
        cs = tams.contour(tb, 219, closed_only=False)

    debug_msgs = [r.message for r in caplog.records if r.levelname == "DEBUG"]
    assert not debug_msgs

    assert (~cs.closed).sum() == (~cs.is_closed).sum() == (len(cs) - len(cs_closed)) == 2

    for gdf in [cs_closed, cs]:
        assert gdf.columns.tolist() == ["contour", "closed", "encloses_higher"]
        assert gdf.active_geometry_name == "contour"
        assert gdf.crs == "EPSG:4326"
        assert set(gdf.geom_type) <= {"LinearRing", "LineString"}
        assert gdf.dtypes["contour"] == "geometry"
        assert gdf.dtypes["closed"] == bool
        assert gdf.dtypes["encloses_higher"] == "boolean"


def test_message_coord_obfuscation():
    s = "invalid closed (Ring Self-intersection[-77.6131744384766 37.6409950256348])"
    obfuscated = tams.core._remove_validity_explanation_location(s)
    obfuscated_again = tams.core._remove_validity_explanation_location(obfuscated)
    assert obfuscated == "invalid closed (Ring Self-intersection[...])" == obfuscated_again


@pytest.mark.parametrize(
    "contour, messages",
    [
        pytest.param(
            [[]],
            "skipped contours: too few points: 1",
            id="empty",
        ),
        pytest.param(
            [[0, 0]],
            "skipped contours: too few points: 1",
            id="1-pt",
        ),
        pytest.param(
            [[0, 0], [0, 0]],
            "skipped contours: invalid closed (An input LineString must be valid.): 1",
            id="2-pt closed",
        ),
        pytest.param(
            [[0, 0], [1, 1]],
            "skipped contours: open: 1",
            id="2-pt open",
        ),
        pytest.param(
            [[0, 0], [1, 1], [0, 0]],
            "skipped contours: invalid closed (Too few points in geometry component[0 0]): 1",
            id="3-pt closed",
        ),
        pytest.param(
            [[0, 0], [1, 0], [0.5, 1], [0.5, -1], [0, 0]],
            "skipped contours: invalid closed (Ring Self-intersection[0.5 0]): 1",
            id="self-intersecting",
        ),
    ],
)
def test_contour_skipped(contour, messages, caplog, monkeypatch):
    monkeypatch.setattr(tams.core, "_KEEP_INVALID_CONTOUR_EXPLANATION_LOCATION", True)

    contours = [np.asarray(contour)]
    if isinstance(messages, str):
        messages = [messages]

    with caplog.at_level("DEBUG", logger="tams"):
        cs = tams.core._contour_segs_to_gdf(contours)

    assert cs.empty

    debug_msgs = [r.message for r in caplog.records if r.levelname == "DEBUG"]
    assert debug_msgs == messages


@pytest.mark.parametrize(
    "contour, messages",
    [
        pytest.param(
            [[0, 0], [1, 1], [0, 0], [1, 1]],
            "skipped contours: non-simple open: 1",
            id="back-and-forth",
        ),
        pytest.param(
            [[0, 0], [1, 0], [0.5, 1], [0.5, -1]],
            "skipped contours: non-simple open: 1",
            id="self-intersecting (through)",
        ),
        pytest.param(
            [[0, 0], [1, 0], [0.5, 1], [0.5, 0]],
            "skipped contours: non-simple open: 1",
            id="self-intersecting (tangent)",
        ),
    ],
)
def test_contour_skipped_open(contour, messages, caplog):
    contours = [np.asarray(contour)]
    if isinstance(messages, str):
        messages = [messages]

    with caplog.at_level("DEBUG", logger="tams"):
        cs = tams.core._contour_segs_to_gdf(contours, closed_only=False)

    assert cs.empty

    debug_msgs = [r.message for r in caplog.records if r.levelname == "DEBUG"]
    assert debug_msgs == messages


def test_contour_repeated_point():
    closed_contour = [[0, 0], [1, 0], [1, 0], [0.5, 1], [0.5, 1], [0, 0]]
    open_contour = [[0, 0], [0, 0], [1, 1], [2, 2], [2, 2]]
    contours = [
        np.asarray(closed_contour),
        np.asarray(open_contour),
    ]
    assert [len({tuple(row) for row in c}) for c in contours] == [3] * len(contours)

    cs = tams.core._contour_segs_to_gdf(contours, closed_only=False)

    assert len(cs) == 2
    assert cs.iloc[0].closed
    assert not cs.iloc[1].closed

    for geom in cs.geometry:
        assert geom.is_valid
        assert geom.is_simple
        assert shapely.get_coordinates(geom).shape[0] == 4 if geom.is_closed else 3


def test_contour_tolerance_snap():
    eps = 1e-6
    contour = [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0 + eps]]
    contours = [np.asarray(contour)]

    cs = tams.core._contour_segs_to_gdf(contours)
    assert cs.empty

    cs = tams.core._contour_segs_to_gdf(contours, tolerance=eps * 2)
    assert len(cs) == 1


def test_contour_tolerance_dedupe():
    eps = 1e-6
    contour = [[0, 0], [1, 0], [1, 0 + eps], [1, 1], [0, 1], [0, 0]]
    contours = [np.asarray(contour)]

    cs = tams.core._contour_segs_to_gdf(contours)
    assert len(cs) == 1
    assert shapely.get_coordinates(cs.iloc[0].contour).shape[0] == len(contour)

    cs = tams.core._contour_segs_to_gdf(contours, tolerance=eps * 2)
    assert len(cs) == 1
    assert shapely.get_coordinates(cs.iloc[0].contour).shape[0] == len(contour) - 1


@pytest.mark.parametrize("rem", [0, 1], ids=["inner-ccw", "inner-cw"])
@pytest.mark.parametrize("rev", [True, False], ids=["rev", "fwd"])
@pytest.mark.parametrize("num", [4, 5])
def test_contours_to_shields_auto_edge(rem, rev, num):
    # Nested contours, auto detecting if polygon edges are `encloses_higher`
    # true or false

    # CCW square made of ones
    inner_ccw = rem == 0
    is_even = num % 2 == 0
    is_odd = not is_even
    ones_square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]])

    # Scale the square, reversing winding every other
    segs = [f * ones_square[:: -1 if f % 2 == rem else 1] for f in range(1, num + 1)]
    i_inner, i_outer = 0, -1
    if rev:
        segs = segs[::-1]
        i_outer, i_inner = i_inner, i_outer
    assert shapely.LinearRing(segs[i_inner]).is_ccw == inner_ccw

    cs = tams.core._contour_segs_to_gdf(segs)
    assert len(cs) == len(segs)
    assert cs.iloc[i_outer].encloses_higher == (not inner_ccw if is_even else inner_ccw)
    assert cs.encloses_higher.sum() == len(cs) // 2 + int(is_odd and inner_ccw)

    el = tams.core._contours_to_polygons(cs)
    assert el.to_crs("EPSG:32663").area.is_monotonic_increasing
    assert len(el) == len(cs) // 2 + int(is_odd)
    if is_even:
        assert el.geometry.interiors.str.len().eq(1).all()
    else:
        assert len(el.iloc[0].geometry.interiors) == 0
        assert el.iloc[1:].geometry.interiors.str.len().eq(1).all()


def test_contours_to_shields_manual_edge():
    # Two contours, one inside the other

    # CCW square made of ones
    ones_square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]])
    segs = [(2 * ones_square), ones_square[::-1]]

    assert shapely.LinearRing(segs[0]).is_ccw
    assert not shapely.LinearRing(segs[1]).is_ccw

    cs = tams.core._contour_segs_to_gdf(segs)
    assert len(cs) == len(segs)
    assert cs.iloc[0].encloses_higher  # edge
    assert not cs.iloc[1].encloses_higher

    # Outermost encloses higher, but we specified edges don't enclose higher
    # so the outermost is a hole with no parent (not returned),
    # and the innermost is a polygon with no holes
    el = tams.core._contours_to_polygons(cs, edge_encloses_higher=False)
    assert len(el) == 1
    assert el.geometry.interiors.str.len().eq(0).all()
    assert (shapely.get_coordinates(el.iloc[0].geometry) == segs[1][::-1]).all()

    # Outermost encloses higher, and we specified edges do enclose higher
    # so we get one polygon with one hole
    el = tams.core._contours_to_polygons(cs, edge_encloses_higher=True)
    assert len(el) == 1
    assert el.geometry.interiors.str.len().eq(1).all()
    assert (shapely.get_coordinates(el.iloc[0].geometry.exterior) == segs[0]).all()
    assert (shapely.get_coordinates(el.iloc[0].geometry.interiors[0]) == segs[1]).all()


def test_contours_to_shields_two_holes():
    # CCW square made of ones
    ones_square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]])
    h1 = ones_square[::-1] - np.r_[1.5, 0]
    h2 = ones_square[::-1] + np.r_[1.5, 0]
    segs = [(5 * ones_square), h1, h2]

    cs = tams.core._contour_segs_to_gdf(segs)
    assert len(cs) == len(segs)

    el = tams.core._contours_to_polygons(cs)
    assert len(el) == 1
    assert el.geometry.interiors.str.len().eq(2).all()


def test_identify_no_ces_warning(msg_tb0):
    tb = msg_tb0
    tb_p100 = tb + 100
    with pytest.warns(UserWarning, match="No CEs identified"):
        _ = tams.identify(tb_p100)

    ctt = xr.concat(
        [
            tb,
            tb_p100.assign_coords(time=tb_p100.time + np.timedelta64(1, "h")),
            tb_p100.assign_coords(time=tb_p100.time + np.timedelta64(2, "h")),
        ],
        dim="time",
    )
    with pytest.warns(UserWarning, match=r"No CEs identified for time steps: \[1, 2\]"):
        _ = tams.identify(ctt)


@pytest.mark.parametrize("convex_hull", [True, False])
def test_identify_antimeridian_idealized_blob(convex_hull):
    from tams.idealized import Blob, Field

    lat = np.arange(-10.0, 10.5, 0.5)
    lon = np.arange(-179.75, 180.0, 0.5)
    blob = Blob(center=(0, 0), width=6, height=4, angle=15, depth=30)
    da_ref = Field(blob, lat=lat, lon=lon).to_xarray()

    # Roll halfway in lon so the identical blob is centered on ±180°
    da_am = da_ref.roll(lon=lon.size // 2, roll_coords=False)

    ce_ref = tams.identify(da_ref, convex_hull=convex_hull)[0]
    assert len(ce_ref) == 1

    # Opt-in: default is_global=False misses the antimeridian-crossing blob
    with pytest.warns(UserWarning, match="No CEs identified"):
        ce_default = tams.identify(da_am, convex_hull=convex_hull)[0]
    assert ce_default.empty

    # With is_global=True: blob is identified, split into a valid MultiPolygon in [-180, 180]
    with pytest.warns(
        UserWarning, match="cross the antimeridian and were split into MultiPolygons"
    ):
        ce_am = tams.identify(da_am, is_global=True, convex_hull=convex_hull)[0]

    assert len(ce_am) == 1
    geom = ce_am.geometry.iloc[0]
    assert geom.geom_type == "MultiPolygon"
    assert geom.is_valid
    coords = shapely.get_coordinates(geom)
    assert (coords[:, 0] >= -180.0).all() and (coords[:, 0] <= 180.0).all()

    assert ce_am.area_km2.iloc[0] == pytest.approx(ce_ref.area_km2.iloc[0], rel=1e-6)
    assert ce_am.area_core_km2.iloc[0] == pytest.approx(ce_ref.area_core_km2.iloc[0], rel=1e-6)
    core_geom = ce_am.core.iloc[0]
    assert core_geom.geom_type == "MultiPolygon"
    assert core_geom.is_valid

    # Public reunite / split round-trip
    reunited = tams.util.reunite_antimeridian(geom)
    assert reunited.geom_type == "Polygon"
    assert reunited.is_valid
    resplit = tams.util.split_antimeridian(reunited)
    assert resplit.geom_type == "MultiPolygon"
    assert geom.symmetric_difference(resplit).area == pytest.approx(0.0, abs=1e-12)

    # Downstream ellipse fit & eccentricity
    # (Splitting/reuniting adds two boundary vertices at ±180°, slightly shifting the
    # unweighted least-squares vertex fit by ~1e-4.)
    ell_ref = tams.fit_ellipse(ce_ref.geometry.iloc[0])
    ell_am = tams.fit_ellipse(geom)
    assert ell_am.eccentricity == pytest.approx(ell_ref.eccentricity, rel=1e-3)
    assert ell_am.width == pytest.approx(ell_ref.width, rel=1e-3)
    assert ell_am.height == pytest.approx(ell_ref.height, rel=1e-3)
    assert abs(ell_am.center[0]) == pytest.approx(180.0, abs=1e-2)
    assert ell_am.center[1] == pytest.approx(0.0, abs=1e-2)
    assert tams.eccentricity(geom) == pytest.approx(
        tams.eccentricity(ce_ref.geometry.iloc[0]), rel=1e-3
    )

    # Downstream projection across ±180° (u_projection != 0)
    for u in (-10, 0, 10):
        proj = tams.project(ce_am, u=u)
        assert proj.is_valid.all()
        proj_area = proj.to_crs("EPSG:32663").area.iloc[0] / 1e6
        assert proj_area == pytest.approx(ce_am.area_km2.iloc[0], rel=1e-6)

    # Antimeridian-aware centroid (default EPSG:32663 and crs=None/"none")
    for crs in ("EPSG:32663", None, "none"):
        cen = tams.util.centroid(ce_am, crs=crs)
        assert cen.crs == ce_am.crs
        assert abs(cen.x.iloc[0]) == pytest.approx(180.0, abs=1e-2)
        assert cen.y.iloc[0] == pytest.approx(0.0, abs=1e-2)


@pytest.mark.parametrize(
    "lon",
    [
        pytest.param(np.arange(0.0, 360.0, 1.0), id="0-to-360"),
        pytest.param(np.linspace(-180.0, 180.0, 361), id="inclusive-180"),
    ],
)
def test_identify_is_global_lon_range_check(lon):
    lat = np.arange(-10.0, 11.0, 1.0)
    da = xr.DataArray(
        np.full((lat.size, lon.size), 270.0),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
    )
    with pytest.raises(ValueError, match=r"Longitudes must be in \[-180, 180\)"):
        tams.identify(da, is_global=True)


def test_split_antimeridian_touching_wrapped_parts_valid():
    # Wrapped piece from [178, 182] lands at [-180, -178], sharing an edge with [-178, -175].
    # Wrapping must merge touching parts so the returned geometry stays valid.
    geom = shapely.MultiPolygon(
        [
            shapely.box(178.0, -2.0, 182.0, 2.0),
            shapely.box(-178.0, -2.0, -175.0, 2.0),
        ]
    )
    res = tams.util.split_antimeridian(geom)
    assert res.is_valid
    assert res.area == pytest.approx(geom.area)


def test_identify_antimeridian_no_duplicates_and_grid_types():
    from tams.idealized import Blob, Field

    lat = np.arange(-10.0, 11.0, 1.0)
    lon = np.arange(-179.5, 180.0, 1.0)

    # Blob at (0°, 0°) rolled to ±180°, plus blobs at (0°, 0°) and (140°, 0°) (inside Pass 2 window)
    da_am_only = Field(
        Blob(center=(0, 0), width=6, height=6, depth=30), lat=lat, lon=lon
    ).to_xarray()
    da_am_only = da_am_only.roll(lon=lon.size // 2, roll_coords=False)
    da_others = Field(
        [
            Blob(center=(0, 0), width=6, height=6, depth=30),
            Blob(center=(140, 0), width=6, height=6, depth=30),
        ],
        lat=lat,
        lon=lon,
    ).to_xarray()
    da = xr.ufuncs.minimum(da_am_only, da_others)

    # 1. Structured 1-D: Pass 1 (2 blobs) + Pass 2 (1 antimeridian blob), zero duplicates
    with pytest.warns(UserWarning, match=r"1 CE\(s\) cross the antimeridian"):
        ce_1d = tams.identify(da, is_global=True)[0]
    assert len(ce_1d) == 3
    assert ce_1d.geom_type.value_counts().to_dict() == {"Polygon": 2, "MultiPolygon": 1}
    assert ce_1d.is_valid.all()

    # 2. Structured 2-D curvilinear (dims y/x with 2-D lon/lat coords)
    lon2d, lat2d = np.meshgrid(lon, lat)
    da_curv = xr.DataArray(
        da.values,
        dims=("y", "x"),
        coords={"lat": (("y", "x"), lat2d), "lon": (("y", "x"), lon2d)},
    )
    with pytest.warns(UserWarning, match=r"1 CE\(s\) cross the antimeridian"):
        ce_2d = tams.identify(da_curv, is_global=True)[0]
    assert len(ce_2d) == 3
    assert ce_2d.geom_type.value_counts().to_dict() == {"Polygon": 2, "MultiPolygon": 1}
    assert ce_2d.is_valid.all()

    # 3. Unstructured 1-D (flattened cell dim)
    da_ug = xr.DataArray(
        da.values.ravel(),
        dims=("cell",),
        coords={"lat": (("cell",), lat2d.ravel()), "lon": (("cell",), lon2d.ravel())},
    )
    with pytest.warns(UserWarning, match=r"1 CE\(s\) cross the antimeridian"):
        ce_ug = tams.identify(da_ug, is_global=True)[0]
    assert len(ce_ug) == 3
    assert ce_ug.geom_type.value_counts().to_dict() == {"Polygon": 2, "MultiPolygon": 1}
    assert ce_ug.is_valid.all()


def test_classify_antimeridian_mcc():
    import pandas as pd

    from tams.idealized import Blob, Field

    lat = np.arange(-10.0, 11.0, 1.0)
    lon = np.arange(-179.5, 180.0, 1.0)
    # Circular blob (eccentricity ~ 0 <= 0.7) sized for MCC (>= 50k km2 CE, >= 25k km2 core)
    da_am = (
        Field(Blob(center=(0, 0), width=6, height=6, depth=40), lat=lat, lon=lon)
        .to_xarray()
        .roll(lon=lon.size // 2, roll_coords=False)
    )
    with pytest.warns(UserWarning, match=r"1 CE\(s\) cross the antimeridian"):
        ce0 = tams.identify(da_am, is_global=True)[0]
    assert ce0.geometry.iloc[0].geom_type == "MultiPolygon"

    times = pd.date_range("2020-01-01", periods=7, freq="1h")
    tracked = tams.track([ce0.copy() for _ in times], times)
    classified = tams.classify(tracked)
    assert (classified["mcs_class"] == "MCC").all()
