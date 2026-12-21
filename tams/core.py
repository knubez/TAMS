"""
Core routines that make up the TAMS algorithm.

Functions for external use should be exported from the top-level;
users shouldn't need to import/use objects from this module directly.
"""

from __future__ import annotations

import functools
import re
import warnings
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd
import xarray as xr

from .options import OPTIONS
from .util import (
    area,
    centroid,
    distance,
    get_logger,
    get_worker_logger,
    reunite_antimeridian,
    sort_ew,
    split_antimeridian,
    the_unique,
)

if TYPE_CHECKING:
    import geopandas
    import numpy
    import pandas
    import pyproj
    import shapely
    import xarray
    from matplotlib.tri import Triangulation


logger = get_logger()

_RE_BRACKETED_COORDS = re.compile(r"\[[0-9eE+\-.,\s]+\]")

_KEEP_INVALID_CONTOUR_EXPLANATION_LOCATION = False

# Half-width (degrees) around ±180° used for the second contouring pass
# when `is_global=True` in `identify` (set to 180.0 for full shifted globe).
_ANTIMERIDIAN_WINDOW_HALF_WIDTH: float = 90.0


def _remove_validity_explanation_location(s: str) -> str:
    """Obfuscate bracketed coordinate locations in Shapely messages.

    Example: 'Ring Self-intersection[-77.6131744384766 37.6409950256348]'
    -> 'Ring Self-intersection[...]'
    """
    if _KEEP_INVALID_CONTOUR_EXPLANATION_LOCATION:
        return s
    return _RE_BRACKETED_COORDS.sub("[...]", s)


def _contour_segs_to_gdf(
    segs: list[numpy.ndarray],
    *,
    closed_only: bool = True,
    tolerance: float = 1e-12,
) -> geopandas.GeoDataFrame:
    """Convert contour segments from matplotlib to a GeoDataFrame.

    Parameters
    ----------
    segs
        List of 2-D arrays describing contours.
        The arrays are shape ``(n, 2)``; each row is a coordinate pair.
    closed_only
        Only return closed contours.
    tolerance
        Tolerance for snapping the start and end points of a contour together
        and for removing repeated points.

    Returns
    -------
    :
        GeoDataframe of analyzed contours.
        Closed contours as :class:`~shapely.LinearRing`,
        open contours as :class:`~shapely.LineString`.
    """
    from collections import Counter

    import geopandas as gpd
    from shapely import LinearRing, LineString, Polygon, remove_repeated_points
    from shapely.errors import TopologicalError
    from shapely.geometry.polygon import orient
    from shapely.validation import explain_validity

    logger = get_worker_logger()

    if not tolerance >= 0:
        raise ValueError("tolerance must be non-negative")

    n0 = len(segs)
    skipped: Counter[str] = Counter()
    logger.info(f"processing {n0} contours")
    data = []
    for c in segs:
        if c.shape[0] < 2:
            # 0 -> empty LinearRing or LineString
            # 1 -> LineString GEOS exception (needs 2)
            # 1-2 -> LinearRing ValueError (needs 4)
            # 3 -> LinearRing will add the first point to the end to make 4
            skipped["too few points"] += 1
            continue

        # Snap closed if close
        if np.isclose(c[0], c[-1], atol=tolerance, rtol=0).all():
            c[-1] = c[0]

        is_closed = (c[-1] == c[0]).all()
        ls = remove_repeated_points(LineString(c), tolerance=tolerance)

        # "closed line loops are oriented anticlockwise
        # if they enclose a region that is higher then the contour level,
        # or clockwise if they enclose a region that is lower than the contour level"
        if is_closed:
            try:
                r = LinearRing(ls)
            except (ValueError, TopologicalError) as e:
                expl = _remove_validity_explanation_location(str(e))
                skipped[f"invalid closed ({expl})"] += 1
                continue
            if not r.is_valid:
                expl = _remove_validity_explanation_location(explain_validity(r))
                skipped[f"invalid closed ({expl})"] += 1
                continue
            encloses_higher = r.is_ccw
            r_ccw = orient(Polygon(r)).exterior  # ensure consistent
            assert r_ccw.is_valid
            data.append(
                {
                    "contour": r_ccw,
                    "closed": is_closed,
                    "encloses_higher": encloses_higher,
                }
            )
        elif closed_only:
            skipped["open"] += 1
            continue
        else:
            encloses_higher = None
            if not ls.is_valid:
                expl = _remove_validity_explanation_location(explain_validity(ls))
                skipped[f"invalid open ({expl})"] += 1
                continue
            if not ls.is_simple:
                # e.g. self-intersecting
                skipped["non-simple open"] += 1
                continue
            data.append(
                {
                    "contour": ls,
                    "closed": is_closed,
                    "encloses_higher": encloses_higher,
                }
            )

    assert skipped.total() == n0 - len(data)
    if skipped:
        logger.debug(
            "skipped contours: " + ", ".join(f"{k}: {v}" for k, v in sorted(skipped.items()))
        )
    logger.info(f"returning {len(data)}/{n0} contours")
    if not data:
        data = {  # type: ignore[assignment]
            "contour": [],
            "closed": [],
            "encloses_higher": [],
        }

    return gpd.GeoDataFrame(
        data,
        geometry="contour",
        crs="EPSG:4326",
    ).astype(
        {
            "closed": bool,
            "encloses_higher": "boolean",  # nullable
        },
    )


def contour(
    x: xarray.DataArray,
    value: float,
    *,
    unstructured: bool | None = None,
    triangulation: Triangulation | None = None,
    closed_only: bool = True,
    tolerance: float = 1e-12,
) -> geopandas.GeoDataFrame:
    """Contour `x` at `value`, producing a dataframe of contour lines.

    Parameters
    ----------
    x
        Data to be contoured.
        Needs to have ``'lat'`` and ``'lon'`` coordinates.
        The array should be 2-D if structured, 1-D if unstructured.
    value
        Find contours where `x` has this value.
    unstructured
        Whether the grid of `x` is unstructured (e.g. MPAS native output).
        Default: assume unstructured if `x` is 1-D.
    triangulation : Triangulation, optional
        A pre-computed :class:`~matplotlib.tri.Triangulation` for `x`
        with unstructured grid.
    closed_only
        Only return closed contours.
    tolerance
        Tolerance for snapping the start and end points of a contour together
        and for removing repeated points.

    Returns
    -------
    :
        GeoDataframe of analyzed contours.
        Closed contours as :class:`~shapely.LinearRing`,
        open contours as :class:`~shapely.LineString`.

        Columns:

        - ``contour`` -- geometry, the contours
        - ``closed`` -- bool, whether the contour is closed
        - ``encloses_higher`` -- nullable bool, if closed, whether the contour
          encloses a region with values higher than `value`.
          If not closed, this is null.

    Raises
    ------
    ValueError
        If all values in `x` are null.
        Or if `x` has an unexpected number of dimensions.
    """
    import matplotlib.pyplot as plt

    logger = get_worker_logger()

    if x.isnull().all():
        raise ValueError("input array `x` is all null (e.g. NaN)")

    if unstructured is None:
        unstructured = x.ndim == 1

    name = x.name or "?"
    s_dims = ", ".join(f"{d}: {n}" for d, n in x.sizes.items())
    s_tri = "..." if triangulation is not None else "None"
    logger.info(
        f"contouring {name} ({s_dims}) at {value}, "
        f"unstructured={unstructured}, triangulation={s_tri}, "
        f"closed_only={closed_only}, tolerance={tolerance}"
    )

    if unstructured:
        if not x.ndim == 1:
            raise ValueError(
                "this is for a single time step. For unstructured grid there should be one dim."
            )
        tri = triangulation
        if tri is None:
            from matplotlib.tri import Triangulation

            tri = Triangulation(x=x.lon, y=x.lat)
        with plt.ioff():  # requires mpl 3.4
            fig = plt.figure()
            cs = plt.tricontour(tri, x, levels=[value])
    else:
        if not x.ndim == 2:
            raise ValueError("this is for a single image")
        with plt.ioff():  # requires mpl 3.4
            fig = plt.figure()
            cs = x.plot.contour(x="lon", y="lat", levels=[value])

    plt.close(fig)
    assert len(cs.allsegs) == 1, "only one level"

    return _contour_segs_to_gdf(cs.allsegs[0], closed_only=closed_only, tolerance=tolerance)


def _contours_to_polygons(
    cs: geopandas.GeoDataFrame,
    *,
    edge_encloses_higher: bool | None = None,
    area_method: Any = None,
) -> geopandas.GeoDataFrame:
    """Take the closed contours in `cs` (from :func:`contour`),
    which are :class:`~shapely.LineString`,
    and convert to :class:`~shapely.Polygon`, accounting for holes."""
    from collections import defaultdict

    import geopandas as gpd
    from shapely import Polygon
    from shapely.geometry.polygon import orient

    logger = get_worker_logger()

    if cs.empty:
        return gpd.GeoDataFrame(
            geometry=[],
            crs="EPSG:4326",
        )

    n0 = len(cs)

    # Preprocess by selecting closed contours, converting to polygons,
    # computing area, and sorting (smallest -> largest)
    cs = (
        cs.query("closed")
        .assign(contour=cs.geometry.apply(lambda r: Polygon(r)))
        .assign(area_km2=lambda df: area(df.geometry, method=area_method) / 1e6)
        .sort_values("area_km2")
        .reset_index(drop=True)
    )
    if edge_encloses_higher is None:
        largest = cs.iloc[-1]
        edge_encloses_higher = largest.encloses_higher

    contains = cs.sjoin(cs, predicate="contains", how="left")

    # Work from smallest outwards
    # A contour is a hole if it is within another contour and its `encloses_higher`
    # is opposite that of `edge_encloses_higher`.
    # Take the smallest container to be the parent.
    # A hole can only belong to one parent,
    # though a parent can have multiple holes.
    hole_inds = defaultdict(list)
    all_holes = set()
    for _, g in contains.rename_axis("index_left").reset_index().groupby("index_left"):
        for _, row in g.iterrows():
            if (
                row.encloses_higher_right != edge_encloses_higher
                and row.encloses_higher_left == edge_encloses_higher
                and row.index_right not in all_holes
            ):
                hole_inds[row.index_left].append(row.index_right)
                all_holes.add(row.index_right)

    # Construct new polygons from the existing
    new_polys = []
    for i in cs.index:
        if i in hole_inds:
            p = Polygon(
                cs.loc[i].contour.exterior,
                [orient(cs.loc[j].contour, -1).exterior for j in hole_inds[i]],
            )
            new_polys.append(p)
        elif i in all_holes:
            continue
        else:
            # Technically, an outermost edge could still be a hole
            if cs.loc[i].encloses_higher != edge_encloses_higher:
                continue
            new_polys.append(cs.loc[i].contour)

    logger.info(f"{n0} contours -> {len(new_polys)} polygons")

    return gpd.GeoDataFrame(
        geometry=new_polys,
        crs="EPSG:4326",
    )


def _size_filter(
    ce: geopandas.GeoDataFrame,
    core: geopandas.GeoDataFrame,
    *,
    threshold: float = 4000,
    area_method: Any = None,
) -> geopandas.GeoDataFrame:
    """Compute areas, associate core areas with cloud elements,
    filter based on size threshold,
    returning the CE frame only.

    `threshold` is for the total cold-core contour area within a given CE contour
    (units: km2).
    """
    import geopandas as gpd

    logger = get_worker_logger()

    n0 = len(ce)

    # Drop small CEs (a CE with area < 4000 km2 can't have cold-core area of 4000)
    ce["area_km2"] = area(ce, method=area_method) / 1e6
    big_enough = ce.area_km2 >= threshold
    if not big_enough.empty:
        logger.info(
            f"{big_enough.value_counts().get(True, 0) / big_enough.size * 100:.1f}% "
            f"of CEs are big enough ({threshold} km2)"
        )
    ce = ce[big_enough].reset_index(drop=True)

    # Drop very small cold cores (insignificant)
    # Note: This wasn't done in original TAMS, but here we are sometimes seeing
    # tiny core contours inside larger ones.
    individual_core_threshold = min(threshold, 10)  # km2
    core["area_km2"] = area(core, method=area_method) / 1e6
    big_enough = core.area_km2 >= individual_core_threshold
    if not big_enough.empty:
        logger.info(
            f"{big_enough.value_counts().get(True, 0) / big_enough.size * 100:.1f}% "
            f"of cores are big enough ({individual_core_threshold} km2)"
        )
    core = core[big_enough].reset_index(drop=True)

    # Identify the cold cores that are inside CEs and store them inside the CE frame
    # Note that some CEs might not have any cores inside (-> None),
    # and while some have one (Polygon), some may have more than one (-> MultiPolygon)
    ce_core_as_index = ce.index.map(
        core.sjoin(
            ce,
            predicate="within",
            how="inner",
            lsuffix="core",
            rsuffix="ce",
        )
        .groupby("index_ce")
        .geometry.apply(lambda gs: gs.union_all(method="unary"))
    )
    ce["core"] = gpd.GeoSeries(
        # When empty, dtype is int64
        ce_core_as_index.astype("geometry"),
        crs="EPSG:4326",
    )

    # Drop CEs whose total cold-core area doesn't meet the threshold
    ce["area_core_km2"] = (area(ce.core, method=area_method) / 1e6).fillna(0)
    big_enough = ce.area_core_km2 >= threshold
    if not big_enough.empty:
        logger.info(
            f"{big_enough.value_counts().get(True, 0) / big_enough.size * 100:.1f}% "
            f"of big-enough CEs have enough cold-core area ({threshold} km2)"
        )
    ce = ce[big_enough].reset_index(drop=True)

    logger.info(f"{len(ce)}/{n0} CEs retained after size filtering")

    return ce


def _check_lon_range(x: xarray.DataArray) -> tuple[float, float]:
    """Validate that finite longitudes in `x` lie in [-180, 180) and return (min, max)."""
    lon = np.asarray(x["lon"], dtype=float)
    if np.isnan(lon).all():
        raise ValueError("longitude coordinate is all null")
    lon_min = float(np.nanmin(lon))
    lon_max = float(np.nanmax(lon))
    if not (lon_min >= -180.0 and lon_max < 180.0):
        raise ValueError(
            f"Longitudes must be in [-180, 180) when `is_global=True` "
            f"(got [{lon_min:g}, {lon_max:g}]). "
            "Convert longitudes to [-180, 180) first, e.g. `((lon + 180) % 360) - 180` "
            "(and reorder/roll along the longitude dimension for structured grids)."
        )
    return lon_min, lon_max


def _shift_lon_to_antimeridian(
    x: xarray.DataArray,
    *,
    unstructured: bool,
    half_width: float | None = None,
) -> xarray.DataArray:
    """Shift longitudes from ``[-180, 180)`` to antimeridian-centered coords (``±180° -> 0°``),
    optionally subsetting to ``[-half_width, +half_width]`` around the antimeridian.
    """
    if half_width is None:
        half_width = _ANTIMERIDIAN_WINDOW_HALF_WIDTH
    if not (0.0 < half_width <= 180.0):
        raise ValueError(f"`half_width` must be in (0, 180], got {half_width!r}")

    lon_da = x["lon"]
    lon = np.asarray(lon_da, dtype=float)
    lon_shifted = np.where(lon < 0.0, lon + 180.0, lon - 180.0)

    if unstructured:
        if lon_da.ndim != 1:
            raise ValueError(f"Expected 1-D `lon` for unstructured data, got dims {lon_da.dims}")
        cell_dim = lon_da.dims[0]
        if half_width < 180.0:
            mask = np.abs(lon_shifted) <= half_width
            if not np.any(mask):
                raise ValueError(
                    "No grid points found within the antimeridian window "
                    f"(±{half_width:g}° of ±180°); is the data actually global?"
                )
            return x.isel({cell_dim: mask}).assign_coords(lon=(cell_dim, lon_shifted[mask]))
        return x.assign_coords(lon=(cell_dim, lon_shifted))

    if lon_da.ndim == 1:
        lon_dim = lon_da.dims[0]
        if half_width < 180.0:
            keep = np.flatnonzero(np.abs(lon_shifted) <= half_width)
        else:
            keep = np.arange(lon.size)
        if keep.size < 2:
            raise ValueError(
                "Too few longitude points found within the antimeridian window "
                f"(±{half_width:g}° of ±180°); is the data actually global?"
            )
        order = keep[np.argsort(lon_shifted[keep])]
        return x.isel({lon_dim: order}).assign_coords(lon=(lon_dim, lon_shifted[order]))

    if lon_da.ndim == 2:
        # Curvilinear 2-D lon: identify zonal axis via larger median span
        span_ax0 = float(np.nanmedian(np.nanmax(lon, axis=0) - np.nanmin(lon, axis=0)))
        span_ax1 = float(np.nanmedian(np.nanmax(lon, axis=1) - np.nanmin(lon, axis=1)))
        lon_axis = 1 if span_ax1 >= span_ax0 else 0
        lat_axis = 1 - lon_axis
        lon_dim = lon_da.dims[lon_axis]

        # Use equatorial-most profile to avoid high-latitude distortion when rolling
        lat = np.asarray(x["lat"], dtype=float)
        if lat.ndim == 2:
            eq_idx = int(np.nanargmin(np.abs(np.nanmean(lat, axis=lon_axis))))
        else:
            eq_idx = lon.shape[lat_axis] // 2
        lon_eq = lon[eq_idx, :] if lon_axis == 1 else lon[:, eq_idx]
        lon_shifted_eq = lon_shifted[eq_idx, :] if lon_axis == 1 else lon_shifted[:, eq_idx]

        # Ensure original lon is ascending along lon_axis before rolling
        x_work = x
        lon_s_work = lon_shifted
        if lon_eq.size >= 2 and np.nanmedian(np.diff(lon_eq)) < 0:
            x_work = x_work.isel({lon_dim: slice(None, None, -1)})
            lon_s_work = np.flip(lon_s_work, axis=lon_axis)
            lon_shifted_eq = lon_shifted_eq[::-1]

        shift = -int(np.nanargmin(lon_shifted_eq))
        x_rolled = x_work.roll({lon_dim: shift}, roll_coords=True)
        lon_s_rolled = np.roll(lon_s_work, shift, axis=lon_axis)
        eq_rolled = np.roll(lon_shifted_eq, shift)

        if half_width < 180.0:
            keep = np.flatnonzero(np.abs(eq_rolled) <= half_width)
            if keep.size < 2:
                raise ValueError(
                    "Too few longitude points found within the antimeridian window "
                    f"(±{half_width:g}° of ±180°); is the data actually global?"
                )
            x_rolled = x_rolled.isel({lon_dim: keep})
            lon_s_rolled = np.take(lon_s_rolled, keep, axis=lon_axis)

        return x_rolled.assign_coords(lon=(lon_da.dims, lon_s_rolled))

    raise ValueError(f"Expected 1-D or 2-D `lon`, got {lon_da.ndim}-D")


def _largest_contour_edge_sign(
    *css: geopandas.GeoDataFrame,
    area_method: Any = None,
) -> bool | None:
    """Return ``encloses_higher`` of the largest closed contour across one or more contour frames."""
    import geopandas as gpd
    from shapely import Polygon

    best_area = -1.0
    best_sign: bool | None = None
    for cs in css:
        if cs.empty:
            continue
        closed = cs.query("closed")
        if closed.empty:
            continue
        polys = gpd.GeoSeries([Polygon(r) for r in closed.geometry], crs=closed.crs)
        areas = area(polys, method=area_method).to_numpy()
        imax = int(np.argmax(areas))
        if areas[imax] > best_area:
            best_area = float(areas[imax])
            best_sign = bool(closed.iloc[imax].encloses_higher)
    return best_sign


def _identify_polygons(
    ctt: xr.DataArray,
    threshold: float,
    *,
    convex_hull: bool,
    unstructured: bool | None,
    triangulation: Triangulation | None,
    is_global: bool,
    ctt_shifted: xr.DataArray | None = None,
    triangulation_shifted: Triangulation | None = None,
    lon_bounds: tuple[float, float] | None = None,
    area_method: Any = None,
) -> geopandas.GeoDataFrame:
    """Contour `ctt` at `threshold` and convert to polygons, optionally handling the antimeridian."""
    import geopandas as gpd
    from shapely import LineString, affinity, box

    cs1 = contour(
        ctt,
        threshold,
        unstructured=unstructured,
        triangulation=triangulation,
        closed_only=True,
    )

    if not is_global:
        polys = _contours_to_polygons(cs1, area_method=area_method)
        # Note: Shapely convex_hull is planar in (lon, lat) degrees; a spherical/projected
        # hull could differ slightly for very large or high-latitude CEs.
        if convex_hull and not polys.empty:
            polys["geometry"] = polys.geometry.convex_hull
        return polys.pipe(sort_ew).reset_index(drop=True)

    assert ctt_shifted is not None and lon_bounds is not None
    lon_min, lon_max = lon_bounds

    cs2 = contour(
        ctt_shifted,
        threshold,
        unstructured=unstructured,
        triangulation=triangulation_shifted,
        closed_only=True,
    )

    # Infer edge sign jointly across Pass 1 and Pass 2 so neither pass flips on orphaned holes
    edge_sign = _largest_contour_edge_sign(cs1, cs2, area_method=area_method)
    p1 = _contours_to_polygons(cs1, edge_encloses_higher=edge_sign, area_method=area_method)
    p2 = _contours_to_polygons(cs2, edge_encloses_higher=edge_sign, area_method=area_method)

    if not p2.empty:
        if not unstructured and ctt["lon"].ndim == 1:
            # Strict [-180, 180) guarantees x_west < 0 <= x_east
            seam = box(lon_max - 180.0, -91.0, lon_min + 180.0, 91.0)
            keep_mask = [g.relate_pattern(seam, "T********") for g in p2.geometry]
            p2 = p2.loc[keep_mask].reset_index(drop=True)
        else:
            # Unstructured / 2-D curvilinear: Pass 1 boundary near ±180° is jagged
            meridian = LineString([(0.0, -91.0), (0.0, 91.0)])
            band = max(abs(lon_max - 180.0), abs(lon_min + 180.0), 2.0)
            band_box = box(-band, -91.0, band, 91.0)
            keep_inds: list[int] = []
            for i, g in enumerate(p2.geometry):
                if g.relate_pattern(meridian, "T********"):
                    keep_inds.append(i)
                elif g.intersects(band_box):
                    if p1.empty:
                        keep_inds.append(i)
                    else:
                        g_orig = split_antimeridian(affinity.translate(g, xoff=180.0))
                        cand = p1.sindex.query(g_orig, predicate="intersects")
                        if not any(p1.geometry.iloc[j].intersection(g_orig).area > 0 for j in cand):
                            keep_inds.append(i)
            p2 = p2.iloc[keep_inds].reset_index(drop=True)

    # Apply planar (lon, lat) convex hull while Pass 2 polygons are still continuous around x = 0°
    # (see note above regarding spherical/projected hulls).
    if convex_hull:
        if not p1.empty:
            p1["geometry"] = p1.geometry.convex_hull
        if not p2.empty:
            p2["geometry"] = p2.geometry.convex_hull

    if not p2.empty:
        p2["geometry"] = gpd.GeoSeries(
            [split_antimeridian(affinity.translate(g, xoff=180.0)) for g in p2.geometry],
            crs="EPSG:4326",
        )

    if p1.empty:
        polys = p2
    elif p2.empty:
        polys = p1
    else:
        polys = gpd.GeoDataFrame(
            pd.concat([p1, p2], ignore_index=True),
            geometry="geometry",
            crs="EPSG:4326",
        )

    return polys.pipe(sort_ew).reset_index(drop=True)


def _identify_one(
    ctt: xr.DataArray,
    *,
    ctt_threshold: float = 235,
    ctt_core_threshold: float = 219,
    size_filter: bool = True,
    size_threshold: float = 4000,
    convex_hull: bool = True,
    unstructured: bool | None = None,
    triangulation: Triangulation | None = None,
    is_global: bool = False,
    triangulation_shifted: Triangulation | None = None,
    lon_bounds: tuple[float, float] | None = None,
    antimeridian_half_width: float | None = None,
    area_method: Any = None,
) -> geopandas.GeoDataFrame:
    """Identify clouds in 2-D cloud-top temperature data `ctt` (e.g. at a specific time)."""

    logger = get_worker_logger()

    name = ctt.name or "?"
    time = ctt.coords.get("time", None)
    if time is None:
        s_time = "?"
    else:
        s_time = str(time.values[()])
    logger.info(f"identifying CEs in {name} at time {s_time}")

    if unstructured is None:
        unstructured = ctt.ndim == 1

    ctt_shifted: xr.DataArray | None = None
    if is_global:
        if lon_bounds is None:
            lon_bounds = _check_lon_range(ctt)
        ctt_shifted = _shift_lon_to_antimeridian(
            ctt,
            unstructured=unstructured,
            half_width=antimeridian_half_width,
        )

    poly_kws = dict(
        convex_hull=convex_hull,
        unstructured=unstructured,
        triangulation=triangulation,
        is_global=is_global,
        ctt_shifted=ctt_shifted,
        triangulation_shifted=triangulation_shifted,
        lon_bounds=lon_bounds,
        area_method=area_method,
    )
    ce = _identify_polygons(ctt, ctt_threshold, **poly_kws)
    core = _identify_polygons(ctt, ctt_core_threshold, **poly_kws)

    if not size_filter:
        warnings.warn(
            "Disabling size filtering via the `size_filter` argument is deprecated. "
            "Instead set `size_threshold=0` to achieve the same effect.",
            FutureWarning,
            stacklevel=3,
        )
        size_threshold = 0

    ce = _size_filter(ce, core, threshold=size_threshold, area_method=area_method)

    return ce


def identify(
    ctt: xarray.DataArray,
    *,
    ctt_threshold: float = 235,
    ctt_core_threshold: float = 219,
    size_filter: bool = True,
    size_threshold: float = 4000,
    convex_hull: bool = True,
    is_global: bool = False,
    parallel: bool = False,
) -> list[geopandas.GeoDataFrame]:
    """Identify clouds in 2-D (lat/lon) or 3-D (lat/lon + time) cloud-top temperature data `ctt`.
    The returned list of polygon dataframes serves to identify cloud elements (CEs).
    In a given frame from this list, each row corresponds to a certain CE.

    This is the first step in a TAMS workflow.

    Parameters
    ----------
    ctt
        Cloud-top temperature array.
    ctt_threshold
        Used to identify the edges of cloud elements (CEs).
    ctt_core_threshold
        Used to identify deep convective cloud regions within larger cloud areas (cold cores).
        This is used to determine whether or not a system is eligible for being classified
        as an organized system.
        It helps target raining clouds.
    size_filter
        Whether to apply size-filtering
        (using CE and cold-core areas to filter out CEs that are not MCS material).
        Only CEs with enough cold-core area (`size_threshold`) are kept.

        .. deprecated:: 0.2.0
           Set ``size_threshold=0`` instead to disable size filtering.
    size_threshold
        Cold-core area threshold (units: km²).
        CEs with total cold-core area below this threshold
        are considered not MCS material and are filtered out.
        Set to 0 to disable size filtering (e.g. in order to do your own).
        Note that filtering at this stage makes TAMS more computationally efficient overall.
    convex_hull
        Apply convex hull to the CE polygons to simplify the shapes.

        .. note::

           * This is done before size filtering / area computation.
           * This fills in any holes the CE polygons may have.

        .. versionadded:: 0.2.0
           In v0.1.x it was not possible to disable convex hulling.
    is_global
        Whether `ctt` covers the globe in longitude (``[-180, 180)``).
        When ``True``, a second shifted contouring pass is performed around the
        antimeridian (``±180°``) and CEs crossing the antimeridian are split into
        valid :class:`~shapely.MultiPolygon` geometries in ``[-180, 180]``.

        .. versionadded:: 0.2.0
    parallel
        Identify in parallel along ``'time'`` dimension for 3-D `ctt` (requires `joblib`).

    Returns
    -------
    :
        List of dataframes of CE polygons.
        Columns:

        - ``geometry`` -- geometry, the CE polygons
          (:class:`~shapely.Polygon`, or :class:`~shapely.MultiPolygon` if split
          across the antimeridian when ``is_global=True``)
        - ``area_km2`` -- float, area of the CE polygons (km²)
        - ``core`` -- geometry, the cold cores within each CE
          (:class:`~shapely.MultiPolygon`, :class:`~shapely.Polygon`, or ``None`` if no cores)
        - ``area_core_km2`` -- float, the CE's cold-core area (km²)

    See Also
    --------
    :doc:`/examples/identify`
        Demonstrating the impacts of options.

    :func:`contour`
        A lower-level and more general routine for producing shapes by contouring a threshold.
    """
    # TODO: allowing specifying `method`, shapely options (buffer, convex-hull), ...
    dims = tuple(ctt.dims)

    s_dims = ", ".join(f"{d}: {n}" for d, n in ctt.sizes.items())
    name = ctt.name or "?"
    logger.info(
        f"identifying CEs in {name} ({s_dims}), "
        f"ctt_threshold={ctt_threshold}, ctt_core_threshold={ctt_core_threshold}, "
        f"size_filter={size_filter}, size_threshold={size_threshold}, "
        f"convex_hull={convex_hull}, is_global={is_global}, "
        f"parallel={parallel}"
    )

    unstructured = (len(dims) == 2 and "time" in dims) or (len(dims) == 1)
    logger.debug(f"assuming unstructured={unstructured}")

    lon_bounds: tuple[float, float] | None = None
    antimeridian_half_width: float | None = None
    if is_global:
        lon_bounds = _check_lon_range(ctt)
        antimeridian_half_width = _ANTIMERIDIAN_WINDOW_HALF_WIDTH
        if not (0.0 < antimeridian_half_width <= 180.0):
            raise ValueError(
                f"`_ANTIMERIDIAN_WINDOW_HALF_WIDTH` must be in (0, 180], "
                f"got {antimeridian_half_width!r}"
            )

    triangulation = None
    triangulation_shifted = None
    if unstructured:
        if ctt.lat.ndim == 1 and ctt.lon.ndim == 1:
            from matplotlib.tri import Triangulation

            triangulation = Triangulation(x=ctt.lon, y=ctt.lat)
            if is_global:
                assert antimeridian_half_width is not None
                lon_arr = np.asarray(ctt.lon, dtype=float)
                lat_arr = np.asarray(ctt.lat, dtype=float)
                lon_s = np.where(lon_arr < 0.0, lon_arr + 180.0, lon_arr - 180.0)
                if antimeridian_half_width < 180.0:
                    mask = np.abs(lon_s) <= antimeridian_half_width
                    if not np.any(mask):
                        raise ValueError(
                            "No grid points found within the antimeridian window "
                            f"(±{antimeridian_half_width:g}° of ±180°); is the data actually global?"
                        )
                    lon_s = lon_s[mask]
                    lat_arr = lat_arr[mask]
                triangulation_shifted = Triangulation(x=lon_s, y=lat_arr)
        else:
            warnings.warn(
                "detected unstructured data but not 1-D lat/lon "
                f"(got lat dims {ctt.lat.dims}, lon dims {ctt.lon.dims}), "
                "not pre-computing the triangulation",
                stacklevel=2,
            )

    area_method = OPTIONS["area_method"]
    f = functools.partial(
        _identify_one,
        ctt_threshold=ctt_threshold,
        ctt_core_threshold=ctt_core_threshold,
        size_filter=size_filter,
        size_threshold=size_threshold,
        convex_hull=convex_hull,
        unstructured=unstructured,
        triangulation=triangulation,
        is_global=is_global,
        triangulation_shifted=triangulation_shifted,
        lon_bounds=lon_bounds,
        antimeridian_half_width=antimeridian_half_width,
        area_method=area_method,
    )

    if (not unstructured and len(dims) == 2) or (unstructured and len(dims) == 1):
        if parallel:
            logger.debug(f"assuming one time, ignoring parallel={parallel}")

        ces = [f(ctt)]

    elif "time" in dims and (
        (not unstructured and len(dims) == 3) or (unstructured and len(dims) == 2)
    ):
        assert ctt.time.ndim == 1
        itimes = np.arange(ctt.time.size)

        if parallel:
            try:
                import joblib
            except ImportError as e:
                raise RuntimeError("joblib required") from e

            logger.info(f"identifying in parallel over {len(itimes)} time steps")
            ces = joblib.Parallel(n_jobs=-2, verbose=10)(
                joblib.delayed(f)(ctt.isel(time=i)) for i in itimes
            )

        else:
            ces = [f(ctt.isel(time=i)) for i in itimes]

    else:
        raise ValueError(
            f"Got unexpected `ctt` dims: {dims}. "
            "They should be 2-D (lat/lon) + optional 'time' dim for structured grid data, "
            "or 1-D (cell) + optional 'time' dim for unstructured grid data."
        )

    inds_empty = [i for i, ce in enumerate(ces) if ce.empty]
    if len(inds_empty) == len(ces):
        warnings.warn("No CEs identified", stacklevel=2)
    elif inds_empty:
        warnings.warn(f"No CEs identified for time steps: {inds_empty}", stacklevel=2)
    logger.info(f"identified CEs in {len(ces) - len(inds_empty)}/{len(ces)} time steps")

    if is_global:
        n_split = sum(int(ce.geom_type.eq("MultiPolygon").sum()) for ce in ces if not ce.empty)
        if n_split:
            warnings.warn(
                f"{n_split} CE(s) cross the antimeridian and were split into MultiPolygons "
                "in [-180, 180]. Planar GeoPandas operations (e.g. `.centroid`, `.convex_hull`, "
                "`.buffer`) may behave unexpectedly on split geometries; see "
                "`tams.util.centroid`, `tams.util.reunite_antimeridian`, and "
                "`tams.util.split_antimeridian`.",
                UserWarning,
                stacklevel=2,
            )

    return ces


def _data_in_contours_sjoin(
    data: xarray.DataArray | xarray.Dataset | pandas.DataFrame | geopandas.GeoDataFrame,
    contours: geopandas.GeoDataFrame,
    *,
    varnames: list[str],
    agg=("mean", "std", "count"),
) -> pandas.DataFrame:
    """Compute stats on `data` within `contours` using :func:`~geopandas.tools.sjoin`.

    `data` must have ``'lat'`` and ``'lon'`` variables.
    """
    import geopandas as gpd

    # Convert possibly-2-D data to GeoDataFrame of points
    if isinstance(data, gpd.GeoDataFrame):
        points = data
    else:
        if isinstance(data, pd.DataFrame):
            data_df = data
        else:
            data_df = data.to_dataframe().reset_index(drop=set(data.dims) != {"lat", "lon"})
        lat = data_df["lat"].values
        lon = data_df["lon"].values
        geom = gpd.points_from_xy(lon, lat, crs="EPSG:4326")  # can be slow with many points
        points = gpd.GeoDataFrame(data_df, geometry=geom)

    # Determine which contour (if any) each point is inside
    points = points.sjoin(contours, predicate="within", how="left", rsuffix="contour")
    points = points.dropna().convert_dtypes()
    points["lat"] = points.geometry.y
    points["lon"] = points.geometry.x

    # Aggregate points inside contour
    # TODO: a way to do this without groupby loop?
    new_data_ = {}
    for i, g in points.groupby("index_contour"):
        r = g[varnames].agg(agg).T  # columns: aggs; rows: variables
        new_data_[i] = r
    if not new_data_:
        raise ValueError("no data found in contours")
    new_data = pd.concat(new_data_).convert_dtypes()

    # Convert to standard (non-multi) index and str columns
    new_data = new_data.unstack()  # multi index -> (variable, agg) columns
    new_data.columns = ["_".join(s for s in tup) for tup in new_data.columns]

    return new_data


def _data_in_contours_regionmask(
    data: xarray.DataArray | xarray.Dataset,
    contours: geopandas.GeoDataFrame,
    *,
    varnames: list[str],
    agg=("mean", "std", "count"),
) -> pandas.DataFrame:
    import regionmask

    # Form regionmask(s)
    shapes = contours[["geometry"]]
    regions = regionmask.from_geopandas(shapes)
    mask = regions.mask(data)
    # Note: before Shapely v2, having `pygeos` installed made this faster

    # Aggregate points inside contour
    new_data_ = {
        i: data.where(mask == i).to_dataframe()[varnames].dropna().agg(agg).T
        for i in regions.numbers
    }
    if not new_data_:
        raise ValueError("no data found in contours")
    new_data = pd.concat(new_data_).convert_dtypes()
    # TODO: also try with xarray methods instead of going through pandas
    # TODO: try with xarray groupby

    # Convert to standard (non-multi) index and str columns
    new_data = new_data.unstack()  # multi index -> (variable, agg) columns
    new_data.columns = ["_".join(s for s in tup) for tup in new_data.columns]

    return new_data


def data_in_contours(
    data: xarray.DataArray | xarray.Dataset | pandas.DataFrame | geopandas.GeoDataFrame,
    contours: geopandas.GeoDataFrame,
    *,
    agg=("mean", "std", "count"),  # TODO: type
    method: str = "sjoin",
    merge: bool = False,
) -> pandas.DataFrame | geopandas.GeoDataFrame:
    """Compute statistics on `data` within the shapes of `contours`.

    With the default settings, we calculate,
    for each shape (row) in the `contours` dataframe:

    - the mean value of `data` within the shape
    - the standard deviation of `data` within the shape
    - the count of non-null values of `data` within the shape

    Parameters
    ----------
    data
        It should have ``'lat'`` and ``'lon'`` coordinates.
        If you pass a :class:`xarray.Dataset`,
        all :attr:`~xarray.Dataset.data_vars` will be included.
        If you pass a dataframe (supported for default `method` ``'sjoin'``),
        all columns except ``{'time', 'lat', 'lon', 'geometry'}`` will be included.
    contours
        For example, a dataframe of CE or MCS shapes, e.g.
        from :func:`identify` or :func:`track`.
    agg : sequence of str or callable
        Suitable for passing to :meth:`pandas.DataFrame.aggregate`.
    method : {'sjoin', 'regionmask'}
        The regionmask method is suited for data on a structured grid,
        while the GeoPandas sjoin method works for scattered point data as well.
        The sjoin method is the default since it is more general
        and currently often faster.
    merge
        Whether to merge the new data with `contours` or return a separate frame.
        If false (default), the index of the returned non-geo frame
        will be the same as that of `contours`
        (e.g. a row corresponding to an individual CE or MCS at a certain time).

    Raises
    ------
    ValueError
        If the input data is all null or the input frame of shapes is empty.

    See Also
    --------
    :ref:`ctt_thresh_data_in_contours`
        A usage example.
    """
    import geopandas as gpd

    if isinstance(data, xr.DataArray):
        varnames = [data.name]
        if data.isnull().all():
            raise ValueError("Input array `data` is all null (e.g. NaN)")
            # TODO: warn instead for this and return cols of NaNs?
    elif isinstance(data, xr.Dataset):
        varnames = list(data.data_vars)
    elif isinstance(data, (pd.DataFrame, gpd.GeoDataFrame)):
        if method in {"regionmask"}:
            raise TypeError(f"method {method!r} requires `data` to be in xarray format")
        varnames = [vn for vn in data.columns if vn not in {"time", "lat", "lon", "geometry"}]
    else:
        raise TypeError(f"`data` has invalid type {type(data)!r}")

    if contours.empty:
        raise ValueError("Input frame `contours` is empty")

    if isinstance(agg, str):
        agg = (agg,)

    args = (data, contours)
    kwargs = dict(varnames=varnames, agg=agg)

    if method in {"sjoin", "geopandas", "gpd"}:
        new_data = _data_in_contours_sjoin(*args, **kwargs)
    elif method in {"regionmask"}:
        new_data = _data_in_contours_regionmask(*args, **kwargs)
    else:
        raise ValueError(f"method {method!r} not recognized")

    if merge:
        # Merge with the `contours` gdf, appending columns
        new_data = contours.merge(new_data, left_index=True, right_index=True, how="left")

    return new_data


def _project_geometry(s: geopandas.GeoSeries, *, dx: float) -> geopandas.GeoSeries:
    import geopandas as gpd
    import shapely
    from shapely import MultiPolygon, Point, Polygon

    if dx == 0 or s.empty:
        return s.copy()

    if s.crs is not None and not s.crs.is_geographic:
        return s.translate(xoff=dx)

    if s.crs is not None:
        geod = s.crs.get_geod()
    else:
        from pyproj import Geod

        geod = Geod(ellps="WGS84")
    a = geod.a
    es = geod.es

    def _shift_coords(coords: np.ndarray) -> np.ndarray:
        out = coords.copy()
        lat_rad = np.deg2rad(out[:, 1])
        cos_lat = np.cos(lat_rad)
        sin_lat = np.sin(lat_rad)
        n_rad = a / np.sqrt(1.0 - es * sin_lat**2)
        r_par = n_rad * cos_lat
        with np.errstate(divide="ignore", invalid="ignore"):
            dlon_deg = np.where(r_par > 1e-6, np.rad2deg(dx / r_par), 0.0)
        out[:, 0] += dlon_deg
        return out

    orig_bounds = s.bounds
    orig_in_180 = not bool(
        (orig_bounds["minx"] < -180.0).any() or (orig_bounds["maxx"] > 180.0).any()
    )

    geoms = [reunite_antimeridian(g) if isinstance(g, MultiPolygon) else g for g in s.geometry]
    shifted = gpd.GeoSeries(
        shapely.transform(geoms, _shift_coords),
        index=s.index,
        crs=s.crs,
    )

    bounds = shifted.bounds
    if orig_in_180 and ((bounds["minx"] < -180.0).any() or (bounds["maxx"] > 180.0).any()):

        unwrapped_types: set[str] = set()

        def _wrap_geom(g):
            if g is None or g.is_empty:
                return g
            if isinstance(g, (Polygon, MultiPolygon)):
                return split_antimeridian(g)
            if isinstance(g, Point):
                return Point(((g.x + 180.0) % 360.0) - 180.0, g.y)
            minx, _, maxx, _ = g.bounds
            if minx < -180.0 or maxx > 180.0:
                unwrapped_types.add(g.geom_type)
            return g

        shifted = gpd.GeoSeries(
            [_wrap_geom(g) for g in shifted.geometry],
            index=s.index,
            crs=s.crs,
        )
        if unwrapped_types:
            types_str = ", ".join(sorted(unwrapped_types))
            warnings.warn(
                f"Antimeridian wrapping in `project` is only supported for Polygon, "
                f"MultiPolygon, and Point geometries; leaving {types_str} unwrapped.",
                UserWarning,
                stacklevel=3,
            )

    return shifted


def project(df: geopandas.GeoDataFrame, *, u: float = 0, dt: float = 3600):
    """Project the coordinates by `u` * `dt` meters in the *x* (zonal) direction.

    For geographic CRSs (such as ``'EPSG:4326'``), each vertex is shifted along
    its parallel on the CRS's ellipsoid by
    ``dx / (N(lat) * cos(lat))`` radians, preserving ellipsoidal area and
    wrapping :class:`~shapely.Polygon`, :class:`~shapely.MultiPolygon`, and
    :class:`~shapely.Point` geometries cleanly across the antimeridian
    (``±180°``). Other geometry types (e.g. :class:`~shapely.LineString`) are
    shifted without antimeridian wrapping (emitting a warning if they cross
    ``±180°``).
    For projected CRSs, geometries are translated by `u` * `dt` in projected
    *x* units.

    Parameters
    ----------
    df
        Dataframe of objects to be spatially projected.
    u
        Speed [m s-1].
    dt
        Time [s]. Default: one hour.

    Notes
    -----
    .. versionchanged:: 0.2.0
       Zonal displacement on geographic CRSs now accounts for latitude on the
       CRS ellipsoid instead of applying a constant-longitude shift via
       ``EPSG:32663``.
    """
    dx = u * dt
    new_geometry = _project_geometry(df.geometry, dx=dx)

    return df.assign(geometry=new_geometry)


def overlap(a: geopandas.GeoDataFrame, b: geopandas.GeoDataFrame, *, norm: str = "a"):
    """For each contour in `a`, determine those in `b` that overlap and by how much.

    Currently the mapping is based on indices of the frames:
    iloc position in `a` : loc position in `b` : overlap fraction.

    Parameters
    ----------
    norm : {'a', 'b', 'max', 'min', 'mean'}
        Area to use to normalize the overlap to a fraction.
    """
    # TODO: test(s) for the different `norm` options
    area_a = area(a)
    area_b = area(b)

    res = {}
    for i in range(len(a)):
        a_i = a.iloc[i : i + 1]  # slicing preserves GeoDataFrame type
        a_i_poly = a_i.values[0][0]
        with warnings.catch_warnings():
            # We get this warning when an empty intersection is found
            warnings.filterwarnings(
                "ignore",
                category=RuntimeWarning,
                message="invalid value encountered in intersection",
            )
            inter = b.intersection(a_i_poly)
        inter = inter[~inter.is_empty]

        ov = area(inter)

        if norm == "a":
            area_norm = area_a.iloc[i]
        elif norm == "b":
            area_norm = area_b.loc[ov.index]
        elif norm in {"max", "min", "mean"}:
            op = norm
            b_area_i = area_b.loc[ov.index]
            area_norm = getattr(
                pd.concat(
                    [
                        pd.Series(
                            data=np.full(len(b_area_i), area_a.iloc[i]),
                            index=b_area_i.index,
                        ),
                        b_area_i,
                    ],
                    axis="columns",
                ),
                op,
            )(axis="columns")
        else:
            raise ValueError(f"invalid `norm` {norm!r}")

        ov_frac = ov / area_norm

        res[i] = ov_frac.to_dict()

    return res


def track(
    contours_sets: list[geopandas.GeoDataFrame],
    times,  # TODO: could replace these two with single dict?
    *,
    overlap_threshold: float = 0.5,
    u_projection: float = 0,
    durations=None,
    look: str = "back",
    largest: bool = False,
    overlap_norm: str | None = None,
) -> geopandas.GeoDataFrame:
    """Assign group IDs to the CEs identified at each time, returning a single CE frame.

    Currently this works by: for each CE at the current time step,
    searching for a "parent" from the previous time step by computing
    overlap with all previous CEs.

    Parameters
    ----------
    contours_sets
        List of identified contours, in GeoDataFrame format.
    times
        Timestamps associated with each identified set of contours.
    overlap_threshold
        In [0, 1] (i.e., fractional), the overlap threshold.
    u_projection
        Zonal projection velocity, to project previous time step CEs by before
        computing overlap.
        5--13 m/s are typical magnitudes to use.
        For AEWs, a negative value should be used.
    durations
        Durations associated with the times in `times` (akin to the time resolution).
        If not provided, they will be estimated using ``times[1:] - times[:-1]``.
    look
        (time) direction in which we "look" and compute overlaps,
        linking CEs in time.
    largest
        Only the largest CE continues a track.
    overlap_norm
        Passed to :func:`overlap`.
        Default is to use child area (
        ``'a'`` for ``look='back'``,
        ``'b'`` for ``look='forward'``
        ), i.e. the CE at the later of the two times.
    """

    logger = get_worker_logger()

    assert len(contours_sets) == len(times) and len(times) > 1
    times = pd.DatetimeIndex(times)
    itimes = list(range(times.size))

    if durations is not None:
        assert len(durations) == len(times)
        dt = pd.TimedeltaIndex(durations)
    else:
        # Estimate dt values
        dt = times[1:] - times[:-1]
        assert (dt.astype(np.int64) > 0).all()
        if not dt.unique().size == 1:
            warnings.warn("unequal time spacing detected", stacklevel=2)
        dt = dt.insert(-1, dt[-1])

    # IDEA: even at initial time, could put CEs together in groups based on edge-to-edge distance

    if look in {"f", "forward"}:
        warnings.warn("forward `look` considered experimental", stacklevel=2)

    css: list[geopandas.GeoDataFrame] = []
    for i in itimes:
        cs_i = contours_sets[i]
        cs_i["time"] = times[i]  # actual time
        cs_i["itime"] = itimes[i]  # time index (from 0)
        cs_i["dtime"] = dt[i]  # delta time
        n_i = len(cs_i)
        if i == 0:
            # IDs all new for first time step
            cs_i["mcs_id"] = range(n_i)
            next_id = n_i
        else:
            # Assign IDs using overlap threshold
            cs_im1 = css[i - 1]
            dt_im1_s = dt[i - 1].total_seconds()

            if look in {"b", "back"}:
                if overlap_norm is None:
                    overlap_norm = "a"
                ovs = overlap(cs_i, project(cs_im1, u=u_projection, dt=dt_im1_s), norm=overlap_norm)
                ids = []
                for j, d in ovs.items():
                    # For each CE at current time ("kid"/"child"),
                    # find previous CE of maximum overlap (single "parent")
                    k, frac = max(d.items(), key=lambda tup: tup[1], default=(None, 0))
                    if k is None or frac < overlap_threshold:
                        # No parent or not enough overlap => new ID
                        ids.append(next_id)
                        next_id += 1
                    else:
                        # Has parent; use their family ID
                        ids.append(cs_im1.loc[k].mcs_id)

                assert len(ids) == len(cs_i)

                if largest:
                    # For current CEs, make sure no MCS ID is shared (give to largest)
                    sz = cs_i["area_km2"].to_numpy(dtype=np.float64)
                    for mcs_id in set(ids):
                        inds_with_id = [j for j, id_ in enumerate(ids) if id_ == mcs_id]
                        if len(inds_with_id) == 1:
                            continue
                        logger.info(f"multiple CEs with same MCS ID: {inds_with_id}")
                        ind_largest, _ = max(
                            zip(inds_with_id, sz[inds_with_id]),
                            key=lambda tup: tup[1],
                        )
                        logger.info(f"largest: {sz[ind_largest]} out of {sz[inds_with_id]}")
                        for j in inds_with_id:
                            if j == ind_largest:
                                continue
                            ids[j] = next_id
                            next_id += 1
                        assert ids[ind_largest] == mcs_id

            elif look in {"f", "forward"}:
                # Following `look='b'`,
                # `j`: iloc of CE at current time (i, `cs_i`)
                # `k`: iloc of CE at previous time (i-1, `cs_im1`)
                if overlap_norm is None:
                    overlap_norm = "b"
                ovs = overlap(project(cs_im1, u=u_projection, dt=dt_im1_s), cs_i, norm=overlap_norm)
                ids: list[int | None] = [None for _ in range(len(cs_i))]  # type: ignore[no-redef]
                sz_i = cs_i["area_km2"].to_numpy(dtype=np.float64)
                for k, d in ovs.items():
                    # For each CE at previous time ("parent"),
                    # look at CEs of current time that overlap ("kid"/"child")
                    mcs_id = cs_im1.loc[k].mcs_id
                    if not d:
                        continue

                    if largest and len(d) > 1:
                        # NOTE: 1-1 track not guaranteed since multiple parents could have same ID
                        # j, frac = max(d.items(), key=lambda tup: tup[1])  # max overlap
                        js = list(d.keys())
                        logger.info(f"{len(d)} possible children: {js}")
                        sz_ji = sz_i[js]
                        j, frac, _ = max(
                            zip(d.keys(), d.values(), sz_ji),
                            key=lambda tup: tup[2],
                        )  # max child area
                        assert sz_i[j] == sz_ji.max()
                        logger.info(f"keeping largest: {sz_i[j]} out of {sz_ji}")
                        d = {j: frac}

                    for j, frac in d.items():
                        if frac >= overlap_threshold:
                            if ids[j] is not None:
                                logger.info(
                                    f"warning: {j} already set to ID {ids[j]}, now {mcs_id}"
                                )
                                # TODO: support multiple parent
                            # Assign child the MCS ID of parent
                            ids[j] = mcs_id

                # For current CEs with no assigned parent, give new IDs
                for j, mcs_id in enumerate(ids):
                    if mcs_id is None:
                        ids[j] = next_id
                        next_id += 1

            else:
                raise ValueError("invalid `look`")

            cs_i["mcs_id"] = ids

        css.append(cs_i)

    # Combine into one frame
    cs = pd.concat(css)

    # Ensure MCS ID is int (in case of empty times)
    cs["mcs_id"] = cs["mcs_id"].astype(int)

    return cs.reset_index(drop=True)  # drop nested time, CE ind index


class Ellipse(NamedTuple):
    """Ellipse fit parameters, e.g. returned by :func:`fit_ellipse`."""

    center: tuple[float, float]
    """Center ``(x, y)`` coordinates (in ``crs`` units, if set)."""

    width: float
    """Diameter in the x-direction before rotation (in ``crs`` units, if set)."""

    height: float
    """Diameter in the y-direction before rotation (in ``crs`` units, if set)."""

    angle: float
    """Rotation angle (degrees) from x-axis to the width axis.
    Positive counter-clockwise."""

    crs: pyproj.crs.CRS | None = None
    """Coordinate reference system of the ellipse parameters, or ``None`` if unprojected/planar."""

    @property
    def a(self) -> float:
        """Semi-major axis length.
        ``width/2`` or ``height/2``, whichever is larger.
        """
        a2, _ = sorted([self.width, self.height], reverse=True)
        return a2 / 2

    @property
    def b(self) -> float:
        """Semi-minor axis length.
        ``width/2`` or ``height/2``, whichever is smaller.
        """
        _, b2 = sorted([self.width, self.height], reverse=True)
        return b2 / 2

    @property
    def c(self) -> float:
        r"""The linear eccentricity (distance from center to focus).

        .. math::
           c = \sqrt{a^2 - b^2}
        """
        return np.sqrt(self.a**2 - self.b**2)

    @property
    def eccentricity(self) -> float:
        r"""The (first) eccentricity.

        .. math::
           e = \sqrt{1 - \frac{b^2}{a^2}}
        """
        return np.sqrt(1 - self.b**2 / self.a**2)

    @property
    def e(self) -> float:
        """Alias for :attr:`eccentricity`."""
        return self.eccentricity

    def to_polygon(
        self,
        *,
        crs: Any = "EPSG:4326",
    ) -> shapely.Polygon | shapely.MultiPolygon:
        """Convert to a Shapely polygon.

        Parameters
        ----------
        crs : str, int, or pyproj.CRS, optional
            Target CRS to reproject the ellipse polygon into when :attr:`crs` is set
            (default ``'EPSG:4326'``). Geographic outputs crossing the antimeridian
            are split into ``[-180, 180]`` via :func:`~tams.util.split_antimeridian`.
            Pass ``None`` to return the polygon in native :attr:`crs` coordinates
            without reprojecting. Ignored when :attr:`crs` is ``None``.
        """
        from pyproj import CRS, Transformer
        from shapely import Point, Polygon, affinity

        c = Point(self.center)
        d = min(self.width, self.height)
        circle = c.buffer(d / 2)
        if self.width == self.height:
            poly = circle
        else:
            poly = affinity.rotate(
                affinity.scale(circle, xfact=self.width / d, yfact=self.height / d),
                angle=self.angle,
                origin=c,
                use_radians=False,
            )

        if self.crs is None or crs is None:
            return poly

        target_crs = CRS.from_user_input(crs)
        if target_crs == self.crs:
            return split_antimeridian(poly) if target_crs.is_geographic else poly

        if target_crs.is_geographic:
            xy = np.asarray(poly.exterior.coords)
            tran = Transformer.from_crs(self.crs, target_crs, always_xy=True)
            lons, lats = tran.transform(xy[:, 0], xy[:, 1])
            lons_u = np.unwrap(lons, period=360.0)
            if abs(lons_u[-1] - lons_u[0]) < 180.0:
                lons_u[-1] = lons_u[0]
                return split_antimeridian(Polygon(np.column_stack((lons_u, lats))))
            return Polygon(np.column_stack((lons, lats)))

        import geopandas as gpd

        return gpd.GeoSeries([poly], crs=self.crs).to_crs(target_crs).iat[0]

    def to_geopandas(
        self,
        *,
        crs: Any = "EPSG:4326",
    ) -> geopandas.GeoSeries:
        """Convert to a single-element :class:`geopandas.GeoSeries`.

        Parameters
        ----------
        crs : str, int, or pyproj.CRS, optional
            Target CRS (default ``'EPSG:4326'``). When :attr:`crs` is set, the ellipse
            is reprojected to `crs` (pass ``None`` to keep native :attr:`crs`).
            When :attr:`crs` is ``None``, the returned GeoSeries is tagged with `crs`.
        """
        import geopandas as gpd

        poly = self.to_polygon(crs=crs)
        out_crs = self.crs if crs is None else crs
        return gpd.GeoSeries([poly], crs=out_crs)


def _resolve_ellipse_method(method: Any) -> str | pyproj.CRS:
    """Validate and resolve the ``method`` argument for :func:`fit_ellipse` / :func:`eccentricity`."""
    from pyproj import CRS
    from pyproj.exceptions import CRSError

    if isinstance(method, str):
        low = method.lower()
        if low in ("aeqd", "none"):
            return low
    if method is None:
        raise ValueError("Invalid method: None. Pass 'aeqd', 'none', or a CRS accepted by pyproj.")
    try:
        return CRS.from_user_input(method)
    except (CRSError, TypeError, ValueError) as e:
        raise ValueError(
            f"Invalid method: {method!r}. Pass 'aeqd', 'none', or a CRS accepted by pyproj."
        ) from e


def _local_aeqd_crs(p: shapely.Polygon) -> pyproj.CRS:
    """Build a WGS 84 local Azimuthal Equidistant CRS (meters) centered on `p`."""
    from pyproj import CRS

    minx, miny, maxx, maxy = p.bounds
    lon0 = ((0.5 * (minx + maxx) + 180.0) % 360.0) - 180.0
    lat0 = float(np.clip(0.5 * (miny + maxy), -90.0, 90.0))
    return CRS.from_proj4(f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m")


def fit_ellipse(
    p: shapely.Polygon | shapely.MultiPolygon,
    *,
    method: Any = "aeqd",
) -> Ellipse:
    """Fit ellipse to the exterior coordinates of the polygon.

    By default (``method='aeqd'``), `p` is assumed to be in geographic
    ``(lon, lat)`` degrees (WGS 84) and is projected to a local Azimuthal
    Equidistant CRS (meters) centered on `p` before fitting so that
    eccentricity and axes are not distorted by latitude.

    If `p` is a :class:`~shapely.MultiPolygon` split across the antimeridian,
    it is reunited via :func:`~tams.util.reunite_antimeridian` before fitting.

    Parameters
    ----------
    p
        Polygon (or antimeridian-split MultiPolygon) to fit.
    method : str, int, or pyproj.CRS, optional
        Coordinate projection used for fitting:

        - ``'aeqd'`` (default): local WGS 84 Azimuthal Equidistant (meters)
          centered on `p`. Returned :class:`Ellipse` parameters are in meters
          with :attr:`~Ellipse.crs` set to that local CRS.
        - ``'none'``: fit directly in the polygon's raw planar coordinates
          with :attr:`~Ellipse.crs` set to ``None`` (v0.1 behavior).
        - Any CRS accepted by :meth:`pyproj.crs.CRS.from_user_input`:
          project `p` from ``'EPSG:4326'`` to that CRS before fitting.

    Raises
    ------
    ValueError
        If `method` is invalid, if ``EllipseModel`` fitting reports failure,
        if `p` has zero area, or if `p` is a :class:`~shapely.MultiPolygon`
        that does not reunite into a single polygon.

    Notes
    -----
    Uses scikit-image ``EllipseModel``
    (https://scikit-image.org/docs/dev/api/skimage.measure.html#skimage.measure.EllipseModel).

    .. versionadded:: 0.2.0
       In v0.1, the fitted ellipse parameters were used to compute the eccentricity
       but not exposed.
    """
    from pyproj import Transformer
    from shapely import Polygon
    from skimage.measure import EllipseModel

    resolved = _resolve_ellipse_method(method)

    p_orig = p
    p = reunite_antimeridian(p)
    if not isinstance(p, Polygon):
        raise ValueError(
            "fit_ellipse expects a single Polygon "
            "(or a MultiPolygon that reunites across the antimeridian)"
        )

    xy = np.asarray(p.exterior.coords)
    assert xy.shape[1] == 2

    target_crs: pyproj.CRS | None
    if resolved == "none":
        target_crs = None
    elif resolved == "aeqd":
        target_crs = _local_aeqd_crs(p) if len(xy) > 0 else None
    else:
        assert not isinstance(resolved, str)
        target_crs = resolved

    if target_crs is not None and len(xy) > 0:
        tran = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
        tx, ty = tran.transform(xy[:, 0], xy[:, 1])
        xy = np.column_stack((tx, ty))

    with warnings.catch_warnings():
        # Current usage is deprecated as of v0.26 (2025-12)
        warnings.filterwarnings(
            "ignore",
            category=FutureWarning,
            message=".* deprecated",
        )
        # Exact circles hit a == c in skimage's arctan(2b / (a - c)) (arctan(inf) = pi/2)
        warnings.filterwarnings(
            "ignore",
            category=RuntimeWarning,
            message="divide by zero encountered in scalar divide",
        )

        m = EllipseModel()
        success = m.estimate(xy)

        if not success or m.params is None or all(v is None for v in m.params):
            # pre v0.26, success will be False on early exit,
            # but in v0.26, if estimate exits early for one of the defined warnings,
            # success True is returned, but params is not properly defined
            # success is still False for linalg issues
            raise ValueError("unable to fit ellipse to polygon exterior")

        if p.area == 0:
            raise ValueError("unable to fit ellipse to degenerate zero-area polygon")

        xc, yc, xhw, yhw, theta = m.params
        # xc, yc, a, b, theta; from the docs
        # a with x, b with y (after subtracting the rotation)
        # they are half-widths, not necessarily the a and b semi-axes
        # theta is in radians

    if TYPE_CHECKING:
        assert isinstance(xc, float)
        assert isinstance(yc, float)

    if p is not p_orig and (target_crs is None or target_crs.is_geographic):
        xc = ((xc + 180.0) % 360.0) - 180.0

    return Ellipse(
        center=(xc, yc),
        width=xhw * 2,
        height=yhw * 2,
        angle=np.rad2deg(theta),
        crs=target_crs,
    )


def eccentricity(
    p: shapely.Polygon | shapely.MultiPolygon,
    *,
    method: Any = "aeqd",
) -> float:
    """Compute the (first) eccentricity of the least-squares best-fit ellipse
    to the coordinates of the polygon's exterior.

    Parameters
    ----------
    p
        Polygon (or antimeridian-split MultiPolygon) to fit.
    method : str, int, or pyproj.CRS, optional
        Coordinate projection used for ellipse fitting (default: ``'aeqd'``,
        local WGS 84 Azimuthal Equidistant). Pass ``'none'`` for raw planar
        coordinates. See :func:`fit_ellipse`.

    Notes
    -----
    .. versionchanged:: 0.2.0
       Renamed from :func:`calc_ellipse_eccen` and now fits in a local
       Azimuthal Equidistant projection (``method='aeqd'``) by default.

    See Also
    --------
    fit_ellipse
    Ellipse.eccentricity
    """
    resolved = _resolve_ellipse_method(method)
    try:
        res = fit_ellipse(p, method=resolved)
    except Exception as e:
        warnings.warn(f"ellipse fitting failed for {p}: {e}", stacklevel=2)
        return np.nan
    else:
        return res.eccentricity


def calc_ellipse_eccen(p: shapely.Polygon) -> float:
    """Calculate the (first) eccentricity of the least-squares best-fit ellipse
    to the coordinates of the polygon's exterior.

    .. deprecated:: 0.2.0
       Renamed to :func:`eccentricity`.
    """
    warnings.warn(
        "`calc_ellipse_eccen` has been renamed to `eccentricity` "
        "and will be removed in a future version",
        FutureWarning,
        stacklevel=2,
    )

    return eccentricity(p)


def _classify_one(cs: geopandas.GeoDataFrame) -> str:
    """Classify one CE family group."""
    # eps = sqrt(1 - (b^2/a^2)) -- ellipse "first eccentricity"
    #
    # Below from most to least strict:
    #
    # MCCs (organized)
    # - 219 K region >= 25k km2
    # - 235 K region >= 50k km2
    # - size durations have to be met for >= 6 hours
    # - eps <= 0.7
    #
    # CCCs (organized)
    # - 219 K region >= 25k km2
    # - size durations have to be met for >= 6 hours
    # - no shape criterion
    #
    # DLL (disorganized)
    # - >= 6 hour duration
    # - (no size or shape criterion)
    #
    # DSL (disorganized)
    # - < 6 hour duration
    #
    # Classification is for the "family" groups

    assert cs.mcs_id.unique().size == 1, "this is for a certain CE family group"

    # Sum areas over cloud elements
    time_groups = cs.groupby("time")
    area = time_groups[["area_km2", "area_core_km2"]].sum()

    # Get duration (time resolution of our CE data)
    dt = time_groups["dtime"].apply(the_unique)
    dur_tot = dt.sum()

    # Compute area-duration criteria
    dur_219_25k = dt[area.area_core_km2 >= 25_000].sum()
    dur_235_50k = dt[area.area_km2 >= 50_000].sum()
    six_hours = pd.Timedelta(hours=6)

    if dur_219_25k >= six_hours:  # organized
        # Compute ellipse eccentricity (note: convex_hull is planar in lon/lat degrees
        # after antimeridian reuniting; eccentricity itself fits in local AEQD)
        eps = time_groups[["geometry"]].apply(
            lambda g: eccentricity(reunite_antimeridian(g.dissolve().geometry.iloc[0]).convex_hull)
        )
        dur_eps = dt[eps <= 0.7].sum()
        if dur_235_50k >= six_hours and dur_eps >= six_hours:
            class_ = "MCC"
        else:
            class_ = "CCC"

    else:  # disorganized
        if dur_tot >= six_hours:
            class_ = "DLL"
        else:
            class_ = "DSL"

    return class_


def classify(cs: geopandas.GeoDataFrame) -> geopandas.GeoDataFrame:
    """Classify the CE groups into MCS classes
    (categorical column ``'mcs_class'`` in the result).

    Raises
    ------
    ValueError
        If the input frame is missing required columns.
    """
    if cs.empty:
        warnings.warn("empty input frame supplied to `classify`", stacklevel=2)
        return cs.assign(mcs_class=None)

    cols = set(cs.columns)
    cols_needed = {"mcs_id", "geometry", "time", "dtime", "area_km2", "area_core_km2"}
    missing = cols_needed - cols
    if missing:
        raise ValueError(
            f"missing these columns needed by the classify algorithm: {sorted(missing)}"
        )

    classes = cs.groupby("mcs_id")[list(cols_needed)].apply(_classify_one)

    return cs.assign(mcs_class=cs.mcs_id.map(classes).astype("category"))


def run(
    ds: xarray.DataArray,
    *,
    ctt_threshold: float = 235,
    ctt_core_threshold: float = 219,
    u_projection: float = 0,
    parallel: bool = True,
) -> tuple[geopandas.GeoDataFrame, geopandas.GeoDataFrame, geopandas.GeoDataFrame]:
    r"""Run all TAMS steps, including precip assignment.

    .. important::
       `ds` must have ``'ctt'`` (cloud-top temperature) and ``'pr'`` (precip rate) variables.
       Dims should be ``'time'``, ``'lat'``, ``'lon'``.
       ``'lon'`` should be in -180 -- 180 format.


    Usage:

    >>> ce, mcs, mcs_summary = tams.run(ds)

    Parameters
    ----------
    ds
        Dataset containing 3-D cloud-top temperature and precipitation rate.
    ctt_threshold
        Used to identify the edges of cloud elements.
    ctt_core_threshold
        Used to identify deep convective cloud regions within larger cloud areas.
        This is used to determine whether or not a system is eligible for being classified
        as an organized system.
        It helps target raining clouds.
    u_projection
        *x*\-direction projection velocity to apply before computing overlaps.
    parallel
        Whether to apply parallelization (where possible).

    See Also
    --------
    :func:`tams.identify`
    :func:`tams.track`
    :func:`tams.classify`

    :doc:`/examples/tams-run`
    """
    import itertools

    import geopandas as gpd
    from shapely import MultiPolygon
    from shapely.errors import ShapelyDeprecationWarning

    assert {"ctt", "pr"} <= set(ds.data_vars)
    assert "time" in ds.dims

    # TODO: timing and progress indicators, possibly with Rich

    def msg(s):
        """Print message and current time"""
        import datetime

        st = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(s, st)

    #
    # 1. Identify
    #

    msg("Starting `identify`")
    ces = identify(
        ds.ctt,
        ctt_threshold=ctt_threshold,
        ctt_core_threshold=ctt_core_threshold,
        parallel=parallel,
    )

    #
    # 2. Track
    #

    msg("Starting `track`")
    times = ds.time.values
    dt = pd.Timedelta(times[1] - times[0])  # TODO: equal spacing check here?
    ce = track(ces, times, u_projection=u_projection)

    #
    # 3. Classify
    #

    msg("Starting `classify`")
    ce = classify(ce)

    #
    # 4. Stats (including precip)
    #

    if ce.empty:
        raise RuntimeError("no MCSs, unable to compute stats")

    msg("Starting statistics calculations")

    # Cleanup
    ce = ce.drop(columns=["itime", "dtime"]).convert_dtypes()
    ce.core = ce.core.set_crs("EPSG:4326")  # TODO: ensure set in `identify`

    msg("Starting CE aggregation (into MCS time series)")
    dfs_t = []
    ds_nt = []
    for mcs_id, mcs_ in ce.groupby("mcs_id"):
        # Time-varying
        time_group = mcs_.groupby("time")
        d = {}

        with warnings.catch_warnings():
            # ShapelyDeprecationWarning: __len__ for multi-part geometries is deprecated ...
            warnings.filterwarnings(
                "ignore",
                category=ShapelyDeprecationWarning,
                message="__len__ for multi-part geometries is deprecated",
            )
            d["geometry"] = gpd.GeoSeries(
                time_group[["geometry"]].apply(
                    lambda g: MultiPolygon(
                        itertools.chain.from_iterable(
                            mp.geoms if isinstance(mp, MultiPolygon) else [mp]
                            for mp in g.geometry.values
                        )
                    )
                )
            )
            d["core"] = gpd.GeoSeries(
                time_group[["core"]].apply(
                    lambda g: MultiPolygon(
                        itertools.chain.from_iterable(
                            mp.geoms if isinstance(mp, MultiPolygon) else [mp]
                            for mp in g.core.values
                        )
                    )
                )
            )

        d["nce"] = time_group.size()  # codespell:ignore nce
        d["area_km2"] = time_group.area_km2.sum()
        d["area_core_km2"] = time_group.area_core_km2.sum()
        # TODO: compare to re-computing area after (could be different if shift to dissolve)?

        df = pd.DataFrame(d).reset_index()  # time -> column
        df["mcs_id"] = mcs_id
        assert mcs_.mcs_class.unique().size == 1
        df["mcs_class"] = mcs_.mcs_class.values[0]

        # Summary stuff
        d2 = {}
        times = mcs_.time.unique()
        d2["first_time"] = times.min()
        d2["last_time"] = times.max()
        d2["duration"] = d2["last_time"] - d2["first_time"] + dt
        d2["mcs_id"] = mcs_id
        d2["mcs_class"] = mcs_.mcs_class.values[0]

        dfs_t.append(df)
        ds_nt.append(d2)

    # Initial MCS time-resolved
    mcs = (
        gpd.GeoDataFrame(pd.concat(dfs_t).reset_index(drop=True))
        .set_geometry("geometry", crs="EPSG:4326")
        .convert_dtypes()
    )
    mcs.core = mcs.core.set_crs("EPSG:4326")
    mcs.mcs_class = mcs.mcs_class.astype("category")

    # Add CTT and PR data stats (time-resolved)
    msg("Starting gridded data aggregation")

    def _agg_one(ds_t, g):
        df1 = data_in_contours(ds_t.pr, g, merge=True)
        df2 = data_in_contours(
            ds_t.pr,
            g.set_geometry("core").drop(columns=["geometry"]),
            merge=False,
        ).add_suffix("_core")
        df3 = data_in_contours(
            ds_t.ctt,
            g.set_geometry("core").drop(columns=["geometry"]),
            merge=False,
        ).add_suffix("_core")
        df = (
            df1.join(df2)
            .join(df3)
            .drop(
                columns=[
                    "count_pr_core",
                ]
            )
            .rename(columns={"count_pr": "npixel", "count_ctt_core": "npixel_core"})
        )
        return df

    if parallel:
        try:
            import joblib
        except ImportError as e:
            raise RuntimeError("joblib required") from e

        # TODO: Sometimes getting
        # > UserWarning: A worker stopped while some jobs were given to the executor.
        # > This can be caused by a too short worker timeout or by a memory leak.
        # Increasing `batch_size` reduces the number of these (e.g. to 1 with batch 10, 119 jobs, 11 workers).
        # Probably better to leave on auto to keep more general though.
        # Run time doesn't seem affected.
        dfs = joblib.Parallel(n_jobs=-2, verbose=10, batch_size="auto")(
            joblib.delayed(_agg_one)(ds.sel(time=t).copy(deep=True), g.copy())
            for t, g in mcs.groupby("time")
        )
    else:
        dfs = [_agg_one(ds.sel(time=t), g) for t, g in mcs.groupby("time")]

    mcs = pd.concat(dfs)

    # Initial MCS summary
    mcs_summary = pd.DataFrame(ds_nt).reset_index(drop=True).convert_dtypes()
    mcs_summary.mcs_class = mcs_summary.mcs_class.astype("category")

    # Add some CTT and PR stats to summary dataset
    # TODO: these should be duration-weighted, in case dt is not constant (or missing times filled)
    msg("Computing stats for MCS summary dataset")
    vns = [
        "mean_pr",
        "mean_pr_core",
        "mean_ctt_core",
        "std_ctt_core",
        "area_km2",
        "area_core_km2",
        "nce",  # codespell:ignore nce
    ]
    mcs_summary = mcs_summary.join(
        mcs.groupby("mcs_id")[vns].mean().rename(columns={vn: f"mean_{vn}" for vn in vns})
    )

    # Add first and last points and distance to MCS summary dataset,
    # setting first point as the `geometry`

    def f(g):
        g = g.sort_values(by="time")  # should be already but just in case...
        cen = centroid(g.geometry.iloc[[0, -1]])
        return gpd.GeoSeries({"first_centroid": cen.iloc[0], "last_centroid": cen.iloc[-1]})

    mcs_summary_points = gpd.GeoDataFrame(
        mcs.groupby("mcs_id")[["geometry", "time"]].apply(f).astype("geometry")
    )
    # ^ Initially we have GeoDataFrame but the columns don't have dtype geometry
    # `.astype("geometry")` makes that conversion but we lose GeoDataFrame

    # `.set_crs()` only works on a dtype=geometry column in a GeoDataFrame
    mcs_summary_points.first_centroid = mcs_summary_points.first_centroid.set_crs("EPSG:4326")
    mcs_summary_points.last_centroid = mcs_summary_points.last_centroid.set_crs("EPSG:4326")
    assert (
        mcs_summary_points.first_centroid.crs == mcs_summary_points.last_centroid.crs == "EPSG:4326"
    )

    mcs_summary_points["distance_km"] = (
        distance(mcs_summary_points.first_centroid, mcs_summary_points.last_centroid) / 1e3
    ).astype("Float64")

    mcs_summary = (
        gpd.GeoDataFrame(mcs_summary).join(mcs_summary_points).set_geometry("first_centroid")
    )

    # Final cleanup
    mcs = mcs.reset_index(drop=True)
    mcs_summary = mcs_summary.reset_index(drop=True)

    msg("Done")

    return ce, mcs, mcs_summary
