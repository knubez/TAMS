"""
Utility functions supporting TAMS workflows.

Includes general geometry (including antimeridian), pandas, plotting, and
logging helpers. Unlike the :ref:`core routines <core>`, the functions here
are accessed through :mod:`tams.util` rather than the top-level :mod:`tams`
namespace.
"""

from __future__ import annotations

import functools
import logging
import os
import sys
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    import geopandas
    import pandas
    import pyproj
    import shapely
    from cartopy.mpl.geoaxes import GeoAxes
    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap

    from .shapes import PointLike


def reunite_antimeridian(
    geom: shapely.Polygon | shapely.MultiPolygon,
) -> shapely.Polygon | shapely.MultiPolygon:
    """Reunite a geometry split across the antimeridian into continuous
    longitude coordinates (shifting Western-hemisphere parts by +360°)
    when doing so narrows its longitude span.

    Parts touching ±180° are dissolved back together along the antimeridian
    seam via :func:`shapely.union_all`. Non-crossing geometries are
    returned unchanged.

    See Also
    --------
    split_antimeridian
        The inverse operation, splitting continuous geometries back into ``[-180, 180]``.

    Notes
    -----
    .. versionadded:: 0.2.0
    """
    from shapely import MultiPolygon, Polygon, affinity, union_all

    if not isinstance(geom, MultiPolygon) or geom.is_empty:
        return geom

    minx, _, maxx, _ = geom.bounds
    if (maxx - minx) <= 180.0:
        return geom

    shifted_parts = [
        affinity.translate(p, xoff=360.0) if p.bounds[2] <= 0.0 else p for p in geom.geoms
    ]
    shifted = MultiPolygon(shifted_parts)
    s_minx, _, s_maxx, _ = shifted.bounds
    if (s_maxx - s_minx) < (maxx - minx):
        merged = union_all(shifted_parts)
        assert isinstance(merged, (Polygon, MultiPolygon))
        return merged

    return geom


def _extract_polygons(geom: shapely.Geometry) -> list[shapely.Polygon]:
    from shapely import MultiPolygon, Polygon

    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return [p for p in geom.geoms if not p.is_empty]
    return [p for p in getattr(geom, "geoms", ()) if isinstance(p, Polygon) and not p.is_empty]


def _wrap_x_bounds(
    geom: shapely.Polygon | shapely.MultiPolygon,
    *,
    x_max: float,
    y_max: float,
) -> shapely.Polygon | shapely.MultiPolygon:
    """Clip a polygon/multipolygon extending beyond ``[-x_max, x_max]`` into three
    horizontal bands, wrap overflow bands by ``±2 * x_max``, and merge parts cleanly.
    """
    from shapely import MultiPolygon, Polygon, affinity, box, union_all

    if geom.is_empty:
        return geom

    minx, _, maxx, _ = geom.bounds
    if minx >= -x_max and maxx <= x_max:
        return geom

    parts: list[Polygon] = []
    if minx < -x_max:
        for p in _extract_polygons(geom.intersection(box(-3.0 * x_max, -y_max, -x_max, y_max))):
            parts.append(affinity.translate(p, xoff=2.0 * x_max))
    for p in _extract_polygons(geom.intersection(box(-x_max, -y_max, x_max, y_max))):
        parts.append(p)
    if maxx > x_max:
        for p in _extract_polygons(geom.intersection(box(x_max, -y_max, 3.0 * x_max, y_max))):
            parts.append(affinity.translate(p, xoff=-2.0 * x_max))

    if not parts:
        return geom
    if len(parts) == 1:
        return parts[0]
    merged = union_all(parts)
    assert isinstance(merged, (Polygon, MultiPolygon))
    return merged


def split_antimeridian(
    geom: shapely.Polygon | shapely.MultiPolygon,
) -> shapely.Polygon | shapely.MultiPolygon:
    """Split a polygon or multipolygon extending beyond ``[-180, 180]`` longitude
    at the antimeridian (``±180°``) and wrap overflow parts back into ``[-180, 180]``.

    Geometries already within ``[-180, 180]`` are returned unchanged.

    See Also
    --------
    reunite_antimeridian
        The inverse operation, reuniting split antimeridian geometries.

    Notes
    -----
    .. versionadded:: 0.2.0
    """
    return _wrap_x_bounds(geom, x_max=180.0, y_max=91.0)


def local_crs(
    origin: PointLike,
    *,
    proj: Literal["aeqd", "laea"] = "aeqd",
    units: Literal["m", "km"] = "m",
) -> pyproj.crs.CRS:
    """Build a WGS 84 local azimuthal projected CRS centered on `origin`.

    Shapes built in 2-D coordinates around ``(0, 0)`` in this CRS represent
    true physical distances (``proj='aeqd'``) or equal areas (``proj='laea'``)
    around `origin`, and can be transformed to geographic coordinates with
    :func:`to_geographic`.

    Parameters
    ----------
    origin
        Geographic ``(lon, lat)`` center in degrees.
        Longitudes are normalized into ``[-180, 180)``.
    proj : {'aeqd', 'laea'}
        Azimuthal projection family:

        - ``'aeqd'`` (default): Azimuthal Equidistant (preserves radial distances
          and bearings from `origin`).
        - ``'laea'``: Lambert Azimuthal Equal-Area (preserves areas).
    units : {'m', 'km'}
        Linear coordinate units (default ``'m'``).

    Returns
    -------
    :
        Projected :class:`pyproj.crs.CRS`.

    Notes
    -----
    .. versionadded:: 0.2.0
    """
    from pyproj import CRS
    from shapely import Point

    pt = origin if isinstance(origin, Point) else Point(origin)
    lon0, lat0 = float(pt.x), float(pt.y)
    if not -90.0 <= lat0 <= 90.0:
        raise ValueError(f"origin latitude must be in [-90, 90] (got {lat0})")
    lon0 = ((lon0 + 180.0) % 360.0) - 180.0

    proj_l = proj.lower()
    if proj_l not in ("aeqd", "laea"):
        raise ValueError(f"proj must be 'aeqd' or 'laea' (got {proj!r})")

    units_l = units.lower()
    if units_l not in ("m", "km"):
        raise ValueError(f"units must be 'm' or 'km' (got {units!r})")

    return CRS.from_proj4(
        f"+proj={proj_l} +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units={units_l}"
    )


@functools.lru_cache(maxsize=64)
def _get_transformer(src_wkt: str, dst_wkt: str) -> pyproj.Transformer:
    from pyproj import CRS, Transformer

    return Transformer.from_crs(CRS.from_wkt(src_wkt), CRS.from_wkt(dst_wkt), always_xy=True)


def _extract_lines(geom: shapely.Geometry) -> list[shapely.LineString]:
    from shapely import LineString, MultiLineString

    if geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom]
    if isinstance(geom, MultiLineString):
        return [ls for ls in geom.geoms if not ls.is_empty]
    return [
        ls for ls in getattr(geom, "geoms", ()) if isinstance(ls, LineString) and not ls.is_empty
    ]


def _split_line_antimeridian(
    line: shapely.LineString,
) -> shapely.LineString | shapely.MultiLineString:
    """Split an unwrapped :class:`~shapely.LineString` extending beyond ``[-180, 180]``
    at the antimeridian (``±180°``) and wrap overflow parts back into ``[-180, 180]``.
    """
    from shapely import MultiLineString, affinity, box

    if line.is_empty:
        return line

    minx, _, maxx, _ = line.bounds
    if minx >= -180.0 and maxx <= 180.0:
        return line

    parts: list[shapely.LineString] = []
    if minx < -180.0:
        for ls in _extract_lines(line.intersection(box(-540.0, -91.0, -180.0, 91.0))):
            parts.append(affinity.translate(ls, xoff=360.0))
    for ls in _extract_lines(line.intersection(box(-180.0, -91.0, 180.0, 91.0))):
        parts.append(ls)
    if maxx > 180.0:
        for ls in _extract_lines(line.intersection(box(180.0, -91.0, 540.0, 91.0))):
            parts.append(affinity.translate(ls, xoff=-360.0))

    if not parts:
        return line
    if len(parts) == 1:
        return parts[0]
    return MultiLineString(parts)


def to_geographic(
    geom: shapely.Geometry,
    *,
    origin: PointLike | None = None,
    crs: Any = None,
    proj: Literal["aeqd", "laea"] = "aeqd",
    units: Literal["m", "km"] = "m",
    target_crs: Any = "EPSG:4326",
    max_segment_length: float | None = None,
) -> shapely.Geometry:
    """Transform a 2-D geometry from a local projected CRS to geographic coordinates.

    Specify either `origin` (to build a local azimuthal CRS via :func:`local_crs`)
    or an existing `crs`. Geographic outputs crossing the antimeridian (``±180°``)
    are unwrapped and split cleanly back into ``[-180, 180]`` longitude
    (via :func:`split_antimeridian` for polygons).

    Parameters
    ----------
    geom : Shapely geometry
        Geometry in the source projected CRS (e.g. centered around ``(0, 0)``).
    origin
        Geographic ``(lon, lat)`` center in degrees for :func:`local_crs`.
        Mutually exclusive with `crs`.
    crs : str, int, or pyproj.CRS, optional
        Explicit source CRS of `geom`. Mutually exclusive with `origin`.
    proj : {'aeqd', 'laea'}
        Projection family passed to :func:`local_crs` when `origin` is given
        (default ``'aeqd'``).
    units : {'m', 'km'}
        Coordinate units passed to :func:`local_crs` when `origin` is given
        (default ``'m'``).
    target_crs : str, int, or pyproj.CRS
        Target geographic CRS (default ``'EPSG:4326'``).
    max_segment_length
        Optional maximum segment length (in source CRS units) used to densify
        `geom` via :func:`shapely.segmentize` before transforming.
        Useful for polygons or lines with long straight edges (e.g. rectangles,
        triangles, straight cone sides) so edges curve accurately on the globe.
        Currently, no densification is performed by default; pass ``0`` to
        explicitly opt out.

    Returns
    -------
    Shapely geometry
        Transformed Shapely geometry in `target_crs` coordinates.

    Notes
    -----
    Pole-enclosing polygons (whose exterior rings wind by ±360° in longitude)
    are returned as raw ``(lon, lat)`` rings without antimeridian splitting,
    which is not a valid planar Plate Carree polygon.

    .. versionadded:: 0.2.0
    """
    import shapely
    from pyproj import CRS
    from shapely import (
        GeometryCollection,
        LinearRing,
        LineString,
        MultiLineString,
        MultiPoint,
        MultiPolygon,
        Point,
        Polygon,
    )

    if (origin is None) == (crs is None):
        raise ValueError("Specify exactly one of `origin` or `crs`.")

    src_crs = (
        local_crs(origin, proj=proj, units=units)
        if origin is not None
        else CRS.from_user_input(crs)
    )
    dst_crs = CRS.from_user_input(target_crs)
    if not dst_crs.is_geographic:
        raise ValueError(f"target_crs must be geographic (got {target_crs!r})")

    if max_segment_length is not None:
        if not max_segment_length >= 0:
            raise ValueError(f"max_segment_length must be non-negative (got {max_segment_length})")
        if max_segment_length > 0:
            geom = shapely.segmentize(geom, max_segment_length)

    if geom.is_empty:
        return geom

    if src_crs == dst_crs:

        def _split_same_crs(g: shapely.Geometry) -> shapely.Geometry:
            if g.is_empty:
                return g
            if isinstance(g, (Polygon, MultiPolygon)):
                return split_antimeridian(g)
            if isinstance(g, LinearRing):
                split_ls = _split_line_antimeridian(g)
                if isinstance(split_ls, LineString) and split_ls.is_ring:
                    return LinearRing(split_ls.coords)
                return split_ls
            if isinstance(g, LineString):
                return _split_line_antimeridian(g)
            if isinstance(g, MultiLineString):
                line_parts: list[LineString] = []
                for ls in g.geoms:
                    line_parts.extend(_extract_lines(_split_line_antimeridian(ls)))
                return line_parts[0] if len(line_parts) == 1 else MultiLineString(line_parts)
            if isinstance(g, GeometryCollection):
                return GeometryCollection([_split_same_crs(sub) for sub in g.geoms])
            return g

        return _split_same_crs(geom)

    tran = _get_transformer(src_crs.to_wkt(), dst_crs.to_wkt())

    def _transform_poly(poly: Polygon) -> Polygon | MultiPolygon:
        xy = np.asarray(poly.exterior.coords)
        lons, lats = tran.transform(xy[:, 0], xy[:, 1])
        lons_u = np.unwrap(lons, period=360.0)
        if abs(lons_u[-1] - lons_u[0]) < 180.0:
            lons_u[-1] = lons_u[0]
            ext_mean = float(np.mean(lons_u[:-1]))
            holes: list[np.ndarray] = []
            for ring in poly.interiors:
                hxy = np.asarray(ring.coords)
                hlons, hlats = tran.transform(hxy[:, 0], hxy[:, 1])
                hlons_u = np.unwrap(hlons, period=360.0)
                if abs(hlons_u[-1] - hlons_u[0]) < 180.0:
                    hlons_u[-1] = hlons_u[0]
                shift = 360.0 * round((ext_mean - float(np.mean(hlons_u[:-1]))) / 360.0)
                holes.append(np.column_stack((hlons_u + shift, hlats)))
            return split_antimeridian(Polygon(np.column_stack((lons_u, lats)), holes))

        # Pole-enclosing ring (longitudes wind by ±360°)
        pole_holes: list[np.ndarray] = []
        for ring in poly.interiors:
            hxy = np.asarray(ring.coords)
            hlons, hlats = tran.transform(hxy[:, 0], hxy[:, 1])
            pole_holes.append(np.column_stack((hlons, hlats)))
        return Polygon(np.column_stack((lons, lats)), pole_holes)

    def _transform(g: shapely.Geometry) -> shapely.Geometry:
        if g.is_empty:
            return g
        if isinstance(g, Point):
            lon, lat = tran.transform(g.x, g.y)
            return Point(lon, lat)
        if isinstance(g, MultiPoint):
            xy = np.asarray([(pt.x, pt.y) for pt in g.geoms])
            lons, lats = tran.transform(xy[:, 0], xy[:, 1])
            return MultiPoint(np.column_stack((lons, lats)))
        if isinstance(g, LinearRing):
            xy = np.asarray(g.coords)
            lons, lats = tran.transform(xy[:, 0], xy[:, 1])
            lons_u = np.unwrap(lons, period=360.0)
            if abs(lons_u[-1] - lons_u[0]) < 180.0:
                lons_u[-1] = lons_u[0]
                split_ls = _split_line_antimeridian(LineString(np.column_stack((lons_u, lats))))
                if isinstance(split_ls, LineString) and split_ls.is_ring:
                    return LinearRing(split_ls.coords)
                return split_ls
            return LinearRing(np.column_stack((lons, lats)))
        if isinstance(g, LineString):
            xy = np.asarray(g.coords)
            lons, lats = tran.transform(xy[:, 0], xy[:, 1])
            lons_u = np.unwrap(lons, period=360.0)
            return _split_line_antimeridian(LineString(np.column_stack((lons_u, lats))))
        if isinstance(g, MultiLineString):
            parts_l: list[LineString] = []
            for ls in g.geoms:
                parts_l.extend(_extract_lines(_transform(ls)))
            return parts_l[0] if len(parts_l) == 1 else MultiLineString(parts_l)
        if isinstance(g, Polygon):
            return _transform_poly(g)
        if isinstance(g, MultiPolygon):
            parts_p: list[Polygon] = []
            for p in g.geoms:
                parts_p.extend(_extract_polygons(_transform_poly(p)))
            return parts_p[0] if len(parts_p) == 1 else MultiPolygon(parts_p)
        if isinstance(g, GeometryCollection):
            return GeometryCollection([_transform(sub) for sub in g.geoms])
        raise TypeError(f"Unsupported geometry type: {type(g).__name__}")

    return _transform(geom)


def _import_spherely():
    try:
        import spherely
    except ImportError as e:
        raise RuntimeError(
            "The optional `spherely` package (>=0.1) is required when using method='spherely'."
        ) from e
    return spherely


def _ensure_geographic(s: geopandas.GeoSeries) -> geopandas.GeoSeries:
    if s.crs is None:
        raise ValueError("Input geometries must have a CRS set for this calculation")
    if not s.crs.is_geographic:
        return s.to_crs(s.crs.geodetic_crs)
    return s


def _missing_and_empty(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import shapely

    missing = shapely.is_missing(arr)
    empty = np.zeros(len(arr), dtype=bool)
    empty[~missing] = shapely.is_empty(arr[~missing])
    return missing, empty


def _crs_central_meridian(crs: Any) -> float:
    from pyproj import CRS

    c = CRS.from_user_input(crs)
    if c.coordinate_operation is not None:
        for p in c.coordinate_operation.params:
            name = p.name.lower()
            if "longitude" in name and any(k in name for k in ("origin", "center", "centre")):
                return float(p.value)
    return 0.0


def _geodesic_area_pyproj(s: geopandas.GeoSeries) -> np.ndarray:
    """Compute ellipsoidal geodesic polygon areas (m²) via ``pyproj.Geod``."""
    import itertools

    import shapely

    geod = s.crs.get_geod()
    arr = s.to_numpy()
    parts, index = shapely.get_parts(arr, return_index=True)
    is_multi = shapely.get_type_id(parts) >= shapely.GeometryType.MULTIPOINT
    while is_multi.any():
        sub_parts, sub_index = shapely.get_parts(parts[is_multi], return_index=True)
        parts = np.concatenate([parts[~is_multi], sub_parts])
        index = np.concatenate([index[~is_multi], index[is_multi][sub_index]])
        is_multi = shapely.get_type_id(parts) >= shapely.GeometryType.MULTIPOINT

    is_polygon = shapely.get_type_id(parts) == shapely.GeometryType.POLYGON
    polygon_index = index[is_polygon]
    rings, ring_polygon = shapely.get_rings(parts[is_polygon], return_index=True)
    if len(rings) == 0:
        out = np.zeros(len(arr), dtype="float64")
        out[shapely.is_missing(arr)] = np.nan
        return out

    coords, ring_coords = shapely.get_coordinates(rings, return_index=True)

    ring_start = np.r_[0, np.cumsum(np.bincount(ring_coords, minlength=len(rings)))]
    ring_area = np.zeros(len(rings), dtype="float64")
    for i, (start, end) in enumerate(itertools.pairwise(ring_start)):
        lons, lats = coords[start:end, 0], coords[start:end, 1]
        ring_area[i] = abs(geod.polygon_area_perimeter(lons, lats)[0])

    is_exterior = np.ones(len(rings), dtype=bool)
    is_exterior[1:] = ring_polygon[1:] != ring_polygon[:-1]
    polygon_area = np.bincount(
        ring_polygon,
        weights=np.where(is_exterior, ring_area, -ring_area),
        minlength=len(polygon_index),
    )

    res = np.bincount(polygon_index, weights=polygon_area, minlength=len(arr)).astype(
        "float64", copy=False
    )
    res[shapely.is_missing(arr)] = np.nan
    return res


def area(
    g: geopandas.GeoDataFrame | geopandas.GeoSeries,
    *,
    method: Any = None,
) -> pandas.Series:
    """Compute areas of geometries in `g` (units: m²).

    By default, uses the current ``area_method`` option (defaults to
    ``'EPSG:6933'``, WGS 84 / NSIDC EASE-Grid 2.0 Global, equal-area;
    see :func:`tams.set_options`).

    Parameters
    ----------
    g
        GeoDataFrame or GeoSeries of geometries.
    method : str, int, or pyproj.CRS, optional
        Override the ``area_method`` option for this call.
        Accepts any CRS accepted by :meth:`pyproj.crs.CRS.from_user_input`
        (meter-based projected CRS expected), ``'geodesic'`` (ellipsoidal
        geodesic on the CRS ellipsoid via GeoPandas ``geodesic_calculation``
        when available or :class:`pyproj.Geod`), ``'spherely'``
        (spherical area via the optional `spherely` package), or ``'none'``
        to compute planar areas directly in `g`'s :attr:`~geopandas.GeoSeries.crs`
        without reprojecting (suppressing GeoPandas' geographic-CRS warning).

    Returns
    -------
    :
        Series of areas in m² (or native/projected CRS squared units) with the
        same index as `g`. Missing geometries yield ``NaN``.

    Notes
    -----
    .. versionadded:: 0.2.0
    """
    import geopandas as gpd
    import pandas as pd
    import shapely

    from .options import _resolve_geo_method

    s = g.geometry if isinstance(g, gpd.GeoDataFrame) else g
    if s.empty:
        return pd.Series([], index=s.index, dtype="float64")

    if isinstance(method, str) and method.lower() == "none":
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=UserWarning,
                message=r"Geometry is in a geographic CRS\. Results from 'area' are likely incorrect\.",
            )
            return s.area

    m = _resolve_geo_method(method, kind="area")

    if m == "geodesic":
        s_geo = _ensure_geographic(s)
        if getattr(gpd.options, "geodesic_calculation", False):
            # GeoPandas geodesic option for area and length is in main (8619b68, Dec 2026), not in 1.2.x yet
            return s_geo.area.astype("float64", copy=False)
        return pd.Series(_geodesic_area_pyproj(s_geo), index=s.index, dtype="float64")

    if m == "spherely":
        spherely = _import_spherely()
        s_geo = _ensure_geographic(s)
        arr = s_geo.to_numpy()
        missing, empty = _missing_and_empty(arr)
        valid = ~(missing | empty)

        out = np.zeros(len(arr), dtype="float64")
        out[missing] = np.nan
        if valid.any():
            geogs = spherely.from_wkb(shapely.to_wkb(arr[valid]))
            out[valid] = spherely.area(geogs)
        return pd.Series(out, index=s.index, dtype="float64")

    return s.to_crs(m).area


def distance(
    a: geopandas.GeoDataFrame | geopandas.GeoSeries,
    b: geopandas.GeoDataFrame | geopandas.GeoSeries | shapely.Geometry,
    *,
    method: Any = None,
    align: bool = True,
) -> pandas.Series:
    """Compute elementwise distances between geometries in `a` and `b` (units: m).

    By default, uses the current ``distance_method`` option (defaults to
    ``'geodesic'``, ellipsoidal geodesic via :class:`pyproj.Geod`;
    see :func:`tams.set_options`).
    If ``distance_method`` is ``None``, the current ``area_method`` is used.

    Parameters
    ----------
    a
        GeoDataFrame or GeoSeries of geometries.
    b : GeoDataFrame, GeoSeries, or Shapely geometry
        Other geometries (or a single Shapely geometry to broadcast against `a`).
    method : str, int, or pyproj.CRS, optional
        Override the ``distance_method`` option for this call.
        Accepts ``'geodesic'`` (ellipsoidal geodesic via :class:`pyproj.Geod`;
        currently supports :class:`~shapely.Point` geometries only),
        ``'spherely'`` (spherical distance via the optional `spherely` package),
        any CRS accepted by :meth:`pyproj.crs.CRS.from_user_input`, or ``'none'``
        to compute planar distances directly in `a`'s :attr:`~geopandas.GeoSeries.crs`
        without reprojecting (suppressing GeoPandas' geographic-CRS warning).
    align
        If ``True`` (default) and `b` is a GeoDataFrame or GeoSeries, align `a`
        and `b` on their indices before computing distances (matching
        :meth:`geopandas.GeoSeries.distance`).

    Returns
    -------
    :
        Series of distances in meters (or native/projected CRS units).
        Missing or empty geometries yield ``NaN``.

    Notes
    -----
    .. versionadded:: 0.2.0
    """
    import geopandas as gpd
    import pandas as pd
    import shapely

    from .options import _resolve_geo_method

    sa = a.geometry if isinstance(a, gpd.GeoDataFrame) else a
    b_is_series = isinstance(b, (gpd.GeoDataFrame, gpd.GeoSeries))
    sb: geopandas.GeoSeries | None = None
    if b_is_series:
        sb = b.geometry if isinstance(b, gpd.GeoDataFrame) else b
        if align:
            sa, sb = sa.align(sb)
        elif len(sa) != len(sb):
            raise ValueError(f"Lengths must match when `align=False` (got {len(sa)} and {len(sb)})")

    if sa.empty:
        return pd.Series([], index=sa.index, dtype="float64")

    skip_crs = isinstance(method, str) and method.lower() == "none"
    m = None if skip_crs else _resolve_geo_method(method, kind="distance")

    if not b_is_series and (b is None or b.is_empty):
        return pd.Series(np.nan, index=sa.index, dtype="float64")

    if skip_crs:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=UserWarning,
                message=r"Geometry is in a geographic CRS\. Results from 'distance' are likely incorrect\.",
            )
            return sa.distance(sb, align=align) if sb is not None else sa.distance(b)

    if m in {"geodesic", "spherely"}:
        sa_geo = _ensure_geographic(sa)
        arr_a = sa_geo.to_numpy()
        bad_a = np.logical_or(*_missing_and_empty(arr_a))

        if sb is not None:
            sb_geo = _ensure_geographic(sb)
            if sb_geo.crs != sa_geo.crs:
                sb_geo = sb_geo.to_crs(sa_geo.crs)
            arr_b = sb_geo.to_numpy()
            bad_b = np.logical_or(*_missing_and_empty(arr_b))
            valid = ~(bad_a | bad_b)
            b_geom = None
        else:
            b_geom = (
                b
                if sa.crs.is_geographic
                else gpd.GeoSeries([b], crs=sa.crs).to_crs(sa_geo.crs).iloc[0]
            )
            arr_b = None
            valid = ~bad_a

        out = np.full(len(arr_a), np.nan, dtype="float64")
        if m == "geodesic":
            non_point_msg = (
                "Geodesic distance currently supports Point geometries only; "
                "use a projected CRS or method='spherely' for other geometry types."
            )
            if valid.any():
                va = arr_a[valid]
                vb = arr_b[valid] if arr_b is not None else np.array([b_geom], dtype=object)
                if not (
                    (shapely.get_type_id(va) == shapely.GeometryType.POINT).all()
                    and (shapely.get_type_id(vb) == shapely.GeometryType.POINT).all()
                ):
                    raise NotImplementedError(non_point_msg)
                x1, y1 = shapely.get_x(va), shapely.get_y(va)
                if arr_b is not None:
                    x2, y2 = shapely.get_x(vb), shapely.get_y(vb)
                else:
                    x2 = np.full(va.shape, float(shapely.get_x(b_geom)), dtype="float64")
                    y2 = np.full(va.shape, float(shapely.get_y(b_geom)), dtype="float64")
                geod = sa_geo.crs.get_geod()
                if len(va) == 1:
                    _, _, dist = geod.inv(float(x1[0]), float(y1[0]), float(x2[0]), float(y2[0]))
                else:
                    _, _, dist = geod.inv(x1, y1, x2, y2)
                out[valid] = dist
            elif b_geom is not None and shapely.get_type_id(b_geom) != shapely.GeometryType.POINT:
                raise NotImplementedError(non_point_msg)
        else:
            spherely = _import_spherely()
            if valid.any():
                ga = spherely.from_wkb(shapely.to_wkb(arr_a[valid]))
                gb = (
                    spherely.from_wkb(shapely.to_wkb(arr_b[valid]))
                    if arr_b is not None
                    else spherely.from_wkb(shapely.to_wkb(b_geom))
                )
                out[valid] = spherely.distance(ga, gb)

        return pd.Series(out, index=sa.index, dtype="float64")

    if sb is not None:
        return sa.to_crs(m).distance(sb.to_crs(m), align=align)
    b_proj = gpd.GeoSeries([b], crs=sa.crs).to_crs(m).iloc[0]
    return sa.to_crs(m).distance(b_proj)


def centroid(
    g: geopandas.GeoDataFrame | geopandas.GeoSeries,
    *,
    method: Any = None,
) -> geopandas.GeoSeries:
    """Compute antimeridian-aware centroids of geometries in `g`.

    Geometries split across the antimeridian are temporarily reunited via
    :func:`reunite_antimeridian` before computing centroids, with resulting
    longitudes wrapped back into ``[-180, 180)``.

    Parameters
    ----------
    g
        GeoDataFrame or GeoSeries of geometries.
    method : str, int, or pyproj.CRS, optional
        Projected CRS or method used to compute centroids before transforming
        back to `g`'s :attr:`~geopandas.GeoSeries.crs`.
        By default (``None``), uses the current ``area_method`` option
        (defaults to ``'EPSG:6933'``; see :func:`tams.set_options`); when
        ``'geodesic'``, falls back to ``'EPSG:6933'`` (global equal-area),
        and when ``'spherely'``, uses ``spherely.centroid``.
        Pass ``'none'`` to compute centroids directly in `g`'s
        :attr:`~geopandas.GeoSeries.crs` without reprojecting
        (suppressing GeoPandas' geographic-CRS warning).

    Returns
    -------
    :
        GeoSeries of :class:`~shapely.Point` centroids with the same index and CRS as `g`.

    Notes
    -----
    .. versionadded:: 0.2.0
    """
    import geopandas as gpd
    import shapely
    from shapely import Point, affinity

    from .options import _resolve_geo_method

    s = g.geometry if isinstance(g, gpd.GeoDataFrame) else g
    if s.empty:
        return gpd.GeoSeries([], index=s.index, crs=s.crs)

    skip_crs = isinstance(method, str) and method.lower() == "none"
    crs: Any = None
    if not skip_crs:
        crs = _resolve_geo_method(method, kind="area")
        if crs == "geodesic":
            crs = "EPSG:6933"
        elif crs == "spherely":
            spherely = _import_spherely()
            crs0 = s.crs
            s_geo = _ensure_geographic(s)
            arr = s_geo.to_numpy()
            missing, empty = _missing_and_empty(arr)
            valid = ~(missing | empty)

            out = np.empty(len(arr), dtype=object)
            out[missing] = None
            out[empty] = Point()
            if valid.any():
                geogs = spherely.from_wkb(shapely.to_wkb(arr[valid]))
                cen_geogs = spherely.centroid(geogs)
                out[valid] = shapely.points(
                    spherely.get_x(cen_geogs),
                    spherely.get_y(cen_geogs),
                )
            cen = gpd.GeoSeries(out, index=s.index, crs=s_geo.crs)
            return cen.to_crs(crs0) if crs0 is not None and crs0 != s_geo.crs else cen

    if s.crs is not None and not s.crs.is_geographic:
        return s.centroid if skip_crs else s.to_crs(crs).centroid.to_crs(s.crs)

    reunited_list = [reunite_antimeridian(geom) if geom is not None else None for geom in s]
    is_reunited = [r is not orig for r, orig in zip(reunited_list, s)]

    shift_x = 0.0
    if skip_crs:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=UserWarning,
                message=r"Geometry is in a geographic CRS\. Results from 'centroid' are likely incorrect\.",
            )
            cen = gpd.GeoSeries(reunited_list, index=s.index, crs=s.crs).centroid
    else:
        crs0 = s.crs
        if not any(is_reunited):
            return s.to_crs(crs).centroid.to_crs(crs0)

        # Shift reunited geometries by -180° when the projection's central meridian is near 0°
        # so ±180° sits at 0° before projecting (avoiding PROJ longitude wrapping at ±180°).
        # Skip the shift for ±180°-centered CRSs where 180° is already the central meridian.
        shift_x = -180.0 if abs(_crs_central_meridian(crs)) <= 90.0 else 0.0
        work = [
            affinity.translate(r, xoff=shift_x) if (flag and shift_x != 0.0) else r
            for r, flag in zip(reunited_list, is_reunited)
        ]
        cen = gpd.GeoSeries(work, index=s.index, crs=crs0).to_crs(crs).centroid.to_crs(crs0)

    if any(is_reunited):
        xoff = -shift_x
        cen = gpd.GeoSeries(
            [
                (
                    Point(((pt.x + xoff + 180.0) % 360.0) - 180.0, pt.y)
                    if (flag and pt is not None and not pt.is_empty)
                    else pt
                )
                for pt, flag in zip(cen, is_reunited)
            ],
            index=s.index,
            crs=s.crs,
        )

    return cen


def sort_ew(cs: geopandas.GeoDataFrame) -> geopandas.GeoDataFrame:
    """Sort the frame east to west descending, using the centroid lon value."""
    # TODO: optional reset_index ?
    return (
        cs.assign(x=centroid(cs, method="none").x)
        .sort_values("x", ascending=False)
        .drop(columns="x")
    )


def cmap_section(
    cmap: str | Colormap,
    start: float = 0.0,
    stop: float = 1.0,
    num: int = 256,
) -> Colormap:
    """Sample a portion of a colormap to make a new one.

    Parameters
    ----------
    cmap : str or Colormap
        Input colormap name or object.
    start, stop
        Normalized bounds in ``[0, 1]`` with ``start < stop``.
    num
        Number of color samples in the new colormap.

    Returns
    -------
    Colormap
        New :class:`~matplotlib.colors.ListedColormap` sampled from `cmap`.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    if not 0 <= start < stop <= 1:
        raise ValueError(
            "invalid start/stop values. "
            "Must be in [0, 1] and start < stop "
            f"(got {start=}, {stop=})."
        )

    cmap_ = plt.get_cmap(cmap)

    base_name = getattr(cmap_, "name", "cmap")

    return ListedColormap(
        cmap_(np.linspace(start, stop, num)),
        name=f"{base_name}_{start}_{stop}",
    )


def plot_tracked(
    cs: geopandas.GeoDataFrame,
    *,
    alpha: float = 0.25,
    background: str = "countries",
    label: str = "id",
    add_colorbar: bool = False,
    cmap: str | Colormap | None = None,
    cbar_kwargs: dict | None = None,
    ax: Axes | GeoAxes | None = None,
    size: float = 4,
    aspect: float | None = None,
) -> None:
    """Plot CEs at a range of times (colors) with CE group ID (MCS ID) identified.

    Parameters
    ----------
    cs
        Tracked CEs (with MCS ID column).
    alpha
        Alpha applied when plotting the CEs.
    background : {"map", "countries", "none"}
        "map" uses Mercator projection Cartopy's stock image.
        "countries" uses Mercator projection and adds Cartopy coastlines and country borders.
        "none" plots without projection or background.
        This setting is only relevant if `ax` is not provided.
    label : {"id", "none"}
        "id": label each CE with its MCS ID.
        "none": don't label CEs.
    add_colorbar
        Add colorbar with time info.
        Only allowed if there is more than one unique time.
    cmap : str or Colormap, optional
        Colormap, used to indicate the time of each CE
        relative to the min and max time in the frame.
        The default is the 0.2--0.85 section of ``'GnBu'`` (using :func:`cmap_section`),
        such that the earliest CEs are light green.
        Note that the upper bound will be used if there is only one unique time.
    cbar_kwargs
        Keyword arguments to pass to ``plt.colorbar``.
    ax : Axes or GeoAxes, optional
        Axes to plot on. If not provided, a new figure is created.
        The figure size used is ``(size * aspect, size)``.
    size
        Height of the figure (in inches) if `ax` is not provided.
    aspect
        Figure width : height.
        If not provided, it is estimated using the ``total_bounds`` of `cs`.

    Notes
    -----
    .. versionchanged:: 0.2.0
       Access via the top-level :mod:`tams` namespace (:func:`tams.plot_tracked`) is deprecated;
       use :func:`tams.util.plot_tracked` instead.
    """

    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib import patheffects

    valid_backgrounds = {"map", "countries", "none"}
    if background not in valid_backgrounds:
        raise ValueError(f"`background` must be one of {valid_backgrounds}")

    valid_labels = {"id", "none"}
    if label not in valid_labels:
        raise ValueError(f"`label` must be one of {valid_labels}")

    if aspect is None:
        # TODO: maybe better to use `.envelope`
        x0, y0, x1, y1 = cs.total_bounds
        aspect = (x1 - x0) / (y1 - y0)
        # ^ estimate for controlling figure size like in xarray
        # https://xarray.pydata.org/en/stable/user-guide/plotting.html#controlling-the-figure-size

    blob_kwargs = dict(alpha=alpha, lw=1.5)
    text_kwargs = dict(
        fontsize=14,
        zorder=10,
        path_effects=[patheffects.withStroke(linewidth=2, foreground="0.2")],
    )
    if ax is None:
        if background in {"map", "countries"}:
            try:
                import cartopy.crs as ccrs
            except ImportError as e:
                raise RuntimeError("cartopy required") from e

            proj = ccrs.Mercator()
            fig = plt.figure(figsize=(size * aspect, size))
            ax = fig.add_subplot(projection=proj)
            if TYPE_CHECKING:
                assert isinstance(ax, GeoAxes)
            ax.set_extent([x0, x1, y0, y1])
            ax.gridlines(draw_labels=True)

            if background == "map":
                # TODO: a more high-res image
                ax.stock_img()
            else:  # countries
                import cartopy.feature as cfeature

                ax.add_feature(cfeature.BORDERS, linewidth=0.7, edgecolor="0.3")
                ax.coastlines()

        else:  # none
            _, ax = plt.subplots()

            ax.set(xlabel="lon [°E]", ylabel="lat [°N]")

    try:
        import cartopy.crs as ccrs
        from cartopy.mpl.geoaxes import GeoAxes
    except ImportError:
        pass
    else:
        if isinstance(ax, GeoAxes):
            tran = ccrs.PlateCarree()

            blob_kwargs.update(transform=tran)
            text_kwargs.update(transform=tran)

    t = pd.Series(sorted(cs.time.unique()))
    tmin, tmax = t.iloc[0], t.iloc[-1]
    dt = t.diff().min()
    if tmin == tmax and add_colorbar:
        raise ValueError("adding colorbar when there is only one unique time is not supported")

    if cmap is None:
        cmap = cmap_section("GnBu", 0.2, 0.85)

    cmap_obj = plt.get_cmap(cmap)

    def get_color(t_):
        if tmin == tmax:
            return cmap_obj(1.0)
        else:
            x = (t_ - tmin) / (tmax - tmin)
            return cmap_obj(x)

    # Plot blobs at each time
    for t_, g in cs.groupby("time"):
        color = get_color(t_)
        blob_kwargs.update(facecolor=color, edgecolor=color)
        text_kwargs.update(color=color)

        g.plot(ax=ax, **blob_kwargs)

        # Label blobs with assigned ID
        if label == "id":
            cen = centroid(g, method="none")
            for id_, x, y in zip(g.mcs_id, cen.x, cen.y):
                ax.text(x, y, id_, **text_kwargs)  # type: ignore[arg-type]

    if add_colorbar:
        import matplotlib as mpl

        cbar_kwargs_default = {
            "orientation": "horizontal",
            "label": f"hours since {cs.time.min():%Y-%m-%d %H:%M}",
            "shrink": 0.7,
            "aspect": 40,
        }
        if cbar_kwargs is None:
            cbar_kwargs = {}
        cbar_kwargs = {**cbar_kwargs_default, **cbar_kwargs}

        cmap = mpl.colors.ListedColormap([get_color(t_) for t_ in t])
        hours = ((t - tmin).dt.total_seconds() / 3600).values
        hours = np.append(hours, hours[-1] + dt.total_seconds() / 3600)
        m = mpl.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.BoundaryNorm(hours, cmap.N))
        plt.colorbar(m, ax=ax, **cbar_kwargs)


def _plot_tracked_deprecated(*args, **kwargs):
    """Plot CEs at a range of times (colors) with CE group ID (MCS ID) identified.

    .. deprecated:: 0.2.0
       Use :func:`tams.util.plot_tracked` instead.
    """
    warnings.warn(
        "`tams.plot_tracked` is deprecated and will be removed from the top-level "
        "`tams` namespace in a future version. Use `tams.util.plot_tracked` instead.",
        FutureWarning,
        stacklevel=2,
    )
    return plot_tracked(*args, **kwargs)


def the_unique(s: pandas.Series | pandas.Index, *, dropna: bool = False) -> Any:
    """Return the single unique value in `s`, or raise :class:`ValueError`.

    Parameters
    ----------
    s
        Series or Index expected to contain exactly one unique value.
    dropna
        If ``True``, drop null values before checking uniqueness.
        Default is ``False`` (matching :meth:`pandas.Series.unique`).

    Returns
    -------
    :data:`~typing.Any`
        The single unique value in `s`.

    Raises
    ------
    ValueError
        If `s` has zero unique values (empty, or all null when ``dropna=True``)
        or more than one unique value.

    Notes
    -----
    .. versionchanged:: 0.2.0
       Promoted from private ``_the_unique`` and added the ``dropna`` parameter.
    """
    if dropna:
        s = s.dropna()
    u = s.unique()
    n = len(u)
    if n == 1:
        return u[0]
    if n == 0:
        detail = "empty after dropping nulls" if dropna else "empty"
        raise ValueError(f"expected 1 unique value, got 0 ({detail})")
    preview = f"{u[:3].tolist()!r}..." if n > 3 else repr(u.tolist())
    raise ValueError(f"expected 1 unique value, got {n}: {preview}")


def get_logger() -> logging.Logger:
    """Get the ``'tams'`` logger."""
    logger = logging.getLogger("tams")

    return logger


def set_logger_level(level: int | str) -> None:
    """Set the logging level for the ``'tams'`` logger.

    Parameters
    ----------
    level
        Logging level, e.g., ``0`` (unset), ``logging.DEBUG``, ``'INFO'``, ``logging.WARNING``.
    """
    logger = get_logger()
    logger.setLevel(level)


def set_logger_handler(
    *,
    stderr: bool = False,
    stdout: bool = False,
    file: str | Path | None = None,
) -> None:
    """Set logging handler(s) for the ``'tams'`` logger.
    By default, resets to no handlers.

    Parameters
    ----------
    stderr
        Log to standard error.
    stdout
        Log to standard output.
    file : str or Path, optional
        Log to this file path.

    Examples
    --------
    To stderr:

    >>> set_logger_handler(stderr=True)

    To file:

    >>> set_logger_handler(file="tams.log")

    Reset to nothing:

    >>> set_logger_handler()
    """
    logger = get_logger()

    if stderr and stdout:
        raise ValueError("only one of `stderr` and `stdout` can be True")

    for h in logger.handlers:
        logger.removeHandler(h)

    fmt_file = "%(levelname)s:%(asctime)s - %(message)s"
    fmt_console = f"%(name)s:{fmt_file}"

    handler: logging.Handler
    if stderr:
        handler = logging.StreamHandler(sys.stderr)
        formatter = logging.Formatter(fmt_console)
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    elif stdout:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(fmt_console)
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    if file is not None:
        handler = logging.FileHandler(file)
        formatter = logging.Formatter(fmt_file)
        handler.setFormatter(formatter)
        logger.addHandler(handler)


def get_worker_logger() -> logging.Logger:
    """Get logger for a worker process, adapting to the joblib backend.

    Special cases:

    * serial execution: the ``'tams'`` logger will be returned, unmodified

      - :func:`get_logger`

    * Dask: the ``'distributed.worker'`` logger will be returned, unmodified

      - ``client.get_worker_logs()``

    * Ray: the ``'ray'`` logger will be returned, unmodified

      - https://docs.ray.io/en/latest/ray-observability/user-guides/configure-logging.html

    Otherwise (joblib loky, multiprocessing, threading backends),
    the ``'tams.worker'`` logger will be returned,
    configured to indicate process and/or thread ID in the log messages,
    and handler/level consistent with the TAMS options.

    Configure Dask or Ray logging beforehand.
    This can be as simple as::

        logging.getLogger('distributed.worker').setLevel(logging.DEBUG)

    or::

        logging.getLogger('ray').setLevel(logging.DEBUG)
    """
    from multiprocessing import current_process
    from threading import current_thread

    # For Dask or Ray, just return their logger,
    # rely on their native logging.
    try:
        from dask.distributed import get_client

        _ = get_client()
        return logging.getLogger("distributed.worker")
    except (ImportError, ValueError):
        pass
    try:
        import ray

        if ray.is_initialized():
            return logging.getLogger("ray")
    except (ImportError, ValueError):
        pass

    # Standard joblib backends or serial execution
    fmt_file = "%(levelname)s:%(asctime)s - %(message)s"
    this_process = current_process()
    this_thread = current_thread()
    if this_process.name != "MainProcess":
        # Joblib process-based (loky or multiprocessing)
        fmt_file = "%(processName)s:" + fmt_file
    elif this_thread.name != "MainThread":
        # Threading
        fmt_file = "%(threadName)s:" + fmt_file
    else:
        # Serial
        return get_logger()

    # For joblib, use worker logger
    logger = logging.getLogger("tams.worker")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    logger.propagate = False

    # Set handler
    handler_setting = os.getenv("TAMS_WORKER_LOGGER_HANDLER", "").strip()
    if handler_setting != "":
        h: logging.Handler
        if handler_setting == "stderr":
            h = logging.StreamHandler(sys.stderr)
            fmt = f"%(name)s:{fmt_file}"
        elif handler_setting == "stdout":
            h = logging.StreamHandler(sys.stdout)
            fmt = f"%(name)s:{fmt_file}"
        else:
            h = logging.FileHandler(handler_setting)
            fmt = fmt_file
        h.setFormatter(logging.Formatter(fmt))
        logger.addHandler(h)

    # Set log level
    level_setting: int | str = os.getenv("TAMS_WORKER_LOGGER_LEVEL", "").strip()
    try:
        level_setting = int(level_setting)
    except ValueError:
        pass
    if level_setting == "":
        logger.setLevel(logging.NOTSET)
    else:
        logger.setLevel(level_setting)

    # Log worker info
    this_pid = os.getpid()
    main_pid = os.getppid()
    logger.debug(f"{this_pid=}, {main_pid=}, {this_process.name=}, {this_thread.name=}")

    return logger
