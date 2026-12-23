"""
Shapely 2-D shape builders and polygon splitting helpers.

All builders operate in a pure 2-D Cartesian plane. To construct real-Earth shapes
in physical units and project them to geographic coordinates (with antimeridian
splitting), pair them with :func:`tams.util.local_crs` and :func:`tams.util.to_geographic`.

See :doc:`the example notebook <examples/shapes>` for demonstrations.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, TypeAlias

import numpy as np

if TYPE_CHECKING:
    import shapely
    from shapely import LineString, MultiPolygon, Polygon

__all__ = (
    "PointLike",
    "make_arc",
    "make_circle",
    "make_circle_cone",
    "make_cone",
    "make_ellipse",
    "make_line",
    "make_rectangle",
    "make_sector",
    "make_square",
    "split",
)

PointLike: TypeAlias = "Iterable[float] | shapely.Point"
"""
A 2 (or 3, technically) element sequence of x, y[, z] coords or a :class:`shapely.Point` instance.

Examples
--------
>>> (0, 0)
>>> [10.5, -2.0]
>>> np.array([1.0, 2.0])
>>> shapely.Point(1.0, 2.0)
"""


def _xy(p: PointLike) -> tuple[float, float]:
    """Extract ``(x, y)`` floats from a :data:`PointLike`."""
    from shapely import Point

    pt = p if isinstance(p, Point) else Point(p)
    return float(pt.x), float(pt.y)


def _normalize_angle_range(angle_range: tuple[float, float]) -> tuple[float, float]:
    """Validate and wrap ``angle_range=(a, b)`` so ``b > a``."""
    from math import ceil

    a, b = angle_range
    if not (np.isfinite(a) and np.isfinite(b)):
        raise ValueError(f"angle_range values must be finite (got {angle_range})")
    if b < a:
        b += 360 * ceil((a - b) / 360)
    if a == b:
        raise ValueError(f"angle_range start and end must differ (got {angle_range})")
    return float(a), float(b)


def make_line(p1: PointLike, p2: PointLike) -> LineString:
    """Return the line connecting two points.

    Parameters
    ----------
    p1, p2
        Start and end points.

    Notes
    -----
    .. versionadded:: 0.2.0
    """
    from shapely import LineString

    return LineString([_xy(p1), _xy(p2)])


def make_arc(
    center: PointLike,
    radius: float,
    angle_range: tuple[float, float],
    *,
    n: int | None = None,
) -> LineString:
    """Make a circular arc for angle ``a -> b`` (degrees, counter-clockwise from +x).

    Parameters
    ----------
    center
        Center of the circle the arc lies on.
    radius
        Circle radius (must be positive).
    angle_range
        Start and end angles ``(a, b)`` in degrees.
        If ``b < a``, multiples of 360° are added to ``b`` so the arc sweeps
        counter-clockwise from ``a`` to ``b``.
    n
        Number of vertices along the arc (at least 2).
        Defaults to the angular span in degrees, clipped to ``[10, 360]``.

    Notes
    -----
    .. versionadded:: 0.2.0
    """
    # Based on https://stackoverflow.com/a/30762727
    from math import ceil

    from shapely import LineString

    if not radius > 0:
        raise ValueError(f"radius must be positive (got {radius})")

    cx, cy = _xy(center)
    a, b = _normalize_angle_range(angle_range)

    if n is None:
        n = int(np.clip(ceil(abs(b - a)), 10, 360))
    elif n < 2:
        raise ValueError(f"n must be at least 2 (got {n})")

    theta = np.deg2rad(np.linspace(a, b, n))
    x = cx + radius * np.cos(theta)
    y = cy + radius * np.sin(theta)

    return LineString(np.column_stack((x, y)))


def make_rectangle(
    center: PointLike,
    width: float,
    height: float,
    *,
    angle: float = 0,
) -> Polygon:
    """Return a rectangle centered on `center` with dimensions `width` and `height`.

    Parameters
    ----------
    center
        Center point.
    width, height
        Rectangle width (along x before rotation) and height (along y before rotation).
        Both must be positive.
    angle
        Counter-clockwise rotation about `center` (degrees).

    See Also
    --------
    shapely.box
        Create an axis-aligned rectangle from corner coordinates.

    Notes
    -----
    .. versionadded:: 0.2.0
    """
    from shapely import Polygon, affinity

    if not (width > 0 and height > 0):
        raise ValueError(f"width and height must be positive (got {width=}, {height=})")

    cx, cy = _xy(center)
    hw, hh = width / 2, height / 2

    poly = Polygon(
        [
            (cx - hw, cy - hh),
            (cx + hw, cy - hh),
            (cx + hw, cy + hh),
            (cx - hw, cy + hh),
        ]
    )
    if angle != 0:
        poly = affinity.rotate(poly, angle=angle, origin=(cx, cy), use_radians=False)

    return poly


def make_square(
    center: PointLike,
    width: float,
    *,
    angle: float = 0,
) -> Polygon:
    """Return a square centered on `center` with side length `width`.

    Parameters
    ----------
    center
        Center point.
    width
        Side length (must be positive).
    angle
        Counter-clockwise rotation about `center` (degrees).

    Notes
    -----
    .. versionadded:: 0.2.0
    """
    if not width > 0:
        raise ValueError(f"width must be positive (got {width})")

    return make_rectangle(center, width, width, angle=angle)


def make_circle(
    center: PointLike,
    radius: float | None = None,
    *,
    diameter: float | None = None,
    quad_segs: int = 16,
) -> Polygon:
    """Return a circle centered on `center`.

    Specify either `radius` (positional or keyword) or `diameter` (keyword).

    Parameters
    ----------
    center
        Center point.
    radius
        Circle radius (must be positive). Mutually exclusive with `diameter`.
    diameter
        Circle diameter (must be positive). Mutually exclusive with `radius`.
    quad_segs
        Number of line segments used to approximate a quarter circle
        (passed to :meth:`shapely.Point.buffer`).

    Notes
    -----
    .. versionadded:: 0.2.0
    """
    from shapely import Point

    if (radius is None) == (diameter is None):
        raise ValueError("Specify exactly one of `radius` or `diameter`.")

    if radius is not None:
        r = radius
    else:
        assert diameter is not None
        r = diameter / 2

    if not r > 0:
        raise ValueError(f"radius/diameter must be positive (got {radius=}, {diameter=})")
    if quad_segs < 1:
        raise ValueError(f"quad_segs must be at least 1 (got {quad_segs})")

    return Point(_xy(center)).buffer(r, quad_segs=quad_segs)


def make_ellipse(
    center: PointLike,
    width: float,
    height: float,
    *,
    angle: float = 0,
    half: bool = False,
    quad_segs: int = 16,
) -> Polygon:
    """Return an ellipse centered on `center`.

    Parameters
    ----------
    center
        Center point.
    width, height
        Ellipse full width (along x before rotation) and height (along y before rotation).
        If `half` is ``True``, interpreted as semi-diameters (half-width and half-height).
        Both must be positive.
    angle
        Counter-clockwise rotation about `center` (degrees).
        For example, ``angle=90`` swaps width and height in the result.
    half
        Whether `width` and `height` are expressed as
        full diameters (``False``, default)
        or semi/half diameters (``True``).
    quad_segs
        Number of line segments used to approximate a quarter ellipse
        (passed to :meth:`shapely.Point.buffer`).

    Notes
    -----
    .. versionadded:: 0.2.0
    """
    # Based on https://gis.stackexchange.com/a/243462
    from shapely import Point, affinity

    if not (width > 0 and height > 0):
        raise ValueError(f"width and height must be positive (got {width=}, {height=})")
    if quad_segs < 1:
        raise ValueError(f"quad_segs must be at least 1 (got {quad_segs})")

    w = 2 * width if half else width
    h = 2 * height if half else height

    c = Point(_xy(center))
    d = min(w, h)
    circle = c.buffer(d / 2, quad_segs=quad_segs)
    if w == h:
        return circle

    return affinity.rotate(
        affinity.scale(circle, xfact=w / d, yfact=h / d, origin=c),
        angle=angle,
        origin=c,
        use_radians=False,
    )


def make_sector(
    center: PointLike,
    radius: float,
    angle_range: tuple[float, float],
    *,
    n: int | None = None,
) -> Polygon:
    """Make a circular sector (wedge) centered on `center`.

    Parameters
    ----------
    center
        Center (apex) of the sector.
    radius
        Sector radius (must be positive).
    angle_range
        Start and end angles ``(a, b)`` in degrees, counter-clockwise from +x.
        If ``b < a``, multiples of 360° are added to ``b``.
        The resulting angular span must satisfy ``0 < span <= 360``.
    n
        Number of vertices along the outer arc (passed to :func:`make_arc`).

    Notes
    -----
    .. versionadded:: 0.2.0
    """
    from shapely import Polygon

    a, b = _normalize_angle_range(angle_range)
    span = b - a
    if span > 360:
        raise ValueError(f"angle_range span must be <= 360 degrees (got {span})")

    arc = make_arc(center, radius, (a, b), n=n)
    if span == 360:
        return Polygon(arc.coords)

    cx, cy = _xy(center)
    return Polygon([(cx, cy), *arc.coords])


def make_cone(
    apex: PointLike,
    height: float,
    width: float,
    *,
    angle: float = 0,
    cap_radius: float | None = None,
    n: int | None = None,
) -> Polygon:
    """Make a pointed cone by combining two straight sides and a circular-arc cap.

    At ``angle=0``, the cone extends along the +x axis from `apex` to
    ``(apex_x + height, apex_y ± width / 2)`` and is closed by a circular arc
    of radius `cap_radius`.

    Compared to :func:`make_circle_cone`:

    * the tip (`apex`) is a point rather than a circle
    * cap curvature is independently controllable from a flat triangle
      (``cap_radius=np.inf``) to a circular sector (default) to a semicircle
      (``cap_radius=width / 2``)

    Parameters
    ----------
    apex
        Base/tip point (opposite the cap).
    height
        Distance from `apex` to the chord connecting the two cap corners
        (height of the inscribed isosceles triangle; must be positive).
    width
        Chord length between the two cap corners
        (base of the inscribed isosceles triangle; must be positive).
    angle
        Counter-clockwise rotation about `apex` (degrees).
    cap_radius
        Radius of the circular arc cap (must be ``>= width / 2``).
        Defaults to ``hypot(height, width / 2)``, which forms a circular sector
        centered on `apex`.
        Pass ``np.inf`` for a flat cap (an isosceles triangle).
    n
        Number of vertices along the cap arc (passed to :func:`make_arc`).
        Ignored when ``cap_radius=np.inf``.

    Notes
    -----
    .. versionadded:: 0.2.0
    """
    from shapely import Polygon, affinity

    if not (height > 0 and width > 0):
        raise ValueError(f"height and width must be positive (got {height=}, {width=})")

    cx, cy = _xy(apex)
    r = width / 2
    if cap_radius is None:
        cap_radius = float(np.hypot(height, r))

    if not cap_radius >= r:
        raise ValueError(
            f"cap_radius ({cap_radius}) is too small given {height=} and {width=} "
            f"(minimum is {r})"
        )

    if np.isinf(cap_radius):
        poly = Polygon([(cx, cy), (cx + height, cy - r), (cx + height, cy + r)])
    else:
        t = float(np.arcsin(min(r / cap_radius, 1.0)))  # half-angle for the cap circle
        c = cap_radius * np.cos(t)
        xc = cx + height - c
        tdeg = float(np.rad2deg(t))
        cap = make_arc((xc, cy), cap_radius, (-tdeg, tdeg), n=n)
        poly = Polygon([(cx, cy), *cap.coords])

    if angle != 0:
        poly = affinity.rotate(poly, angle=angle, origin=(cx, cy), use_radians=False)

    return poly


def make_circle_cone(
    p1: PointLike,
    p2: PointLike,
    radii: float | tuple[float, float],
    *,
    quad_segs: int = 16,
) -> Polygon:
    """Make a tapered cone or capsule as the convex hull of two circles.

    The result resembles an ice-cream cone (when ``r1 != r2``) or a stadium /
    capsule (when ``r1 == r2``).

    Parameters
    ----------
    p1, p2
        Centers of the start and end circles.
    radii
        Radii ``(r1, r2)`` of the circles at `p1` and `p2`, or a single scalar
        radius used for both endpoints (forming a uniform capsule).
        Both radii must be non-negative and at least one must be positive.
        Setting one radius to ``0`` yields a pointed tip tangent to the other circle.
    quad_segs
        Number of line segments used to approximate a quarter circle
        (passed to :meth:`shapely.Point.buffer`).

    Notes
    -----
    .. versionadded:: 0.2.0
    """
    from shapely import GeometryCollection, Point, Polygon

    if isinstance(radii, Iterable):
        r_vals = tuple(float(v) for v in radii)
        if len(r_vals) != 2:
            raise ValueError(f"radii must be a float or 2-tuple (got {len(r_vals)} elements)")
        r1, r2 = r_vals
    else:
        r1 = r2 = float(radii)

    if not (r1 >= 0 and r2 >= 0) or max(r1, r2) <= 0:
        raise ValueError(f"radii must be non-negative with at least one positive (got {(r1, r2)})")
    if quad_segs < 1:
        raise ValueError(f"quad_segs must be at least 1 (got {quad_segs})")

    pt1 = Point(_xy(p1))
    pt2 = Point(_xy(p2))
    g1 = pt1 if r1 == 0 else pt1.buffer(r1, quad_segs=quad_segs)
    g2 = pt2 if r2 == 0 else pt2.buffer(r2, quad_segs=quad_segs)

    cone = GeometryCollection([g1, g2]).convex_hull
    assert isinstance(cone, Polygon), f"expected Polygon, got {type(cone)}"

    return cone


def _extract_cut_lines(geom: shapely.Geometry) -> list[shapely.Geometry]:
    """Extract linear cut geometry from a cutter (taking ``.boundary`` on polygons)."""
    from shapely import GeometryCollection, MultiPolygon, Polygon

    if geom.is_empty:
        return []
    if isinstance(geom, (Polygon, MultiPolygon)):
        return [geom.boundary]
    if isinstance(geom, GeometryCollection):
        out: list[shapely.Geometry] = []
        for sub in geom.geoms:
            out.extend(_extract_cut_lines(sub))
        return out
    return [geom]


def split(
    polygon: Polygon | MultiPolygon,
    cutter: shapely.Geometry | Iterable[shapely.Geometry],
) -> list[Polygon]:
    """Split a polygon (or multipolygon) along one or more cutting geometries.

    Parameters
    ----------
    polygon
        The :class:`~shapely.Polygon` or :class:`~shapely.MultiPolygon` to split.
        Interior holes are preserved in the resulting pieces.
    cutter : Shapely geometry or iterable of Shapely geometry
        Cutting geometry or iterable of geometries (for example,
        :class:`~shapely.LineString` objects from :func:`make_line` or
        :func:`make_arc`, or :class:`~shapely.Polygon` objects whose
        :attr:`~shapely.Polygon.boundary` is used as the cut).

    Returns
    -------
    :
        Non-overlapping :class:`~shapely.Polygon` pieces covering `polygon`.

    Notes
    -----
    .. versionadded:: 0.2.0
    """
    from shapely import Geometry, MultiPolygon, Polygon, union_all
    from shapely.ops import polygonize

    if not isinstance(polygon, (Polygon, MultiPolygon)):
        raise TypeError(f"polygon must be a Polygon or MultiPolygon (got {type(polygon).__name__})")
    if polygon.is_empty:
        return []

    src_polys = list(polygon.geoms) if isinstance(polygon, MultiPolygon) else [polygon]

    cutters: list[shapely.Geometry] = [cutter] if isinstance(cutter, Geometry) else list(cutter)
    cut_lines: list[shapely.Geometry] = []
    for c in cutters:
        cut_lines.extend(_extract_cut_lines(c))

    if not cut_lines:
        return src_polys

    # Union polygon boundaries (including interior rings) with cutting linework and polygonize
    unioned = union_all([polygon.boundary, *cut_lines])
    return [poly for poly in polygonize(unioned) if poly.representative_point().within(polygon)]
