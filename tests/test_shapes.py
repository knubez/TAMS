"""
Tests for :mod:`tams.shapes`.
"""

import numpy as np
import pytest
from shapely import LineString, MultiPolygon, Point, Polygon

import tams
from tams import shapes
from tams.idealized import Blob


def test_module_export():
    assert tams.shapes is shapes
    assert "shapes" in tams.__all__


@pytest.mark.parametrize(
    "pt",
    [
        (1.0, 2.0),
        [1.0, 2.0],
        np.array([1.0, 2.0]),
        Point(1.0, 2.0),
    ],
)
def test_pointlike_accepted_everywhere(pt):
    assert shapes.make_line(pt, (3, 4)).length == pytest.approx(np.hypot(2, 2))
    assert shapes.make_arc(pt, 2, (0, 90)).is_valid
    assert shapes.make_rectangle(pt, 4, 2).centroid.equals_exact(Point(1, 2), 1e-12)
    assert shapes.make_square(pt, 3).centroid.equals_exact(Point(1, 2), 1e-12)
    assert shapes.make_circle(pt, 2).centroid.equals_exact(Point(1, 2), 1e-12)
    assert shapes.make_ellipse(pt, 4, 2).centroid.equals_exact(Point(1, 2), 1e-12)
    assert shapes.make_sector(pt, 2, (0, 90)).is_valid
    assert shapes.make_cone(pt, 4, 2).is_valid
    assert shapes.make_circle_cone(pt, (4, 2), (0.5, 1.0)).is_valid


def test_make_line():
    line = shapes.make_line((0, 0), (3, 4))
    assert isinstance(line, LineString)
    assert list(line.coords) == [(0.0, 0.0), (3.0, 4.0)]
    assert line.length == pytest.approx(5.0)


def test_make_arc():
    arc = shapes.make_arc((0, 0), 2.0, (0, 90))
    assert isinstance(arc, LineString)
    coords = np.asarray(arc.coords)
    assert len(coords) == 90
    assert np.allclose(np.hypot(coords[:, 0], coords[:, 1]), 2.0)
    assert coords[0] == pytest.approx([2.0, 0.0], abs=1e-12)
    assert coords[-1] == pytest.approx([0.0, 2.0], abs=1e-12)

    # Wrapping when b < a: (25, -25) -> (25, 335), span 310°
    arc_wrap = shapes.make_arc((0, 0), 1.0, (25, -25))
    assert len(arc_wrap.coords) == 310

    # Auto n clipping to [10, 360]
    assert len(shapes.make_arc((0, 0), 1.0, (0, 3)).coords) == 10
    assert len(shapes.make_arc((0, 0), 1.0, (0, 500)).coords) == 360

    # Explicit n
    assert len(shapes.make_arc((0, 0), 1.0, (0, 90), n=5).coords) == 5

    with pytest.raises(ValueError, match="radius must be positive"):
        shapes.make_arc((0, 0), 0, (0, 90))
    with pytest.raises(ValueError, match="radius must be positive"):
        shapes.make_arc((0, 0), -1, (0, 90))
    with pytest.raises(ValueError, match="must differ"):
        shapes.make_arc((0, 0), 1, (45, 45))
    with pytest.raises(ValueError, match="must differ"):
        shapes.make_arc((0, 0), 1, (360, 0))
    with pytest.raises(ValueError, match="must differ"):
        shapes.make_arc((0, 0), 1, (0, -360))
    for bad_range in [(0, np.inf), (0, -np.inf), (np.nan, 90)]:
        with pytest.raises(ValueError, match="must be finite"):
            shapes.make_arc((0, 0), 1, bad_range)
    with pytest.raises(ValueError, match="n must be at least 2"):
        shapes.make_arc((0, 0), 1, (0, 90), n=1)


def test_make_rectangle_and_square():
    rect = shapes.make_rectangle((1, -2), 4, 2)
    assert isinstance(rect, Polygon)
    assert rect.bounds == pytest.approx((-1, -3, 3, -1))
    assert rect.area == pytest.approx(8.0)

    rect90 = shapes.make_rectangle((0, 0), 4, 2, angle=90)
    assert rect90.bounds == pytest.approx((-1, -2, 1, 2))
    assert rect90.area == pytest.approx(8.0)

    sq = shapes.make_square((0, 0), 2)
    assert sq.bounds == pytest.approx((-1, -1, 1, 1))
    assert sq.area == pytest.approx(4.0)

    sq45 = shapes.make_square((0, 0), 2, angle=45)
    assert sq45.area == pytest.approx(4.0)
    assert sq45.bounds == pytest.approx((-np.sqrt(2), -np.sqrt(2), np.sqrt(2), np.sqrt(2)))

    # Validation (including former precedence bug where width > 0 and height <= 0 passed)
    for w, h in [(0, 2), (-1, 2), (2, 0), (2, -1), (-1, -1)]:
        with pytest.raises(ValueError, match="width and height must be positive"):
            shapes.make_rectangle((0, 0), w, h)
    for w in (0, -2):
        with pytest.raises(ValueError, match="width must be positive"):
            shapes.make_square((0, 0), w)


def test_make_circle():
    c_pos = shapes.make_circle((0, 0), 2.0)
    c_rad = shapes.make_circle((0, 0), radius=2.0)
    c_dia = shapes.make_circle((0, 0), diameter=4.0)

    assert c_pos.equals(c_rad)
    assert c_pos.equals(c_dia)
    assert c_pos.bounds == pytest.approx((-2.0, -2.0, 2.0, 2.0))
    assert len(c_pos.exterior.coords) == 4 * 16 + 1
    assert c_pos.area == pytest.approx(np.pi * 4.0, rel=1e-2)

    c_fine = shapes.make_circle((0, 0), 2.0, quad_segs=64)
    assert len(c_fine.exterior.coords) == 4 * 64 + 1
    assert c_fine.area == pytest.approx(np.pi * 4.0, rel=2e-4)

    with pytest.raises(ValueError, match="Specify exactly one"):
        shapes.make_circle((0, 0))
    with pytest.raises(ValueError, match="Specify exactly one"):
        shapes.make_circle((0, 0), 2.0, diameter=4.0)
    with pytest.raises(ValueError, match="must be positive"):
        shapes.make_circle((0, 0), -1.0)
    with pytest.raises(ValueError, match="must be positive"):
        shapes.make_circle((0, 0), diameter=0.0)
    with pytest.raises(ValueError, match="quad_segs must be at least 1"):
        shapes.make_circle((0, 0), 1.0, quad_segs=0)


def test_make_ellipse_and_parity():
    e_full = shapes.make_ellipse((0, 0), 4, 2)
    e_half = shapes.make_ellipse((0, 0), 2, 1, half=True)
    assert e_full.equals(e_half)
    assert e_full.bounds == pytest.approx((-2, -1, 2, 1))
    assert len(e_full.exterior.coords) == 4 * 16 + 1
    assert e_full.area == pytest.approx(np.pi * 2.0 * 1.0, rel=1e-2)

    e_fine = shapes.make_ellipse((0, 0), 4, 2, quad_segs=64)
    assert len(e_fine.exterior.coords) == 4 * 64 + 1
    assert e_fine.area == pytest.approx(np.pi * 2.0 * 1.0, rel=2e-4)

    e_rot = shapes.make_ellipse((0, 0), 4, 2, angle=90)
    assert e_rot.bounds == pytest.approx((-1, -2, 1, 2))

    # Circular fast-path matches make_circle
    e_cir = shapes.make_ellipse((1, 2), 4, 4, angle=30)
    assert e_cir.equals(shapes.make_circle((1, 2), 2))

    # Exact parity with Blob.polygon and Ellipse.to_polygon
    blob = Blob(center=(1.5, -2.5), width=6.0, height=2.0, angle=25.0)
    ell = tams.Ellipse(center=(1.5, -2.5), width=6.0, height=2.0, angle=25.0)
    direct = shapes.make_ellipse((1.5, -2.5), 6.0, 2.0, angle=25.0)
    assert blob.polygon.equals_exact(direct, 1e-12)
    assert ell.to_polygon().equals_exact(direct, 1e-12)

    with pytest.raises(ValueError, match="width and height must be positive"):
        shapes.make_ellipse((0, 0), 2, 0)
    with pytest.raises(ValueError, match="quad_segs must be at least 1"):
        shapes.make_ellipse((0, 0), 2, 1, quad_segs=0)


def test_make_sector():
    sec = shapes.make_sector((0, 0), 2.0, (0, 90))
    assert isinstance(sec, Polygon)
    assert sec.is_valid
    assert sec.area == pytest.approx(0.25 * np.pi * 4.0, rel=1e-3)
    assert sec.bounds == pytest.approx((0.0, 0.0, 2.0, 2.0))

    # Angle wrap: (330, 30) -> (330, 390), 60° sector
    sec_wrap = shapes.make_sector((0, 0), 3.0, (330, 30))
    assert sec_wrap.is_valid
    assert sec_wrap.area == pytest.approx((60 / 360) * np.pi * 9.0, rel=1e-3)

    # Full 360° sector -> full disk without interior slit
    full = shapes.make_sector((0, 0), 2.0, (0, 360))
    assert full.is_valid
    assert len(full.interiors) == 0
    assert full.area == pytest.approx(np.pi * 4.0, rel=1e-3)
    assert (0.0, 0.0) not in list(full.exterior.coords)

    with pytest.raises(ValueError, match="must differ"):
        shapes.make_sector((0, 0), 2.0, (10, 10))
    with pytest.raises(ValueError, match="must differ"):
        shapes.make_sector((0, 0), 2.0, (0, -360))
    with pytest.raises(ValueError, match="must be finite"):
        shapes.make_sector((0, 0), 2.0, (0, -np.inf))
    with pytest.raises(ValueError, match="<= 360"):
        shapes.make_sector((0, 0), 2.0, (0, 400))
    with pytest.raises(ValueError, match="radius must be positive"):
        shapes.make_sector((0, 0), -1.0, (0, 90))


def test_make_cone():
    # Flat cap -> exact isosceles triangle
    tri = shapes.make_cone((0, 0), 10.0, 5.0, cap_radius=np.inf)
    assert isinstance(tri, Polygon)
    assert tri.is_valid
    assert tri.area == pytest.approx(0.5 * 10.0 * 5.0)
    assert tri.bounds == pytest.approx((0.0, -2.5, 10.0, 2.5))

    # Default cap_radius = hypot(h, w/2) -> circular sector centered on apex
    sec_cone = shapes.make_cone((0, 0), 10.0, 5.0)
    assert sec_cone.is_valid
    hyp = np.hypot(10.0, 2.5)
    half_angle = np.arctan2(2.5, 10.0)
    assert sec_cone.area == pytest.approx(half_angle * hyp**2, rel=1e-3)

    # Semicircle cap (cap_radius == width / 2)
    semi = shapes.make_cone((0, 0), 10.0, 5.0, cap_radius=2.5)
    assert semi.is_valid
    assert semi.area == pytest.approx(0.5 * 10.0 * 5.0 + 0.5 * np.pi * 2.5**2, rel=1e-2)
    assert semi.bounds[2] == pytest.approx(12.5, abs=1e-3)

    # Rotation
    tri90 = shapes.make_cone((0, 0), 10.0, 5.0, angle=90, cap_radius=np.inf)
    assert tri90.bounds == pytest.approx((-2.5, 0.0, 2.5, 10.0))

    # Large meter-scale coordinates (verifies direct polygon construction vs polygonize)
    big = shapes.make_cone((1_234_567.0, 2_345_678.0), 500_000.0, 200_000.0)
    assert big.is_valid
    assert big.area > 0

    with pytest.raises(ValueError, match="height and width must be positive"):
        shapes.make_cone((0, 0), -1, 5)
    with pytest.raises(ValueError, match="height and width must be positive"):
        shapes.make_cone((0, 0), 10, 0)
    with pytest.raises(ValueError, match="cap_radius .* is too small"):
        shapes.make_cone((0, 0), 10, 5, cap_radius=2.0)
    with pytest.raises(ValueError, match="cap_radius .* is too small"):
        shapes.make_cone((0, 0), 10, 5, cap_radius=float("nan"))


def test_make_circle_cone():
    cone = shapes.make_circle_cone((0, 0), (-10, 0), (0.2, 3.0))
    assert isinstance(cone, Polygon)
    assert cone.is_valid
    assert cone.bounds == pytest.approx((-13.0, -3.0, 0.2, 3.0))

    # Pointed tip (r1 == 0)
    pointed = shapes.make_circle_cone((0, 0), (10, 0), (0, 2.0))
    assert pointed.is_valid
    assert pointed.bounds[0] == pytest.approx(0.0)
    assert pointed.bounds[2] == pytest.approx(12.0)

    # Uniform capsule (scalar radii): two semicircles + two straight tangents
    cap = shapes.make_circle_cone((0, 0), (10, 0), 2.0)
    assert cap.is_valid
    assert len(cap.exterior.coords) == 4 * 16 + 2 + 1
    assert cap.area == pytest.approx(10.0 * 4.0 + np.pi * 4.0, rel=1e-2)

    cap_fine = shapes.make_circle_cone((0, 0), (10, 0), 2.0, quad_segs=64)
    assert len(cap_fine.exterior.coords) == 4 * 64 + 2 + 1
    assert cap_fine.area == pytest.approx(10.0 * 4.0 + np.pi * 4.0, rel=2e-4)

    # Coincident centers -> larger circle
    same_pt = shapes.make_circle_cone((1, 2), (1, 2), (1.0, 3.0))
    assert same_pt.equals(shapes.make_circle((1, 2), 3.0))

    with pytest.raises(ValueError, match="radii must be non-negative"):
        shapes.make_circle_cone((0, 0), (5, 0), (0, 0))
    with pytest.raises(ValueError, match="radii must be non-negative"):
        shapes.make_circle_cone((0, 0), (5, 0), (-1, 2))
    with pytest.raises(ValueError, match="2-tuple"):
        shapes.make_circle_cone((0, 0), (5, 0), (1, 2, 3))
    with pytest.raises(ValueError, match="quad_segs must be at least 1"):
        shapes.make_circle_cone((0, 0), (5, 0), (1, 2), quad_segs=0)


def test_split_basic_and_multiple_cutters():
    cir = shapes.make_circle((0, 0), 2.0)
    knife = shapes.make_line((-5, 0), (5, 0))
    parts = shapes.split(cir, knife)
    assert len(parts) == 2
    assert sum(p.area for p in parts) == pytest.approx(cir.area)

    # Arc cutter on cone
    cone = shapes.make_circle_cone((0, 0), (-10, 0), (0.2, 3.0))
    arc_parts = shapes.split(cone, shapes.make_arc((-3, 0), 4, (45, 315)))
    assert len(arc_parts) == 2
    assert sum(p.area for p in arc_parts) == pytest.approx(cone.area)

    # Non-intersecting cutter -> unchanged
    miss = shapes.split(cir, shapes.make_line((10, 0), (10, 5)))
    assert len(miss) == 1
    assert miss[0].area == pytest.approx(cir.area)

    # Iterable of cutters in one call -> 8 non-overlapping quadrants
    outer = shapes.make_ellipse((0, 0), 7, 5.5, half=True)
    inner = shapes.make_ellipse((0, 0), 3, 2.5, half=True)
    l1 = shapes.make_line((-10, -10), (10, 10))
    l2 = shapes.make_line((-10, 10), (10, -10))
    quads = shapes.split(outer, [inner, l1, l2])
    assert len(quads) == 8
    assert sum(p.area for p in quads) == pytest.approx(outer.area)
    for i, a in enumerate(quads):
        for b in quads[i + 1 :]:
            assert a.intersection(b).area == pytest.approx(0.0, abs=1e-12)


def test_split_nested_rings_and_holes():
    # Strictly nested polygon cutter -> inner disk + outer ring (non-overlapping!)
    outer = shapes.make_circle((0, 0), 5.0)
    inner = shapes.make_circle((0, 0), 2.0)
    parts = shapes.split(outer, inner)
    assert len(parts) == 2
    areas = sorted(p.area for p in parts)
    assert areas[0] == pytest.approx(inner.area)
    assert areas[1] == pytest.approx(outer.area - inner.area)
    assert parts[0].intersection(parts[1]).area == pytest.approx(0.0, abs=1e-12)

    # Splitting a polygon that already has a hole:
    donut = outer.difference(inner)
    # 1. Cutter crossing the hole
    halves = shapes.split(donut, shapes.make_line((-6, 0), (6, 0)))
    assert len(halves) == 2
    assert sum(p.area for p in halves) == pytest.approx(donut.area)

    # 2. Cutter NOT touching the hole (offset to x = 3)
    offset_parts = shapes.split(donut, shapes.make_line((3, -6), (3, 6)))
    assert len(offset_parts) == 2
    assert sum(p.area for p in offset_parts) == pytest.approx(donut.area)
    assert any(len(p.interiors) == 1 for p in offset_parts)

    # MultiPolygon input (including an island inside a hole)
    mp = MultiPolygon([shapes.make_square((-5, 0), 2), shapes.make_square((5, 0), 2)])
    mp_parts = shapes.split(mp, shapes.make_line((-10, 0), (10, 0)))
    assert len(mp_parts) == 4
    assert sum(p.area for p in mp_parts) == pytest.approx(mp.area)

    island = shapes.make_circle((0, 0), 1.0)
    mp_island = MultiPolygon([donut, island])
    island_parts = shapes.split(mp_island, shapes.make_line((-6, 0), (6, 0)))
    assert len(island_parts) == 4
    assert sum(p.area for p in island_parts) == pytest.approx(mp_island.area)

    island_offset = shapes.split(mp_island, shapes.make_line((3, -6), (3, 6)))
    assert len(island_offset) == 3
    assert sum(p.area for p in island_offset) == pytest.approx(mp_island.area)

    # Empty polygon
    assert shapes.split(Polygon(), shapes.make_line((0, 0), (1, 1))) == []

    # Invalid type
    with pytest.raises(TypeError, match="Polygon or MultiPolygon"):
        shapes.split(LineString([(0, 0), (1, 1)]), shapes.make_line((0, 1), (1, 0)))
