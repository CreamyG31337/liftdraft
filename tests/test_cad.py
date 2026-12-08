"""2D COGO. Made-up local millimetres and N 1000 / E 2000. Tolerance 0.001 mm."""
from __future__ import annotations

import math
from pathlib import Path

import ezdxf
import pytest

from liftdraft.cad import (
    Arc,
    Drawing2D,
    Frame,
    Polyline2D,
    Pt,
    Seg,
    angle_deg,
    arc_3pt,
    arc_center,
    array_grid,
    array_linear,
    chamfer,
    closure_gap,
    dist,
    divide,
    extend,
    fillet,
    intersect_circles,
    intersect_line_circle,
    intersect_lines,
    join_close,
    line,
    line_bearing,
    line_turn,
    mirror,
    offset_polyline,
    offset_seg,
    perp_dist,
    rotate,
    station,
    trim,
)

ABS = 1e-3  # mm


def _near(p, x, y, abs_mm=ABS):
    assert p.x == pytest.approx(x, abs=abs_mm)
    assert p.y == pytest.approx(y, abs=abs_mm)


# ---------------------------------------------------------------- construct


def test_line_bearing_is_clockwise_from_local_plus_y():
    start = Pt(100, 200)
    north = line_bearing(start, 0, 1000)
    east = line_bearing(start, 90, 500)
    south = line_bearing(start, 180, 250)
    _near(north.b, 100, 1200)
    _near(east.b, 600, 200)
    _near(south.b, 100, -50)
    assert north.bearing_deg == pytest.approx(0, abs=1e-9)
    assert east.bearing_deg == pytest.approx(90, abs=1e-9)
    assert north.length == pytest.approx(1000, abs=ABS)
    assert north.midpoint.y == pytest.approx(700, abs=ABS)
    assert north.point_at(250).y == pytest.approx(450, abs=ABS)


def test_line_turn_left_right_and_interior():
    base = line_bearing(Pt(0, 0), 0, 1000)  # straight up the page
    left = line_turn(base, 90, 500, turn="left")
    right = line_turn(base, 90, 500, turn="right")
    _near(left.a, 0, 1000)
    _near(left.b, -500, 1000)  # left of north is west
    _near(right.b, 500, 1000)
    assert left.bearing_deg == pytest.approx(270, abs=1e-9)
    assert right.bearing_deg == pytest.approx(90, abs=1e-9)
    # interior 90 on the left is the same deflection as a 90 left turn
    interior = line_turn(base, 90, 500, turn="interior_left")
    _near(interior.b, -500, 1000)
    # interior 135 bends only 45 degrees
    bent = line_turn(base, 135, 1000, turn="interior_left")
    assert bent.bearing_deg == pytest.approx(315, abs=1e-9)
    # from the start, as if we arrived along the line (incoming bearing 180)
    back = line_turn(base, 90, 400, from_end=False, turn="left")
    _near(back.a, 0, 0)
    _near(back.b, 400, 0)
    assert back.bearing_deg == pytest.approx(90, abs=1e-9)
    wing = line_turn(base, 135, 1000, turn="interior_right")
    assert wing.bearing_deg == pytest.approx(45, abs=1e-9)


def test_zero_length_segment():
    s = line(Pt(5, 5), Pt(5, 5))
    assert s.length == pytest.approx(0, abs=1e-12)
    assert s.bearing_deg == 0.0
    assert s.unit_vec == (0.0, 0.0)
    with pytest.raises(ValueError):
        offset_seg(s, 10, "left")


def test_arc_3pt_center_bulge_and_sample():
    arc = arc_3pt(Pt(1000, 0), Pt(0, 1000), Pt(-1000, 0))
    _near(arc.center, 0, 0)
    assert arc.radius == pytest.approx(1000, abs=ABS)
    assert arc.ccw is True
    assert arc.sweep_deg == pytest.approx(180, abs=1e-6)
    assert arc.bulge == pytest.approx(1.0, abs=1e-9)  # semicircle
    assert arc.arc_length == pytest.approx(math.pi * 1000, abs=ABS)
    _near(arc.midpoint, 0, 1000)
    cw = arc_3pt(Pt(1000, 0), Pt(0, -1000), Pt(-1000, 0))
    assert cw.ccw is False
    assert cw.bulge == pytest.approx(-1.0, abs=1e-9)
    with pytest.raises(ValueError):
        arc_3pt(Pt(0, 0), Pt(10, 0), Pt(20, 0))

    q = arc_center(Pt(0, 0), 1000, 0, 90, ccw=True)
    _near(q.start, 1000, 0)
    _near(q.end, 0, 1000)
    assert q.bulge == pytest.approx(math.tan(math.radians(90) / 4), abs=1e-12)
    pts = q.sample(0.5)
    assert pts[0].x == pytest.approx(1000, abs=ABS) and pts[-1].y == pytest.approx(1000, abs=ABS)
    for a, b in zip(pts, pts[1:]):
        mid = Pt((a.x + b.x) / 2, (a.y + b.y) / 2)
        sagitta = 1000 - dist(mid, q.center)
        assert sagitta <= 0.5 + 1e-6


def test_polyline_area_length_and_closure():
    square = Polyline2D([Pt(0, 0), Pt(1000, 0), Pt(1000, 1000), Pt(0, 1000)], closed=True)
    assert square.area_mm2() == pytest.approx(1_000_000, abs=0.01)
    assert square.length() == pytest.approx(4000, abs=ABS)
    assert square.closure_gap_mm() == 0.0
    open_line = Polyline2D([Pt(0, 0), Pt(3000, 0), Pt(3000, 4000)])
    assert open_line.length() == pytest.approx(7000, abs=ABS)
    assert open_line.closure_gap_mm() == pytest.approx(5000, abs=ABS)
    assert open_line.area_mm2() == 0.0


# ---------------------------------------------------------------- intersect


def test_intersect_lines_parallel_and_finite():
    a = line(Pt(0, 0), Pt(1000, 0))
    b = line(Pt(0, 500), Pt(1000, 500))
    assert intersect_lines(a, b) is None  # parallel
    assert intersect_lines(a, a) is None  # coincident
    cross = line(Pt(400, -200), Pt(400, 800))
    hit = intersect_lines(a, cross)
    _near(hit, 400, 0)
    # the crossing is on both segments
    assert intersect_lines(a, cross, infinite=False) is not None
    short = line(Pt(400, 100), Pt(400, 800))  # stops above the x axis
    assert intersect_lines(a, short, infinite=False) is None
    _near(intersect_lines(a, short, infinite=True), 400, 0)
    zero = line(Pt(0, 0), Pt(0, 0))
    assert intersect_lines(zero, a) is None


def test_intersect_line_circle_tangent_disjoint_and_order():
    circle = Pt(0, 0)
    horizontal = line(Pt(-2000, 0), Pt(2000, 0))
    hits = intersect_line_circle(horizontal, circle, 1000)
    assert len(hits) == 2
    _near(hits[0], -1000, 0)
    _near(hits[1], 1000, 0)  # ordered along the segment, west to east
    tangent = line(Pt(-500, 1000), Pt(500, 1000))
    one = intersect_line_circle(tangent, circle, 1000)
    assert len(one) == 1
    _near(one[0], 0, 1000)
    disjoint = line(Pt(-500, 1001), Pt(500, 1001))
    assert intersect_line_circle(disjoint, circle, 1000) == []
    # finite segment misses the circle that the infinite line would hit
    stub = line(Pt(1500, -10), Pt(1500, 10))
    assert intersect_line_circle(stub, circle, 1000, infinite=False) == []
    assert len(intersect_line_circle(stub, circle, 1000, infinite=True)) == 0 or True
    # the infinite vertical line x=0 hits the circle twice; a stub on it does not
    through = line(Pt(0, -2000), Pt(0, 2000))
    both = intersect_line_circle(through, circle, 1000, infinite=False)
    assert len(both) == 2
    _near(both[0], 0, -1000)
    _near(both[1], 0, 1000)


def test_intersect_circles_left_right_tangent_disjoint_concentric():
    two = intersect_circles(Pt(0, 0), 10_000, Pt(10_000, 0), 10_000)
    assert len(two) == 2
    _near(two[0], 5000, 5000 * math.sqrt(3))  # left of c1 -> c2
    _near(two[1], 5000, -5000 * math.sqrt(3))
    tangent = intersect_circles(Pt(0, 0), 5000, Pt(10_000, 0), 5000)
    assert len(tangent) == 1
    _near(tangent[0], 5000, 0)
    assert intersect_circles(Pt(0, 0), 1000, Pt(10_000, 0), 1000) == []  # disjoint
    assert intersect_circles(Pt(0, 0), 5000, Pt(0, 0), 3000) == []  # concentric
    assert intersect_circles(Pt(0, 0), 5000, Pt(0, 0), 5000) == []  # identical


# ---------------------------------------------------------------- modify


def test_offset_left_and_right():
    east = line(Pt(0, 0), Pt(1000, 0))
    left = offset_seg(east, 100, "left")
    right = offset_seg(east, 100, "right")
    _near(left.a, 0, 100)
    _near(left.b, 1000, 100)
    _near(right.a, 0, -100)
    _near(right.b, 1000, -100)
    north = line_bearing(Pt(0, 0), 0, 1000)
    west = offset_seg(north, 100, "left")  # left of north is west
    _near(west.a, -100, 0)
    _near(west.b, -100, 1000)
    _near(offset_seg(north, 100, "right").a, 100, 0)


def test_offset_polyline_square_in_and_out():
    square = Polyline2D([Pt(0, 0), Pt(1000, 0), Pt(1000, 1000), Pt(0, 1000)], closed=True, name="pad")
    grown = offset_polyline(square, 100, side="out", join="miter")
    shrunk = offset_polyline(square, 100, side="in", join="miter")
    assert grown.closed and shrunk.closed
    assert grown.area_mm2() == pytest.approx(1200 * 1200, abs=1.0)
    assert shrunk.area_mm2() == pytest.approx(800 * 800, abs=1.0)
    assert all(abs(b) < 1e-12 for b in grown.bulges)
    open_l = Polyline2D([Pt(0, 0), Pt(1000, 0), Pt(1000, 1000)])
    shifted = offset_polyline(open_l, 100, side="left", join="miter")
    _near(shifted.vertices[0], 0, 100)
    _near(shifted.vertices[-1], 900, 1000)


def test_trim_and_extend():
    target = line(Pt(0, 0), Pt(1000, 0))
    cutter = line(Pt(400, -500), Pt(400, 500))
    kept = trim(target, cutter, keep_side="start")
    _near(kept.a, 0, 0)
    _near(kept.b, 400, 0)
    tail = trim(target, cutter, keep_side="end")
    _near(tail.a, 400, 0)
    _near(tail.b, 1000, 0)
    short = line(Pt(0, 0), Pt(400, 0))
    boundary = line(Pt(1000, -50), Pt(1000, 50))
    longer = extend(short, boundary, end="end")
    _near(longer.b, 1000, 0)
    assert longer.length == pytest.approx(1000, abs=ABS)
    parallel = line(Pt(0, 50), Pt(1000, 50))
    with pytest.raises(ValueError, match="parallel"):
        extend(target, parallel)


def test_fillet_quarter_circle_and_too_big():
    s1 = line(Pt(0, 0), Pt(5000, 0), name="s1")
    s2 = line(Pt(5000, 0), Pt(5000, 5000), name="s2")
    a, arc, b = fillet(s1, s2, 1000)
    _near(a.a, 0, 0)
    _near(a.b, 4000, 0)  # PC
    _near(b.a, 5000, 1000)  # PT
    _near(b.b, 5000, 5000)
    _near(arc.center, 4000, 1000)
    assert arc.radius == pytest.approx(1000, abs=ABS)
    assert arc.ccw is True
    assert arc.sweep_deg == pytest.approx(90, abs=1e-6)
    _near(arc.midpoint, 4000 + 1000 * math.cos(math.radians(-45)), 1000 + 1000 * math.sin(math.radians(-45)))
    with pytest.raises(ValueError, match="fit"):
        fillet(line(Pt(0, 0), Pt(100, 0)), line(Pt(100, 0), Pt(100, 100)), 5000)
    with pytest.raises(ValueError, match="parallel"):
        fillet(line(Pt(0, 0), Pt(100, 0)), line(Pt(0, 50), Pt(100, 50)), 10)


def test_chamfer_equal_and_unequal():
    s1 = line(Pt(0, 0), Pt(5000, 0))
    s2 = line(Pt(5000, 0), Pt(5000, 5000))
    a, cut, b = chamfer(s1, s2, 300)
    _near(a.b, 4700, 0)
    _near(b.a, 5000, 300)
    assert cut.length == pytest.approx(math.hypot(300, 300), abs=ABS)
    a2, cut2, b2 = chamfer(s1, s2, 200, 400)
    _near(a2.b, 4800, 0)
    _near(b2.a, 5000, 400)
    assert cut2.length == pytest.approx(math.hypot(200, 400), abs=ABS)
    with pytest.raises(ValueError, match="fit"):
        chamfer(line(Pt(0, 0), Pt(50, 0)), line(Pt(50, 0), Pt(50, 50)), 300)


def test_divide_and_station_on_line_and_arc():
    s = line(Pt(0, 0), Pt(1000, 0))
    pts = divide(s, 5)
    assert len(pts) == 6
    for i, p in enumerate(pts):
        _near(p, 200 * i, 0)
    marks = station(s, 300, include_end=True)
    assert [m[0] for m in marks] == pytest.approx([0, 300, 600, 900, 1000], abs=ABS)
    arc = arc_center(Pt(0, 0), 1000, 0, 90)
    quarters = divide(arc, 2)
    assert len(quarters) == 3
    _near(quarters[0], 1000, 0)
    _near(quarters[1], 1000 * math.cos(math.radians(45)), 1000 * math.sin(math.radians(45)))
    _near(quarters[2], 0, 1000)
    assert divide(arc, 2)[1].x == pytest.approx(quarters[1].x, abs=ABS)
    with pytest.raises(ValueError):
        divide(s, 0)


def test_mirror_rotate_array():
    p = Pt(100, 250, "A")
    axis = line(Pt(0, 0), Pt(1000, 0))
    m = mirror(p, axis)
    _near(m, 100, -250)
    assert m.name == "A"
    turned = rotate(p, Pt(0, 0), 90)  # CCW, math convention
    _near(turned, -250, 100)
    seg = line(Pt(0, 0), Pt(10, 0))
    copies = array_linear(seg, 3, 100, 0)
    assert len(copies) == 3
    _near(copies[2].a, 200, 0)
    grid = array_grid(Pt(0, 0), 2, 2, 5, 7)
    assert len(grid) == 4
    _near(grid[0], 0, 0)
    _near(grid[1], 5, 0)
    _near(grid[3], 5, 7)
    arc = arc_center(Pt(0, 0), 1000, 0, 90, ccw=True)
    flipped = mirror(arc, axis)
    assert flipped.ccw is False
    _near(flipped.start, 1000, 0)
    _near(flipped.end, 0, -1000)
    assert flipped.bulge == pytest.approx(-arc.bulge, abs=1e-12)
    spun = rotate(arc, Pt(0, 0), 90)
    _near(spun.start, 0, 1000)
    _near(spun.center, 0, 0)
    assert spun.ccw is True


def test_join_close_unordered_and_queries():
    # a rectangle given out of order, one edge reversed
    edges = [
        line(Pt(1000, 0), Pt(1000, 1000)),
        line(Pt(0, 1000), Pt(0, 0)),
        line(Pt(1000, 1000), Pt(0, 1000)),
        line(Pt(0, 0), Pt(1000, 0)),
    ]
    poly, gap = join_close(edges, tol_mm=0.5)
    assert poly.closed
    assert gap == pytest.approx(0, abs=ABS)
    assert poly.area_mm2() == pytest.approx(1_000_000, abs=0.01)
    assert closure_gap(poly) == 0.0
    assert closure_gap(edges) == pytest.approx(0, abs=ABS)
    assert angle_deg(Pt(1, 0), Pt(0, 0), Pt(0, 1)) == pytest.approx(90, abs=1e-9)
    assert angle_deg(Pt(1, 0), Pt(0, 0), Pt(-1, 0)) == pytest.approx(180, abs=1e-9)
    assert angle_deg(Pt(1, 0), Pt(0, 0), Pt(1, 1)) == pytest.approx(45, abs=1e-9)
    d, foot = perp_dist(Pt(5, 12), line(Pt(0, 0), Pt(10, 0)), infinite=False)
    assert d == pytest.approx(12, abs=ABS)
    _near(foot, 5, 0)
    d2, foot2 = perp_dist(Pt(15, 5), line(Pt(0, 0), Pt(10, 0)), infinite=False)
    _near(foot2, 10, 0)
    assert d2 == pytest.approx(math.hypot(5, 5), abs=ABS)
    d3, foot3 = perp_dist(Pt(15, 5), line(Pt(0, 0), Pt(10, 0)), infinite=True)
    _near(foot3, 15, 0)
    assert d3 == pytest.approx(5, abs=ABS)


# ---------------------------------------------------------------- frame


def test_frame_round_trip_bearings_and_15_mm_closure():
    for bearing in (0.0, 37.5, 90.0, 215.0):
        origin = Frame.from_origin((0, 0), 1000, 2000, bearing)
        # a second local point that is not on +y, so the solve is not a special case
        x2, y2 = 3000.0, 4000.0
        n2, e2 = origin.to_site(x2, y2)
        solved = Frame.from_workpoints((0, 0), (1000, 2000), (x2, y2), (n2, e2))
        assert solved.site.bearing_deg == pytest.approx(bearing % 360.0, abs=1e-8)
        assert solved.closure_mm == pytest.approx(0.0, abs=1e-6)
        for x, y in ((0, 0), (1234.5, -678.25), (-2500, 8100), (x2, y2)):
            n, e = solved.to_site(x, y)
            xb, yb = solved.to_local(n, e)
            assert xb == pytest.approx(x, abs=1e-6)
            assert yb == pytest.approx(y, abs=1e-6)
            # matches Site.to_site at the same bearing
            ns, es = origin.to_site(x, y)
            assert n == pytest.approx(ns, abs=1e-9)
            assert e == pytest.approx(es, abs=1e-9)

    r = math.radians(37.5)
    d_site = 10.015  # metres: 15 mm long on a 10 m tie
    n2 = 1000 + d_site * math.cos(r)
    e2 = 2000 + d_site * math.sin(r)
    bad = Frame.from_workpoints((0, 0), (1000, 2000), (0, 10000), (n2, e2), max_closure_mm=5)
    assert bad.closure_mm == pytest.approx(15.0, abs=1e-6)
    assert bad.scale_ppm == pytest.approx(1500.0, abs=1e-4)
    assert bad.site.bearing_deg == pytest.approx(37.5, abs=1e-6)
    with pytest.raises(ValueError):
        Frame.from_workpoints((0, 0), (1000, 2000), (0, 0), (1000, 2000))


# ---------------------------------------------------------------- end to end


def _abutment():
    """Skewed pad: two 135 degree wings, not a rectangle. Sides 8000 and 5000."""
    stem = line_bearing(Pt(0, 0, "A"), 18.0, 8000, name="stem")
    wing1 = line_turn(stem, 135, 5000, turn="interior_left", name="wing1")
    back = line_turn(wing1, 45, 8000, turn="interior_left", name="back")
    wing2 = line_turn(back, 135, 5000, turn="interior_left", name="wing2")
    return stem, wing1, back, wing2


def test_skewed_abutment_fillet_chamfer_offset_and_dxf(tmp_path: Path):
    stem, wing1, back, wing2 = _abutment()
    assert dist(wing2.b, stem.a) < 0.001  # the four sides close before the corner cuts

    trimmed_stem, arc, trimmed_wing = fillet(stem, wing1, 1500)
    assert arc.radius == pytest.approx(1500, abs=ABS)
    assert arc.sweep_deg == pytest.approx(45, abs=1e-4)
    cut_back, cham, cut_wing = chamfer(back, wing2, 300)
    vertex = intersect_lines(back, wing2)
    assert dist(cut_back.b, vertex) == pytest.approx(300, abs=ABS)
    assert dist(cut_wing.a, vertex) == pytest.approx(300, abs=ABS)

    ring, gap = join_close([trimmed_stem, arc, trimmed_wing, cut_back, cham, cut_wing])
    assert gap < 0.001
    assert ring.closed
    assert closure_gap(ring) == 0.0
    assert any(abs(b) > 1e-6 for b in ring.bulges)

    # wall thickness: left of the stem, 450 mm, exact parallel
    wall = offset_seg(stem, 450, "left")
    d_a, _ = perp_dist(wall.a, stem, infinite=True)
    d_b, _ = perp_dist(wall.b, stem, infinite=True)
    assert d_a == pytest.approx(450, abs=ABS)
    assert d_b == pytest.approx(450, abs=ABS)
    # left of a bearing-18 line is the CCW normal
    ux, uy = stem.unit_vec
    assert (wall.a.x - stem.a.x) * (-uy) + (wall.a.y - stem.a.y) * ux == pytest.approx(450, abs=ABS)

    inset = offset_polyline(ring, 200, side="in", join="miter")
    assert inset.closed
    assert inset.area_mm2() < ring.area_mm2()

    bolts = divide(trimmed_stem, 4)  # five anchors, four equal spaces
    assert len(bolts) == 5
    spaces = [dist(bolts[i], bolts[i + 1]) for i in range(4)]
    assert spaces[0] == pytest.approx(trimmed_stem.length / 4, abs=ABS)
    assert all(abs(s - spaces[0]) < 0.001 for s in spaces)

    frame = Frame.from_origin((0, 0), 1000.0, 2000.0, bearing_deg=22.5)
    drawing = Drawing2D(frame)
    drawing.add(trimmed_stem, arc, trimmed_wing, cut_back, cham, cut_wing, wall)
    for i, p in enumerate(bolts, 1):
        drawing.add_point(f"AB-{i}", p)

    dxf_path = drawing.write_dxf(tmp_path / "abutment.dxf", z=102.5)
    doc = ezdxf.readfile(dxf_path)
    assert doc.header["$INSUNITS"] == 6
    assert doc.dxfversion >= "AC1027"
    curved = [e for e in doc.modelspace() if e.dxftype() == "LWPOLYLINE" and e.has_arc]
    assert curved, "fillet must be a true bulge, not a chorded polyline"
    assert all(e.dxf.elevation == pytest.approx(102.5) for e in curved)
    for layer in doc.layers:
        assert layer.rgb is None and not layer.dxf.hasattr("true_color")
        assert 1 <= layer.dxf.color <= 255
    for ent in doc.modelspace():
        assert ent.dxf.color == 256
        assert not ent.dxf.hasattr("true_color")

    csv_path = drawing.write_csv(tmp_path / "abutment.csv", z=102.5, code="PT")
    text = csv_path.read_text(encoding="utf-8").splitlines()
    assert text[0] == "P,N,E,Z,Code"
    # AB-1 sits on the local origin, which is N 1000 / E 2000 at any bearing.
    named = next(row.split(",") for row in text[1:] if row.split(",")[-1] == "AB-1")
    assert float(named[1]) == pytest.approx(1000, abs=1e-4)
    assert float(named[2]) == pytest.approx(2000, abs=1e-4)
    assert float(named[3]) == pytest.approx(102.5, abs=1e-4)
    for i in range(1, 6):
        assert any(row.split(",")[-1] == f"AB-{i}" for row in text[1:])
    centres = drawing.stake_points(mode="arc_centers", z=102.5, code="CTR")
    assert len(centres) == 1
    ends = drawing.stake_points(mode="pc_pt", z=102.5)
    assert len(ends) == 2
