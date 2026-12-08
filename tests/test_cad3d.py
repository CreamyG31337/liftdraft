"""3D linework, batters, sleeves, and section cuts. Made-up N 1000 / E 2000, elevations near 100 m."""
from __future__ import annotations

import math
from pathlib import Path

import ezdxf
import pytest
from shapely.geometry import Polygon

from liftdraft import outputs
from liftdraft.cad import Polyline2D, Pt, arc_from_bulge
from liftdraft.cad3d import (
    HorizontalEmbed,
    assign_z_const,
    assign_z_grade,
    assign_z_interp,
    assign_z_plane,
    batter_outline,
    cut_section,
    render_section_overlay,
    render_section_png,
)
from liftdraft.spec import load

ROOT = Path(__file__).resolve().parents[1]
ABS = 1e-3


def _rect(w=4000.0, h=2000.0) -> Polyline2D:
    return Polyline2D([Pt(0, 0), Pt(w, 0), Pt(w, h), Pt(0, h)], closed=True, name="wall")


def test_assign_z_const_grade_plane_and_interp():
    square = _rect(1000, 1000)
    flat = assign_z_const(square, 102.5)
    assert flat.constant_z()
    assert all(p.z == pytest.approx(102.5) for p in flat.points)
    assert flat.bulges == [0.0, 0.0, 0.0, 0.0]

    graded = assign_z_grade(square, Pt(0, 0), 100.0, grade_x_pct=1.0, grade_y_pct=-0.5)
    # 1% is 10 mm per metre, so 1000 mm of +x rises 0.010 m
    assert graded.points[1].z == pytest.approx(100.01, abs=1e-9)
    assert graded.points[3].z == pytest.approx(99.995, abs=1e-9)
    assert graded.points[2].z == pytest.approx(100.005, abs=1e-9)

    fitted, plane = assign_z_plane(square, [(0, 0, 100.0), (1000, 0, 101.0), (0, 1000, 100.5)])
    assert plane.z(1000, 1000) == pytest.approx(101.5, abs=1e-6)
    assert fitted.points[2].z == pytest.approx(101.5, abs=1e-6)

    path = Polyline2D([Pt(0, 0), Pt(1000, 0), Pt(1000, 1000)])
    sloped = assign_z_interp(path, 100.0, 102.0)
    assert sloped.points[0].z == pytest.approx(100.0)
    assert sloped.points[1].z == pytest.approx(101.0, abs=1e-9)
    assert sloped.points[2].z == pytest.approx(102.0)


def test_batter_shifts_300_mm_and_section_is_one_in_eight():
    base = _rect()
    solid = batter_outline(base, 100.0, 102.4, hv_ratio=0.125, direction="in", name="stem")
    xs = [p.x for p in solid.to.points]
    ys = [p.y for p in solid.to.points]
    assert min(xs) == pytest.approx(300.0, abs=ABS)
    assert max(xs) == pytest.approx(3700.0, abs=ABS)
    assert min(ys) == pytest.approx(300.0, abs=ABS)
    assert max(ys) == pytest.approx(1700.0, abs=ABS)
    assert all(p.z == pytest.approx(100.0) for p in solid.us.points)
    assert all(p.z == pytest.approx(102.4) for p in solid.to.points)

    cut = cut_section([solid], Pt(0, 1000), Pt(4000, 1000))
    batters = [s for s in cut.segments if s[4].endswith("BATTER")]
    assert len(batters) == 2
    runs = sorted(abs(s[2] - s[0]) for s in batters)
    assert runs[0] == pytest.approx(300.0, abs=ABS)
    for s0, z0, s1, z1, _lab in batters:
        run = abs(s1 - s0)
        rise = abs(z1 - z0) * 1000.0
        assert run / rise == pytest.approx(0.125, abs=1e-6)


def test_horizontal_embed_clearance_and_clash():
    wall = Polygon([(0, 0), (2000, 0), (2000, 2000), (0, 2000)])
    pipe = HorizontalEmbed.from_invert("S1", Pt(500, 500), Pt(1500, 500), invert_z=100.9, dia_mm=200)
    assert pipe.cl_z == pytest.approx(101.0, abs=1e-9)
    cover = pipe.clearance_to_solid(wall, z_bot=100.0, z_top=102.0)
    assert cover["top_mm"] == pytest.approx(900.0, abs=ABS)
    assert cover["bottom_mm"] == pytest.approx(900.0, abs=ABS)
    assert cover["side_mm"] == pytest.approx(400.0, abs=ABS)

    cross = HorizontalEmbed("S2", Pt(500, -500), Pt(500, 500), cl_z=101.0, dia_mm=200)
    # S1 runs along y=500 and S2 ends at (500, 500): they meet, so the bores clash
    assert pipe.clearance_to_embed(cross) == pytest.approx(-200.0, abs=0.05)
    # a parallel pipe 500 mm away in plan, same elevation, 200 mm bores: 300 mm of clear
    beside = HorizontalEmbed("S3", Pt(500, 1000), Pt(1500, 1000), cl_z=101.0, dia_mm=200)
    assert pipe.clearance_to_embed(beside) == pytest.approx(300.0, abs=0.05)


def test_foundation_section_elevations_and_pictures(tmp_path: Path):
    lift = load(ROOT / "examples" / "synthetic" / "foundation.toml")
    cut = cut_section(lift.pours, Pt(0, 750), Pt(4600, 750))
    zs = {round(z, 3) for seg in cut.segments for z in (seg[1], seg[3])}
    assert {100.0, 101.0, 101.6, 102.7} <= zs
    png = render_section_png(cut, tmp_path / "section.png", title="Foundation section")
    assert png.stat().st_size > 2000
    # the schematic section's underside is the long line at PDF y=420
    overlay = render_section_overlay(
        lift.sheet.file, 2,
        [((80.0, 420.0), (0.0, 100_000.0)), ((520.0, 420.0), (4600.0, 100_000.0))],
        cut, tmp_path / "section-overlay.png", dpi=72,
    )
    assert overlay.stat().st_size > 2000


def test_constant_z_arc_is_lwpolyline_and_slope_is_chorded(tmp_path: Path):
    bulge = math.tan(math.radians(90) / 4.0)
    # quarter circle, radius 1.5 m, around a made-up site point
    start = (2001.5, 1000.0)
    end = (2000.0, 1001.5)
    centre = (2000.0, 1000.0)
    radius = 1.5

    def write(zs, name):
        doc = ezdxf.new("R2013", setup=True)
        doc.header["$INSUNITS"] = 6
        msp = doc.modelspace()
        outputs._write_ring_dxf(msp, [start, end], zs, [bulge], False, "LD-POUR", {"color": 256})
        path = tmp_path / name
        doc.saveas(path)
        return ezdxf.readfile(path)

    flat = write([102.5, 102.5], "flat.dxf")
    arcs = [e for e in flat.modelspace() if e.dxftype() == "LWPOLYLINE"]
    assert len(arcs) == 1 and arcs[0].has_arc
    assert arcs[0].dxf.elevation == pytest.approx(102.5)
    assert not arcs[0].dxf.hasattr("true_color")
    assert flat.layers.get("LD-POUR").rgb is None

    sloped = write([100.0, 101.0], "slope.dxf")
    polys = [e for e in sloped.modelspace() if e.dxftype() == "POLYLINE"]
    assert len(polys) == 1 and not any(e.dxftype() == "LWPOLYLINE" for e in sloped.modelspace())
    pts = [(v.dxf.location.x, v.dxf.location.y) for v in polys[0].vertices]
    assert len(pts) > 4
    for a, b in zip(pts, pts[1:]):
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        sag_mm = (radius - math.hypot(mid[0] - centre[0], mid[1] - centre[1])) * 1000.0
        assert sag_mm <= 0.5 + 1e-6
    # the sampled arc still runs from the true start to the true end
    assert pts[0][0] == pytest.approx(start[0], abs=1e-6)
    assert pts[-1][1] == pytest.approx(end[1], abs=1e-6)
    # and a point on the arc agrees with the bulge geometry
    arc = arc_from_bulge(Pt(start[0] * 1000, start[1] * 1000), Pt(end[0] * 1000, end[1] * 1000), bulge)
    assert arc.radius == pytest.approx(1500.0, abs=0.01)
