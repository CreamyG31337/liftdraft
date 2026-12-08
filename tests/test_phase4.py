"""Workpoints, fillets, new checks, and compare on arcs and stacked tops. Made-up coordinates."""
from __future__ import annotations

import math
from pathlib import Path

import ezdxf
import pymupdf
import pytest

from liftdraft import checks, compare as cmp, outputs
from liftdraft.cli import main
from liftdraft.spec import load

K = 72.0 / 25.4 / 50.0


def _write(tmp: Path, name: str, body: str) -> Path:
    p = tmp / name
    p.write_text(body, encoding="utf-8")
    return p


def test_workpoint_tie_passes_and_a_12_mm_miss_fails(tmp_path: Path):
    ok = load(_write(tmp_path, "ok.toml", """
name = "tie"
[site]
workpoints = [
  { at = [0, 0], N = 1000, E = 2000 },
  { at = [0, 10000], N = 1010, E = 2000 },
]
"""))
    res = checks.run(ok)
    tie = next(r for r in res if r.what == "workpoint distance")
    assert tie.status == "OK"
    assert tie.measured == pytest.approx(0.0, abs=1e-6)
    assert ok.site.bearing_deg == pytest.approx(0.0, abs=1e-6)
    assert ok.site.to_site(0, 10000) == pytest.approx((1010.0, 2000.0))

    bad = load(_write(tmp_path, "bad.toml", """
name = "tie"
[site]
workpoints = [
  { at = [0, 0], N = 1000, E = 2000 },
  { at = [0, 10000], N = 1010.012, E = 2000 },
]
"""))
    tie = next(r for r in checks.run(bad) if r.what == "workpoint distance")
    assert tie.status == "MISMATCH"
    assert tie.measured == pytest.approx(12.0, abs=0.01)


def test_angle_radius_and_batter_pass_fail_query_and_cite(tmp_path: Path):
    lift = load(_write(tmp_path, "checks.toml", """
name = "checks"
[points]
A = [-1000, 0]
B = [0, 0]
C = { from = "B", bearing_deg = 45, dist = 1414.21356237 }
[[angle]]
sheet = "D001"
a = "A"
vertex = "B"
b = "C"
value = 135
[[angle]]
sheet = "D002"
a = "A"
vertex = "B"
b = "C"
value = 90
[[angle]]
sheet = "D003"
a = "A"
vertex = "B"
b = "C"
value = 90
query = "the sheet says 90 but the points make 135"
[[angle]]
sheet = "D004"
a = "A"
vertex = "B"
b = "C"
value = 135
[[pour]]
name = "P1"
outline = [
  { n = "sw", x = 0, y = 0 },
  { n = "se", x = 6000, y = 0, fillet = 1500 },
  { n = "ne", x = 6000, y = 4000 },
  { n = "nw", x = 0, y = 4000 },
]
toc = 102.5
[[radius]]
sheet = "D005"
pour = "P1"
corner = "se"
value = 1500
[[radius]]
sheet = "D006"
pour = "P1"
corner = "se"
value = 1200
[[radius]]
sheet = "D007"
pour = "P1"
corner = "se"
value = 1200
query = "the sheet radius does not fit this corner"
[[pour]]
name = "W"
outline = [[0, 5000], [4000, 5000], [4000, 5800], [0, 5800]]
bot = 100.0
toc = 102.4
batter = { hv = 0.125, direction = "in" }
[[batter]]
sheet = "D008"
pour = "W"
value = "1H:8V"
[[batter]]
sheet = "D009"
pour = "W"
value = 0.25
[[batter]]
sheet = "D010"
pour = "W"
value = 0.25
query = "drawn flatter than 1H:8V"
"""))
    assert lift.points["C"][0] == pytest.approx(1000, abs=0.01)
    assert lift.points["C"][1] == pytest.approx(1000, abs=0.01)
    vals = {"D001": 135, "D002": 90, "D003": 90, "D004": 140,
            "D005": 1500, "D006": 1200, "D007": 1200, "D008": 0.125, "D009": 0.25, "D010": 0.25}
    res = checks.run(lift, vals)
    by = {}
    for r in res:
        for s in r.sheet:
            by.setdefault(s, []).append(r)
    assert by["D001"][0].status == "OK" and by["D001"][0].kind == "angle"
    assert by["D002"][0].status == "MISMATCH"
    assert by["D003"][0].status == "QUERY"
    assert any(r.kind == "cite" and r.status == "ERROR" and "D004" in r.sheet for r in res)
    assert by["D005"][0].status == "OK" and by["D005"][0].kind == "radius"
    assert by["D006"][0].status == "MISMATCH"
    assert by["D007"][0].status == "QUERY"
    assert by["D008"][0].status == "OK" and by["D008"][0].measured == pytest.approx(0.125, abs=1e-6)
    assert by["D009"][0].status == "MISMATCH"
    assert by["D010"][0].status == "QUERY"
    assert not any(r.kind == "overlap" and r.status == "ERROR" for r in res)
    ys = [y for _n, _x, y in lift.pour("W").to_vertices]
    assert min(ys) == pytest.approx(5300, abs=0.01)  # 5000 + 300 mm inset


def test_filleted_pour_exports_a_true_arc_and_fits_the_sheet(tmp_path: Path):
    pdf = tmp_path / "plan.pdf"
    spec = _write(tmp_path, "fillet.toml", f"""
name = "fillet"
[sheet]
file = "plan.pdf"
page = 1
scale = "1:50"
snap = false
register = [
  {{ pdf = [100, 500], at = "P1.sw" }},
  {{ pdf = [{100 + 6000 * K}, {500 - 4000 * K}], at = "P1.ne" }},
]
[site]
origin = {{ at = [0, 0], N = 1000, E = 2000 }}
[[pour]]
name = "P1"
outline = [
  {{ n = "sw", x = 0, y = 0 }},
  {{ n = "se", x = 6000, y = 0, fillet = 1500 }},
  {{ n = "ne", x = 6000, y = 4000 }},
  {{ n = "nw", x = 0, y = 4000 }},
]
toc = 102.5
[[radius]]
pour = "P1"
corner = "se"
value = 1500
""")
    lift = load(spec)
    p = lift.pour("P1")
    assert p.vertex("se_pc") == pytest.approx((4500, 0), abs=0.01)
    assert p.vertex("se_pt") == pytest.approx((6000, 1500), abs=0.01)
    assert p.vertex("se_center") == pytest.approx((4500, 1500), abs=0.01)
    assert p.vertex("se") == pytest.approx((6000, 0), abs=0.01)  # the PI stays citable
    assert p.polygon.is_valid
    assert p.polygon.area < 6000 * 4000 - 1
    assert not any(r.status == "ERROR" and r.kind in ("overlap", "gap") for r in checks.run(lift))

    doc = pymupdf.open()
    pg = doc.new_page(width=800, height=600)
    shape = pg.new_shape()

    def P(x, y):
        return pymupdf.Point(100 + x * K, 500 - y * K)

    verts = p.vertices
    bulges = p.bulges
    for i, (n, x, y) in enumerate(verts):
        n2, x2, y2 = verts[(i + 1) % len(verts)]
        bulge = bulges[i] if i < len(bulges) else 0
        if abs(bulge) < 1e-9:
            shape.draw_line(P(x, y), P(x2, y2))
        else:
            from liftdraft.cad import Pt, arc_from_bulge
            arc = arc_from_bulge(Pt(x, y), Pt(x2, y2), bulge)
            pts = [P(q.x, q.y) for q in arc.sample(0.5)]
            shape.draw_polyline(pts)
    shape.finish(width=0.6, color=(0, 0, 0))
    shape.commit()
    doc.save(pdf)
    doc.close()

    reg, _ = outputs.registration(lift)
    assert reg is not None
    assert outputs.overlay_fit(lift, reg) == []

    dxf = outputs.write_dxf(lift, tmp_path / "fillet.dxf")
    drawn = ezdxf.readfile(dxf)
    arcs = [e for e in drawn.modelspace() if e.dxftype() == "LWPOLYLINE" and e.has_arc]
    assert arcs
    bulges_out = [pt[4] for e in arcs for pt in e.get_points("xyseb")]
    assert any(abs(b - math.tan(math.radians(90) / 4)) < 1e-6 for b in bulges_out)


def test_compare_stacked_xy_arcs_blocks_and_edge_mode(tmp_path: Path):
    def save(name, build):
        doc = ezdxf.new("R2013")
        doc.header["$INSUNITS"] = 6
        build(doc.modelspace(), doc)
        path = tmp_path / name
        doc.saveas(path)
        return path

    def stacked(msp, _doc, z0, z1):
        for z in (z0, z1):
            msp.add_line((2000, 1000, z), (2006, 1000, z), dxfattribs={"layer": "WALL"})
            msp.add_line((2006, 1000, z), (2006, 1004, z), dxfattribs={"layer": "WALL"})

    a = save("stack-a.dxf", lambda m, d: stacked(m, d, 100.0, 101.0))
    b = save("stack-b.dxf", lambda m, d: stacked(m, d, 100.0, 101.0))
    pairs = cmp.compare(cmp.read_vertices(a), cmp.read_vertices(b), tol=0.001, ztol=None)
    assert pairs and all(p.status == "MATCH" for p in pairs)

    arc = save("arc.dxf", lambda m, d: m.add_arc((2000, 1000), radius=1.5, start_angle=0, end_angle=90,
                                                dxfattribs={"layer": "CURVE"}))
    pts = cmp.read_vertices(arc, ["CURVE"])
    xy = {(round(v.x, 3), round(v.y, 3)) for v in pts}
    assert (2001.5, 1000.0) in xy
    assert (2000.0, 1001.5) in xy
    mid = (round(2000 + 1.5 * math.cos(math.radians(45)), 3), round(1000 + 1.5 * math.sin(math.radians(45)), 3))
    assert mid in xy

    def blocked(msp, doc):
        blk = doc.blocks.new("MARK")
        blk.add_line((0, 0, 0), (2, 0, 0), dxfattribs={"layer": "0"})
        msp.add_blockref("MARK", (2000, 1000), dxfattribs={"layer": "MARKS"})

    block = save("block.dxf", blocked)
    bpts = {(round(v.x, 3), round(v.y, 3)) for v in cmp.read_vertices(block)}
    assert (2000.0, 1000.0) in bpts and (2002.0, 1000.0) in bpts

    bulge = math.tan(math.radians(90) / 4)

    def true_arc(msp, _doc):
        msp.add_lwpolyline([(2001.5, 1000, bulge), (2000.0, 1001.5, 0)], format="xyb",
                           dxfattribs={"layer": "CURVE", "elevation": 102.5})

    def stroked(msp, _doc, radius=1.5):
        pts = []
        for i in range(65):
            ang = math.radians(90 * i / 64)
            pts.append((2000 + radius * math.cos(ang), 1000 + radius * math.sin(ang)))
        msp.add_lwpolyline(pts, dxfattribs={"layer": "CURVE", "elevation": 102.5})

    arc_dxf = save("true.dxf", true_arc)
    stroke_dxf = save("stroke.dxf", lambda m, d: stroked(m, d, 1.5))
    off_dxf = save("off.dxf", lambda m, d: stroked(m, d, 1.51))
    v_pairs = cmp.compare(cmp.read_vertices(arc_dxf), cmp.read_vertices(stroke_dxf), tol=0.001)
    assert any(p.status != "MATCH" for p in v_pairs)
    summary = cmp.compare_edges(cmp.read_edges(arc_dxf), cmp.read_edges(stroke_dxf), tol=0.001)
    assert summary.pct_within_tol == pytest.approx(100.0, abs=0.01)
    assert summary.max_a_to_b_mm <= 1.0
    assert summary.max_b_to_a_mm <= 1.0
    off = cmp.compare_edges(cmp.read_edges(arc_dxf), cmp.read_edges(off_dxf), tol=0.001)
    assert max(off.max_a_to_b_mm, off.max_b_to_a_mm) == pytest.approx(10.0, abs=1.0)
    assert main(["compare", str(arc_dxf), str(off_dxf), "--mode", "edges", "--tol-mm", "1",
                 "--out", str(tmp_path / "edges")]) == 1
    assert (tmp_path / "edges" / "compare-edges.csv").is_file()

    dwg = tmp_path / "missing.dwg"
    dwg.write_bytes(b"not really a dwg")
    with pytest.raises(RuntimeError, match="dwg2dxf"):
        cmp.read_dwg_or_dxf(dwg, converter="__no_such_dwg_tool__")
