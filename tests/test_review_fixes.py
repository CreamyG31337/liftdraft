"""Regression tests for the review of the COGO workbench branch. Made-up local coordinates."""
import textwrap

import pymupdf
import pytest

from liftdraft import checks, outputs, sheet as sh, view
from liftdraft.expr import SpecError
from liftdraft.spec import load


def _spec(tmp_path, body: str):
    p = tmp_path / "t.toml"
    p.write_text(textwrap.dedent(body), encoding="utf-8")
    return p


# ---------------------------------------------------------------- sheet D-ids


def _pdf(tmp_path, items):
    doc = pymupdf.open()
    pg = doc.new_page(width=600, height=400)
    for x, y, text in items:
        pg.insert_text((x, y), text, fontsize=10, fontname="helv")
    path = tmp_path / "s.pdf"
    doc.save(path)
    return path


def test_split_and_merged_readings_keep_old_ids(tmp_path):
    # one word per number gave: 1520x1520mm D001, 300 D002, 4 D003, 250 D004, 600 D005
    pdf = _pdf(tmp_path, [(50, 50, "1520x1520mm"), (300, 50, "300"),
                          (50, 150, "4 250"), (50, 250, "600")])
    by_id = {n.id: (n.text, n.value) for n in sh.numbers(pdf)}
    assert by_id["D001"] == ("1520", 1520.0)
    assert by_id["D002"] == ("300", 300.0)
    assert by_id["D003"] == ("4 250", 4250.0)  # merged reading keeps the first word's id
    assert "D004" not in by_id  # the swallowed word's id is left unused
    assert by_id["D005"] == ("600", 600.0)
    assert by_id["D006"] == ("1520", 1520.0)  # second half of the split is appended


# ---------------------------------------------------------------- fillets


def test_fillet_corner_pi_is_citable_and_overlap_raises(tmp_path):
    lift = load(_spec(tmp_path, """
        [[pour]]
        name = "S"
        toc = 100.0
        outline = [
          { n = "a", x = 0, y = 0 },
          { n = "b", x = 6000, y = 0, fillet = 1500 },
          { n = "c", x = 6000, y = 5000 },
          { n = "d", x = 0, y = 5000 },
        ]
    """))
    assert lift.pour("S").vertex("b") == pytest.approx((6000, 0))
    with pytest.raises(SpecError, match="only 1000.0 mm"):
        load(_spec(tmp_path, """
            [[pour]]
            name = "S"
            toc = 100.0
            outline = [
              { n = "a", x = 0, y = 0, fillet = 800 },
              { n = "b", x = 1000, y = 0, fillet = 800 },
              { n = "c", x = 1000, y = 5000 },
              { n = "d", x = 0, y = 5000 },
            ]
        """))


def test_fillet_next_to_bulge_raises(tmp_path):
    with pytest.raises(SpecError, match="bulge"):
        load(_spec(tmp_path, """
            [[pour]]
            name = "S"
            toc = 100.0
            outline = [
              { n = "a", x = 0, y = 0, bulge = 0.2 },
              { n = "b", x = 6000, y = 0, fillet = 1500 },
              { n = "c", x = 6000, y = 5000 },
              { n = "d", x = 0, y = 5000 },
            ]
        """))


# ---------------------------------------------------------------- radius


def test_radius_wrong_corner_and_ambiguous_pour_are_errors(tmp_path):
    lift = load(_spec(tmp_path, """
        [[pour]]
        name = "S"
        toc = 100.0
        outline = [
          { n = "a", x = 0, y = 0, fillet = 500 },
          { n = "b", x = 6000, y = 0, fillet = 1500 },
          { n = "c", x = 6000, y = 5000 },
          { n = "d", x = 0, y = 5000 },
        ]
        [[radius]]
        value = 500
        pour = "S"
        corner = "c"
        [[radius]]
        value = 500
        pour = "S"
        [[radius]]
        value = 1500
        pour = "S"
        corner = "b"
    """))
    got = [(r.status, r.note) for r in checks.run(lift) if r.kind == "radius"]
    assert got[0][0] == "ERROR" and "corner 'c'" in got[0][1]
    assert got[1][0] == "ERROR" and "500, 1500" in got[1][1]
    assert got[2][0] == "OK"


# ---------------------------------------------------------------- angles


def test_reflex_angle(tmp_path):
    lift = load(_spec(tmp_path, """
        [points]
        A = [0, 0]
        V = [1000, 0]
        B = [1000, -1000]
        [[pour]]
        name = "S"
        toc = 100.0
        outline = [[0,0],[1000,0],[1000,1000]]
        [[angle]]
        value = 270
        a = "A"
        vertex = "V"
        b = "B"
        [[angle]]
        value = 90
        a = "A"
        vertex = "V"
        b = "B"
    """))
    got = [(r.status, round(r.measured, 6)) for r in checks.run(lift) if r.kind == "angle"]
    assert got == [("OK", 270.0), ("OK", 90.0)]


# ---------------------------------------------------------------- sleeve vs vertical embeds


def test_anchor_and_vertical_sleeve_over_horizontal_sleeve(tmp_path):
    lift = load(_spec(tmp_path, """
        [[pour]]
        name = "S"
        toc = 100.0
        bot = 99.0
        outline = [[0,0],[6000,0],[6000,5000],[0,5000]]
        [[embed]]
        name = "SL1"
        kind = "sleeve"
        at = [1000, 2500]
        at_end = [5000, 2500]
        dia = 200
        cl_z = 99.5
        [[embed]]
        name = "AB1"
        kind = "anchor"
        at = [3000, 2500]
        dia = 25
        [[embed]]
        name = "VS1"
        kind = "sleeve"
        at = [4000, 2550]
        dia = 100
        [[embed]]
        name = "AB2"
        kind = "anchor"
        at = [3000, 4000]
        dia = 25
    """))
    found = {r.what: r.status for r in checks.run(lift) if r.kind == "embed"}
    assert found["AB1 is over sleeve SL1 in plan"] == "WARN"
    assert found["VS1 clashes with SL1"] == "ERROR"
    assert not any("AB2" in w for w in found)


# ---------------------------------------------------------------- batter


def test_batter_top_corners_follow_bottom_order(tmp_path):
    lift = load(_spec(tmp_path, """
        [[pour]]
        name = "W"
        bot = 100.0
        toc = 104.0
        batter = { hv = "1H:8V", direction = "in" }
        outline = [
          { n = "sw", x = 0, y = 0 },
          { n = "se", x = 8000, y = 0 },
          { n = "ne", x = 8000, y = 3000 },
          { n = "nw", x = 0, y = 3000 },
        ]
    """))
    p = lift.pour("W")
    names = [n for n, _x, _y in p.to_vertices]
    assert names == ["sw_top", "se_top", "ne_top", "nw_top"]
    assert p.vertex("ne_top") == pytest.approx((7500, 2500), abs=1e-6)  # 4 m at 1:8 = 500 mm in


# ---------------------------------------------------------------- overlay


def test_overlay_draws_fillet_as_arc(tmp_path):
    lift = load(_spec(tmp_path, """
        [points]
        WP = [0, 0]
        [[pour]]
        name = "S"
        toc = 100.0
        outline = [
          { n = "a", x = 0, y = 0 },
          { n = "b", x = 6000, y = 0, fillet = 1500 },
          { n = "c", x = 6000, y = 5000 },
          { n = "d", x = 0, y = 5000 },
        ]
    """))

    class Reg:  # 0.05 pt per mm, origin at (50, 350)
        pt_per_mm = 0.05

        def to_pdf(self, x, y):
            return 50 + x * 0.05, 350 - y * 0.05

    doc = pymupdf.open()
    pg = doc.new_page(width=600, height=400)
    shape = pg.new_shape()
    view._draw_geometry(shape, Reg(), lift, False, pg)
    shape.commit()
    pts = [p for d in pg.get_drawings() for item in d["items"] for p in item[1:] if hasattr(p, "x")]
    # a straight chord b_pc (4500, 0) -> b_pt (6000, 1500) has no vertices between them;
    # the arc has many, each 1500 mm from the centre (4500, 1500)
    local = [((p.x - 50) / 0.05, (350 - p.y) / 0.05) for p in pts]
    on_arc = [(x, y) for x, y in local if 4510 < x < 5990 and 10 < y < 1490]
    assert len(on_arc) > 10
    assert all(abs(((x - 4500) ** 2 + (y - 1500) ** 2) ** 0.5 - 1500) < 5 for x, y in on_arc)
    assert "WP" in view.measure(lift, "dist", ["WP", "S.c"])
    assert "ARC S.b_pc-b_pt  R 1500.000" in view.inspect_geometry(lift)


# ---------------------------------------------------------------- DWG converters


def test_dwg_converter_arguments(tmp_path):
    from pathlib import Path

    from liftdraft import compare as cmp

    src, dest = Path("a.dwg"), Path("out/a.dxf")
    assert cmp._dwg_command(r"C:\tools\behin-dwg.exe", src, dest) == [r"C:\tools\behin-dwg.exe", "convert", "a.dwg",
                                                                       str(dest)]
    assert cmp._dwg_command("/usr/bin/dwg2dxf", src, dest) == ["/usr/bin/dwg2dxf", "-o", str(dest), "a.dwg"]
    fake = tmp_path / "behin-dwg.exe"
    fake.write_bytes(b"")
    assert cmp._find_dwg_converter(str(fake)) == str(fake)


# ---------------------------------------------------------------- TBC names instead of text


def test_field_dxf_names_every_object_and_has_no_text(tmp_path):
    import ezdxf

    from liftdraft import cad

    lift = load(_spec(tmp_path, """
        [grids.x]
        1 = 0
        [grids.y]
        A = 0
        [[pour]]
        name = "FTG-1"
        bot = 99.0
        toc = 100.0
        outline = [{ n = "sw", x = 0, y = 0 }, { n = "se", x = 2000, y = 0 },
                   { n = "ne", x = 2000, y = 2000 }, { n = "nw", x = 0, y = 2000 }]
        [[embed]]
        name = "AB-1"
        kind = "anchor"
        at = [1000, 1000]
        dia = 25
    """))
    path = outputs.write_dxf(lift, tmp_path / "f.dxf")
    doc = ezdxf.readfile(path)
    ents = list(doc.modelspace())
    assert not [e for e in ents if e.dxftype() in ("TEXT", "MTEXT")]
    assert "LD-TEXT" not in doc.layers
    names = {e.get_xdata(cad.TRIMBLE_NAME)[0].value for e in ents}
    assert {"FTG-1 U/S", "FTG-1 T/O", "FTG-1.sw VERT", "AB-1", "GRID 1", "GRID A"} <= names

    d = cad.Drawing2D(cad.Frame.from_origin((0, 0), 1000, 2000))
    d.add(cad.line((0, 0), (1000, 0), name="WALL-E"))
    d.add_point("WP1", (0, 0))
    doc = ezdxf.readfile(d.write_dxf(tmp_path / "c.dxf"))
    assert {e.get_xdata(cad.TRIMBLE_NAME)[0].value for e in doc.modelspace()} == {"WALL-E", "WP1"}


def test_grid_layer_style_and_building_label(tmp_path):
    import ezdxf

    from liftdraft import cad

    lift = load(_spec(tmp_path, """
        [output]
        grid_layer = "BLDG GL"
        label = "BLDG"
        [site]
        origin = { at = [0, 0], N = 1000, E = 2000 }
        bearing_deg = 30
        [grids.x]
        1 = 0
        2 = 8000
        [grids.y]
        B = 0
        A = 4000
        [[pour]]
        name = "S"
        toc = 100.0
        outline = [[0, 0], [8000, 0], [8000, 4000], [0, 4000]]
    """))
    doc = ezdxf.readfile(outputs.write_dxf(lift, tmp_path / "g.dxf"))
    assert doc.header["$LTSCALE"] == pytest.approx(0.6)
    gl = doc.layers.get("BLDG GL")
    assert gl.dxf.color == 40 and gl.dxf.linetype == "CENTER2"
    lines = doc.modelspace().query('LINE[layer=="BLDG GL"]')
    assert sorted(e.get_xdata(cad.TRIMBLE_NAME)[0].value for e in lines) == ["BLDG GL 1", "BLDG GL 2", "BLDG GL A", "BLDG GL B"]
    a = next(e for e in lines if e.get_xdata(cad.TRIMBLE_NAME)[0].value == "BLDG GL A")
    assert a.dxf.start.distance(a.dxf.end) == pytest.approx(12.0)  # 8 m of grid + 2 m each end
    (txt,) = [m for m in doc.modelspace().query("MTEXT") if m.text == "BLDG"]
    assert txt.text == "BLDG" and txt.dxf.color == 1 and txt.dxf.char_height == 1.0
    n, e = lift.site.to_site(4000, 2000)
    assert (txt.dxf.insert.x, txt.dxf.insert.y) == pytest.approx((e, n))
    d = txt.dxf.text_direction.normalize()  # along grids A/B, which run along local +x
    (n0, e0), (n1, e1) = lift.site.to_site(0, 0), lift.site.to_site(1000, 0)
    assert (d.x, d.y) == pytest.approx(((e1 - e0), (n1 - n0)), abs=1e-6)


def test_horizontal_sleeve_ends_stand_in_the_wall_face(tmp_path):
    import math

    import ezdxf

    lift = load(_spec(tmp_path, """
        [[pour]]
        name = "W"
        bot = 99.0
        toc = 101.0
        outline = [[0, 0], [4000, 0], [4000, 600], [0, 600]]
        [[embed]]
        name = "SLV-1"
        kind = "sleeve"
        pour = "W"
        at = [2000, 0]
        at_end = [2000, 600]
        dia = 100
        cl_z = 100.0
    """))
    doc = ezdxf.readfile(outputs.write_dxf(lift, tmp_path / "s.dxf"))
    rings = [e for e in doc.modelspace().query("POLYLINE") if e.dxf.layer == "LD-EMBED-SLEEVE"]
    assert len(rings) == 2 and not doc.modelspace().query("CIRCLE")
    for r in rings:
        pts = [v.dxf.location for v in r.vertices]
        cx, cy, cz = (sum(p[i] for p in pts) / len(pts) for i in range(3))
        assert cz == pytest.approx(100.0, abs=1e-6)
        assert all(math.dist(p, (cx, cy, cz)) == pytest.approx(0.05, abs=1e-9) for p in pts)
        assert max(p[2] for p in pts) - min(p[2] for p in pts) == pytest.approx(0.1, abs=1e-3)  # vertical
        # every point lies in the wall face: no offset along the sleeve axis
        (n0, e0), (n1, e1) = lift.site.to_site(2000, 0), lift.site.to_site(2000, 600)
        ax = ((e1 - e0) / 0.6, (n1 - n0) / 0.6)
        assert all(abs((p[0] - cx) * ax[0] + (p[1] - cy) * ax[1]) < 1e-9 for p in pts)


def test_grid_labels_one_side(tmp_path):
    import ezdxf

    lift = load(_spec(tmp_path, """
        [output]
        grid_layer = "BLDG GL"
        grid_labels = true
        [grids.x]
        1 = 0
        2 = 8000
        [grids.y]
        B = 0
        A = 4000
        [[pour]]
        name = "S"
        toc = 100.0
        outline = [[0, 0], [8000, 0], [8000, 4000], [0, 4000]]
    """))
    doc = ezdxf.readfile(outputs.write_dxf(lift, tmp_path / "g.dxf"))
    labels = {m.text: m for m in doc.modelspace().query("MTEXT")}
    assert set(labels) == {"1", "2", "A", "B"}  # no building label asked for
    for g, (x, y) in {"1": (0, 6800), "2": (8000, 6800), "B": (-2800, 0), "A": (-2800, 4000)}.items():
        n, e = lift.site.to_site(x, y)
        m = labels[g]
        assert (m.dxf.insert.x, m.dxf.insert.y) == pytest.approx((e, n))
        assert m.dxf.layer == "BLDG GL" and m.dxf.color == 256 and m.dxf.char_height == 1.0