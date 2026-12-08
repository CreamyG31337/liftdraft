"""All synthetic: local grid, N 1000 / E 2000."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

from liftdraft import checks, compare as cmp, outputs, sheet as sh
from liftdraft.cli import main
from liftdraft.expr import SpecError, evaluate
from liftdraft.spec import load

EX = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EX))
import make_synthetic  # noqa: E402


@pytest.fixture(scope="module")
def synth(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("synth")
    make_synthetic.main(d / "S-201-lift2.pdf")
    shutil.copy(EX / "synthetic" / "lift2.toml", d / "lift2.toml")
    return d


def _spec(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "t.toml"
    p.write_text(body, encoding="utf-8")
    return p


BASE = """
name = "t"
[grids.x]
A = 0
B = 6000
[grids.y]
1 = 0
2 = 5000
"""


def _by(results, status):
    return [r for r in results if r.status == status]


# ---------------------------------------------------------------- expressions


def test_expr():
    g = {"A": 0.0, "B": 6000.0, "1": 0.0}.__getitem__
    v = {"joint": 12.5}.__getitem__
    assert evaluate("@B+$joint", g, v) == 6012.5
    assert evaluate("(@A+@B)/2", g, v) == 3000
    assert evaluate("@1-300", g, v) == -300
    assert evaluate("6,000", g, v) == 6000
    with pytest.raises(SpecError):
        evaluate("__import__('os')", g, v)


# ---------------------------------------------------------------- the synthetic sheet, end to end


def test_sheet_numbers(synth):
    nums = sh.numbers(synth / "S-201-lift2.pdf")
    texts = {n.text: n for n in nums}
    assert texts["13100"].value == 13100
    assert texts["Ø150"].value == 150 and texts["Ø150"].kind == "dia"
    assert texts["4-Ø25"].value == 25
    assert texts["181.128"].kind == "elev"
    assert any(n.vertical and n.text == "5600" for n in nums)


def test_finds_exactly_the_planted_errors(synth):
    lift = load(synth / "lift2.toml")
    nums = sh.numbers(lift.sheet.file)
    res = checks.run(lift, {n.id: n.value for n in nums})
    bad = [r for r in res if r.status in checks.FAILING]
    assert sorted(s for r in bad for s in r.sheet) == ["D005", "D012"], [(r.what, r.note) for r in bad]
    d005 = next(r for r in bad if "D005" in r.sheet)
    assert d005.measured == pytest.approx(6787.5)
    d012 = next(r for r in bad if "D012" in r.sheet)
    assert d012.measured == pytest.approx(181.182, abs=0.0005)
    assert not _by(res, "UNCHECKED")


def test_query_turns_red_into_purple(synth, tmp_path):
    txt = (synth / "lift2.toml").read_text(encoding="utf-8")
    txt = txt.replace('sheet = "D005"\nvalue = 6800', 'sheet = "D005"\nvalue = 6800\nquery = "RFI: 6800 ignores the joint"')
    txt = txt.replace('value = 181.128', 'value = 181.128\nquery = "RFI: transposed? plane gives 181.182"')
    (synth / "lift2q.toml").write_text(txt, encoding="utf-8")
    assert main(["check", str(synth / "lift2q.toml"), "--out", str(tmp_path)]) == 0
    rep = (tmp_path / "S-201 lift2-report.md").read_text(encoding="utf-8")
    assert "PASS" in rep and "RFI" in rep


def test_registration_and_scale(synth):
    lift = load(synth / "lift2.toml")
    reg, res = outputs.registration(lift)
    assert reg is not None
    x, y = reg.to_pdf(0, 0)
    assert (x, y) == pytest.approx((make_synthetic.OX, make_synthetic.OY), abs=0.05)
    assert next(r for r in res if "scale" in r.what).status == "OK"
    assert not outputs.overlay_fit(lift, reg)


def test_check_writes_everything(synth, tmp_path):
    assert main(["check", str(synth / "lift2.toml"), "--out", str(tmp_path)]) == 1  # the two drawing errors
    for f in ["S-201 lift2.dxf", "S-201 lift2-points.csv", "S-201 lift2-check.pdf", "S-201 lift2-report.md"]:
        assert (tmp_path / f).exists(), f
    rows = (tmp_path / "S-201 lift2-points.csv").read_text().splitlines()
    assert rows[0] == "P,N,E,Z,Code"
    sw = next(r for r in rows if "P1.sw" in r).split(",")
    assert (float(sw[1]), float(sw[2]), float(sw[3])) == pytest.approx((999.7, 1999.7, 181.25))
    ab = next(r for r in rows if "AB-1" in r).split(",")
    assert float(ab[3]) == pytest.approx(181.325)  # TOC + 75 projection


def test_miscited_number(synth):
    txt = (synth / "lift2.toml").read_text(encoding="utf-8").replace('sheet = "D034"', 'sheet = "D035"', 1)
    (synth / "lift2c.toml").write_text(txt, encoding="utf-8")
    lift = load(synth / "lift2c.toml")
    res = checks.run(lift, {n.id: n.value for n in sh.numbers(lift.sheet.file)})
    assert any(r.kind == "cite" and r.status == "ERROR" and "D035" in r.sheet for r in res)


# ---------------------------------------------------------------- Lego rules


def _two(tmp_path, p2_west: str, joint: str = "", extra: str = ""):
    return load(_spec(tmp_path, BASE + f"""
[[pour]]
name = "P1"
outline = [["@A", "@1"], ["@B", "@1"], ["@B", "@2"], ["@A", "@2"]]
toc = 100.0
[[pour]]
name = "P2"
outline = [[{p2_west}, "@1"], [12000, "@1"], [12000, "@2"], [{p2_west.replace('@1', '@2')}, "@2"]]
toc = 100.0
{joint}
{extra}
"""))


def test_overlap_is_an_error(tmp_path):
    res = checks.run(_two(tmp_path, '"@B-10"'))
    assert any(r.kind == "overlap" and r.status == "ERROR" for r in res)


def test_undeclared_gap_is_an_error(tmp_path):
    res = checks.run(_two(tmp_path, '"@B+12.5"'))
    assert any(r.kind == "gap" and r.status == "ERROR" and "12.5" in r.what for r in res)


def test_joint_width_and_taper(tmp_path):
    j = '[[joint]]\nbetween = ["P1", "P2"]\nwidth = 12.5'
    assert next(r for r in checks.run(_two(tmp_path, '"@B+12.5"', j)) if r.kind == "joint").status == "OK"
    assert next(r for r in checks.run(_two(tmp_path, '"@B+10"', j)) if r.kind == "joint").status == "ERROR"
    lift = load(_spec(tmp_path, BASE + """
[[pour]]
name = "P1"
outline = [["@A", "@1"], ["@B", "@1"], ["@B", "@2"], ["@A", "@2"]]
[[pour]]
name = "P2"
outline = [[6012.5, 0], [12000, 0], [12000, 5000], [6020, 5000]]
[[joint]]
between = ["P1", "P2"]
width = 12.5
"""))
    r = next(r for r in checks.run(lift) if r.kind == "joint")
    assert r.status == "ERROR" and "varies" in r.note


def test_embed_rules(tmp_path):
    lift = load(_spec(tmp_path, BASE + """
[[pour]]
name = "P1"
outline = [["@A", "@1"], ["@B", "@1"], ["@B", "@2"], ["@A", "@2"]]
toc = 100.0
[[embed]]
name = "E1"
at = [100, 2500]
dia = 25
min_edge = 150
[[embed]]
name = "E2"
at = [7000, 2500]
[[embed]]
name = "E3"
at = [3000, 2500]
dia = 100
[[embed]]
name = "E4"
at = [3050, 2500]
dia = 100
"""))
    res = checks.run(lift)
    whats = " | ".join(r.what for r in res if r.status == "ERROR")
    assert "E1 edge distance" in whats and "E2 is not inside" in whats and "E3 clashes with E4" in whats


def test_four_corners_need_a_tiebreak(tmp_path):
    body = BASE + """
[[pour]]
name = "P1"
outline = [{n="sw", x=0, y=0}, {n="se", x=6000, y=0}, {n="ne", x=6000, y=5000}, {n="nw", x=0, y=5000}]
toc = { fit = "elev" }
[[elev]]
at = "P1.sw"
value = 100.000
[[elev]]
at = "P1.se"
value = 99.940
[[elev]]
at = "P1.ne"
value = 99.904
[[elev]]
at = "P1.nw"
value = 100.000
"""
    res = checks.run(load(_spec(tmp_path, body)))
    plane = next(r for r in res if r.kind == "plane")
    assert plane.status == "ERROR" and "one of these" in plane.note
    body += '[[grade]]\npour = "P1"\naxis = "x"\nvalue = -1.0\n[[grade]]\npour = "P1"\naxis = "y"\nvalue = 0\n'
    res = checks.run(load(_spec(tmp_path, body)))
    bad = [r for r in res if r.status in checks.FAILING]
    assert len(bad) == 1 and bad[0].what == "TOC at P1.ne" and bad[0].measured == pytest.approx(99.94)


# ---------------------------------------------------------------- two drafters


def test_compare_two_drafters(synth, tmp_path):
    lift = load(synth / "lift2.toml")
    a = outputs.write_dxf(lift, tmp_path / "a.dxf")
    txt = (synth / "lift2.toml").read_text(encoding="utf-8").replace('"@B+$joint"', '"@B"')  # drafter B forgot the joint
    (synth / "lift2b.toml").write_text(txt, encoding="utf-8")
    b = outputs.write_dxf(load(synth / "lift2b.toml"), tmp_path / "b.dxf")
    va, vb = cmp.read_vertices(a, ["LD-POUR"]), cmp.read_vertices(b, ["LD-POUR"])
    pairs = cmp.compare(va, vb, tol=0.001)
    # B's P2 corners collapse onto P1's: two vertices only A has, each 12.5 mm from B's nearest
    only = [p for p in pairs if p.status != "MATCH"]
    assert [p.status for p in only] == ["ONLY_A", "ONLY_A"] and all(p.dxy == pytest.approx(0.0125) for p in only)
    assert cmp.compare(va, va)[0].status == "MATCH"
    assert main(["compare", str(a), str(a), "--layer", "LD-POUR", "--out", str(tmp_path / "same")]) == 0


def test_sheet_units_metres_and_vertex_register(tmp_path):
    lift = load(_spec(tmp_path, BASE + """
[sheet]
units = "m"
register = [
  { pdf = [100, 200], at = "P1.sw" },
  { pdf = [400, 200], at = "P1.se" },
]
[[pour]]
name = "P1"
outline = [{n="sw", x="@A", y="@1"}, {n="se", x="@B", y="@1"}, {n="ne", x="@B", y="@2"}, {n="nw", x="@A", y="@2"}]
toc = 100.0
[[dim]]
sheet = "D001"
value = 6.000
a = "P1.sw"
b = "P1.se"
axis = "x"
[[dim]]
sheet = "D002"
unit = "mm"
value = 5000
a = "P1.sw"
b = "P1.nw"
axis = "y"
"""))
    assert lift.sheet.units == "m"
    assert lift.sheet.register[0][1] == (0.0, 0.0) and lift.sheet.register[1][1] == (6000.0, 0.0)
    res = checks.run(lift, {"D001": 6.0, "D002": 5000.0})
    assert all(r.status == "OK" for r in res)
    d1 = next(r for r in res if r.sheet == ["D001"])
    d2 = next(r for r in res if r.sheet == ["D002"])
    assert d1.unit == "m" and d1.expected == pytest.approx(6.0) and d1.measured == pytest.approx(6.0)
    assert d2.unit == "mm" and d2.expected == pytest.approx(5000.0)


def test_compare_ocs_to_wcs_and_3d_matching(tmp_path):
    import ezdxf

    # Build a DXF with a tilted CIRCLE (non-Z extrusion) and a 3D wall with top + bottom at the same XY
    doc_a = ezdxf.new("R2013")
    msp_a = doc_a.modelspace()
    msp_a.add_line((2000.0, 1000.0, 105.0), (2006.0, 1000.0, 105.0), dxfattribs={"layer": "WALL"})
    msp_a.add_circle((2003.0, 1000.0, 105.0), 0.025, dxfattribs={"layer": "DOWEL"})
    msp_a.add_line((1999.0, 999.0, 105.0), (2007.0, 999.0, 105.0), dxfattribs={"layer": "LD-GRID"})
    pa = tmp_path / "a.dxf"
    doc_a.saveas(pa)

    doc_b = ezdxf.new("R2013")
    msp_b = doc_b.modelspace()
    # Bottom line first (Z=104.0), then top line (Z=105.0) at identical XY
    msp_b.add_line((2000.0, 1000.0, 104.0), (2006.0, 1000.0, 104.0), dxfattribs={"layer": "WALL"})
    msp_b.add_line((2000.0, 1000.0, 105.0), (2006.0, 1000.0, 105.0), dxfattribs={"layer": "WALL"})
    # Tilted circle whose WCS center is (2003, 1000, 105)
    c = msp_b.add_circle((0, 0, 0), 0.025, dxfattribs={"layer": "DOWEL", "extrusion": (0.02, -0.01, 1.0)})
    c.dxf.center = c.ocs().from_wcs((2003.0, 1000.0, 105.0))
    pb = tmp_path / "b.dxf"
    doc_b.saveas(pb)

    va = cmp.read_vertices(pa, exclude_layers=["LD-GRID"])
    vb = cmp.read_vertices(pb)
    pairs = cmp.compare(va, vb, tol=0.001, ztol=0.001)
    # All 3 vertices in A (2 top wall corners + 1 dowel) must MATCH their 3D partners in B
    matched = [p for p in pairs if p.status == "MATCH"]
    assert len(matched) == 3
    assert all(p.status == "ONLY_B" for p in pairs if p.status != "MATCH")


def test_trig_expr_and_pour_holes_island_joint(tmp_path):
    lift = load(_spec(tmp_path, BASE + """
[vars]
flare = "1000 * tan(45)"
[[pour]]
name = "SLAB"
outline = [["@A", "@1"], ["@B", "@1"], ["@B", "@2"], ["@A", "@2"]]
holes = [
  [[1000, 1000], [3000, 1000], [3000, 2000], [1000, 2000]],
]
toc = 100.0
[[pour]]
name = "ISLAND"
outline = [[1025, 1025], [2975, 1025], [2975, 1975], [1025, 1975]]
toc = 100.2
[[joint]]
between = ["SLAB", "ISLAND"]
width = 25
"""))
    assert lift.vars["flare"] == pytest.approx(1000.0)
    res = checks.run(lift)
    assert all(r.status == "OK" for r in res)
    dxf = outputs.write_dxf(lift, tmp_path / "island.dxf")
    vs = cmp.read_vertices(dxf, ["LD-POUR"])
    assert len(vs) == 12  # 4 outer + 4 hole + 4 island


# ---------------------------------------------------------------- stepped foundations


SQ = """
[[pour]]
name = "P1"
outline = [{n="sw", x=0, y=0}, {n="se", x=6000, y=0}, {n="ne", x=6000, y=5000}, {n="nw", x=0, y=5000}]
"""


def test_bot_thickness_and_rejections(tmp_path):
    lift = load(_spec(tmp_path, BASE + SQ + "toc = 101.0\nthickness = 1000\n"))
    assert lift.pour("P1").bot.z(0, 0) == pytest.approx(100.0)
    assert lift.pour("P1").toc.z(0, 0) == pytest.approx(101.0)
    lift = load(_spec(tmp_path, BASE + SQ + "bot = 100.0\nthickness = 600\n"))
    assert lift.pour("P1").toc.z(0, 0) == pytest.approx(100.6)
    lift = load(_spec(tmp_path, BASE + SQ + "bot = 100.0\ntoc = 101.0\nthickness = 1000\n"))
    assert lift.pour("P1").bot is not None and lift.pour("P1").toc is not None
    with pytest.raises(SpecError, match="thickness"):
        load(_spec(tmp_path, BASE + SQ + "bot = 100.0\ntoc = 101.0\nthickness = 500\n"))
    with pytest.raises(SpecError, match="bot needs"):
        load(_spec(tmp_path, BASE + SQ + "bot = 100.0\n"))
    with pytest.raises(SpecError, match="thickness needs"):
        load(_spec(tmp_path, BASE + SQ + "thickness = 250\n"))


def test_dxf_is_aci_wireframe_and_stake_codes(tmp_path):
    lift = load(_spec(tmp_path, BASE + """
[[pour]]
name = "F1"
layer = "FTG"
color = 30
code = "FTG"
outline = [{n="sw", x=0, y=0}, {n="se", x=2000, y=0}, {n="ne", x=2000, y=1500}, {n="nw", x=0, y=1500}]
bot = 100.0
toc = 101.0
[[pour]]
name = "S1"
outline = [{n="sw", x=3000, y=0}, {n="se", x=4000, y=0}, {n="ne", x=4000, y=1000}, {n="nw", x=3000, y=1000}]
toc = 100.0
"""))
    dxf = outputs.write_dxf(lift, tmp_path / "fdn.dxf")
    import ezdxf
    doc = ezdxf.readfile(dxf)
    for name, color in (("FTG-US", 30), ("FTG-TO", 30), ("FTG-VERT", 30), ("LD-POUR", 7)):
        layer = doc.layers.get(name)
        assert layer.dxf.color == color
        assert layer.rgb is None and not layer.dxf.hasattr("true_color")
    ents = [e for e in doc.modelspace() if e.dxf.layer.startswith("FTG")]
    assert {e.dxftype() for e in ents} == {"POLYLINE", "LINE"}
    assert all(e.dxf.color == 256 and not e.dxf.hasattr("true_color") for e in ents)
    us = next(e for e in ents if e.dxf.layer == "FTG-US")
    to = next(e for e in ents if e.dxf.layer == "FTG-TO")
    assert all(v.dxf.location.z == pytest.approx(100.0) for v in us.vertices)
    assert all(v.dxf.location.z == pytest.approx(101.0) for v in to.vertices)
    assert len([e for e in ents if e.dxftype() == "LINE"]) == 4
    # the slab that only has a top stays on LD-POUR, one polyline, stake code TOC
    assert len(list(cmp.read_vertices(dxf, ["LD-POUR"]))) == 4
    outputs.write_csv(lift, tmp_path / "pts.csv")
    rows = (tmp_path / "pts.csv").read_text(encoding="utf-8").splitlines()
    us_row = next(r for r in rows if "F1.sw FTG-US" in r).split(",")
    to_row = next(r for r in rows if "F1.sw FTG-TO" in r).split(",")
    assert float(us_row[3]) == pytest.approx(100.0) and float(to_row[3]) == pytest.approx(101.0)
    assert any("S1.sw TOC" in r for r in rows)
    with pytest.raises(SpecError, match="ACI"):
        load(_spec(tmp_path, BASE + SQ + "layer = 'FTG'\ncolor = 1\nbot = 100\ntoc = 101\n"
                   "[[pour]]\nname = 'F2'\nlayer = 'FTG'\ncolor = 2\nbot = 100\ntoc = 101\n"
                   "outline = [[6000, 0], [8000, 0], [8000, 5000], [6000, 5000]]\n"))


def test_stacked_is_not_a_clash_and_shared_z_gaps_still_are(tmp_path):
    def pair(p2, extra=""):
        return checks.run(load(_spec(tmp_path, BASE + f"""
[[pour]]
name = "P1"
bot = 100.0
toc = 101.0
outline = [[0, 0], [6000, 0], [6000, 5000], [0, 5000]]
[[pour]]
name = "P2"
{p2}
outline = [[1000, 1000], [5000, 1000], [5000, 4000], [1000, 4000]]
{extra}
""")))
    # dado sits on the footing: plan overlap, elevations only touch
    res = pair("bot = 101.0\ntoc = 102.1")
    assert not any(r.kind in ("overlap", "gap") and r.status == "ERROR" for r in res)
    # true volume overlap
    res = pair("bot = 100.5\ntoc = 102.0")
    assert any(r.kind == "overlap" and r.status == "ERROR" for r in res)
    # separated vertically, still overlapping in plan
    res = pair("bot = 103.0\ntoc = 104.0")
    assert not any(r.status == "ERROR" for r in res)
    # 12.5 mm gap is fine when the Z ranges don't meet, and an error when they do
    def beside(bot, toc):
        return checks.run(load(_spec(tmp_path, BASE + f"""
[[pour]]
name = "P1"
bot = 100.0
toc = 101.0
outline = [[0, 0], [6000, 0], [6000, 5000], [0, 5000]]
[[pour]]
name = "P2"
bot = {bot}
toc = {toc}
outline = [[6012.5, 0], [9000, 0], [9000, 5000], [6012.5, 5000]]
""")))
    assert not any(r.kind == "gap" for r in beside(102.0, 103.0))
    assert any(r.kind == "gap" and r.status == "ERROR" for r in beside(100.2, 100.8))


def test_monolithic_contact_allows_only_a_zero_gap(tmp_path):
    def touch(gap, how):
        return checks.run(load(_spec(tmp_path, BASE + f"""
[[pour]]
name = "P1"
group = "fdn"
bot = 100.0
toc = 101.0
outline = [[0, 0], [6000, 0], [6000, 5000], [0, 5000]]
[[pour]]
name = "P2"
{how}
bot = 100.0
toc = 101.6
outline = [[{gap}, 0], [9000, 0], [9000, 5000], [{gap}, 5000]]
""")))
    res = touch(6000, 'group = "fdn"')
    assert any(r.kind == "contact" and r.status == "OK" for r in res)
    assert not any(r.kind == "gap" for r in res)
    res = touch(6012.5, 'group = "fdn"')
    assert any(r.kind == "gap" and r.status == "ERROR" and "12.5" in r.what for r in res)
    res = touch(6000, "")  # no group: 0 mm is still an undeclared gap
    assert any(r.kind == "gap" and r.status == "ERROR" for r in res)
    res = checks.run(load(_spec(tmp_path, BASE + """
[[pour]]
name = "P1"
bot = 100.0
toc = 101.0
outline = [[0, 0], [6000, 0], [6000, 5000], [0, 5000]]
[[pour]]
name = "P2"
bot = 100.0
toc = 101.0
outline = [[6000, 0], [9000, 0], [9000, 5000], [6000, 5000]]
[[contact]]
pours = ["P1", "P2"]
""")))
    assert any(r.kind == "contact" and r.status == "OK" for r in res)
    assert not any(r.status == "ERROR" for r in res)


def test_apron_offset_is_exempt_from_lego(tmp_path):
    lift = load(_spec(tmp_path, BASE + """
[[pour]]
name = "P1"
group = "fdn"
bot = 100.0
toc = 101.0
thickness = 1000
outline = [[0, 0], [6000, 0], [6000, 5000], [0, 5000]]
[[pour]]
name = "P2"
group = "fdn"
bot = 100.0
toc = 100.2
thickness = 200
outline = [[6000, 0], [7500, 0], [7500, 5000], [6000, 5000]]
[[apron]]
name = "infill"
group = "fdn"
offset_mm = 250
min_thickness_mm = 400
at = "bot"
"""))
    xs = [x for x, _y in lift.aprons[0].parts[0][0]]
    ys = [y for _x, y in lift.aprons[0].parts[0][0]]
    assert min(xs) == pytest.approx(-250) and max(xs) == pytest.approx(6250)
    assert min(ys) == pytest.approx(-250) and max(ys) == pytest.approx(5250)
    assert lift.aprons[0].parts[0][1] == pytest.approx(100.0)
    res = checks.run(lift)
    assert not any(r.kind in ("overlap", "gap") and r.status == "ERROR" for r in res)
    assert next(r for r in res if r.kind == "apron" and "offset" in r.what).status == "OK"
    dxf = outputs.write_dxf(lift, tmp_path / "apron.dxf")
    import ezdxf
    doc = ezdxf.readfile(dxf)
    assert doc.layers.get("LD-INFILL").dxf.color == 4
    assert doc.layers.get("LD-INFILL").rgb is None


def test_vertical_dims_bot_elev_and_levels(tmp_path):
    lift = load(_spec(tmp_path, BASE + SQ + """
bot = 100.0
toc = 101.0
[[elev]]
at = "P1.sw"
of = "bot"
value = 100.0
sheet = "D001"
[[dim]]
axis = "z"
a = "P1.bot"
b = "P1.toc"
value = 1000
sheet = "D002"
[levels]
FF = 102.5
[[elev]]
of = "FF"
value = 102.5
sheet = "D003"
[[dim]]
a = "P1.toc"
b = "level:FF"
value = 1500
"""))
    res = checks.run(lift, {"D001": 100.0, "D002": 1000.0, "D003": 102.5})
    assert all(r.status == "OK" for r in res)
    assert next(r for r in res if "U/S" in r.what).measured == pytest.approx(100.0)
    ff = next(r for r in res if "level:FF" in r.what)
    assert ff.measured == pytest.approx(1500)
    with pytest.raises(SpecError, match="unknown level"):
        load(_spec(tmp_path, BASE + SQ + "toc = 101\n[levels]\nFF = 102.5\n[[dim]]\naxis = \"z\"\na = \"P1.toc\"\nb = \"level:ZZ\"\nvalue = 1\n"))
    sloped = load(_spec(tmp_path, BASE + SQ + """
toc = { at = "sw", z = 101.0, grade_x = -1.0 }
thickness = 1000
[[dim]]
axis = "z"
a = "P1.bot"
b = "P1.toc"
value = 1000
[[dim]]
axis = "z"
a = "P1.sw.bot"
b = "P1.se.toc"
value = 940
"""))
    res = checks.run(sloped)
    bad = next(r for r in res if r.status == "ERROR")
    assert "sloped" in bad.note
    ok = next(r for r in res if r.what.startswith("P1.sw.bot"))
    assert ok.status == "OK" and ok.measured == pytest.approx(940)


def test_sheet_pages_and_section_ids(tmp_path):
    with pytest.raises(SpecError, match="needs page"):
        load(_spec(tmp_path, BASE + SQ + """
toc = 100
[sheet]
pages = [1, 2]
[[dim]]
sheet = "D001"
value = 6000
a = "P1.sw"
b = "P1.se"
axis = "x"
"""))
    lift = load(_spec(tmp_path, BASE + SQ + """
bot = 100
toc = 101
[sheet]
pages = [1, 2]
page = 1
[[dim]]
page = 2
sheet = "D014"
axis = "z"
value = 1000
a = "P1.bot"
b = "P1.toc"
[[ignore]]
page = 2
sheet = ["D001-D003"]
reason = "section titles"
"""))
    assert lift.dims[0].sheet == ["P2:D014"]
    assert lift.ignore["P2:D001"] == "section titles"
    assert lift.sheet.page == 1 and [sp.id for sp in lift.sheet.pages] == ["P1", "P2"]
    lift = load(_spec(tmp_path, BASE + SQ + """
toc = 100
[[sheet]]
page = 1
id = "S1"
[[sheet]]
page = 2
id = "S2"
[[elev]]
page = 2
sheet = "D014"
at = "P1.sw"
value = 100
"""))
    assert lift.elevs[0].sheet == ["S2:D014"]


def test_foundation_sheet_checks_clean(tmp_path):
    import pymupdf

    import make_foundation
    d = tmp_path / "fdn"
    d.mkdir()
    make_foundation.main(d / "foundation.pdf")
    shutil.copy(EX / "synthetic" / "foundation.toml", d / "foundation.toml")
    out = d / "out"
    assert main(["check", str(d / "foundation.toml"), "--out", str(out)]) == 0
    assert "PASS" in (out / "synthetic-foundation-report.md").read_text(encoding="utf-8")
    doc = pymupdf.open(out / "synthetic-foundation-check.pdf")
    assert doc.page_count >= 2
    assert any(True for _ in doc[0].annots()) and any(True for _ in doc[1].annots())
    assert (out / "synthetic-foundation-check-p2.png").exists()
    csv = (out / "synthetic-foundation-points.csv").read_text(encoding="utf-8")
    assert "F1.sw FTG-US" in csv and "F1.sw FTG-TO" in csv and "INFILL" in csv
    dxf = out / "synthetic-foundation.dxf"
    assert main(["compare", str(dxf), str(dxf), "--z", "--out", str(d / "same")]) == 0
    assert main(["compare", str(dxf), str(dxf), "--layer-a", "FTG-US", "--layer-b", "FTG-TO",
                 "--z", "--ztol-mm", "1", "--search", "2", "--out", str(d / "ust")]) == 1
    offs = [row for row in (d / "ust" / "compare.csv").read_text(encoding="utf-8").splitlines() if row.startswith("OFF")]
    assert offs and all(abs(float(row.split(",")[-1]) - 1000) < 1.5 for row in offs)
    assert main(["dims", str(d / "foundation.pdf"), "--pages", "1,2", "--out", str(d / "dims")]) == 0
    table = (d / "dims" / "sheet-numbers.md").read_text(encoding="utf-8")
    assert "P1:D004" in table and "P2:D010" in table


