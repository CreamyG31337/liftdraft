"""Trench rebates (grate ledges) and the L edge angles cast into them. Made-up coordinates."""
from __future__ import annotations

import ezdxf
import pytest

from liftdraft import checks, setout
from liftdraft.expr import SpecError
from liftdraft.outputs import stake_points, write_dxf
from liftdraft.seccheck import model_cut
from liftdraft.spec import load

SLAB = """
name = "r"
[[pour]]
name = "S1"
group = "slab"
outline = [{ n = "a", x = 0, y = 0 }, { n = "b", x = 3000, y = 0 }, { n = "c", x = 3000, y = 3000 }, { n = "d", x = 0, y = 3000 }]
toc = { at = [3000, 0], z = 100.000, grade_x = -0.5, grade_y = 1.0 }
bot = 99.600
[[pour]]
name = "S2"
group = "slab"
outline = [{ n = "a", x = 3000, y = 0 }, { n = "b", x = 6000, y = 0 }, { n = "c", x = 6000, y = 3000 }, { n = "d", x = 3000, y = 3000 }]
toc = { at = [3000, 0], z = 100.000, grade_x = 0.5, grade_y = 1.0 }
bot = 99.600
[tolerance.class.ANGLE]
across = 2
along = 10
v = 2
"""

TRENCH = """
[[recess]]
name = "T1"
pour = ["S1", "S2"]
outline = [{{ n = "a", x = 300, y = 200 }}, {{ n = "b", x = 5700, y = 200 }}, {{ n = "c", x = 5700, y = 500 }}, {{ n = "d", x = 300, y = 500 }}]
floor = {{ at = "b", z = 99.850, grade_x = 0.5 }}
rebate = {{ width = {w}, depth = {d}{edges} }}
{angle}
"""


def _lift(tmp_path, w=50, d=40, edges=', edges = ["a-b", "c-d"]', angle='edge_angle = { tolerance = "ANGLE" }',
          extra=""):
    p = tmp_path / "r.toml"
    p.write_text(SLAB + TRENCH.format(w=w, d=d, edges=edges, angle=angle) + extra, encoding="utf-8")
    return load(p)


def _bad(lift):
    return [r for r in checks.run(lift) if r.status not in ("OK", "IGNORED")]


def test_long_side_rebates_and_angles(tmp_path):
    lift = _lift(tmp_path)
    t = lift.recess("T1")
    assert t.footprint.area == pytest.approx(5400 * 300 + 2 * 5400 * 50)
    a1, a2 = t.angles
    assert a1.outer == ((300, 150), (5700, 150)) and a1.nose == ((300, 200), (5700, 200))
    assert a2.outer == ((5700, 550), (300, 550))
    assert not _bad(lift)


def test_all_round_rebate_is_mitred(tmp_path):
    lift = _lift(tmp_path, edges="")
    t = lift.recess("T1")
    assert t.footprint.area == pytest.approx((5400 + 100) * (300 + 100))  # corners filled square
    ends = {pt for g in t.angles for pt in g.outer}
    assert ends == {(250, 150), (5750, 150), (5750, 550), (250, 550)}  # the outer faces meet at the corners


def test_angle_points_are_citable(tmp_path):
    lift = _lift(tmp_path, extra="""
[[dim]]
value = 50
a = "T1.A1.ns"
b = "T1.A1.s"
axis = "y"
[[dim]]
value = 5400
a = "T1.A2.s"
b = "T1.A2.e"
axis = "x"
[[given]]
recess = "T1"
attr = "rebate_depth"
value = 40
[[elev]]
at = [1500, 200]
of = "seat"
pour = "T1"
value = 99.9695
""")
    res = [r for r in checks.run(lift) if r.kind in ("dim", "given", "elev")]
    assert len(res) == 4 and all(r.status == "OK" for r in res), [(r.what, r.measured, r.note) for r in res]
    with pytest.raises(SpecError, match="has .s .e"):
        _lift(tmp_path, extra='[[dim]]\nvalue = 1\na = "T1.A1.x"\nb = "T1.A1.s"\naxis = "y"\n')


def test_rebate_as_deep_as_the_channel(tmp_path):
    bad = _bad(_lift(tmp_path, d=200))
    assert any("not below the grate seat" in r.what for r in bad)


def test_rebate_leaving_the_slab(tmp_path):
    bad = _bad(_lift(tmp_path, w=250))
    assert any("rebate leaves" in r.what for r in bad)


def test_bad_rebate_specs(tmp_path):
    with pytest.raises(SpecError, match="not a side"):
        _lift(tmp_path, edges=', edges = ["a-c"]')
    with pytest.raises(SpecError, match="give rebate too"):
        p = tmp_path / "x.toml"
        p.write_text(SLAB + '[[recess]]\nname = "T"\npour = "S1"\nfloor = 99.8\nedge_angle = true\n'
                     'outline = [[300, 200], [900, 200], [900, 500]]\n', encoding="utf-8")
        load(p)


def test_dxf_angle_lines_bend_at_the_valley(tmp_path):
    lift = _lift(tmp_path)
    doc = ezdxf.readfile(write_dxf(lift, tmp_path / "r.dxf"))
    lines = {e.get_xdata("TrimbleName")[0].value: [tuple(p) for p in e.points()]
             for e in doc.modelspace() if e.dxf.layer == "LD-EDGE-ANGLE"}
    assert set(lines) == {f"T1.A{k} ANGLE {w}" for k in (1, 2) for w in ("TOP", "HEEL", "NOSE")}
    top = lines["T1.A1 ANGLE TOP"]
    assert len(top) == 3 and top[1][2] == pytest.approx(100.0015)  # down at the valley, x = 3000
    heel = lines["T1.A1 ANGLE HEEL"]
    assert all(h[2] == pytest.approx(t[2] - 0.040) for h, t in zip(heel, top))


def test_channel_top_ring_stops_at_the_seat(tmp_path):
    lift = _lift(tmp_path)
    doc = ezdxf.readfile(write_dxf(lift, tmp_path / "r.dxf"))
    top = next(e for e in doc.modelspace() if e.has_xdata("TrimbleName")
               and e.get_xdata("TrimbleName")[0].value == "T1 RCS TOP")
    corner = next(p for p in top.points() if p.z and abs(p.x - 0.3) < 1e-6 and abs(p.y - 0.2) < 1e-6)
    assert corner.z == pytest.approx(100.0155 - 0.040)  # slab top 100 + 0.5 % x 2.7 m + 1 % x 0.2 m, less the rebate


def test_section_cuts_the_ledge(tmp_path):
    lift = _lift(tmp_path)
    cut = model_cut(lift, {"p0": (1500, -500), "p1": (1500, 1500), "register": []})
    labels = {lab for *_, lab in cut.segments}
    assert "T1-REBATE" in labels and "T1-RECESS" in labels


def test_stake_points_and_angle_tolerances(tmp_path):
    lift = _lift(tmp_path, angle='edge_angle = { tolerance = "ANGLE", stake_every = 2000, code = "GRATE" }')
    codes = [r[4] for r in stake_points(lift) if ".A1" in r[4]]
    assert codes == ["T1.A1.s GRATE-TOP", "T1.A1+2000 GRATE-TOP", "T1.A1+4000 GRATE-TOP", "T1.A1.e GRATE-TOP",
                     "T1.A1.ns GRATE-SEAT", "T1.A1.ne GRATE-SEAT"]
    pts = {s.name: s for s in setout.setout_points(lift)}
    a1, a2 = pts["T1.A1+2000"], pts["T1.A2.s"]
    assert a1.tol.across == 2 and a1.group == "T1.A1"
    assert a1.tol.axis_deg == pytest.approx(0.0) and a2.tol.axis_deg == pytest.approx(180.0)  # each along its own edge
    assert pts["T1.a"].tol is None  # the channel corners have no tolerance of their own here
