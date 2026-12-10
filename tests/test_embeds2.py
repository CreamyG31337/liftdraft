"""Sloped pipes, crane rails, embed plates, rotated grids and rows of anchors. Made-up coordinates."""
from __future__ import annotations

import math

import ezdxf
import pytest

from liftdraft import checks
from liftdraft.cad import Pt
from liftdraft.cad3d import cut_section
from liftdraft.expr import SpecError
from liftdraft.outputs import stake_points, write_dxf
from liftdraft.spec import load

SLAB = """
name = "e"
[[pour]]
name = "S"
outline = [{ n = "a", x = 0, y = 0 }, { n = "b", x = 10000, y = 0 }, { n = "c", x = 10000, y = 3000 }, { n = "d", x = 0, y = 3000 }]
bot = 100.000
toc = 101.000
"""


def _lift(tmp_path, extra):
    p = tmp_path / "e.toml"
    p.write_text(SLAB + extra, encoding="utf-8")
    return load(p)


def _bad(lift):
    return [r for r in checks.run(lift) if r.status not in ("OK", "IGNORED")]


PIPE = """
[[embed]]
name = "P1"
kind = "sleeve"
at = [0, 1500]
at_end = [10000, 1500]
dia = 200
invert = {inv}
{end}
"""


def test_sloped_pipe_by_grade_and_invert_end(tmp_path):
    a = _lift(tmp_path, PIPE.format(inv=100.5, end="grade = -2.0")).embed("P1")
    b = _lift(tmp_path, PIPE.format(inv=100.5, end="invert_end = 100.3")).embed("P1")
    assert a.z_end == pytest.approx(100.3 + 0.1) and b.z_end == pytest.approx(a.z_end)
    assert a.cl_z == pytest.approx(100.6)


def test_sloped_pipe_cover_is_checked_at_the_low_end(tmp_path):
    lift = _lift(tmp_path, PIPE.format(inv=100.15, end="grade = -2.0"))  # 99.95 at the far end: cuts the bottom
    assert any("vertical cover" in r.what for r in _bad(lift))
    assert not _bad(_lift(tmp_path, PIPE.format(inv=100.4, end="grade = -2.0")))


def test_pipe_inverts_and_grade_cited(tmp_path):
    lift = _lift(tmp_path, PIPE.format(inv=100.5, end="grade = -2.0") + """
[[elev]]
at = "P1"
of = "invert"
value = 100.500
[[elev]]
at = "P1"
of = "invert_end"
value = 100.300
[[given]]
embed = "P1"
attr = "grade"
value = -2.0
""")
    res = [r for r in checks.run(lift) if r.kind in ("elev", "given")]
    assert len(res) == 3 and all(r.status == "OK" for r in res), [(r.what, r.measured) for r in res]


def test_sloped_pipe_in_a_section(tmp_path):
    lift = _lift(tmp_path, PIPE.format(inv=100.5, end="grade = -2.0"))
    from liftdraft.seccheck import model_cut
    cut = model_cut(lift, {"p0": (5000, -500), "p1": (5000, 3500), "register": []})
    (s, z, r, name), = cut.circles
    assert name == "P1" and z == pytest.approx(100.5 + 0.1 - 0.1) and r == 100


def test_both_ends_given_is_refused(tmp_path):
    with pytest.raises(SpecError, match="not both"):
        _lift(tmp_path, PIPE.format(inv=100.5, end="grade = -2.0\ninvert_end = 100.3"))


RAIL = """
[[embed]]
name = "R{n}"
kind = "rail"
at = [500, {y}]
at_end = [9500, {y}]
top = {top}
stake_every = 3000
"""


def test_crane_rails_gauge_and_stake_every(tmp_path):
    lift = _lift(tmp_path, RAIL.format(n=1, y=500, top=101.08) + RAIL.format(n=2, y=2500, top=101.08) + """
[[dim]]
value = 2000
a = "R1"
b = "R2"
axis = "y"
[[elev]]
at = "R1"
of = "invert"
value = 101.080
""")
    assert not _bad(lift)
    codes = [row[4] for row in stake_points(lift) if row[4].startswith("R1")]
    assert codes == ["R1 TOR", "R1+3000 TOR", "R1+6000 TOR", "R1-END TOR"]
    elev = next(r for r in checks.run(lift) if r.kind == "elev")
    assert elev.what.startswith("top of R1")


def test_rail_below_the_concrete(tmp_path):
    assert any("below the concrete" in r.what for r in _bad(_lift(tmp_path, RAIL.format(n=1, y=500, top=100.9))))


PLATE = """
[[embed]]
name = "{name}"
kind = "plate"
at = {at}
size = [400, 600]
rotate = {rot}
min_edge = 100
"""


def test_plate_corners_rotation_and_flush_top(tmp_path):
    lift = _lift(tmp_path, PLATE.format(name="PL1", at="[2000, 1500]", rot=90))
    e = lift.embed("PL1")
    xs = sorted(round(x) for x, _ in e.plate_corners())
    ys = sorted(round(y) for _, y in e.plate_corners())
    assert xs == [1700, 1700, 2300, 2300] and ys == [1300, 1300, 1700, 1700]
    assert not _bad(lift)
    rows = [r for r in stake_points(lift) if r[4].startswith("PL1")]
    assert len(rows) == 4 and all(r[3] == pytest.approx(101.0) for r in rows)


def test_plate_edge_distance_and_overlap(tmp_path):
    bad = _bad(_lift(tmp_path, PLATE.format(name="PL1", at="[250, 1500]", rot=0)))
    assert any("edge distance" in r.what for r in bad)
    bad = _bad(_lift(tmp_path, PLATE.format(name="PL1", at="[2000, 1500]", rot=0)
                     + PLATE.format(name="PL2", at="[2300, 1500]", rot=0)))
    assert any("overlaps plate" in r.what for r in bad)


def test_plate_needs_size(tmp_path):
    with pytest.raises(SpecError, match="size"):
        _lift(tmp_path, '\n[[embed]]\nname = "X"\nkind = "plate"\nat = [1, 1]\n')


def test_rotated_grid_and_row_toward(tmp_path):
    lift = _lift(tmp_path, """
[[embed]]
name = "AB"
kind = "anchor"
at = [1000, 1000]
dia = 25
pattern = { nx = 2, ny = 2, dx = 300, dy = 200, rotate = 30 }
[[embed]]
name = "DW"
kind = "anchor"
at = "S.a"
dia = 20
min_edge = 50
pattern = { n = 5, spacing = 250, toward = "S.c" }
""")
    ab4 = lift.embed("AB-4")
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    assert (ab4.x, ab4.y) == pytest.approx((1000 + 300 * c - 200 * s, 1000 + 300 * s + 200 * c))
    dw5 = lift.embed("DW-5")
    L = math.hypot(10000, 3000)
    assert (dw5.x, dw5.y) == pytest.approx((1000 * 10000 / L, 1000 * 3000 / L))
    assert lift.embed("DW-1").x == 0  # on the corner: min_edge must flag it
    assert any("DW-1" in r.what for r in _bad(lift))


def test_dxf_layers_for_new_embeds(tmp_path):
    lift = _lift(tmp_path, PIPE.format(inv=100.5, end="grade = -2.0") + RAIL.format(n=1, y=500, top=101.08)
                 + PLATE.format(name="PL1", at="[2000, 2000]", rot=0))
    doc = ezdxf.readfile(write_dxf(lift, tmp_path / "e.dxf"))
    layers = {e.dxf.layer for e in doc.modelspace()}
    assert {"LD-EMBED-SLEEVE", "LD-RAIL", "LD-EMBED-PLATE"} <= layers
    pipe = next(e for e in doc.modelspace() if e.dxftype() == "LINE" and e.dxf.layer == "LD-EMBED-SLEEVE")
    assert pipe.dxf.start.z == pytest.approx(100.6) and pipe.dxf.end.z == pytest.approx(100.4)


def test_level_section_still_cuts_old_style(tmp_path):
    lift = _lift(tmp_path, PIPE.format(inv=100.5, end=""))
    cut = cut_section(lift.pours, Pt(5000, -500), Pt(5000, 3500))
    assert cut.segments
