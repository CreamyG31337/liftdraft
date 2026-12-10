"""Slabs that drain: falls that must meet, and trenches cut into the top. Made-up coordinates."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import ezdxf
import pytest

from liftdraft import checks
from liftdraft.cli import main
from liftdraft.expr import SpecError
from liftdraft.outputs import stake_points, write_dxf
from liftdraft.seccheck import model_cut
from liftdraft.spec import load

EX = Path(__file__).resolve().parents[1] / "examples"

FALLS = """
name = "d"
[[pour]]
name = "S1"
group = "slab"
outline = [{{ n = "a", x = 0, y = 0 }}, {{ n = "b", x = 3000, y = 0 }}, {{ n = "c", x = 3000, y = 6000 }}, {{ n = "d", x = 0, y = 6000 }}]
toc = {{ at = [3000, 0], z = 100.000, grade_x = -0.5, grade_y = 1.0 }}
bot = 99.600
[[pour]]
name = "S2"
group = "slab"
outline = [{{ n = "a", x = 3000, y = 0 }}, {{ n = "b", x = 6000, y = 0 }}, {{ n = "c", x = 6000, y = 6000 }}, {{ n = "d", x = 3000, y = 6000 }}]
toc = {{ at = [3000, 0], z = {s2_z}, grade_x = 0.5, grade_y = 1.0 }}
bot = 99.600
[[contact]]
pours = ["S1", "S2"]
continuous = {continuous}
"""

TRENCH = """
[[recess]]
name = "T1"
pour = {pour}
outline = [{{ n = "a", x = 300, y = 200 }}, {{ n = "b", x = {x1}, y = 200 }}, {{ n = "c", x = {x1}, y = 500 }}, {{ n = "d", x = 300, y = 500 }}]
floor = {{ at = "b", z = {fz}, grade_x = 0.5 }}
min_cover = 150
"""


def _lift(tmp_path, s2_z=100.000, continuous="true", trench=None):
    p = tmp_path / "d.toml"
    p.write_text(FALLS.format(s2_z=s2_z, continuous=continuous) + (trench or ""), encoding="utf-8")
    return load(p)


def _bad(lift):
    return [r for r in checks.run(lift) if r.status not in ("OK", "IGNORED")]


def _trench(pour='["S1", "S2"]', x1=5700, fz=99.850):
    return TRENCH.format(pour=pour, x1=x1, fz=fz)


def test_falls_that_meet_are_ok(tmp_path):
    res = checks.run(_lift(tmp_path))
    meet = [r for r in res if "meet" in r.what]
    assert len(meet) == 1 and meet[0].status == "OK" and meet[0].measured == pytest.approx(0.0, abs=0.01)


def test_a_step_between_falls_is_an_error(tmp_path):
    bad = _bad(_lift(tmp_path, s2_z=100.005))
    assert any("meet" in r.what and r.measured == pytest.approx(5.0) for r in bad)


def test_steps_are_only_checked_when_asked(tmp_path):
    assert not [r for r in checks.run(_lift(tmp_path, s2_z=100.005, continuous="false")) if "meet" in r.what]


def test_trench_across_both_falls(tmp_path):
    lift = _lift(tmp_path, trench=_trench())
    t1 = lift.recess("T1")
    assert t1.floor.z(300, 350) == pytest.approx(99.823)
    assert not _bad(lift)
    codes = [r[4] for r in stake_points(lift) if r[4].startswith("T1")]
    assert codes[:2] == ["T1.a RCS-TOP", "T1.a RCS-INV"] and len(codes) == 8


def test_trench_top_edge_bends_at_the_valley(tmp_path):
    lift = _lift(tmp_path, trench=_trench())
    doc = ezdxf.readfile(write_dxf(lift, tmp_path / "d.dxf"))
    top = next(e for e in doc.modelspace() if e.dxftype() == "POLYLINE" and e.dxf.layer == "LD-RECESS"
               and len(list(e.points())) > 4)
    zs = sorted(p.z for p in top.points())
    assert zs[0] == pytest.approx(100.002)  # the valley at x = 3000, y = 200


def test_trench_floor_too_low_or_above_the_top(tmp_path):
    low = _bad(_lift(tmp_path, trench=_trench(fz=99.700)))
    assert any("concrete under the floor" in r.what for r in low)
    high = _bad(_lift(tmp_path, trench=_trench(fz=100.050)))
    assert any("not below the top" in r.what for r in high)


def test_trench_outside_its_pour(tmp_path):
    bad = _bad(_lift(tmp_path, trench=_trench(pour='"S1"')))
    assert any("leaves pour S1" in r.what for r in bad)


def test_trench_floor_cited_anywhere_and_its_grade(tmp_path):
    lift = _lift(tmp_path, trench=_trench() + """
[[elev]]
at = [1500, 350]
of = "floor"
pour = "T1"
value = 99.829
[[elev]]
at = "T1.b.floor"
value = 99.850
[[grade]]
pour = "T1"
axis = "x"
value = 0.5
""")
    res = [r for r in checks.run(lift) if r.kind in ("elev", "grade")]
    assert len(res) == 3 and all(r.status == "OK" for r in res), [(r.what, r.measured, r.note) for r in res]


def test_section_shows_the_trench_and_skips_the_joint_inside_the_monolith(tmp_path):
    lift = _lift(tmp_path, trench=_trench())
    cut = model_cut(lift, {"p0": (-500, 350), "p1": (6500, 350), "register": []})
    assert any(lab == "T1-RECESS" for *_, lab in cut.segments)
    from liftdraft.seccheck import _interior_edges
    inside = _interior_edges(cut, lift)
    assert inside and all(abs(cut.segments[i][0] - 3500) < 1e-6 for i in inside)  # the S1|S2 face at x = 3000


def test_unknown_recess_key(tmp_path):
    with pytest.raises(SpecError, match="unknown key"):
        _lift(tmp_path, trench=_trench() + "depth = 200\n")


def test_drained_slab_example(tmp_path):
    sys.path.insert(0, str(EX))
    import make_drained_slab

    spec = tmp_path / "drained_slab.toml"
    shutil.copy(EX / "synthetic" / "drained_slab.toml", spec)
    make_drained_slab.main(tmp_path / "drained_slab.pdf")
    assert main(["check", str(spec), "--out", str(tmp_path / "ok")]) == 0
    make_drained_slab.main(tmp_path / "drained_slab.pdf", floor_east=99.900)  # the sheet's floor is 50 mm higher
    assert main(["check", str(spec), "--out", str(tmp_path / "bad")]) == 1
    rep = (tmp_path / "bad" / "synthetic-drained-slab-report.md").read_text(encoding="utf-8")
    assert "T1-RECESS" in rep
