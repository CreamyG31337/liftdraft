"""Openings in a wall: windows, pockets, notches. Made-up coordinates."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import ezdxf
import pytest

from liftdraft import checks
from liftdraft.cad import Pt
from liftdraft.cad3d import cut_section
from liftdraft.cli import main
from liftdraft.expr import SpecError
from liftdraft.outputs import stake_points, write_dxf
from liftdraft.spec import load

EX = Path(__file__).resolve().parents[1] / "examples"

WALL = """
name = "w"
[[pour]]
name = "WALL"
outline = [{ n = "a", x = 0, y = 0 }, { n = "b", x = 8000, y = 0 }, { n = "c", x = 8000, y = 400 }, { n = "d", x = 0, y = 400 }]
bot = 100.000
toc = 104.000
"""


def _lift(tmp_path, extra: str):
    p = tmp_path / "w.toml"
    p.write_text(WALL + extra, encoding="utf-8")
    return load(p)


def _problems(lift):
    return [r for r in checks.run(lift) if r.status not in ("OK", "IGNORED")]


def _opening(**kw):
    base = dict(name='"W1"', pour='"WALL"', face='["a", "b"]', **{"from": 1500}, width=1200, sill=101.2, head=102.4)
    base.update(kw)
    return "\n[[opening]]\n" + "\n".join(f"{k} = {v}" for k, v in base.items()) + "\n"


def test_window_corners_and_refs(tmp_path):
    lift = _lift(tmp_path, _opening() + """
[[dim]]
value = 1500
a = "WALL.a"
b = "W1.a"
axis = "x"
[[dim]]
value = 1200
a = "W1.sill"
b = "W1.head"
""")
    o = lift.opening("W1")
    assert o.corners["a"] == pytest.approx((1500, 0)) and o.corners["c"] == pytest.approx((2700, 400))
    assert o.thickness == pytest.approx((400, 400))
    res = checks.run(lift)
    assert all(r.status == "OK" for r in res if r.kind == "dim"), [(r.what, r.measured) for r in res]
    assert not _problems(lift)


def test_back_face_works_from_the_other_side(tmp_path):
    lift = _lift(tmp_path, _opening(face='["c", "d"]', **{"from": 1000}))
    o = lift.opening("W1")
    assert o.corners["a"] == pytest.approx((7000, 400)) and o.corners["d"] == pytest.approx((7000, 0))


def test_runs_past_the_face(tmp_path):
    bad = _problems(_lift(tmp_path, _opening(**{"from": 7500})))
    assert any("runs past the end" in r.what for r in bad)


def test_head_above_top_and_sill_below_bottom(tmp_path):
    bad = _problems(_lift(tmp_path, _opening(sill=99.9, head=104.2)))
    whats = " | ".join(r.what for r in bad)
    assert "sill is below" in whats and "head is above" in whats


def test_notches_are_allowed_to_reach_the_top_and_bottom(tmp_path):
    lift = _lift(tmp_path, _opening(head='"toc"', sill=103.6, min_edge=200)
                 + _opening(name='"D1"', **{"from": 5000}, sill='"bot"', head=102.1, min_edge=200))
    assert lift.opening("W1").head == pytest.approx(104.0) and lift.opening("D1").sill == pytest.approx(100.0)
    assert not _problems(lift)


def test_min_edge_cover(tmp_path):
    bad = _problems(_lift(tmp_path, _opening(**{"from": 200}, sill=101.2, head=103.8, min_edge=300)))
    whats = " | ".join(r.what for r in bad)
    assert "end of face at a" in whats and "concrete to the top" in whats
    assert "underside" not in whats


def test_pocket_deeper_than_wall(tmp_path):
    bad = _problems(_lift(tmp_path, _opening(depth=500)))
    assert any("deeper than the wall" in r.what for r in bad)


def test_overlapping_openings(tmp_path):
    bad = _problems(_lift(tmp_path, _opening() + _opening(name='"W2"', **{"from": 2500}, sill=102.0, head=103.0)))
    assert any("overlaps opening" in r.what for r in bad)


def test_openings_side_by_side_at_different_heights_do_not_clash(tmp_path):
    lift = _lift(tmp_path, _opening() + _opening(name='"W2"', **{"from": 1500}, sill=103.0, head=103.5))
    assert not _problems(lift)


def test_sleeves_through_an_opening(tmp_path):
    horiz = """
[[embed]]
name = "S1"
kind = "sleeve"
at = [2000, 0]
at_end = [2000, 400]
dia = 150
invert = 101.5
"""
    vert = """
[[embed]]
name = "V1"
kind = "sleeve"
at = [2100, 200]
dia = 100
"""
    bad = _problems(_lift(tmp_path, _opening() + horiz + vert))
    whats = " | ".join(r.what for r in bad)
    assert "S1 runs through opening W1" in whats and "V1 drops through opening W1" in whats


def test_query_downgrades_opening_errors(tmp_path):
    res = checks.run(_lift(tmp_path, _opening(**{"from": 7500}, query='"RFI 7: window past the end"')))
    assert not [r for r in res if r.status in checks.FAILING]
    assert any(r.status == "QUERY" for r in res)


def test_spec_errors(tmp_path):
    with pytest.raises(SpecError, match="not a face"):
        _lift(tmp_path, _opening(face='["a", "c"]'))
    with pytest.raises(SpecError, match="not above sill"):
        _lift(tmp_path, _opening(head=101.0))
    with pytest.raises(SpecError, match="unknown key"):
        _lift(tmp_path, _opening(heigth=500))


def test_section_cuts_the_window_out(tmp_path):
    lift = _lift(tmp_path, _opening())
    cut = cut_section(lift.pours, Pt(2100, -600), Pt(2100, 1000), openings=lift.openings)
    tops = sorted({round(max(z0, z1), 3) for _s0, z0, _s1, z1, _ in cut.segments})
    assert 101.2 in tops and 104.0 in tops
    assert any(lab == "W1-OPENING" for *_, lab in cut.segments)
    assert all(not (101.2 < (z0 + z1) / 2 < 102.4) for _s0, z0, _s1, z1, _ in cut.segments)


def test_dxf_and_stake_points(tmp_path):
    lift = _lift(tmp_path, _opening() + _opening(name='"BS1"', **{"from": 4800}, width=600, sill=102.8, head=103.3,
                                                 depth=200))
    codes = [row[4] for row in stake_points(lift)]
    assert "W1.c OPN-HEAD" in codes and "BS1.a OPN-SILL" in codes and "BS1.c OPN-SILL" not in codes
    path = write_dxf(lift, tmp_path / "w.dxf")
    ents = [e for e in ezdxf.readfile(path).modelspace() if e.dxf.layer == "LD-OPENING"]
    assert len(ents) == 12  # two face rings and four jamb lines per opening


def test_wall_example_checks_clean_and_catches_a_wrong_head(tmp_path):
    sys.path.insert(0, str(EX))
    import make_wall

    spec = tmp_path / "wall.toml"
    shutil.copy(EX / "synthetic" / "wall.toml", spec)
    make_wall.main(tmp_path / "wall.pdf")
    assert main(["check", str(spec), "--out", str(tmp_path / "ok")]) == 0
    make_wall.main(tmp_path / "wall.pdf", wrong_window_head=102.600)
    assert main(["check", str(spec), "--out", str(tmp_path / "bad")]) == 1
    rep = (tmp_path / "bad" / "synthetic-wall-report.md").read_text(encoding="utf-8")
    assert "section edge W1-OPENING" in rep  # the drawn window is a different shape
    assert "prints 102.6" in rep  # and the printed head no longer matches the spec


def test_window_edges_are_checked_when_the_wall_is_cast_with_its_footing(tmp_path):
    """A window's hole is not concrete, even when the wall is in a monolith with another pour."""
    lift = _lift(tmp_path, _opening().replace('pour = "WALL"', 'pour = "WALL"') + """
[[pour]]
name = "FTG"
outline = [{ n = "a", x = -500, y = -500 }, { n = "b", x = 8500, y = -500 }, { n = "c", x = 8500, y = 900 }, { n = "d", x = -500, y = 900 }]
bot = 99.000
toc = 100.000
[[contact]]
pours = ["WALL", "FTG"]
""")
    from liftdraft.seccheck import _interior_edges, model_cut
    cut = model_cut(lift, {"p0": (-1000, 200), "p1": (9000, 200), "register": []})
    inside = _interior_edges(cut, lift)
    labels = {cut.segments[i][4] for i in inside}
    assert not any("OPENING" in lab for lab in labels), labels
    assert any(lab.startswith("WALL") or lab.startswith("FTG") for lab in labels)  # the wall/footing interface
