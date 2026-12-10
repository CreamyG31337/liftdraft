"""Setting-out tolerances and the as-built check. Made-up coordinates."""
from __future__ import annotations

import csv
import math
import shutil
import sys
from pathlib import Path

import pytest

from liftdraft import setout
from liftdraft.cli import main
from liftdraft.expr import SpecError
from liftdraft.spec import Site, load

EX = Path(__file__).resolve().parents[1] / "examples"
SPEC = EX / "synthetic" / "gate_sill.toml"

BASE = """
name = "t"
[site]
origin = { at = [0, 0], N = 1000.000, E = 2000.000 }
bearing_deg = 25
[[pour]]
name = "S"
outline = [{ n = "a", x = 0, y = 0 }, { n = "b", x = 6000, y = 0 }, { n = "c", x = 6000, y = 3000 }, { n = "d", x = 0, y = 3000 }]
bot = 99.0
toc = 100.0
"""


def _lift(tmp_path, extra):
    p = tmp_path / "t.toml"
    p.write_text(BASE + extra, encoding="utf-8")
    return load(p)


def test_site_round_trip():
    s = Site(100.0, -50.0, 1000.0, 2000.0, 25.0)
    for x, y in ((0, 0), (1234.5, -987.6), (6000, 3000)):
        assert s.to_local(*s.to_site(x, y)) == pytest.approx((x, y), abs=1e-6)
    N0, E0 = s.to_site(500, 500)
    N1, E1 = s.to_site(503, 504)
    assert s.local_delta((N1 - N0) * 1000, (E1 - E0) * 1000) == pytest.approx((3, 4))


def test_classes_and_rail_axis(tmp_path):
    lift = load(SPEC)
    assert lift.embed("AB-3").tol.relative == 3 and lift.embed("AB-3").tol.name == "PRIMARY"
    sl = lift.embed("SL1").tol
    assert sl.axis_deg == pytest.approx(0.0) and sl.across == 1.5  # its own line, local +x
    assert lift.tol_default.h == 10
    assert setout.axis_azimuth(lift, 0.0) == pytest.approx(115.0)  # local +x with grid bearing 25 for +y


@pytest.mark.parametrize("extra, msg", [
    ('[[embed]]\nname = "X"\nat = [1, 1]\ntolerance = "NOPE"\n', "no class"),
    ('[[embed]]\nname = "X"\nat = [1, 1]\ntolerance = { along = 2 }\n', "need an axis"),
    ('[[embed]]\nname = "X"\nat = [1, 1]\ntolerance = { h = 2, across = 1, axis = 0 }\n', "not both"),
    ('[[embed]]\nname = "X"\nat = [1, 1]\ntolerance = { hh = 2 }\n', "unknown tolerance key"),
    ('[[embed]]\nname = "X"\nat = [1, 1]\ntolerance = { h = -2 }\n', "positive"),
])
def test_tolerance_spec_errors(tmp_path, extra, msg):
    with pytest.raises(SpecError, match=msg):
        _lift(tmp_path, extra)


def test_axis_from_two_points(tmp_path):
    lift = _lift(tmp_path, '[[embed]]\nname = "X"\nat = [1000, 1000]\ntolerance = { across = 1, axis = ["S.a", "S.c"] }\n')
    assert lift.embed("X").tol.axis_deg == pytest.approx(math.degrees(math.atan2(3000, 6000)))


def test_setout_sheet_and_codes(tmp_path):
    shutil.copy(SPEC, tmp_path / "gate_sill.toml")
    assert main(["check", str(tmp_path / "gate_sill.toml"), "--out", str(tmp_path / "out")]) == 0
    rows = list(csv.DictReader(open(tmp_path / "out" / "synthetic-gate-sill-setout.csv", encoding="utf-8")))
    sl = next(r for r in rows if r["Code"].startswith("SL1+1200"))
    assert (sl["Tol_Across_mm"], sl["Tol_Along_mm"], sl["Tol_V_mm"], sl["Class"]) == ("1.5", "5", "1", "SILL")
    assert float(sl["Axis_Bearing_deg"]) == pytest.approx(115.0)
    corner = next(r for r in rows if r["Code"] == "S" or r["Code"].startswith("SILL.a"))
    assert corner["Tol_H_mm"] == "10" and corner["Class"] == "setout"
    pts = open(tmp_path / "out" / "synthetic-gate-sill-points.csv", encoding="utf-8").read()
    assert "AB-3 AB D25 H10 V10 R3" in pts and "SL1+1200 TOR A5 X1.5 V1" in pts


def test_read_shots_with_and_without_header(tmp_path):
    a = tmp_path / "a.csv"
    a.write_text("Point,Easting,Northing,Elevation,Code\n7,2001.5,1000.5,100.1,AB-1\n", encoding="utf-8")
    b = tmp_path / "b.csv"
    b.write_text("7,1000.5,2001.5,100.1,AB-1\n8,1000.6,2001.6,,\n", encoding="utf-8")
    (sa,), sb = setout.read_shots(a), setout.read_shots(b)
    assert (sa.N, sa.E, sa.z, sa.code) == (1000.5, 2001.5, 100.1, "AB-1")
    assert (sb[0].N, sb[0].E) == (1000.5, 2001.5) and sb[1].z is None


def _shoot(lift, misses_mm: dict, codes=lambda d: d.code):
    """A shot for every non-pour design point, moved by local (dx, dy, dz) mm where asked."""
    out = []
    for i, d in enumerate(setout.setout_points(lift)):
        if d.kind == "pour":
            continue
        x, y = lift.site.to_local(d.N, d.E)
        dx, dy, dz = misses_mm.get(d.code, misses_mm.get(d.name, (0.0, 0.0, 0.0)))
        N, E = lift.site.to_site(x + dx, y + dy)
        out.append(setout.Shot(str(9000 + i), N, E, (d.z or 0) + dz / 1000.0, codes(d)))
    return out


def test_along_and_across_on_a_skewed_grid(tmp_path):
    lift = load(SPEC)
    shots = _shoot(lift, {"SL1+2400": (3.0, 1.0, 0.5)})
    misses, extra = setout.match(setout.setout_points(lift), shots)
    setout.assess(lift, misses)
    m = next(m for m in misses if m.design.name == "SL1+2400")
    assert m.how == "code" and not extra
    assert (m.along, m.across, m.dz) == pytest.approx((3.0, 1.0, 0.5))
    assert m.status == "OK"
    m2 = next(m for m in misses if m.design.name == "SL1+1200")
    assert m2.status == "OK" and m2.radial == pytest.approx(0.0, abs=1e-6)


def test_matching_by_name_nearest_and_number(tmp_path):
    lift = load(SPEC)
    design = setout.setout_points(lift)
    by_name = _shoot(lift, {}, codes=lambda d: d.name if d.group == "AB" else "")
    misses, _ = setout.match(design, by_name)
    hows = {m.design.name: m.how for m in misses if m.shot}
    assert hows["AB-4"] == "name"
    assert hows["SL1+1200"] == "nearest"
    # sill and head of the same corner are told apart by elevation, not by plan
    assert all(m.shot is None or abs((m.shot.z or 0) - (m.design.z or 0)) < 1e-6 for m in misses)
    numbered = [setout.Shot(str(d.p), d.N, d.E, d.z, "") for d in design]
    misses, _ = setout.match(design, numbered, by_number=True)
    assert all(m.how == "number" for m in misses)


def test_far_shots_are_not_matched(tmp_path):
    lift = load(SPEC)
    design = [d for d in setout.setout_points(lift) if d.name == "SL1+1200"]
    x, y = lift.site.to_local(design[0].N, design[0].E)
    N, E = lift.site.to_site(x, y + 150)
    misses, extra = setout.match(design, [setout.Shot("1", N, E, design[0].z, "")], radius_mm=100)
    assert misses[0].status == "NOT SHOT" and len(extra) == 1


def test_template_fit_finds_two_bad_anchors_under_a_shift_and_turn(tmp_path):
    sys.path.insert(0, str(EX))
    import make_gate_sill_shots

    shots_csv = make_gate_sill_shots.main(SPEC, tmp_path / "shots.csv")
    lift = load(SPEC)
    misses, extra = setout.match(setout.setout_points(lift), setout.read_shots(shots_csv))
    setout.assess(lift, misses)
    (g,) = setout.group_fits(lift, misses)
    assert g.group == "AB" and g.status == "OUT"
    assert g.shift_mm == pytest.approx(6.0, abs=0.1) and g.rotation_deg == pytest.approx(0.02, abs=0.002)
    assert [n for n, _ in g.out_of_shape] == ["AB-7", "AB-9"]
    out = {m.design.name: m.why for m in misses if m.status == "OUT"}
    assert set(out) == {"AB-7", "SL1+2400", "SL1-END"}
    assert [s.code for s in extra] == ["CHK1"]


def test_asbuilt_command(tmp_path):
    sys.path.insert(0, str(EX))
    import make_gate_sill_shots

    bad = make_gate_sill_shots.main(SPEC, tmp_path / "bad.csv")
    assert main(["asbuilt", str(SPEC), str(bad), "--out", str(tmp_path / "a")]) == 1
    rep = (tmp_path / "a" / "synthetic-gate-sill-asbuilt.md").read_text(encoding="utf-8")
    assert "OUT OF TOLERANCE" in rep and "AB-9" in rep and (tmp_path / "a" / "synthetic-gate-sill-asbuilt.png").is_file()

    lift = load(SPEC)
    good = tmp_path / "good.csv"
    with open(good, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        for s in _shoot(lift, {}):
            w.writerow([s.p, s.N, s.E, s.z, s.code])
    assert main(["asbuilt", str(SPEC), str(good), "--out", str(tmp_path / "b")]) == 0
    assert main(["asbuilt", str(SPEC), str(good), "--require-all", "--out", str(tmp_path / "c")]) == 1  # no pours shot
    assert main(["asbuilt", str(SPEC), str(good), "--only", "AB", "--require-all", "--out", str(tmp_path / "d")]) == 0
