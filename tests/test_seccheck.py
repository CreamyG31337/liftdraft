"""The section on the sheet is measured, not just drawn over: made-up wall, N 1000 / E 2000 style coordinates."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pymupdf

from liftdraft import seccheck
from liftdraft.checks import FAILING
from liftdraft.cli import main
from liftdraft.spec import load

K = 0.1  # PDF points per mm on the section
X0, Y0 = 100.0, 500.0  # station 0, elevation 100.000


def P(s, z):
    return X0 + s * K, Y0 - (z - 100.0) * 1000.0 * K


SPEC = """
name = "sec-wall"
[sheet]
file = "sec.pdf"
page = 1
snap = false
section_cut = {{ p0 = [2000, -500], p1 = [2000, 800], register = [{{ pdf = [100, 500], at = [0, 100000] }}, {{ pdf = [230, 500], at = [1300, 100000] }}] {extra} }}

[[pour]]
name = "W"
outline = [{{ n = "a", x = 0, y = 0 }}, {{ n = "b", x = 4000, y = 0 }}, {{ n = "c", x = 4000, y = 300 }}, {{ n = "d", x = 0, y = 300 }}]
bot = 100.000
toc = 103.000
"""


def _sheet(path: Path, wall=(500, 800), dashed=False, extra_key=False, hatch=False, width=0.7):
    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=792)
    sh = pg.new_shape()
    s0, s1 = wall
    corners = [(s0, 100.0), (s1, 100.0), (s1, 103.0), (s0, 103.0), (s0, 100.0)]
    for (sa, za), (sb, zb) in zip(corners, corners[1:]):
        a, b = pymupdf.Point(*P(sa, za)), pymupdf.Point(*P(sb, zb))
        if dashed:  # CAD plots linetypes as separate strokes: 3 mm dash, 1 mm gap on paper
            L = abs(b - a)
            u = (b - a) / L
            t, dash, gap = 0.0, 3 * 72 / 25.4, 1 * 72 / 25.4
            while t < L:
                sh.draw_line(a + u * t, a + u * min(t + dash, L))
                t += dash + gap
        else:
            sh.draw_line(a, b)
    sh.finish(width=width, color=(0, 0, 0))
    if extra_key:  # a shear key under the wall that the draft does not have
        sh.draw_polyline([pymupdf.Point(*P(600, 100.0)), pymupdf.Point(*P(600, 99.8)),
                          pymupdf.Point(*P(700, 99.8)), pymupdf.Point(*P(700, 100.0))])
        sh.finish(width=width, color=(0, 0, 0))
    if hatch:  # concrete hatching inside the wall, thin
        for k in range(12):
            z = 100.2 + k * 0.22
            sh.draw_line(pymupdf.Point(*P(s0 + 20, z)), pymupdf.Point(*P(s1 - 20, z + 0.15)))
        sh.finish(width=0.1, color=(0.4, 0.4, 0.4))
    sh.commit()
    doc.save(path)


def _run(tmp_path: Path, extra="", **sheet):
    _sheet(tmp_path / "sec.pdf", **sheet)
    spec = tmp_path / "sec.toml"
    spec.write_text(SPEC.format(extra=extra), encoding="utf-8")
    return seccheck.check_sections(load(spec))


def test_matching_section_is_ok(tmp_path):
    res = _run(tmp_path)
    assert res and all(r.status == "OK" for r in res), [(r.what, r.status, r.note) for r in res]
    assert {r.what.split()[-1] for r in res} == {"W-US", "W-TO", "W-VERT"}


def test_dashed_section_still_matches(tmp_path):
    res = _run(tmp_path, dashed=True)
    assert all(r.status == "OK" for r in res), [(r.what, r.note) for r in res]


def test_thicker_wall_on_sheet_is_a_mismatch(tmp_path):
    res = _run(tmp_path, wall=(500, 900))
    bad = [r for r in res if r.status == "MISMATCH"]
    assert bad, [(r.what, r.status) for r in res]
    assert any("W-VERT" in r.what for r in bad)
    assert max(r.measured for r in bad) >= 95  # the far face is 100 mm off


def test_query_turns_red_into_purple(tmp_path):
    res = _run(tmp_path, wall=(500, 900), extra=', query = "RFI 12: wall shown 400 thick on S-301"')
    assert not [r for r in res if r.status in FAILING]
    assert any(r.status == "QUERY" for r in res)


def test_hatching_does_not_fake_or_break_a_match(tmp_path):
    assert all(r.status == "OK" for r in _run(tmp_path, hatch=True))
    assert any(r.status == "MISMATCH" for r in _run(tmp_path, wall=(500, 900), hatch=True))


def test_missing_key_found_only_with_a_style_filter(tmp_path):
    plain = _run(tmp_path, extra_key=True)
    assert not [r for r in plain if r.status == "WARN"]
    styled = _run(tmp_path, extra_key=True, extra=", width = 0.7")
    warns = [r for r in styled if r.status == "WARN"]
    assert warns and "not in the draft" in warns[0].what
    assert all(r.status == "OK" for r in styled if r.status != "WARN")


def test_nothing_drawn_is_an_error(tmp_path):
    res = _run(tmp_path, extra=", box = [400, 50, 600, 100]")
    assert len(res) == 1 and res[0].status == "ERROR"


def test_unknown_section_key_is_refused(tmp_path):
    import pytest

    from liftdraft.expr import SpecError
    _sheet(tmp_path / "sec.pdf")
    spec = tmp_path / "sec.toml"
    spec.write_text(SPEC.format(extra=", tolerance = 5"), encoding="utf-8")
    with pytest.raises(SpecError, match="unknown key"):
        load(spec)


def test_schematic_abutment_section_fails_the_check(tmp_path):
    ex = Path(__file__).resolve().parents[1] / "examples"
    sys.path.insert(0, str(ex))
    import make_abutment

    spec = tmp_path / "abutment.toml"
    shutil.copy(ex / "synthetic" / "abutment.toml", spec)
    make_abutment.main(tmp_path / "abutment.pdf", spec, schematic=True)
    assert main(["check", str(spec), "--out", str(tmp_path / "out")]) == 1
    report = (tmp_path / "out" / "synthetic-abutment-report.md").read_text(encoding="utf-8")
    assert "section edge STEM-BATTER" in report and "MISMATCH" in report
