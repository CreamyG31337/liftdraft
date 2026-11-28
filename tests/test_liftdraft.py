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
