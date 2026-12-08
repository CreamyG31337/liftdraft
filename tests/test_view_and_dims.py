"""Dimension reading and the on-sheet overlay. The PDF is drawn in the test; nothing here is a real sheet."""
from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from liftdraft import checks, sheet as sh
from liftdraft.cli import main
from liftdraft.spec import load

K = 72.0 / 25.4 / 50.0  # PDF points per local millimetre at 1:50
OX, OY = 80.0, 520.0
TITLE = (300.0, 640.0, 560.0, 760.0)  # PDF points, y down


def _pdf(path: Path) -> None:
    doc = pymupdf.open()
    pg = doc.new_page(width=640, height=800)
    shape = pg.new_shape()

    def local(x, y):
        return pymupdf.Point(OX + x * K, OY - y * K)

    corners = [local(0, 0), local(4000, 0), local(4000, 2000), local(0, 2000), local(0, 0)]
    shape.draw_polyline(corners)
    shape.finish(width=0.8, color=(0, 0, 0))
    shape.draw_rect(pymupdf.Rect(*TITLE))
    shape.finish(width=0.7, color=(0, 0, 0))
    shape.commit()

    def text(x, y, s, size=11):
        pg.insert_text((x, y), s, fontsize=size, fontname="helv")

    # real callouts, clear of the title block
    text(40, 80, "4 250")
    text(40, 100, "12 500")
    text(40, 120, "EL. 104.50")
    text(40, 140, "106.250m")
    text(40, 160, "R=1500")
    text(40, 180, "R 800")
    text(160, 180, "135°")
    text(40, 200, "45 DEG")
    text(40, 220, "1H:8V")
    text(40, 240, "1520x1520mm")
    text(40, 260, "AB-CD-0015")
    text(40, 280, "APRIL2026-BLDG")
    # title block: scale must stay a scale, and every number in here is ignored by the box
    text(310, 660, "SCALE 1:50", 9)
    text(310, 680, "SK-03", 9)
    text(400, 680, "REV 0", 9)
    text(310, 710, "TITLE BLOCK", 9)
    doc.save(path)
    doc.close()


def _spec(pdf: Path, toml: Path) -> None:
    se = OX + 4000 * K
    toml.write_text(f"""
name = "View sheet"
[sheet]
file = "{pdf.name}"
page = 1
scale = "1:50"
snap = false
register = [
  {{ pdf = [{OX}, {OY}], at = "P1.sw" }},
  {{ pdf = [{se}, {OY}], at = "P1.se" }},
]
[site]
origin = {{ at = [0, 0], N = 1000, E = 2000 }}
bearing_deg = 0
[[pour]]
name = "P1"
outline = [
  {{ n = "sw", x = 0, y = 0 }},
  {{ n = "se", x = 4000, y = 0 }},
  {{ n = "ne", x = 4000, y = 2000 }},
  {{ n = "nw", x = 0, y = 2000 }},
]
toc = 104.50
[[ignore]]
box = [{TITLE[0]}, {TITLE[1]}, {TITLE[2]}, {TITLE[3]}]
page = 1
reason = "title block"
""", encoding="utf-8")


def _inside(n) -> bool:
    cx = (n.bbox[0] + n.bbox[2]) / 2
    cy = (n.bbox[1] + n.bbox[3]) / 2
    x0, y0, x1, y1 = TITLE
    return min(x0, x1) <= cx <= max(x0, x1) and min(y0, y1) <= cy <= max(y0, y1)


def test_numbers_parse_grouped_callouts_and_ignore_box(tmp_path: Path):
    pdf = tmp_path / "sheet.pdf"
    toml = tmp_path / "sheet.toml"
    _pdf(pdf)
    nums = sh.numbers(pdf)
    by_val = {}
    for n in nums:
        by_val.setdefault(round(n.value, 3), []).append(n)

    four = next(n for n in nums if n.text.replace(" ", "") == "4250" or n.value == 4250 and "4" in n.text)
    assert four.value == 4250 and four.kind == "dim"
    assert any(n.value == 12500 and n.kind == "dim" for n in nums)
    assert any(abs(n.value - 104.50) < 1e-6 and n.kind == "elev" for n in nums)
    assert any(abs(n.value - 106.250) < 1e-6 and n.kind == "elev" for n in nums)
    assert any(n.value == 1500 and n.kind == "radius" for n in nums)
    assert any(n.value == 800 and n.kind == "radius" for n in nums)
    assert any(n.value == 135 and n.kind == "angle" for n in nums)
    assert any(n.value == 45 and n.kind == "angle" for n in nums)
    batter = next(n for n in nums if n.kind == "batter")
    assert batter.value == pytest.approx(1 / 8, abs=1e-9)
    assert batter.text.upper().replace(" ", "") == "1H:8V"
    assert sum(1 for n in nums if n.value == 1520 and n.kind == "dim") == 2
    assert any(n.kind == "code" and n.text == "AB-CD-0015" and n.value == 15 for n in nums)
    assert any(n.kind == "code" and n.text == "APRIL2026-BLDG" and n.value == 2026 for n in nums)
    assert any(n.kind == "code" and n.text == "SK-03" and n.value == 3 for n in nums)
    scale = next(n for n in nums if n.text == "1:50")
    assert scale.kind == "dim" and scale.value == 1  # a scale, not a batter

    _spec(pdf, toml)
    lift = load(toml)
    assert len(lift.ignore_boxes) == 1
    res = checks.run(lift, {n.id: n.value for n in nums}, nums)
    ignored = {s for r in res if r.status == "IGNORED" for s in r.sheet}
    inside = [n for n in nums if _inside(n)]
    outside = [n for n in nums if not _inside(n)]
    assert inside and outside
    assert {n.id for n in inside} <= ignored
    assert not ({n.id for n in outside} & ignored)
    assert any(n.text == "SK-03" for n in inside)
    assert any(n.value == 4250 for n in outside)


def test_view_and_inspect_commands(tmp_path: Path, capsys):
    pdf = tmp_path / "sheet.pdf"
    toml = tmp_path / "sheet.toml"
    _pdf(pdf)
    _spec(pdf, toml)
    full = tmp_path / "overlay.png"
    crop = tmp_path / "crop.png"
    assert main(["view", str(toml), "--out", str(full), "--dpi", "72"]) == 0
    assert main(["view", str(toml), "--at", "P1.sw", "--radius-mm", "1500", "--out", str(crop), "--dpi", "72"]) == 0
    for png, min_px in ((full, 200), (crop, 40)):
        assert png.stat().st_size > 1000
        pix = pymupdf.Pixmap(str(png))
        assert pix.width >= min_px and pix.height >= min_px
    assert main(["inspect", str(toml)]) == 0
    listed = capsys.readouterr().out
    assert "P1.sw" in listed and "1000" in listed and "2000" in listed
    assert main(["inspect", str(toml), "--dist", "P1.sw", "P1.se"]) == 0
    assert "4000" in capsys.readouterr().out
    assert main(["inspect", str(toml), "--angle", "P1.sw", "P1.se", "P1.ne"]) == 0
    assert "90" in capsys.readouterr().out
    assert main(["inspect", str(toml), "--perp", "P1.ne", "P1.sw", "P1.se"]) == 0
    assert "2000" in capsys.readouterr().out
