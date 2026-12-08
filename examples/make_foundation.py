"""Synthetic stepped foundation: plan on page 1, section on page 2.

Made-up everything. Local grid, N 1000 / E 2000, elevations around 100 m.
Two footings and a tie beam meet at 0 mm (one monolith). A narrower dado sits on
the beam. An infill apron is 250 mm outside the foundation where the concrete is
thicker than 400 mm.

    python examples/make_foundation.py
"""
from __future__ import annotations

from pathlib import Path

import pymupdf

OUT = Path(__file__).parent / "synthetic" / "foundation.pdf"
K = 72 / 25.4 / 50  # PDF points per real mm at 1:50
OX, OY = 160.0, 520.0


def P(x, y):
    return pymupdf.Point(OX + x * K, OY - y * K)


def main(out: Path = OUT) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    _plan(doc.new_page(width=1224, height=792))
    _section(doc.new_page(width=1224, height=792))
    doc.save(out)
    return out


def _plan(pg):
    sh = pg.new_shape()

    def line(a, b, w=0.3, dashes=None, color=(0, 0, 0)):
        sh.draw_line(a, b)
        sh.finish(width=w, color=color, dashes=dashes)

    def text(pt, s, size=6.5, rotate=0, color=(0, 0, 0)):
        pg.insert_text(pt, s, fontsize=size, rotate=rotate, color=color, fontname="helv")

    # grids A at x=0, D at x=4600, P at y=0, Q at y=1500 (letters only, so the bubbles are not dimensions)
    for x, g in ((0, "A"), (4600, "D")):
        line(P(x, -900), P(x, 2600), 0.25, "[6 2 1 2] 0", (0.3, 0.3, 0.3))
        c = P(x, 2900)
        sh.draw_circle(c, 7)
        sh.finish(width=0.4)
        text(pymupdf.Point(c.x - 2.6, c.y + 2.6), g, 8)
    for y, g in ((0, "P"), (1500, "Q")):
        line(P(-1200, y), P(5600, y), 0.25, "[6 2 1 2] 0", (0.3, 0.3, 0.3))
        c = P(5900, y)
        sh.draw_circle(c, 7)
        sh.finish(width=0.4)
        text(pymupdf.Point(c.x - 2.6, c.y + 2.6), g, 8)

    def rect(x0, y0, x1, y1, w=0.9):
        pts = [P(x0, y0), P(x1, y0), P(x1, y1), P(x0, y1)]
        sh.draw_polyline(pts + [pts[0]])
        sh.finish(width=w)

    rect(0, 0, 2000, 1500)        # footing F1
    rect(2000, 0, 2600, 1500)     # tie beam
    rect(2600, 0, 4600, 1500)     # footing F2
    rect(2100, 200, 2350, 1300)   # dado, on the beam
    text(P(700, 700), "FA", 8)
    text(P(2150, 700), "TB", 8)
    text(P(3300, 700), "FB", 8)
    text(P(2140, 1000), "DW", 7)

    def hdim(x0, x1, y, label, yref=None):
        line(P(x0, y), P(x1, y), 0.25)
        for x in (x0, x1):
            line(P(x, yref if yref is not None else y), P(x, y + (120 if y > 0 else -120)), 0.2)
        m = P((x0 + x1) / 2, y)
        w = pymupdf.get_text_length(label, "helv", 6.5)
        text(pymupdf.Point(m.x - w / 2, m.y - 2), label)

    def vdim(y0, y1, x, label):
        line(P(x, y0), P(x, y1), 0.25)
        for y in (y0, y1):
            line(P(x, y), P(x - 120, y), 0.2)
        m = P(x, (y0 + y1) / 2)
        w = pymupdf.get_text_length(label, "helv", 6.5)
        text(pymupdf.Point(m.x - 2, m.y + w / 2), label, rotate=90)

    hdim(0, 2000, 1900, "2000", 1500)
    hdim(2000, 2600, 1900, "600", 1500)
    hdim(2600, 4600, 1900, "2000", 1500)
    hdim(0, 4600, 2400, "4600", 1500)
    vdim(0, 1500, -700, "1500")
    hdim(2100, 2350, 600, "250", 200)

    text(P(-1100, -700), "N 1000.000   E 2000.000", 6)
    text(P(3600, 2700), "N 1001.500   E 2004.600", 6)

    tb = pymupdf.Rect(860, 640, 1180, 770)
    sh.draw_rect(tb)
    sh.finish(width=0.8)
    text(pymupdf.Point(870, 658), "SYNTHETIC FOUNDATION", 9)
    text(pymupdf.Point(870, 678), "NOT A REAL PROJECT. COORDINATES ARE MADE UP.", 6)
    text(pymupdf.Point(870, 698), "PLAN  SCALE 1:50", 7)
    text(pymupdf.Point(870, 718), "DWG F-100", 7)
    text(pymupdf.Point(980, 718), "REV 0", 7)
    text(pymupdf.Point(40, 660), "NOTES:", 7)
    text(pymupdf.Point(40, 674), "DIMENSIONS IN MM, ELEVATIONS IN M.", 6)
    text(pymupdf.Point(40, 686), "FOOTINGS AND TIE BEAM ARE MONOLITHIC.", 6)
    sh.commit()


def _section(pg):
    sh = pg.new_shape()

    def text(x, y, s, size=8):
        pg.insert_text(pymupdf.Point(x, y), s, fontsize=size, fontname="helv")

    def line(x0, y0, x1, y1, w=0.6):
        sh.draw_line(pymupdf.Point(x0, y0), pymupdf.Point(x1, y1))
        sh.finish(width=w)

    # a schematic section, not to scale: footing, beam, dado stacked
    line(80, 420, 520, 420)     # U/S
    line(80, 300, 200, 300)     # top of footing
    line(200, 220, 340, 220)    # top of beam
    line(230, 140, 310, 140)    # top of dado
    line(80, 420, 80, 300)
    line(200, 420, 200, 220)
    line(340, 420, 340, 220)
    line(230, 220, 230, 140)
    line(310, 220, 310, 140)
    text(40, 40, "SYNTHETIC SECTION", 11)
    text(40, 58, "NOT A REAL PROJECT", 8)
    text(40, 80, "U/S FOOTING AND TIE BEAM", 8)
    text(40, 98, "100.000", 9)
    text(40, 130, "U/S TIE BEAM", 8)
    text(40, 148, "100.000", 9)
    text(220, 290, "101.000", 9)
    text(360, 210, "101.600", 9)
    text(360, 250, "101.600", 9)
    text(250, 130, "102.700", 9)
    text(560, 120, "T/O FINISHED FLOOR", 8)
    text(560, 140, "103.000", 9)
    text(90, 360, "1000", 8)
    text(240, 330, "1600", 8)
    text(250, 180, "1100", 8)
    text(40, 480, "WHERE THICKNESS EXCEEDS", 8)
    text(40, 498, "400", 9)
    text(90, 498, "EXTEND INFILL", 8)
    text(40, 520, "250", 9)
    text(90, 520, "BEYOND THE EDGE", 8)
    text(40, 560, "SCALE 1:50", 8)
    text(40, 580, "NOTE 4", 8)
    text(40, 600, "REV 0", 8)
    sh.commit()


if __name__ == "__main__":
    print(main())
