"""Make a synthetic lift drawing (vector PDF, 1:50) to test liftdraft against.

Made-up everything: local grid, N 1000 / E 2000, ACME SURVEYING. Two planted drawing errors, the kind that
really happen:
  - pour P2 is dimensioned 6800, but with the 12.5 expansion joint it is 6787.5 (joint forgotten)
  - the NE TOC elevation of P2 reads 181.128 (digits transposed; the plane through the others gives 181.182)

    python examples/make_synthetic.py            -> examples/synthetic/S-201-lift2.pdf
"""
from __future__ import annotations

import math
from pathlib import Path

import pymupdf

OUT = Path(__file__).parent / "synthetic" / "S-201-lift2.pdf"
K = 72 / 25.4 / 50  # PDF points per real mm at 1:50
OX, OY = 190.0, 560.0  # PDF position of grid A/1


def P(x, y):
    return pymupdf.Point(OX + x * K, OY - y * K)


def main(out: Path = OUT) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    pg = doc.new_page(width=1224, height=792)  # 11x17
    sh = pg.new_shape()

    def line(a, b, w=0.3, dashes=None, color=(0, 0, 0)):
        sh.draw_line(a, b)
        sh.finish(width=w, color=color, dashes=dashes)

    def text(pt, s, size=6.5, rotate=0, color=(0, 0, 0)):
        pg.insert_text(pt, s, fontsize=size, rotate=rotate, color=color, fontname="helv")

    gx = {"A": 0, "B": 6000, "C": 12500}
    gy = {"1": 0, "2": 5000}
    # grids
    for g, x in gx.items():
        line(P(x, -2600), P(x, 6900), 0.25, "[6 2 1 2] 0", (0.3, 0.3, 0.3))
        c = P(x, 7250)
        sh.draw_circle(c, 7)
        sh.finish(width=0.4)
        text(pymupdf.Point(c.x - 2.6, c.y + 2.6), g, 8)
    for g, y in gy.items():
        line(P(-3300, y), P(14000, y), 0.25, "[6 2 1 2] 0", (0.3, 0.3, 0.3))
        c = P(14350, y)
        sh.draw_circle(c, 7)
        sh.finish(width=0.4)
        text(pymupdf.Point(c.x - 2.3, c.y + 2.6), g, 8)

    # pours (true geometry)
    J = 12.5
    p1 = [(-300, -300), (6000, -300), (6000, 5300), (-300, 5300)]
    p2 = [(6000 + J, -300), (12800, -300), (12800, 5300), (6000 + J, 5300)]
    for poly in (p1, p2):
        pts = [P(*v) for v in poly]
        sh.draw_polyline(pts + [pts[0]])
        sh.finish(width=0.9)
    text(P(2300, 2600), "POUR P1", 8)
    text(P(9000, 2600), "POUR P2", 8)
    text(P(6150, 5900), "12.5 EXP JT", 6)
    line(P(6100, 5800), P(6006, 5300), 0.25)

    # dimensions
    def hdim(x0, x1, y, label, yref=None):
        a, b = P(x0, y), P(x1, y)
        line(a, b, 0.25)
        for x in (x0, x1):
            line(P(x, (yref if yref is not None else y) ), P(x, y + (150 if y > 0 else -150)), 0.2)
            t = P(x, y)
            line(pymupdf.Point(t.x - 2, t.y + 2), pymupdf.Point(t.x + 2, t.y - 2), 0.5)
        m = P((x0 + x1) / 2, y)
        w = pymupdf.get_text_length(label, "helv", 6.5)
        text(pymupdf.Point(m.x - w / 2, m.y - 2), label)

    def vdim(y0, y1, x, label, xref=None):
        line(P(x, y0), P(x, y1), 0.25)
        for y in (y0, y1):
            line(P(xref if xref is not None else x, y), P(x - 150, y), 0.2)
            t = P(x, y)
            line(pymupdf.Point(t.x - 2, t.y + 2), pymupdf.Point(t.x + 2, t.y - 2), 0.5)
        m = P(x, (y0 + y1) / 2)
        w = pymupdf.get_text_length(label, "helv", 6.5)
        text(pymupdf.Point(m.x - 2, m.y + w / 2), label, rotate=90)

    # bottom chains: grids, then overall
    for x0, x1, s in [(-300, 0, "300"), (0, 6000, "6000"), (6000, 12500, "6500"), (12500, 12800, "300")]:
        hdim(x0, x1, -1200, s, -300)
    hdim(-300, 12800, -2000, "13100", -300)
    # top chain: pours and joint  (P2 = 6800 is the planted error; true 6787.5)
    hdim(-300, 6000, 6300, "6300", 5300)
    hdim(6012.5, 12800, 6300, "6800", 5300)
    # left chains
    for y0, y1, s in [(-300, 0, "300"), (0, 5000, "5000"), (5000, 5300, "300")]:
        vdim(y0, y1, -1300, s, -300)
    vdim(-300, 5300, -2200, "5600", -300)

    # anchor bolt group in P1: 4-Ø25, 300 x 300, first bolt 1500 from A, 1200 from grid 1
    bolts = [(1500, 1200), (1800, 1200), (1500, 1500), (1800, 1500)]
    for x, y in bolts:
        sh.draw_circle(P(x, y), 25 / 2 * K)
        sh.finish(width=0.4)
    hdim(0, 1500, 900, "1500")
    hdim(1500, 1800, 1800, "300")
    vdim(0, 1200, 1200, "1200")
    vdim(1200, 1500, 2100, "300")
    text(P(2000, 1200), "4-Ø25 ANCHOR BOLTS, PROJ 75", 6)

    # sleeve in P2: Ø150, 2000 from B, 1000 below grid 2
    sh.draw_circle(P(8000, 4000), 150 / 2 * K)
    sh.finish(width=0.5)
    hdim(6000, 8000, 4500, "2000")
    vdim(4000, 5000, 8600, "1000")
    text(P(8200, 3700), "Ø150 PVC SLEEVE", 6)

    # TOC elevations at corners (P2 NE 181.128 is the planted transposition; true 181.182)
    els = {(-300, -300): "181.250", (6000, -300): "181.250", (6000, 5300): "181.250", (-300, 5300): "181.250",
           (6012.5, -300): "181.250", (12800, -300): "181.182", (12800, 5300): "181.128", (6012.5, 5300): "181.250"}
    for (x, y), s in els.items():
        dx = 120 if x in (-300, 6012.5) else -1600
        dy = 180 if y < 0 else -420
        text(P(x + dx, y + dy), f"EL {s}", 6, color=(0, 0, 0.6))
    # grade arrow on P2, falling east
    a, b = P(9200, 1500), P(11200, 1500)
    line(a, b, 0.4)
    sh.draw_polyline([pymupdf.Point(b.x - 4, b.y - 2.5), b, pymupdf.Point(b.x - 4, b.y + 2.5)])
    sh.finish(width=0.4)
    text(P(9800, 1650), "1.0%", 6.5)

    # grid coordinates
    text(P(-3200, -2900), "GRID A/1   N 1000.000   E 2000.000", 6)
    text(P(10500, 7900), "GRID C/2   N 1005.000   E 2012.500", 6)

    # title block + notes
    tb = pymupdf.Rect(900, 650, 1200, 775)
    sh.draw_rect(tb)
    sh.finish(width=0.8)
    text(pymupdf.Point(910, 668), "ACME SURVEYING  -  SYNTHETIC EXAMPLE", 8)
    text(pymupdf.Point(910, 690), "LIFT 2 SLAB PLAN (POURS P1, P2)", 9)
    text(pymupdf.Point(910, 712), "SCALE 1:50", 7)
    text(pymupdf.Point(1010, 712), "DWG S-201", 7)
    text(pymupdf.Point(1100, 712), "REV 0", 7)
    text(pymupdf.Point(910, 735), "NOT A REAL PROJECT. COORDINATES ARE MADE UP.", 6)
    text(pymupdf.Point(40, 660), "NOTES:", 7)
    text(pymupdf.Point(40, 672), "1. ALL DIMENSIONS IN MM, ELEVATIONS IN M.", 6)
    text(pymupdf.Point(40, 682), "2. TOC SLOPES AS SHOWN. EXPANSION JOINT 12.5 FULL DEPTH.", 6)
    sh.commit()
    doc.save(out)
    return out


if __name__ == "__main__":
    print(main())
