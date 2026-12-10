"""Synthetic wall lift with openings: plan, wall elevation and a section through the window.

Made-up everything: local grid, N 1000 / E 2000, elevations around 100 m. The sheet is drawn
from the numbers below (what the engineer drew), not from the spec, so the check compares two
independent things.

- WALL: 8000 x 400, underside 100.000, top 104.000 (a 4 m lift).
- W1: a window through the wall, 1500 from the west end, 1200 wide, sill 101.200, head 102.400.
- BS1: a beam-seat pocket in the south face, 4800 from the west end, 600 wide, 500 high, 200 deep.
- N1: a notch out of the top, 6800 from the west end, 600 wide, 400 deep.
- S1: a 150 mm sleeve through the wall at 3500, invert 100.800.

Page 1 plan 1:50, page 2 elevation A-A (looking north) 1:50, page 3 section B-B through W1 1:20.

    python examples/make_wall.py
    python -m liftdraft check examples/synthetic/wall.toml
"""
from __future__ import annotations

from pathlib import Path

import pymupdf

OUT = Path(__file__).parent / "synthetic" / "wall.pdf"
PT_MM = 72 / 25.4

L, T, BOT, TOP = 8000.0, 400.0, 100.000, 104.000
W1 = (1500.0, 1200.0, 101.200, 102.400)  # from, width, sill, head
BS1 = (4800.0, 600.0, 102.800, 103.300, 200.0)  # from, width, sill, head, depth
N1 = (6800.0, 600.0, 103.600)  # from, width, sill (head is the top)
S1 = (3500.0, 150.0, 100.800)  # x, dia, invert

# where each view sits on its page: plan (x, y) mm; elevation / section (station mm, elevation m)
PLAN = dict(k=PT_MM / 50, ox=150.0, oy=420.0)
ELEV = dict(k=PT_MM / 50, ox=150.0, oy=560.0, s0=-500.0, y_cut=100.0)  # cut along the wall, 100 mm in
SECT = dict(k=PT_MM / 20, ox=300.0, oy=700.0, s0=-600.0, x_cut=2100.0)  # across the wall through W1


def main(out: Path = OUT, wrong_window_head: float | None = None) -> Path:
    """wrong_window_head draws W1's head at another elevation on the elevation and the section."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    head = W1[3] if wrong_window_head is None else wrong_window_head
    _plan(doc.new_page(width=1224, height=792))
    _elevation(doc.new_page(width=1224, height=792), head)
    _section(doc.new_page(width=1224, height=792), head)
    doc.save(out)
    doc.close()
    return out


def _shape(pg):
    sh = pg.new_shape()

    def line(a, b, w=0.7, dashes=None):
        sh.draw_line(pymupdf.Point(*a), pymupdf.Point(*b))
        sh.finish(width=w, color=(0, 0, 0), dashes=dashes)

    def poly(pts, w=0.7, dashes=None, close=True):
        pts = [pymupdf.Point(*p) for p in pts] + ([pymupdf.Point(*pts[0])] if close else [])
        sh.draw_polyline(pts)
        sh.finish(width=w, color=(0, 0, 0), dashes=dashes)

    return sh, line, poly


def _labels(pg, items):
    for i, text in enumerate(items):
        pg.insert_text((40, 40 + 22 * i), text, fontsize=11, fontname="helv")


def _title(pg, sh, heading, scale):
    sh.draw_rect(pymupdf.Rect(880, 640, 1200, 770))
    sh.finish(width=0.8, color=(0, 0, 0))
    pg.insert_text((910, 668), heading, fontsize=11, fontname="helv")
    pg.insert_text((910, 692), f"SCALE {scale}", fontsize=9, fontname="helv")
    pg.insert_text((910, 716), "DWG W-01", fontsize=9, fontname="helv")
    pg.insert_text((910, 740), "MADE-UP COORDINATES", fontsize=8, fontname="helv")


def _plan(pg):
    k, ox, oy = PLAN["k"], PLAN["ox"], PLAN["oy"]

    def P(x, y):
        return ox + x * k, oy - y * k

    sh, line, poly = _shape(pg)
    poly([P(0, 0), P(L, 0), P(L, T), P(0, T)], w=0.9)
    f, w, *_ = W1
    poly([P(f, 0), P(f + w, 0), P(f + w, T), P(f, T)], w=0.35, dashes="[3 2] 0")
    f, w, _s, _h, d = BS1
    poly([P(f, 0), P(f + w, 0), P(f + w, d), P(f, d)], w=0.35, dashes="[3 2] 0")
    f, w, _s = N1
    poly([P(f, 0), P(f + w, 0), P(f + w, T), P(f, T)], w=0.35, dashes="[3 2] 0")
    x, dia, _inv = S1
    line(P(x, 0), P(x, T), w=0.35, dashes="[6 2 1 2] 0")
    _title(pg, sh, "WALL PLAN", "1:50")
    sh.commit()
    _labels(pg, ["8000", "400", "1500", "1200", "4800", "600", "200", "6800", "600", "3500", "150"])


def _elevation(pg, w1_head):
    k, ox, oy, s0 = ELEV["k"], ELEV["ox"], ELEV["oy"], ELEV["s0"]

    def E(s_wall, z):  # s_wall = distance along the wall from its west end
        return ox + (s_wall - s0) * k, oy - (z - 100.0) * 1000 * k

    sh, line, poly = _shape(pg)
    f, w, _ = N1
    poly([E(0, BOT), E(L, BOT), E(L, TOP), E(f + w, TOP), E(f + w, N1[2]), E(f, N1[2]), E(f, TOP), E(0, TOP)],
         w=0.9)
    f, w, sill, _ = W1
    poly([E(f, sill), E(f + w, sill), E(f + w, w1_head), E(f, w1_head)], w=0.9)
    f, w, sill, head, _d = BS1
    poly([E(f, sill), E(f + w, sill), E(f + w, head), E(f, head)], w=0.9)
    x, dia, inv = S1
    c = E(x, inv + dia / 2000)
    sh.draw_circle(pymupdf.Point(*c), dia / 2 * k)
    sh.finish(width=0.6, color=(0, 0, 0))
    _title(pg, sh, "ELEVATION A-A", "1:50")
    sh.commit()
    _labels(pg, ["100.000", "104.000", "101.200", f"{w1_head:.3f}", "102.800", "103.300", "103.600", "100.800"])


def _section(pg, w1_head):
    k, ox, oy, s0 = SECT["k"], SECT["ox"], SECT["oy"], SECT["s0"]

    def S(y_wall, z):  # y_wall = distance from the south face, the cut runs south to north
        return ox + (y_wall - s0) * k, oy - (z - 100.0) * 1000 * k

    sh, line, poly = _shape(pg)
    _f, _w, sill, _ = W1
    poly([S(0, BOT), S(T, BOT), S(T, sill), S(0, sill)], w=0.9)
    poly([S(0, w1_head), S(T, w1_head), S(T, TOP), S(0, TOP)], w=0.9)
    for i in range(6):  # concrete hatch in the lower part, thin
        z = BOT + 0.15 + i * 0.17
        line(S(30, z), S(T - 30, z + 0.1), w=0.1)
    _title(pg, sh, "SECTION B-B", "1:20")
    sh.commit()
    _labels(pg, ["400", "101.200", f"{w1_head:.3f}", "104.000"])


if __name__ == "__main__":
    print(main())
