"""Synthetic slab draining to a trench: two falls meeting in a valley, a trench across both.

Made-up everything: local grid, N 1000 / E 2000, elevations around 100 m. The sheet is drawn from
the numbers below (the engineer's), not from the spec.

- S1 (x 0..3000) and S2 (x 3000..6000), y 0..6000, poured together. Both fall 1.0 % toward the
  trench side (-y) and 0.5 % toward the valley at x = 3000, where the top is 100.000 at y = 0.
  Underside 99.600.
- T1: a trench 300 wide, x 300..5700, y 200..500, cut into both falls. Its floor falls 0.5 %
  toward x = 300: 99.850 at the east end. Along both long sides a 50 wide, 40 deep rebate holds an
  L edge angle (the grate seat), its top flush with the slab.

Page 1 plan 1:50, page 2 section A-A across the trench at x = 1500, page 3 section B-B along the
trench centreline (y = 350). Both sections: 1:50 across, 1:10 up (5x exaggeration).

    python examples/make_drained_slab.py
    python -m liftdraft check examples/synthetic/drained_slab.toml
"""
from __future__ import annotations

from pathlib import Path

import pymupdf

OUT = Path(__file__).parent / "synthetic" / "drained_slab.pdf"
PT_MM = 72 / 25.4
BOT = 99.600
TRENCH = (300.0, 5700.0, 200.0, 500.0)  # x0, x1, y0, y1
FLOOR_E, FLOOR_FALL = 99.850, 0.5  # floor at x1, % falling toward x0
REB_W, REB_D = 50.0, 0.040  # rebate width mm, depth m
KH, KV = PT_MM / 50, PT_MM / 10  # sections: across, up


def toc(x, y):
    """The engineer's top: 1.0 % up from the trench side, 0.5 % up away from the valley at x = 3000."""
    return 100.000 + 0.010 * y / 1000 + 0.005 * abs(x - 3000) / 1000


def floor(x):
    return FLOOR_E - FLOOR_FALL / 100 * (TRENCH[1] - x) / 1000


def main(out: Path = OUT, floor_east: float | None = None) -> Path:
    """floor_east draws the trench floor at another east-end elevation (a wrong sheet)."""
    global FLOOR_E
    keep = FLOOR_E
    if floor_east is not None:
        FLOOR_E = floor_east
    try:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        doc = pymupdf.open()
        _plan(doc.new_page(width=1224, height=792))
        _section_a(doc.new_page(width=1224, height=792))
        _section_b(doc.new_page(width=1224, height=792))
        doc.save(out)
        doc.close()
    finally:
        FLOOR_E = keep
    return out


def _draw(pg):
    sh = pg.new_shape()

    def poly(pts, w=0.8, dashes=None, close=True):
        pts = [pymupdf.Point(*p) for p in pts]
        sh.draw_polyline(pts + (pts[:1] if close else []))
        sh.finish(width=w, color=(0, 0, 0), dashes=dashes)

    return sh, poly


def _labels(pg, items):
    for i, text in enumerate(items):
        pg.insert_text((40, 40 + 22 * i), text, fontsize=11, fontname="helv")


def _title(pg, sh, heading, scale):
    sh.draw_rect(pymupdf.Rect(880, 640, 1200, 770))
    sh.finish(width=0.8, color=(0, 0, 0))
    pg.insert_text((910, 668), heading, fontsize=11, fontname="helv")
    pg.insert_text((910, 692), f"SCALE {scale}", fontsize=9, fontname="helv")
    pg.insert_text((910, 716), "DWG D-01", fontsize=9, fontname="helv")
    pg.insert_text((910, 740), "MADE-UP COORDINATES", fontsize=8, fontname="helv")


def _plan(pg):
    k, ox, oy = PT_MM / 50, 300.0, 560.0

    def P(x, y):
        return ox + x * k, oy - y * k

    sh, poly = _draw(pg)
    poly([P(0, 0), P(6000, 0), P(6000, 6000), P(0, 6000)], w=0.9)
    poly([P(3000, 0), P(3000, 6000)], w=0.4, close=False)  # the valley / pour line
    x0, x1, y0, y1 = TRENCH
    poly([P(x0, y0), P(x1, y0), P(x1, y1), P(x0, y1)], w=0.5, dashes="[3 2] 0")
    for y in (y0 - REB_W, y1 + REB_W):  # the backs of the edge angles
        poly([P(x0, y), P(x1, y)], w=0.7, close=False)
    _title(pg, sh, "SLAB PLAN", "1:50")
    sh.commit()
    _labels(pg, ["6000", "6000", "300", "200", "300", "5400", "1.0%", "0.5%", "0.5%",
                 f"{toc(0, 0):.3f}", f"{toc(3000, 0):.3f}", f"{toc(6000, 6000):.3f}",
                 f"{floor(x0):.3f}", f"{FLOOR_E:.3f}", f"{REB_W:.0f}", f"{REB_D * 1000:.0f}"])


def _section(pg, s_of, z_pts, heading):
    ox, oy = 250.0, 520.0

    def S(s, z):
        return ox + s * KH, oy - (z - 99.5) * 1000 * KV

    sh, poly = _draw(pg)
    poly([S(s_of(p), z) for p, z in z_pts], w=0.8)
    _title(pg, sh, heading, "1:50 H, 1:10 V")
    sh.commit()
    return S


def _section_a(pg):
    """Across the trench at x = 1500, south to north: station = y + 500."""
    x = 1500.0
    _x0, _x1, y0, y1 = TRENCH
    w = REB_W
    pts = [(0, BOT), (6000, BOT), (6000, toc(x, 6000)),
           (y1 + w, toc(x, y1 + w)), (y1 + w, toc(x, y1 + w) - REB_D), (y1, toc(x, y1) - REB_D),  # north rebate
           (y1, floor(x)), (y0, floor(x)),
           (y0, toc(x, y0) - REB_D), (y0 - w, toc(x, y0 - w) - REB_D), (y0 - w, toc(x, y0 - w)),  # south rebate
           (0, toc(x, 0))]
    _section(pg, lambda y: y + 500, pts, "SECTION A-A")
    _labels(pg, [f"{BOT:.3f}", f"{floor(x):.3f}", f"{toc(x, 0):.3f}", f"{toc(x, y0) - REB_D:.3f}"])


def _section_b(pg):
    """Along the trench centreline y = 350, west to east: station = x + 500."""
    y = 350.0
    x0, x1, _y0, _y1 = TRENCH
    pts = [(0, BOT), (6000, BOT), (6000, toc(6000, y)), (x1, toc(x1, y)), (x1, floor(x1)), (x0, floor(x0)),
           (x0, toc(x0, y)), (0, toc(0, y))]
    _section(pg, lambda x: x + 500, pts, "SECTION B-B")
    _labels(pg, [f"{floor(x0):.3f}", f"{FLOOR_E:.3f}", "0.5%"])


if __name__ == "__main__":
    print(main())
