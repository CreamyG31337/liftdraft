"""Synthetic skewed abutment: plan and section, made-up coordinates.

    python examples/make_abutment.py
    python -m liftdraft check examples/synthetic/abutment.toml
"""
from __future__ import annotations

from pathlib import Path

import pymupdf

from liftdraft.cad import Pt, arc_from_bulge
from liftdraft.spec import load

OUT = Path(__file__).parent / "synthetic" / "abutment.pdf"
TOML = Path(__file__).parent / "synthetic" / "abutment.toml"
K = 72 / 25.4 / 50  # PDF points per local millimetre at 1:50
OX, OY = 400.0, 700.0


def main(out: Path = OUT, spec: Path = TOML, schematic: bool = False) -> Path:
    """schematic=True draws the old not-to-scale section, which the section check must reject."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lift = load(spec)
    doc = pymupdf.open()
    _plan(doc.new_page(width=1224, height=792), lift)
    _section(doc.new_page(width=1224, height=792), None if schematic else lift)
    doc.save(out)
    doc.close()
    return out


def _P(x, y):
    return pymupdf.Point(OX + x * K, OY - y * K)


def _draw_pour(shape, pour):
    verts = pour.vertices
    bulges = list(pour.bulges or [])
    for i, (_n, x, y) in enumerate(verts):
        _n2, x2, y2 = verts[(i + 1) % len(verts)]
        bulge = bulges[i] if i < len(bulges) else 0.0
        if abs(bulge) < 1e-9:
            shape.draw_line(_P(x, y), _P(x2, y2))
        else:
            arc = arc_from_bulge(Pt(x, y), Pt(x2, y2), bulge)
            shape.draw_polyline([_P(q.x, q.y) for q in arc.sample(0.5)])


def _title(pg, shape, heading):
    rect = pymupdf.Rect(880, 640, 1200, 770)
    shape.draw_rect(rect)
    shape.finish(width=0.8, color=(0, 0, 0))
    pg.insert_text((910, 668), heading, fontsize=11, fontname="helv")
    pg.insert_text((910, 692), "SCALE 1:50", fontsize=9, fontname="helv")
    pg.insert_text((1040, 692), "REV 0", fontsize=9, fontname="helv")
    pg.insert_text((910, 716), "DWG A-01", fontsize=9, fontname="helv")
    pg.insert_text((910, 740), "MADE-UP COORDINATES", fontsize=8, fontname="helv")


def _plan(pg, lift):
    shape = pg.new_shape()
    for pour in lift.pours:
        _draw_pour(shape, pour)
        shape.finish(width=0.9, color=(0, 0, 0))
    _title(pg, shape, "ABUTMENT PLAN")
    shape.commit()
    # Callouts in reading order, clear of the title block. These are the D-ids on page 1.
    labels = [
        (40, 36, "8000"),
        (40, 58, "5000"),
        (40, 80, "135°"),
        (40, 102, "800"),
        (40, 130, "N 1000.000"),
        (40, 152, "E 2000.000"),
        (40, 180, "N 1009.239"),
        (40, 202, "E 2003.827"),
    ]
    for x, y, text in labels:
        pg.insert_text((x, y), text, fontsize=11, fontname="helv")


def _section(pg, lift=None):
    """The section through the stem, drawn from the drafted cut at the registered section scale.

    With lift=None it draws the old schematic instead (not to scale, wrong footing width), the
    kind of picture the section check has to refuse.
    """
    shape = pg.new_shape()

    def line(x0, y0, x1, y1, w=0.7):
        shape.draw_line(pymupdf.Point(x0, y0), pymupdf.Point(x1, y1))
        shape.finish(width=w, color=(0, 0, 0))

    if lift is None:
        line(80, 460, 520, 460)    # underside of footing, elevation 100
        line(80, 400, 520, 400)    # top of footing, 101
        line(140, 400, 200, 180)   # battered stem face
        line(200, 180, 360, 180)   # top of stem
        line(360, 180, 420, 400)   # other battered face
        line(80, 460, 80, 400)
        line(520, 460, 520, 400)
    else:
        from liftdraft.cad3d import SectionMap
        from liftdraft.seccheck import model_cut

        sc = next(sp.section_cut for sp in lift.sheet.pages if sp.section_cut)
        smap = SectionMap(sc["register"])
        for s0, z0, s1, z1, _label in model_cut(lift, sc).segments:
            line(*smap.to_pdf(s0, z0), *smap.to_pdf(s1, z1))
    _title(pg, shape, "ABUTMENT SECTION")
    shape.commit()
    labels = [
        (40, 40, "100.000"),
        (40, 62, "101.000"),
        (40, 84, "103.400"),
        (40, 110, "2400"),
        (40, 132, "1000"),
        (40, 154, "1H:8V"),
    ]
    for x, y, text in labels:
        pg.insert_text((x, y), text, fontsize=11, fontname="helv")


if __name__ == "__main__":
    print(main())
