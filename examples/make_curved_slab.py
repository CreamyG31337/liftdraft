"""Synthetic slab with filleted corners, five anchors, and a horizontal sleeve.

    python examples/make_curved_slab.py
    python -m liftdraft check examples/synthetic/curved_slab.toml
"""
from __future__ import annotations

from pathlib import Path

import ezdxf
import pymupdf

from liftdraft.cad import Pt, arc_from_bulge
from liftdraft.spec import load

OUT = Path(__file__).parent / "synthetic" / "curved_slab.pdf"
TOML = Path(__file__).parent / "synthetic" / "curved_slab.toml"
K = 72 / 25.4 / 50
OX, OY = 90.0, 640.0


def main(out: Path = OUT, spec: Path = TOML) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lift = load(spec)
    doc = pymupdf.open()
    pg = doc.new_page(width=900, height=700)
    shape = pg.new_shape()
    pour = lift.pour("SLAB")
    verts = pour.vertices
    bulges = list(pour.bulges or [])
    for i, (_n, x, y) in enumerate(verts):
        _n2, x2, y2 = verts[(i + 1) % len(verts)]
        bulge = bulges[i] if i < len(bulges) else 0.0
        if abs(bulge) < 1e-9:
            shape.draw_line(_pt(x, y), _pt(x2, y2))
        else:
            arc = arc_from_bulge(Pt(x, y), Pt(x2, y2), bulge)
            shape.draw_polyline([_pt(q.x, q.y) for q in arc.sample(0.5)])
    shape.finish(width=0.9, color=(0, 0, 0))
    for e in lift.embeds:
        if e.x2 is None:
            c = _pt(e.x, e.y)
            shape.draw_circle(c, max(e.dia / 2 * K, 1.2))
            shape.finish(width=0.4, color=(0, 0, 0))
        else:
            shape.draw_line(_pt(e.x, e.y), _pt(e.x2, e.y2))
            shape.finish(width=0.6, color=(0, 0, 0))
            for px, py in ((e.x, e.y), (e.x2, e.y2)):
                shape.draw_circle(_pt(px, py), max(e.dia / 2 * K, 1.5))
                shape.finish(width=0.5, color=(0, 0, 0))
    rect = pymupdf.Rect(700, 590, 880, 680)
    shape.draw_rect(rect)
    shape.finish(width=0.8, color=(0, 0, 0))
    shape.commit()
    pg.insert_text((710, 612), "SLAB PLAN", fontsize=11, fontname="helv")
    pg.insert_text((710, 634), "SCALE 1:50", fontsize=9, fontname="helv")
    pg.insert_text((800, 634), "REV 0", fontsize=9, fontname="helv")
    pg.insert_text((710, 656), "DWG C-02", fontsize=9, fontname="helv")
    labels = [
        (30, 40, "10000"),
        (30, 62, "7000"),
        (30, 84, "R=1500"),
        (30, 106, "1000"),
        (30, 128, "Ø24"),
        (30, 150, "Ø400"),
        (30, 176, "100.800"),
        (30, 198, "102.000"),
        (30, 220, "100.000"),
    ]
    for x, y, text in labels:
        pg.insert_text((x, y), text, fontsize=11, fontname="helv")
    doc.save(out)
    doc.close()
    return out


def _pt(x, y):
    return pymupdf.Point(OX + x * K, OY - y * K)


def write_stroked(src_dxf: Path, dest: Path, segments: int = 64) -> Path:
    """Replace each true arc with `segments` chords, same elevation and layer."""
    src = ezdxf.readfile(src_dxf)
    out = ezdxf.new("R2013", setup=True)
    out.header["$INSUNITS"] = 6
    msp = out.modelspace()
    for layer in src.layers:
        if layer.dxf.name not in out.layers:
            out.layers.add(layer.dxf.name, color=layer.dxf.color if 1 <= layer.dxf.color <= 255 else 7)
    for e in src.modelspace():
        layer = e.dxf.layer
        if e.dxftype() == "LWPOLYLINE" and e.has_arc:
            z = e.dxf.get("elevation", 0.0)
            for virt in e.virtual_entities():
                if virt.dxftype() == "LINE":
                    msp.add_line(virt.dxf.start, virt.dxf.end, dxfattribs={"layer": layer, "color": 256})
                elif virt.dxftype() == "ARC":
                    tool = virt.construction_tool()
                    count = max(2, segments)
                    step = tool.angle_span / count
                    angs = [tool.start_angle + step * i for i in range(count + 1)]
                    pts = [(float(p.x), float(p.y)) for p in tool.vertices(angs)]
                    msp.add_lwpolyline(pts, format="xy", dxfattribs={"layer": layer, "elevation": z, "color": 256})
        elif e.dxftype() == "LINE":
            msp.add_line(e.dxf.start, e.dxf.end, dxfattribs={"layer": layer, "color": 256})
        elif e.dxftype() == "POLYLINE":
            pts = [(v.dxf.location.x, v.dxf.location.y, v.dxf.location.z) for v in e.vertices]
            if len(pts) >= 2:
                msp.add_polyline3d(pts, close=e.is_closed, dxfattribs={"layer": layer, "color": 256})
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.saveas(dest)
    return dest


if __name__ == "__main__":
    print(main())
