"""Draw drafted linework on the source sheet, and measure it while the spec is still open.

Local plan coordinates are millimetres. The registration from `sheet.register` turns those into
PDF points. A crop is a square in local millimetres, rendered with a scale bar and a light grid.
"""
from __future__ import annotations

from pathlib import Path

import pymupdf

from . import cad
from .spec import Lift

# PDF stroke colours (0..1). These are for the on-screen overlay, not the field DXF.
_LAYER_RGB = {
    "LD-POUR": (0.75, 0.05, 0.65),
    "LD-LINE": (0.1, 0.25, 0.8),
    "LD-ARC": (0.55, 0.1, 0.75),
    "LD-OFFSET": (0.05, 0.5, 0.35),
    "LD-EMBED": (0.85, 0.15, 0.1),
    "LD-EMBED-ANCHOR": (0.85, 0.1, 0.1),
    "LD-EMBED-SLEEVE": (0.1, 0.4, 0.8),
    "LD-STAKE": (0.1, 0.5, 0.2),
    "LD-INFILL": (0.15, 0.45, 0.55),
}
_FALLBACK = ((0.8, 0.35, 0.05), (0.15, 0.35, 0.7), (0.5, 0.15, 0.6), (0.1, 0.5, 0.4))


def _rgb(layer: str, i: int = 0) -> tuple[float, float, float]:
    if layer in _LAYER_RGB:
        return _LAYER_RGB[layer]
    return _FALLBACK[i % len(_FALLBACK)]


def resolve_xy(geometry, target) -> tuple[float, float]:
    """A named point (`P1.sw`, `AB-1`) or an `(x, y)` pair, in local millimetres."""
    if isinstance(target, (tuple, list)) and len(target) >= 2 and not isinstance(target[0], str):
        return float(target[0]), float(target[1])
    name = str(target).strip()
    if isinstance(geometry, cad.Drawing2D):
        if name in geometry.points:
            p = geometry.points[name]
            return p.x, p.y
        for ent in geometry.entities:
            if getattr(ent, "name", "") == name:
                if isinstance(ent, cad.Seg):
                    return ent.a.x, ent.a.y
                if isinstance(ent, cad.Arc):
                    return ent.start.x, ent.start.y
                if isinstance(ent, cad.Polyline2D) and ent.vertices:
                    return ent.vertices[0].x, ent.vertices[0].y
        raise KeyError(name)
    if not isinstance(geometry, Lift):
        raise TypeError(f"cannot resolve a point on {type(geometry).__name__}")
    if name in geometry.points:
        x, y = geometry.points[name]
        return float(x), float(y)
    if "." in name:
        pour_name, vert = name.split(".", 1)
        try:
            return geometry.pour(pour_name).vertex(vert)
        except Exception:
            pass
        o = geometry.opening(pour_name) if hasattr(geometry, "opening") else None
        if o is not None and vert in o.corners:
            return o.corners[vert]
        rc = geometry.recess(pour_name) if hasattr(geometry, "recess") else None
        if rc is not None and vert in rc.corners:
            return rc.corners[vert]
    em = geometry.embed(name)
    if em is not None:
        return em.x, em.y
    # a bare pour name: its centroid
    try:
        pour = geometry.pour(name)
    except Exception:
        pour = None
    if pour is not None:
        c = pour.polygon.centroid
        return float(c.x), float(c.y)
    raise KeyError(name)


def _nice_step(span_mm: float) -> float:
    import math
    span = abs(span_mm) or 1.0
    raw = max(span / 4.0, 1.0)
    base = 10.0 ** math.floor(math.log10(raw))
    for factor in (1, 2, 5, 10):
        step = factor * base
        if step >= raw * 0.6:
            return step
    return base * 10


def render_overlay(pdf, page: int, reg, geometry, out_png, dpi: int | None = None, labels: bool = True,
                   crop_local=None, crop_pdf=None) -> Path:
    """Copy one PDF page, draw the drafted geometry on it, and save a PNG.

    `crop_local` is `(cx, cy, half_width_mm)` in local millimetres. `crop_pdf` is
    `(x0, y0, x1, y1)` in PDF points. A crop renders at 300 dpi unless `dpi` is set;
    a full page renders at 200 dpi.
    """
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    if dpi is None:
        dpi = 300 if (crop_local or crop_pdf) else 200
    src = pymupdf.open(pdf)
    doc = pymupdf.open()
    doc.insert_pdf(src, from_page=page - 1, to_page=page - 1)
    src.close()
    pg = doc[0]
    shape = pg.new_shape()
    _draw_geometry(shape, reg, geometry, labels, pg)
    if crop_local or crop_pdf:
        _draw_crop_guides(shape, pg, reg, crop_local, crop_pdf)
    shape.commit()
    clip = _clip_rect(pg, reg, crop_local, crop_pdf)
    pg.get_pixmap(dpi=int(dpi), clip=clip).save(out_png)
    doc.close()
    return out_png


def render_detail_crop(pdf, page: int, reg, geometry, target, radius_mm: float = 2000.0, out_png=None,
                       dpi: int = 300) -> Path:
    """Zoomed overlay around a named point, an embed, or an `(x, y)` pair."""
    x, y = resolve_xy(geometry, target)
    if out_png is None:
        out_png = Path(pdf).with_name(Path(pdf).stem + "-detail.png")
    return render_overlay(pdf, page, reg, geometry, out_png, dpi=dpi, labels=True,
                          crop_local=(x, y, float(radius_mm)))


def _clip_rect(pg, reg, crop_local, crop_pdf) -> pymupdf.Rect:
    if crop_pdf is not None:
        x0, y0, x1, y1 = crop_pdf
        clip = pymupdf.Rect(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    elif crop_local is not None:
        cx, cy, half = crop_local
        corners = [(cx - half, cy - half), (cx + half, cy - half), (cx + half, cy + half), (cx - half, cy + half)]
        pts = [reg.to_pdf(x, y) for x, y in corners]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        clip = pymupdf.Rect(min(xs), min(ys), max(xs), max(ys))
    else:
        return pg.rect
    clip = clip & pg.rect
    if clip.is_empty or clip.width < 2 or clip.height < 2:
        return pg.rect
    return clip


def _draw_geometry(shape, reg, geometry, labels: bool, pg) -> None:
    if isinstance(geometry, cad.Drawing2D):
        for i, ent in enumerate(geometry.entities):
            color = _rgb(getattr(ent, "layer", "") or "LD-LINE", i)
            if isinstance(ent, cad.Seg):
                _line(shape, reg, ent.a.x, ent.a.y, ent.b.x, ent.b.y, color)
                if labels:
                    _label(pg, reg, ent.a.x, ent.a.y, ent.a.name or ent.name)
                    _label(pg, reg, ent.b.x, ent.b.y, ent.b.name)
            elif isinstance(ent, cad.Arc):
                _poly(shape, reg, ent.sample(0.5), color)
                if labels:
                    _label(pg, reg, ent.start.x, ent.start.y, ent.start.name or "PC")
                    _label(pg, reg, ent.end.x, ent.end.y, ent.end.name or "PT")
            elif isinstance(ent, cad.Polyline2D):
                pts = []
                for a, b, bulge in ent.segments():
                    if abs(bulge) < 1e-12:
                        piece = [a, b]
                    else:
                        piece = cad.arc_from_bulge(a, b, bulge).sample(0.5)
                    pts.extend(piece if not pts else piece[1:])
                _poly(shape, reg, pts, color, close=False)
                if labels:
                    for v in ent.vertices:
                        _label(pg, reg, v.x, v.y, v.name or ent.name)
        for name, p in geometry.points.items():
            _dot(shape, reg, p.x, p.y, _rgb("LD-STAKE"))
            if labels:
                _label(pg, reg, p.x, p.y, name)
        return
    if not isinstance(geometry, Lift):
        return
    for i, pour in enumerate(geometry.pours):
        color = _rgb(pour.layer or "LD-POUR", i)
        poly = pour.polygon  # arcs chorded to 0.5 mm, so fillets draw as arcs
        for ring in (poly.exterior, *poly.interiors):
            _poly(shape, reg, [cad.Pt(x, y) for x, y in ring.coords], color)
        if pour.to_vertices:  # battered top, dashed
            top = [cad.Pt(x, y) for _n, x, y in pour.to_vertices]
            pdf = [pymupdf.Point(*reg.to_pdf(p.x, p.y)) for p in top + top[:1]]
            shape.draw_polyline(pdf)
            shape.finish(color=color, width=0.6, dashes="[2 1.5] 0")
        if labels:
            for ring in [pour.vertices, *pour.holes, pour.to_vertices or []]:
                for n, x, y in ring:
                    _label(pg, reg, x, y, f"{pour.name}.{n}")
    for em in geometry.embeds:
        color = _rgb("LD-EMBED-ANCHOR" if em.kind == "anchor" else "LD-EMBED-SLEEVE" if em.kind == "sleeve" else "LD-EMBED")
        px, py = reg.to_pdf(em.x, em.y)
        if em.kind == "plate":
            pts = [pymupdf.Point(*reg.to_pdf(x, y)) for x, y in em.plate_corners()]
            shape.draw_polyline(pts + [pts[0]])
            shape.finish(color=color, width=0.6)
            if labels:
                _label(pg, reg, em.x, em.y, em.name)
            continue
        rad = max((em.dia or 0) / 2.0 * reg.pt_per_mm, 1.5)
        shape.draw_circle(pymupdf.Point(px, py), rad)
        if em.x2 is not None:  # horizontal sleeve: centreline and far end
            qx, qy = reg.to_pdf(em.x2, em.y2)
            shape.draw_line(pymupdf.Point(px, py), pymupdf.Point(qx, qy))
            shape.draw_circle(pymupdf.Point(qx, qy), rad)
        shape.finish(color=color, width=0.6)
        if labels:
            _label(pg, reg, em.x, em.y, em.name)
    for r in getattr(geometry, "recesses", []):  # trench / sump outline, dashed; edge angles solid
        pts = [pymupdf.Point(*reg.to_pdf(x, y)) for _, x, y in r.vertices]
        shape.draw_polyline(pts + pts[:1])
        shape.finish(color=(0.1, 0.35, 0.8), width=0.6, dashes="[2 1.5] 0")
        for ang in getattr(r, "angles", []):
            shape.draw_line(pymupdf.Point(*reg.to_pdf(*ang.outer[0])), pymupdf.Point(*reg.to_pdf(*ang.outer[1])))
            shape.finish(color=(0.85, 0.1, 0.1), width=0.7)
            if labels:
                _label(pg, reg, *ang.outer[0], f"{ang.name}.s")
        if labels:
            for vn, x, y in r.vertices:
                _label(pg, reg, x, y, f"{r.name}.{vn}")
    for o in getattr(geometry, "openings", []):  # footprint, dashed; corners a b on the face, d c behind
        pts = [pymupdf.Point(*reg.to_pdf(*o.corners[k])) for k in "abcda"]
        shape.draw_polyline(pts)
        shape.finish(color=(0.85, 0.1, 0.75), width=0.6, dashes="[2 1.5] 0")
        if labels:
            for k in "abcd":
                _label(pg, reg, *o.corners[k], f"{o.name}.{k}")


def _line(shape, reg, x0, y0, x1, y1, color) -> None:
    a = pymupdf.Point(*reg.to_pdf(x0, y0))
    b = pymupdf.Point(*reg.to_pdf(x1, y1))
    shape.draw_line(a, b)
    shape.finish(color=color, width=0.8)


def _poly(shape, reg, pts, color, close: bool = False) -> None:
    if len(pts) < 2:
        return
    pdf = [pymupdf.Point(*reg.to_pdf(p.x, p.y)) for p in pts]
    if close:
        pdf = pdf + [pdf[0]]
    shape.draw_polyline(pdf)
    shape.finish(color=color, width=0.9)


def _dot(shape, reg, x, y, color) -> None:
    px, py = reg.to_pdf(x, y)
    shape.draw_circle(pymupdf.Point(px, py), 1.6)
    shape.finish(color=color, width=0.6)


def _label(pg, reg, x, y, text: str) -> None:
    if not text:
        return
    px, py = reg.to_pdf(x, y)
    pg.insert_text((px + 1.5, py - 1.5), text, fontsize=4.5, fontname="helv", color=(0.1, 0.1, 0.35))


def _draw_crop_guides(shape, pg, reg, crop_local, crop_pdf) -> None:
    """Light local grid and a scale bar, drawn in the crop."""
    if crop_local is None and crop_pdf is None:
        return
    if crop_local is not None:
        cx, cy, half = crop_local
        locals_xy = [(cx - half, cy - half), (cx + half, cy + half)]
    else:
        x0, y0, x1, y1 = crop_pdf
        corners = [reg.to_local(x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        locals_xy = [(min(xs), min(ys)), (max(xs), max(ys))]
    lx0, ly0 = locals_xy[0]
    lx1, ly1 = locals_xy[1]
    step = _nice_step(max(lx1 - lx0, ly1 - ly0))
    color = (0.65, 0.65, 0.65)
    x = step * round(lx0 / step)
    while x <= lx1 + 1e-6:
        if lx0 - step <= x <= lx1 + step:
            _line(shape, reg, x, ly0, x, ly1, color)
        x += step
    y = step * round(ly0 / step)
    while y <= ly1 + 1e-6:
        if ly0 - step <= y <= ly1 + step:
            _line(shape, reg, lx0, y, lx1, y, color)
        y += step
    # scale bar along local +x, sitting near the lower local corner
    bar = step
    x0, y0 = lx0 + 0.08 * (lx1 - lx0), ly0 + 0.08 * (ly1 - ly0)
    a = pymupdf.Point(*reg.to_pdf(x0, y0))
    b = pymupdf.Point(*reg.to_pdf(x0 + bar, y0))
    shape.draw_line(a, b)
    shape.finish(color=(0.1, 0.1, 0.1), width=1.4)
    pg.insert_text((a.x, a.y - 3), f"{bar:.0f} mm", fontsize=6, fontname="helv", color=(0.1, 0.1, 0.1))


def inspect_geometry(geometry) -> str:
    """CAD-style list: points (x, y, N, E), segments, arcs, and closed loops."""
    lines: list[str] = []
    if isinstance(geometry, cad.Drawing2D):
        frame = geometry.frame
        for name, p in geometry.points.items():
            north, east = frame.to_site(p.x, p.y)
            lines.append(f"PT {name}  x {p.x:.3f}  y {p.y:.3f}  N {north:.4f}  E {east:.4f}")
        for ent in geometry.entities:
            if isinstance(ent, cad.Seg):
                lines.append(f"LINE {ent.name or 'line'}  L {ent.length:.3f} mm  bearing {ent.bearing_deg:.4f} deg")
            elif isinstance(ent, cad.Arc):
                lines.append(
                    f"ARC {ent.name or 'arc'}  R {ent.radius:.3f} mm  sweep {ent.sweep_deg:.4f} deg  "
                    f"center {ent.center.x:.3f},{ent.center.y:.3f}")
            elif isinstance(ent, cad.Polyline2D):
                if ent.closed:
                    lines.append(
                        f"LOOP {ent.name or 'loop'}  area {ent.area_mm2() / 1e6:.4f} m2  "
                        f"perimeter {ent.length() / 1000:.4f} m  closure {ent.closure_gap_mm():.4f} mm")
                else:
                    lines.append(f"LINE {ent.name or 'poly'}  L {ent.length():.3f} mm  closure {ent.closure_gap_mm():.4f} mm")
        return "\n".join(lines)

    lift: Lift = geometry
    for pour in lift.pours:
        verts = list(pour.vertices)
        for n, x, y in verts:
            north, east = lift.site.to_site(x, y)
            lines.append(f"PT {pour.name}.{n}  x {x:.3f}  y {y:.3f}  N {north:.4f}  E {east:.4f}")
        bulges = list(pour.bulges or [])
        for i, (n, x, y) in enumerate(verts):
            n2, x2, y2 = verts[(i + 1) % len(verts)]
            bulge = bulges[i] if i < len(bulges) else 0.0
            if abs(bulge) > 1e-12:
                arc = cad.arc_from_bulge(cad.Pt(x, y), cad.Pt(x2, y2), bulge)
                lines.append(f"ARC {pour.name}.{n}-{n2}  R {arc.radius:.3f} mm  L {arc.arc_length:.3f} mm  "
                             f"sweep {arc.sweep_deg:.4f} deg")
                continue
            seg = cad.line((x, y), (x2, y2))
            lines.append(f"LINE {pour.name}.{n}-{n2}  L {seg.length:.3f} mm  bearing {seg.bearing_deg:.4f} deg")
        for hi, hole in enumerate(pour.holes):
            for n, x, y in hole:
                north, east = lift.site.to_site(x, y)
                lines.append(f"PT {pour.name}.{n}  x {x:.3f}  y {y:.3f}  N {north:.4f}  E {east:.4f}")
        area = abs(pour.polygon.area) / 1e6
        lines.append(
            f"LOOP {pour.name}  area {area:.4f} m2  perimeter {pour.polygon.length / 1000:.4f} m  closure 0.0000 mm")
    for em in lift.embeds:
        north, east = lift.site.to_site(em.x, em.y)
        lines.append(f"PT {em.name}  x {em.x:.3f}  y {em.y:.3f}  N {north:.4f}  E {east:.4f}")
    for o in getattr(lift, "openings", []):
        for k in "abcd":
            x, y = o.corners[k]
            north, east = lift.site.to_site(x, y)
            lines.append(f"PT {o.name}.{k}  x {x:.3f}  y {y:.3f}  N {north:.4f}  E {east:.4f}")
        lines.append(f"OPENING {o.name} in {o.pour}  face {o.face[0]}-{o.face[1]}  from {o.along:g}  width {o.width:g}  "
                     f"sill {o.sill:.3f}  head {o.head:.3f}  "
                     + ("through" if o.depth is None else f"pocket {o.depth:g} deep"))
    return "\n".join(lines)


def measure(geometry, kind: str, names: list[str]) -> str:
    """One query: dist, angle, or perp. Names are point ids the spec already has."""
    if kind == "dist":
        a, b = (resolve_xy(geometry, n) for n in names)
        d = cad.dist(a, b)
        return f"dist {names[0]} to {names[1]} = {d:.3f} mm"
    if kind == "angle":
        a = cad.Pt(*resolve_xy(geometry, names[0]))
        v = cad.Pt(*resolve_xy(geometry, names[1]))
        b = cad.Pt(*resolve_xy(geometry, names[2]))
        deg = cad.angle_deg(a, v, b)
        return f"angle {names[0]} {names[1]} {names[2]} = {deg:.4f} deg"
    if kind == "perp":
        p = cad.Pt(*resolve_xy(geometry, names[0]))
        a = cad.Pt(*resolve_xy(geometry, names[1]))
        b = cad.Pt(*resolve_xy(geometry, names[2]))
        dist_mm, foot = cad.perp_dist(p, cad.line(a, b), infinite=True)
        return f"perp {names[0]} to {names[1]}-{names[2]} = {dist_mm:.3f} mm  foot {foot.x:.3f},{foot.y:.3f}"
    raise ValueError(f"unknown measure {kind!r}")
