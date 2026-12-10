"""What a check run writes: DXF + stake CSV (site coordinates), plan PNG, the highlighted sheet PDF, report.md."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import ezdxf
import numpy as np
import pymupdf
from ezdxf.math import bulge_center, bulge_radius

from . import sheet as sh
from .cad import TRIMBLE_NAME, trimble_name
from .checks import FAILING, Result, embed_z, sheet_status
from .spec import Lift, pour_layer_specs

COLORS = {  # PDF highlight colours
    "OK": (0.25, 0.85, 0.3),
    "MISMATCH": (1.0, 0.2, 0.2),
    "ERROR": (1.0, 0.2, 0.2),
    "QUERY": (0.65, 0.4, 1.0),
    "WARN": (1.0, 0.6, 0.1),
    "UNCHECKED": (1.0, 0.85, 0.0),
    "IGNORED": (0.75, 0.75, 0.75),
}
OVERLAY = (0.9, 0.0, 0.9)


# ---------------------------------------------------------------- field outputs


def _rings(p):
    return [p.vertices, *p.holes]


def stake_points(lift: Lift) -> list[tuple[int, float, float, float | None, str]]:
    rows = []
    n = lift.first_point
    for p in lift.pours:
        for ring in _rings(p):
            for vn, x, y in ring:
                N, E = lift.site.to_site(x, y)
                if p.bot is None:
                    z = p.toc.z(x, y) if p.toc else None
                    rows.append((n, N, E, z, f"{p.name}.{vn} TOC"))
                    n += 1
                else:
                    stem = p.code or p.name
                    rows.append((n, N, E, p.bot.z(x, y), f"{p.name}.{vn} {stem}-US"))
                    n += 1
                    if not p.to_vertices:
                        zt = p.toc.z(x, y) if p.toc else None
                        rows.append((n, N, E, zt, f"{p.name}.{vn} {stem}-TO"))
                        n += 1
        if p.to_vertices:
            stem = p.code or p.name
            for vn, x, y in p.to_vertices:
                N, E = lift.site.to_site(x, y)
                zt = p.toc.z(x, y) if p.toc else None
                rows.append((n, N, E, zt, f"{p.name}.{vn} {stem}-TO"))
                n += 1
    for e in lift.embeds:
        N, E = lift.site.to_site(e.x, e.y)
        z = e.cl_z if e.cl_z is not None else embed_z(lift, e)
        label = {"anchor": "AB", "sleeve": "SLV", "rail": "TOR", "plate": "PL"}.get(e.kind, e.kind.upper())
        dia = f" D{e.dia:g}" if e.dia else ""
        if e.kind == "plate":
            for k, (x, y) in enumerate(e.plate_corners(), start=1):
                Nc, Ec = lift.site.to_site(x, y)
                rows.append((n, Nc, Ec, z, f"{e.name}.{k} {label}"))
                n += 1
            continue
        rows.append((n, N, E, z, f"{e.name} {label}{dia}"))
        n += 1
        if e.x2 is not None:
            if e.stake_every:
                L = e.length
                steps = int(L // e.stake_every)
                for k in range(1, steps + 1):
                    ch = k * e.stake_every
                    if L - ch < 1.0:
                        break
                    t = ch / L
                    Nk, Ek = lift.site.to_site(e.x + t * (e.x2 - e.x), e.y + t * (e.y2 - e.y))
                    rows.append((n, Nk, Ek, e.cl_z + t * (e.z_end - e.cl_z), f"{e.name}+{ch:.0f} {label}{dia}"))
                    n += 1
            N2, E2 = lift.site.to_site(e.x2, e.y2)
            rows.append((n, N2, E2, e.z_end, f"{e.name}-END {label}{dia}"))
            n += 1
    for o in lift.openings:
        faces = ("ab", "dc") if o.depth is None else ("ab",)  # a pocket's back corners can't be set out
        for face in faces:
            for k in face:
                x, y = o.corners[k]
                N, E = lift.site.to_site(x, y)
                rows.append((n, N, E, o.sill, f"{o.name}.{k} {o.code}-SILL"))
                rows.append((n + 1, N, E, o.head, f"{o.name}.{k} {o.code}-HEAD"))
                n += 2
    from .spec import recess_top
    for r in lift.recesses:
        for vn, x, y in r.vertices:
            N, E = lift.site.to_site(x, y)
            zt = recess_top(lift, r, x, y)
            if zt is not None:
                rows.append((n, N, E, zt, f"{r.name}.{vn} {r.code}-TOP"))
                n += 1
            rows.append((n, N, E, r.floor.z(x, y), f"{r.name}.{vn} {r.code}-INV"))
            n += 1
        from .spec import slab_top
        for ang in r.angles:  # top of the angle (flush with the slab) along its back, seat at the nose ends
            (x0, y0), (x1, y1) = ang.outer
            L = ang.length
            marks = [(f"{ang.name}.s", 0.0)]
            if r.angle_stake_every:
                k = 1
                while k * r.angle_stake_every < L - 1.0:
                    marks.append((f"{ang.name}+{k * r.angle_stake_every:.0f}", k * r.angle_stake_every))
                    k += 1
            marks.append((f"{ang.name}.e", L))
            for label, ch in marks:
                t = ch / L if L else 0.0
                x, y = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
                N, E = lift.site.to_site(x, y)
                rows.append((n, N, E, slab_top(lift, r, x, y), f"{label} {r.angle_code}-TOP"))
                n += 1
            for label, (x, y) in ((f"{ang.name}.ns", ang.nose[0]), (f"{ang.name}.ne", ang.nose[1])):
                N, E = lift.site.to_site(x, y)
                top = slab_top(lift, r, x, y)
                rows.append((n, N, E, None if top is None else top - r.rebate_depth / 1000.0,
                             f"{label} {r.angle_code}-SEAT"))
                n += 1
    for a in lift.aprons:
        if not a.stake:
            continue
        i = 0
        for coords, z, _src in a.parts:
            pts = list(coords)
            if len(pts) >= 2 and pts[0] == pts[-1]:
                pts = pts[:-1]
            for x, y in pts:
                i += 1
                N, E = lift.site.to_site(x, y)
                rows.append((n, N, E, z, f"{a.name}.{i} INFILL"))
                n += 1
    return rows


def write_csv(lift: Lift, path: Path) -> Path:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["P", "N", "E", "Z", "Code"])
        if lift.tol_in_code:
            from .setout import setout_points
            rows = [(s.p, s.N, s.E, s.z, f"{s.code} {s.tol.label()}" if s.tol else s.code) for s in setout_points(lift)]
        else:
            rows = stake_points(lift)
        for p, N, E, z, code in rows:
            w.writerow([p, f"{N:.4f}", f"{E:.4f}", "" if z is None else f"{z:.4f}", code])
    return path


def _ring_bulges(p, ring) -> list[float]:
    """Bulge per vertex of this ring. Only the pour outline carries bulges; holes stay straight."""
    stored = getattr(p, "bulges", None)
    if stored and ring is p.vertices:
        out = [float(b) for b in stored]
        if len(out) < len(ring):
            out.extend([0.0] * (len(ring) - len(out)))
        return out[:len(ring)]
    return [0.0] * len(ring)


def _sample_bulge_3d(p0, p1, z0, z1, bulge, max_sagitta_m: float = 0.0005):
    """Chord one DXF bulge. Coordinates are metres; sagitta limit is 0.5 mm."""
    if abs(bulge) < 1e-12:
        return [(p0[0], p0[1], z0), (p1[0], p1[1], z1)]
    centre = bulge_center(p0, p1, bulge)
    radius = abs(float(bulge_radius(p0, p1, bulge)))
    sweep = 4.0 * math.atan(bulge)
    if radius < 1e-12 or abs(sweep) < 1e-12:
        return [(p0[0], p0[1], z0), (p1[0], p1[1], z1)]
    ratio = max_sagitta_m / radius
    if ratio >= 2.0:
        step = abs(sweep)
    else:
        step = 2.0 * math.acos(max(-1.0, min(1.0, 1.0 - ratio)))
    n = max(1, math.ceil(abs(sweep) / max(step, 1e-12) - 1e-12))
    a0 = math.atan2(p0[1] - float(centre.y), p0[0] - float(centre.x))
    pts = []
    for i in range(n + 1):
        t = i / n
        ang = a0 + t * sweep
        pts.append((float(centre.x) + radius * math.cos(ang), float(centre.y) + radius * math.sin(ang),
                    z0 + t * (z1 - z0)))
    pts[0] = (p0[0], p0[1], z0)
    pts[-1] = (p1[0], p1[1], z1)
    return pts


def _write_ring_dxf(msp, pts_en, zs, bulges, closed: bool, layer: str, bylayer: dict):
    """Write one ring.

    A curve that sits at one elevation is an LWPOLYLINE with the real bulge, so CAD gets
    the arc. A curve that changes elevation is chorded to 0.5 mm sagitta and written as a
    3D polyline. Straight rings stay 3D polylines, same as before. Returns the entity written.
    """
    if layer not in msp.doc.layers:
        msp.doc.layers.add(layer, color=7)
    n = len(pts_en)
    use = list(bulges) if bulges else []
    need = n if closed else max(0, n - 1)
    if len(use) < need:
        use.extend([0.0] * (need - len(use)))
    use = use[:need]
    curved = any(abs(b) > 1e-12 for b in use)
    if not curved:
        return msp.add_polyline3d([(*xy, z) for xy, z in zip(pts_en, zs)], close=closed,
                                  dxfattribs={"layer": layer, **bylayer})
    if zs and max(zs) - min(zs) < 1e-6:
        packed = []
        for i, (east, north) in enumerate(pts_en):
            packed.append((east, north, use[i] if i < len(use) else 0.0))
        return msp.add_lwpolyline(packed, format="xyb", close=closed,
                                  dxfattribs={"layer": layer, "elevation": zs[0], **bylayer})
    pts3 = []
    count = n if closed else n - 1
    for i in range(count):
        j = (i + 1) % n
        piece = _sample_bulge_3d(pts_en[i], pts_en[j], zs[i], zs[j], use[i] if i < len(use) else 0.0)
        pts3.extend(piece if not pts3 else piece[1:])
    if closed and len(pts3) >= 2 and math.hypot(pts3[0][0] - pts3[-1][0], pts3[0][1] - pts3[-1][1]) < 1e-9:
        pts3 = pts3[:-1]
        return msp.add_polyline3d(pts3, close=True, dxfattribs={"layer": layer, **bylayer})
    return msp.add_polyline3d(pts3, close=False, dxfattribs={"layer": layer, **bylayer})


def _aci_layer(doc, name: str, color: int) -> None:
    """ACI colour only. No true-colour / RGB, so TBC and Trimble Access honour the index."""
    if name in doc.layers:
        return
    doc.layers.add(name, color=color)


def write_dxf(lift: Lift, path: Path) -> Path:
    """Field DXF. Every object carries its name in TrimbleName (pour + U/S, T/O or VERT).

    Gridlines: orange (ACI 40) CENTER2 on [output] grid_layer, 2 m past the outer grids, $LTSCALE 0.6,
    named "<grid_layer> <grid>". The only text is the optional [output] label: red, 1 m, at the grid
    centre, along the long gridlines.
    """
    doc = ezdxf.new("R2013", setup=True)
    doc.header["$INSUNITS"] = 6  # metres
    doc.header["$LTSCALE"] = 0.6  # CENTER2 gridlines read well at site scale (same as the survey GL exports)
    doc.appids.new(TRIMBLE_NAME)
    msp = doc.modelspace()
    for name, color in [("LD-EMBED-ANCHOR", 1), ("LD-EMBED-SLEEVE", 5), ("LD-EMBED", 3), ("LD-STAKE", 4),
                        ("LD-EMBED-PLATE", 30), ("LD-RAIL", 6)]:
        _aci_layer(doc, name, color)
    if lift.grid_layer not in doc.layers:
        doc.layers.add(lift.grid_layer, color=40, linetype="CENTER2")
    for p in lift.pours:
        for lname, color, _role in pour_layer_specs(p):
            _aci_layer(doc, lname, color)
    for a in lift.aprons:
        _aci_layer(doc, a.layer, 4 if a.color is None else a.color)
    for o in lift.openings:
        _aci_layer(doc, o.layer, o.color)
    for r in lift.recesses:
        _aci_layer(doc, r.layer, r.color)
        if r.angles:
            _aci_layer(doc, "LD-EDGE-ANGLE", 1)

    def EN(x, y):
        N, E = lift.site.to_site(x, y)
        return E, N

    def _z(p, x, y, bottom: bool, fallback: float) -> float:
        plane = p.bot if bottom else p.toc
        return plane.z(x, y) if plane is not None else fallback

    zs = []
    for p in lift.pours:
        for _, x, y in p.vertices:
            if p.bot is not None:
                zs.append(p.bot.z(x, y))
            if p.toc is not None:
                zs.append(p.toc.z(x, y))
    zmin = min(zs, default=0.0)
    bylayer = {"color": 256}  # BYLAYER: the layer ACI colour is what the field software sees
    for p in lift.pours:
        specs = pour_layer_specs(p)
        for lname, _color, role in specs:
            if role == "vert":
                pairs = list(zip(p.vertices, p.to_vertices)) if p.to_vertices else None
                if pairs:
                    for (n1, x1, y1), (_n2, x2, y2) in pairs:
                        trimble_name(msp.add_line((*EN(x1, y1), p.bot.z(x1, y1)), (*EN(x2, y2), p.toc.z(x2, y2)),
                                                  dxfattribs={"layer": lname, **bylayer}), f"{p.name}.{n1} VERT")
                else:
                    for ring in _rings(p):
                        for vn, x, y in ring:
                            trimble_name(msp.add_line((*EN(x, y), p.bot.z(x, y)), (*EN(x, y), p.toc.z(x, y)),
                                                      dxfattribs={"layer": lname, **bylayer}), f"{p.name}.{vn} VERT")
            else:
                bottom = role == "us"
                rings = [p.to_vertices] if (role == "to" and p.to_vertices) else _rings(p)
                what = {"us": "U/S", "to": "T/O"}.get(role, "")
                for ri, ring in enumerate(rings):
                    label = " ".join(s for s in (p.name, "HOLE" if ri else "", what) if s)
                    pts_en = [EN(x, y) for _, x, y in ring]
                    zz = [_z(p, x, y, bottom, zmin) for _, x, y in ring]
                    bulges = _ring_bulges(p, ring)
                    if any(abs(b) > 1e-12 for b in bulges):
                        ent = _write_ring_dxf(msp, pts_en, zz, bulges, True, lname, bylayer)
                    else:
                        ent = msp.add_polyline3d([(*xy, z) for xy, z in zip(pts_en, zz)], close=True,
                                                 dxfattribs={"layer": lname, **bylayer})
                    trimble_name(ent, label)
    for a in lift.aprons:
        for coords, z, _src in a.parts:
            xy = list(coords)
            if len(xy) >= 2 and xy[0] == xy[-1]:
                xy = xy[:-1]
            if len(xy) < 2:
                continue
            trimble_name(msp.add_polyline3d([(*EN(x, y), z) for x, y in xy], close=True,
                                            dxfattribs={"layer": a.layer, **bylayer}), a.name)
    for e in lift.embeds:
        z = (e.cl_z if e.cl_z is not None else embed_z(lift, e)) or zmin
        layer = {"anchor": "LD-EMBED-ANCHOR", "sleeve": "LD-EMBED-SLEEVE", "plate": "LD-EMBED-PLATE",
                 "rail": "LD-RAIL"}.get(e.kind, "LD-EMBED")
        E_, N_ = EN(e.x, e.y)
        if e.kind == "plate":
            ring = [(*EN(x, y), z) for x, y in e.plate_corners()]
            ents = [msp.add_polyline3d(ring, close=True, dxfattribs={"layer": layer, **bylayer}),
                    msp.add_point((E_, N_, z), dxfattribs={"layer": layer, **bylayer})]
        elif e.x2 is not None:
            E2, N2 = EN(e.x2, e.y2)
            z2 = e.z_end
            ents = [msp.add_line((E_, N_, z), (E2, N2, z2), dxfattribs={"layer": layer, **bylayer})]
            if e.dia:
                for c, zc in (((E_, N_), z), ((E2, N2), z2)):  # the bore, standing in the wall face at each end
                    ring = _ring_across((E_, N_), (E2, N2), c, zc, e.dia / 2000.0)
                    ents.append(msp.add_polyline3d(ring, close=True, dxfattribs={"layer": layer, **bylayer}))
            ents.append(msp.add_point((E_, N_, z), dxfattribs={"layer": layer, **bylayer}))
            ents.append(msp.add_point((E2, N2, z2), dxfattribs={"layer": layer, **bylayer}))
        elif e.dia:
            ents = [msp.add_circle((E_, N_, z), e.dia / 2000.0, dxfattribs={"layer": layer}),
                    msp.add_point((E_, N_, z), dxfattribs={"layer": layer})]
        else:
            ents = [msp.add_point((E_, N_, z), dxfattribs={"layer": layer})]
        for ent in ents:
            trimble_name(ent, e.name)
    for o in lift.openings:  # a box: the opening as it stands in each face, joined through the wall
        def ring(k1, k2, _o=o):
            (x1, y1), (x2, y2) = _o.corners[k1], _o.corners[k2]
            return [(*EN(x1, y1), _o.sill), (*EN(x2, y2), _o.sill), (*EN(x2, y2), _o.head), (*EN(x1, y1), _o.head)]
        attrs = {"layer": o.layer, **bylayer}
        trimble_name(msp.add_polyline3d(ring("a", "b"), close=True, dxfattribs=attrs), f"{o.name} OPENING FACE")
        trimble_name(msp.add_polyline3d(ring("d", "c"), close=True, dxfattribs=attrs),
                     f"{o.name} OPENING {'BACK' if o.depth is None else 'POCKET BACK'}")
        for k1, k2 in (("a", "d"), ("b", "c")):
            (x1, y1), (x2, y2) = o.corners[k1], o.corners[k2]
            for z in (o.sill, o.head):
                trimble_name(msp.add_line((*EN(x1, y1), z), (*EN(x2, y2), z), dxfattribs=attrs),
                             f"{o.name} OPENING {k1.upper()}{k2.upper()}")
    from .spec import recess_ring, recess_top
    for r in lift.recesses:  # the trench: its edge at TOC (bent at pour joints), its floor, the corners between
        attrs = {"layer": r.layer, **bylayer}
        floor = [(*EN(x, y), r.floor.z(x, y)) for _, x, y in r.vertices]
        trimble_name(msp.add_polyline3d(floor, close=True, dxfattribs=attrs), f"{r.name} {r.code} INV")
        ring = recess_ring(lift, r)
        tops = [recess_top(lift, r, x, y) for x, y in ring]
        if all(z is not None for z in tops):
            top = [(*EN(x, y), z) for (x, y), z in zip(ring, tops)]
            trimble_name(msp.add_polyline3d(top, close=True, dxfattribs=attrs), f"{r.name} {r.code} TOP")
            for (vn, x, y), b in zip(r.vertices, floor):
                a = (*EN(x, y), recess_top(lift, r, x, y))
                trimble_name(msp.add_line(a, b, dxfattribs=attrs), f"{r.name}.{vn} {r.code} VERT")
        from .spec import bent_line, slab_top
        dz = r.rebate_depth / 1000.0
        aattrs = {"layer": "LD-EDGE-ANGLE", **bylayer}
        for ang in r.angles:  # three lines per angle: top (flush), heel (back, at the seat), nose
            for what, line, drop in (("TOP", ang.outer, 0.0), ("HEEL", ang.outer, dz), ("NOSE", ang.nose, dz)):
                pts = [(*EN(x, y), z - drop) for x, y in bent_line(lift, r, *line)
                       if (z := slab_top(lift, r, x, y)) is not None]
                if len(pts) >= 2:
                    trimble_name(msp.add_polyline3d(pts, dxfattribs=aattrs), f"{ang.name} {r.angle_code} {what}")
    _write_grids(msp, lift, EN, zmin)
    doc.saveas(path)
    return path


def _ring_across(a, b, centre, z: float, radius: float, n: int = 24) -> list[tuple[float, float, float]]:
    """Circle of `radius` m around `centre`, in the vertical plane square to the horizontal axis a -> b.

    Written as a closed 3D polyline (24 chords; sagitta 0.9 mm on a 103 mm bore) so TBC and the data
    collector draw the hole as it sits in the wall face; a DXF CIRCLE would lie flat.
    """
    ux, uy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(ux, uy) or 1.0
    hx, hy = -uy / length, ux / length  # horizontal, across the sleeve
    return [(centre[0] + radius * math.cos(t) * hx, centre[1] + radius * math.cos(t) * hy, z + radius * math.sin(t))
            for t in (2 * math.pi * i / n for i in range(n))]


def _write_grids(msp, lift: Lift, EN, z: float) -> None:
    """Gridlines 2 m past the outer grids (pour extents when one direction has no grids), plus the label."""
    gx, gy = list(lift.grids_x.values()), list(lift.grids_y.values())
    xs = gx or [x for p in lift.pours for _, x, _ in p.vertices]
    ys = gy or [y for p in lift.pours for _, _, y in p.vertices]
    if not xs or not ys:
        return
    x0, x1, y0, y1 = min(xs) - 2000, max(xs) + 2000, min(ys) - 2000, max(ys) + 2000
    layer = lift.grid_layer
    stem = "GRID" if layer == "LD-GRID" else layer
    attrs = {"layer": layer, "color": 256, "linetype": "BYLAYER"}
    for g, x in lift.grids_x.items():
        trimble_name(msp.add_line((*EN(x, y0), z), (*EN(x, y1), z), dxfattribs=attrs), f"{stem} {g}")
    for g, y in lift.grids_y.items():
        trimble_name(msp.add_line((*EN(x0, y), z), (*EN(x1, y), z), dxfattribs=attrs), f"{stem} {g}")
    along_x = (max(xs) - min(xs)) >= (max(ys) - min(ys))  # the long gridlines run along this axis
    ex0, nx0 = EN(0.0, 0.0)
    ex1, nx1 = EN(1000.0, 0.0) if along_x else EN(0.0, 1000.0)
    direction = (ex1 - ex0, nx1 - nx0, 0.0)  # every text reads the same way, along the long gridlines

    def text(s: str, x: float, y: float, color: int) -> None:
        e, n = EN(x, y)
        msp.add_mtext(s, dxfattribs={"layer": layer, "color": color, "char_height": 1.0, "attachment_point": 5,
                                     "insert": (e, n, z), "text_direction": direction})

    if lift.grid_labels:  # one side only: past the +y end of x-grids and the -x end of y-grids
        for g, x in lift.grids_x.items():
            text(str(g), x, y1 + 800.0, 256)
        for g, y in lift.grids_y.items():
            text(str(g), x0 - 800.0, y, 256)
    if lift.label:
        text(lift.label, (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, 1)


PAPER = {"letter": (11.0, 8.5), "11x17": (17.0, 11.0)}  # landscape, inches


def render_dxf(dxf: Path, png: Path, paper: str = "letter") -> Path:
    """Plan view of a DXF, so the agent (and you) can see what was written. paper: letter | 11x17 (landscape)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ezdxf.addons.drawing import Frontend, RenderContext
    from ezdxf.addons.drawing.config import BackgroundPolicy, Configuration
    from ezdxf.addons.drawing.matplotlib import MatplotlibBackend

    doc = ezdxf.readfile(dxf)
    fig = plt.figure(figsize=PAPER[paper])
    ax = fig.add_axes([0, 0, 1, 1])
    cfg = Configuration(background_policy=BackgroundPolicy.WHITE)
    Frontend(RenderContext(doc), MatplotlibBackend(ax, adjust_figure=False), config=cfg).draw_layout(doc.modelspace())
    ax.set_aspect("equal")
    fig.savefig(png, dpi=200)
    plt.close(fig)
    return png


# ---------------------------------------------------------------- registration + overlay


def registration(lift: Lift) -> tuple[sh.Registration | None, list[Result]]:
    cfg = lift.sheet
    res: list[Result] = []
    if not cfg.file or len(cfg.register) < 2:
        return None, res
    pairs = []
    for pdf_pt, loc in cfg.register:
        p = pdf_pt
        if cfg.snap:
            s = sh.snap(cfg.file, cfg.page, pdf_pt)
            if s is None:
                res.append(Result("sheet", "WARN", f"no grid intersection near PDF {pdf_pt}", note="used as given"))
            else:
                p = s
        pairs.append((p, loc))
    reg = sh.register(pairs)
    worst = max(reg.residuals_mm)
    if len(pairs) > 2:
        res.append(Result("sheet", "OK" if worst < 50 else "WARN", "registration fit", 0.0, worst, "mm",
                          note="worst registration residual, real-world mm"))
    exp = sh.paper_scale(cfg.scale)
    if exp:
        ratio = reg.pt_per_mm / exp
        res.append(Result("sheet", "OK" if abs(ratio - 1) < 0.01 else "WARN",
                          f"sheet scale vs stated {cfg.scale}", 1.0, ratio, "×",
                          note="the grid spacing on paper matches the stated scale" if abs(ratio - 1) < 0.01 else
                          "grid spacing on paper doesn't match the stated scale: wrong grid values, or not to scale"))
    return reg, res


def overlay_fit(lift: Lift, reg: sh.Registration, tol_mm: float = 25.0) -> list[Result]:
    """Advisory: does each drafted corner/embed land on linework actually drawn on the sheet?"""
    segs = sh.segments(lift.sheet.file, lift.sheet.page)
    circ = sh.circles(lift.sheet.file, lift.sheet.page)
    out = []
    if not len(segs):
        return out
    ends = np.vstack([segs[:, :2], segs[:, 2:]])
    for p in lift.pours:
        for vn, x, y in p.vertices:
            px, py = reg.to_pdf(x, y)
            d = float(np.hypot(ends[:, 0] - px, ends[:, 1] - py).min()) / reg.pt_per_mm
            if d > tol_mm:
                out.append(Result("overlay", "WARN", f"{p.name}.{vn} is {d:.0f} mm from any drawn corner", None, d, "mm",
                                  note="the drawing may not be to scale here, or the outline is off"))
    for e in lift.embeds:
        if not len(circ):
            break
        if e.kind in ("plate", "rail"):  # not drawn as circles
            continue
        px, py = reg.to_pdf(e.x, e.y)
        d = float(np.hypot(circ[:, 0] - px, circ[:, 1] - py).min()) / reg.pt_per_mm
        if d > tol_mm:
            out.append(Result("overlay", "WARN", f"{e.name} is {d:.0f} mm from any drawn circle", None, d, "mm"))
    return out


# ---------------------------------------------------------------- highlighted sheet


def _fmt(v, unit):
    if v is None:
        return "-"
    if unit == "m":
        return f"{v:.3f}"
    if unit == "%":
        return f"{v:.2f}"
    return f"{v:.1f}" if abs(v - round(v)) > 1e-6 else f"{v:.0f}"


def write_check_pdf(lift: Lift, results: list[Result], nums: list[sh.SheetNumber], reg: sh.Registration | None,
                    path: Path) -> Path:
    doc = pymupdf.open()
    # (source file, source page) -> page index in the check PDF
    index: dict[tuple[str, int], int] = {}
    plan_i = None
    plan_file = str(lift.sheet.file) if lift.sheet.file else ""
    for sp in lift.sheet.pages or []:
        f = sp.file or lift.sheet.file
        if f is None:
            continue
        src = pymupdf.open(f)
        doc.insert_pdf(src, from_page=sp.page - 1, to_page=sp.page - 1)
        src.close()
        index[(str(f), sp.page)] = doc.page_count - 1
        if str(f) == plan_file and sp.page == lift.sheet.page:
            plan_i = doc.page_count - 1
    if doc.page_count == 0 and lift.sheet.file:
        src = pymupdf.open(lift.sheet.file)
        doc.insert_pdf(src, from_page=lift.sheet.page - 1, to_page=lift.sheet.page - 1)
        src.close()
        index[(plan_file, lift.sheet.page)] = 0
        plan_i = 0
    st = sheet_status(results)
    for r in results:
        if r.kind == "sheet":
            for s in r.sheet:
                st.setdefault(s, r.status)
    by_id = {n.id: n for n in nums}
    detail: dict[str, list[str]] = {}
    for r in results:
        for s in r.sheet:
            detail.setdefault(s, []).append(
                f"{r.status}: {r.what}  sheet {_fmt(r.expected, r.unit)}  drafted {_fmt(r.measured, r.unit)}"
                + (f"  ({r.note})" if r.note else ""))
    for sid, status in st.items():
        n = by_id.get(sid)
        if not n:
            continue
        key = (plan_file, n.page)
        for sp in lift.sheet.pages:
            if sp.page != n.page:
                continue
            f = sp.file or lift.sheet.file
            if f is None or (str(f), sp.page) not in index:
                continue
            prefixed = bool(sp.id) and sid.startswith(sp.id + ":")
            bare = not sp.id and ":" not in sid
            key = (str(f), sp.page)
            if prefixed or bare:
                break
        pg = doc[index.get(key, 0)]
        rect = pymupdf.Rect(n.bbox)
        a = pg.add_highlight_annot(rect.quad)
        a.set_colors(stroke=COLORS.get(status, (1, 1, 0)))
        a.set_info(title=f"liftdraft {status}", content=f"{sid} {n.text}\n" + "\n".join(detail.get(sid, [])))
        a.update(opacity=0.45)

    wants_overlay = (reg is not None and plan_i is not None) or any(
        getattr(sp, "section_cut", None) for sp in (lift.sheet.pages or []))
    ocg = doc.add_ocg("LIFTDRAFT DRAFTED LINEWORK", on=True) if wants_overlay and doc.page_count else None
    if reg is not None and plan_i is not None and ocg is not None:
        pg = doc[plan_i]
        shape = pg.new_shape()
        for p in lift.pours:
            poly = p.polygon  # arcs chorded to 0.5 mm, so fillets show as arcs
            for ring in (poly.exterior, *poly.interiors):
                shape.draw_polyline([pymupdf.Point(*reg.to_pdf(x, y)) for x, y in ring.coords])
        for e in lift.embeds:
            c = pymupdf.Point(*reg.to_pdf(e.x, e.y))
            if e.kind == "plate":
                pts = [pymupdf.Point(*reg.to_pdf(x, y)) for x, y in e.plate_corners()]
                shape.draw_polyline(pts + [pts[0]])
                continue
            rad = max(e.dia / 2 * reg.pt_per_mm, 1.2)
            shape.draw_circle(c, rad)
            if e.x2 is not None:
                c2 = pymupdf.Point(*reg.to_pdf(e.x2, e.y2))
                shape.draw_line(c, c2)
                shape.draw_circle(c2, rad)
        shape.finish(color=OVERLAY, width=0.5, oc=ocg)
        tops = [p for p in lift.pours if p.to_vertices]
        for p in tops:  # battered top outline, dashed
            pts = [pymupdf.Point(*reg.to_pdf(x, y)) for _, x, y in p.to_vertices]
            shape.draw_polyline(pts + [pts[0]])
        for o in lift.openings:  # footprint in plan, dashed like the battered top
            pts = [pymupdf.Point(*reg.to_pdf(*o.corners[k])) for k in "abcd"]
            shape.draw_polyline(pts + [pts[0]])
        for r in lift.recesses:
            pts = [pymupdf.Point(*reg.to_pdf(x, y)) for _, x, y in r.vertices]
            shape.draw_polyline(pts + [pts[0]])
            for ang in r.angles:
                shape.draw_line(pymupdf.Point(*reg.to_pdf(*ang.outer[0])), pymupdf.Point(*reg.to_pdf(*ang.outer[1])))
        if tops or lift.openings or lift.recesses:
            shape.finish(color=OVERLAY, width=0.4, dashes="[2 1.5] 0", oc=ocg)
        shape.commit()
    if ocg is not None:
        _overlay_sections(doc, index, lift, ocg)

    _summary_pages(doc, lift, results)
    doc.save(path, garbage=3, deflate=True)
    return path


def _overlay_sections(doc, index, lift: Lift, ocg) -> None:
    """Draw a live section cut on any sheet page that carries section_cut."""
    from .cad3d import _section_mapper

    for sp in lift.sheet.pages or []:
        sc = getattr(sp, "section_cut", None)
        if not sc or not sc.get("register"):
            continue
        f = sp.file or lift.sheet.file
        if f is None:
            continue
        key = (str(f), sp.page)
        if key not in index:
            continue
        pg = doc[index[key]]
        from .seccheck import model_cut
        cut = model_cut(lift, sc)
        mapper, exag, scale_h = _section_mapper(sc["register"])
        shape = pg.new_shape()
        for s0, z0, s1, z1, _lab in cut.segments:
            shape.draw_line(pymupdf.Point(*mapper(s0, z0)), pymupdf.Point(*mapper(s1, z1)))
        for s, z, radius, _name in cut.circles:
            shape.draw_circle(pymupdf.Point(*mapper(s, z)), max(radius * abs(scale_h), 0.8))
        shape.finish(color=OVERLAY, width=0.7, oc=ocg)
        shape.commit()
        if exag is not None and abs(exag - 1.0) > 0.02:
            pg.insert_text((24, pg.rect.height - 14), f"{sp.id or 'section'}: vertical exaggeration {exag:.2f}",
                           fontsize=7,
                           fontname="helv", color=OVERLAY)


def _summary_pages(doc, lift: Lift, results: list[Result]):
    counts = {}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    lines = [f"liftdraft check: {lift.name}", "",
             "  ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])), "",
             f"{'status':10} {'sheet':10} {'what':52} {'sheet':>10} {'drafted':>10} {'diff':>8}"]
    order = {"ERROR": 0, "MISMATCH": 1, "UNCHECKED": 2, "QUERY": 3, "WARN": 4, "OK": 5, "IGNORED": 6}
    for r in sorted(results, key=lambda r: order.get(r.status, 9)):
        d = r.delta
        lines.append(f"{r.status:10} {','.join(r.sheet)[:10]:10} {r.what[:52]:52} {_fmt(r.expected, r.unit):>10} "
                     f"{_fmt(r.measured, r.unit):>10} {'' if d is None else _fmt(d, r.unit):>8}")
        if r.note and r.status not in ("OK", "IGNORED"):
            lines.append(f"{'':21} {r.note[:110]}")
    per = 62
    for i in range(0, len(lines), per):
        pg = doc.new_page(width=792, height=612)
        y = 40
        for ln in lines[i:i + per]:
            pg.insert_text((30, y), ln, fontname="cour", fontsize=7.5)
            y += 9


def write_report(lift: Lift, results: list[Result], path: Path, outputs: dict[str, Path]) -> Path:
    fails = [r for r in results if r.status in FAILING]
    queries = [r for r in results if r.status == "QUERY"]
    lines = [f"# liftdraft check: {lift.name}", ""]
    lines.append("**PASS**: every number on the sheet is checked and agrees." if not fails else
                 f"**NOT DONE**: {len(fails)} item(s) to resolve (red/amber).")
    lines += ["", "| status | sheet | what | sheet value | drafted | diff | note |", "|---|---|---|---|---|---|---|"]
    order = {"ERROR": 0, "MISMATCH": 1, "UNCHECKED": 2, "QUERY": 3, "WARN": 4, "OK": 5, "IGNORED": 6}
    for r in sorted(results, key=lambda r: order.get(r.status, 9)):
        d = r.delta
        lines.append(f"| {r.status} | {', '.join(r.sheet)} | {r.what} | {_fmt(r.expected, r.unit)} | "
                     f"{_fmt(r.measured, r.unit)} | {'' if d is None else _fmt(d, r.unit)} | {r.note} |")
    if queries:
        lines += ["", "## Queries for the engineer (RFI list)", ""]
        lines += [f"- {', '.join(r.sheet)}: {r.what}: sheet says {_fmt(r.expected, r.unit)} {r.unit}, geometry gives "
                  f"{_fmt(r.measured, r.unit)} {r.unit}. {r.note}" for r in queries]
    lines += ["", "## Outputs", ""] + [f"- {k}: `{v}`" for k, v in outputs.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
