"""Measure the drafted section against the section drawn on the sheet.

The overlay used to be a picture: a section could be visibly wrong and the run still came out
green. This compares the model's cut (`section_cut` on a sheet page) with the strokes actually
drawn there, in real millimetres:

- **Every model edge must be on a drawn line.** Each edge is sampled every half tolerance. An
  edge passes when it stays within `tol_mm` of drawn linework, apart from gaps no longer than
  `max_gap` paper millimetres (dashed hidden lines, small breaks at corners). Otherwise it is a
  MISMATCH with the worst offset and the longest stretch with nothing drawn under it.
- **Sleeves crossing the cut** must match a drawn circle (centre and radius).
- **Drawn lines missing from the draft** (a step, key or haunch you left out) are only looked for
  when the spec names the section's stroke style (`width` and/or `color`), because hatching,
  dimension and leader lines would otherwise drown the result. They come back as WARN.

Spec keys on `section_cut` (all optional): tol_mm (default 0.5 mm on paper at the section's
scale), max_gap (paper mm, default 3), box = [x0, y0, x1, y1] (PDF points to search; default the
cut's own extent plus a margin), width = w or [min, max] (PDF points), color = [r, g, b] (0..1),
skip = ["STEM-US", ...] (edge labels not to check), check = false, query = "..." (known drawing
error: report it purple, not red).
"""
from __future__ import annotations

import math

import numpy as np

from . import sheet as sh
from .cad import Pt
from .cad3d import HorizontalEmbed, SectionCut, SectionMap, cut_section
from .checks import Result
from .spec import Lift

PAPER_MM_PT = 72.0 / 25.4  # PDF points per paper millimetre


def model_cut(lift: Lift, sc: dict) -> SectionCut:
    """The cut the overlay draws and the check measures: pours, horizontal sleeves, openings."""
    sleeves = [HorizontalEmbed(e.name, Pt(e.x, e.y), Pt(e.x2, e.y2), e.cl_z, e.dia, cl_z2=e.cl_z2)
               for e in lift.embeds if e.x2 is not None and e.cl_z is not None and e.kind != "rail"]
    cutters = list(getattr(lift, "openings", []) or []) + list(getattr(lift, "recesses", []) or [])
    return cut_section(lift.pours, Pt(*sc["p0"]), Pt(*sc["p1"]), sleeves, cutters or None)


def _monoliths(lift: Lift) -> dict[str, int]:
    """Pour name -> monolith id: pours in one group or one [[contact]] are poured as one piece."""
    parent = {p.name: p.name for p in lift.pours}

    def find(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    def join(a, b):
        parent[find(a)] = find(b)

    by_group: dict[str, str] = {}
    for p in lift.pours:
        if p.group:
            if p.group in by_group:
                join(p.name, by_group[p.group])
            by_group.setdefault(p.group, p.name)
    for c in lift.contacts:
        names = [n for n in c if n in parent]
        for n in names[1:]:
            join(names[0], n)
    roots = {}
    return {n: roots.setdefault(find(n), len(roots)) for n in parent}


def _interior_edges(cut: SectionCut, lift: Lift) -> set[int]:
    """Indexes of cut segments with concrete of the same monolith on both sides.

    A face between two pours placed together (a valley between falls, a stem cast with its
    footing) is not drawn on a section, so it must not be asked for.
    """
    from shapely.geometry import LineString, Point, Polygon
    from shapely.ops import polygonize, unary_union

    if not cut.owners or len(cut.owners) != len(cut.segments):
        return set()
    mono = _monoliths(lift)
    per_owner: dict[str, list] = {}
    for (s0, z0, s1, z1, _lab), own in zip(cut.segments, cut.owners):
        per_owner.setdefault(own, []).append(LineString([(s0, z0 * 1000.0), (s1, z1 * 1000.0)]))
    by_group: dict[int, list] = {}
    for own, lines in per_owner.items():
        # even-odd: polygonize also returns the face inside a window's ring, which is not concrete
        solid = Polygon()
        for face in polygonize(unary_union(lines)):
            solid = solid.symmetric_difference(Polygon(face.exterior))
        by_group.setdefault(mono.get(own, -1), []).append(solid)
    solids = {gid: unary_union(parts) for gid, parts in by_group.items()}
    out = set()
    for i, ((s0, z0, s1, z1, _lab), own) in enumerate(zip(cut.segments, cut.owners)):
        solid = solids.get(mono.get(own, -1))
        if solid is None or len({o for o, g in mono.items() if g == mono.get(own)}) < 2:
            continue
        a, b = (s0, z0 * 1000.0), (s1, z1 * 1000.0)
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        if L < 1e-6:
            continue
        mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        nx, ny = -(b[1] - a[1]) / L * 2.0, (b[0] - a[0]) / L * 2.0  # 2 mm either side
        if solid.contains(Point(mx + nx, my + ny)) and solid.contains(Point(mx - nx, my - ny)):
            out.add(i)
    return out


def check_sections(lift: Lift) -> list[Result]:
    out: list[Result] = []
    for sp in lift.sheet.pages or []:
        sc = getattr(sp, "section_cut", None)
        if not sc or len(sc.get("register") or []) < 2 or sc.get("check") is False:
            continue
        f = sp.file or lift.sheet.file
        if f is None:
            continue
        out += check_one(lift, sc, f, sp.page, sp.id or f"P{sp.page}")
    return out


def _point_seg_dist(pts: np.ndarray, segs: np.ndarray) -> np.ndarray:
    """(k, n) distances from k points to n segments."""
    a = segs[None, :, :2]
    ab = segs[None, :, 2:] - a
    p = pts[:, None, :]
    L2 = (ab ** 2).sum(-1)
    t = np.where(L2 > 0, ((p - a) * ab).sum(-1) / np.where(L2 > 0, L2, 1.0), 0.0).clip(0.0, 1.0)
    proj = a + ab * t[..., None]
    return np.hypot(*(p - proj).transpose(2, 0, 1))


def _samples(s0, z0, s1, z1, step):
    L = math.hypot(s1 - s0, z1 - z0)
    n = max(2, int(math.ceil(L / step)) + 1)
    t = np.linspace(0.0, 1.0, n)
    return np.column_stack([s0 + t * (s1 - s0), z0 + t * (z1 - z0)]), L / (n - 1)


def _longest_run(mask: np.ndarray) -> int:
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def _style_ok(widths, cols, sc) -> np.ndarray:
    keep = np.ones(len(widths), dtype=bool)
    w = sc.get("width")
    if w is not None:
        lo, hi = (float(w[0]), float(w[1])) if isinstance(w, (list, tuple)) else (float(w) - 0.05, float(w) + 0.05)
        keep &= (widths >= lo - 1e-6) & (widths <= hi + 1e-6)
    c = sc.get("color")
    if c is not None:
        want = np.array([float(v) for v in c])
        keep &= np.array([col is not None and np.abs(np.array(col[:3]) - want).max() < 0.06 for col in cols], dtype=bool)
    return keep


def check_one(lift: Lift, sc: dict, pdf, page: int, tag: str) -> list[Result]:
    out: list[Result] = []
    cut = model_cut(lift, sc)
    smap = SectionMap(sc["register"])
    if not cut.segments:
        return [Result("section", "WARN", f"{tag} section cut misses every pour", note="check p0/p1 of section_cut")]

    paper_tol_mm = 0.5 * PAPER_MM_PT / min(abs(smap.scale_h), abs(smap.scale_v))
    tol = float(sc.get("tol_mm", paper_tol_mm))
    max_gap = float(sc.get("max_gap", 3.0)) * PAPER_MM_PT / min(abs(smap.scale_h), abs(smap.scale_v))
    query = str(sc.get("query", "") or "")
    bad = "QUERY" if query else "MISMATCH"
    skip = set(sc.get("skip", []) or [])

    pdf_pts = np.array([smap.to_pdf(s, z) for s0, z0, s1, z1, _ in cut.segments for s, z in ((s0, z0), (s1, z1))])
    x0, y0 = pdf_pts.min(0)
    x1, y1 = pdf_pts.max(0)
    if sc.get("box"):
        bx = tuple(float(v) for v in sc["box"])
    else:
        m = max(20.0, 0.15 * max(x1 - x0, y1 - y0))
        bx = (x0 - m, y0 - m, x1 + m, y1 + m)
    segs, widths, cols = sh.strokes(pdf, page, clip=bx)
    styled = "width" in sc or "color" in sc
    if styled and len(segs):
        keep = _style_ok(widths, cols, sc)
        segs = segs[keep]
    if not len(segs):
        return [Result("section", "ERROR", f"{tag} section: nothing drawn where the cut lands",
                       note="wrong page, register, or style filter (width/color)")]
    drawn = np.array([(*smap.to_model(a, b), *smap.to_model(c, d)) for a, b, c, d in segs])

    # ---- model -> drawn: every drafted edge sits on a drawn line
    per_label: dict[str, list[tuple[float, float, float]]] = {}
    interior = _interior_edges(cut, lift)
    for i, (s0, z0, s1, z1, label) in enumerate(cut.segments):
        if label in skip or i in interior or math.hypot(s1 - s0, (z1 - z0) * 1000.0) < 1e-6:
            continue
        pts, step = _samples(s0, z0 * 1000.0, s1, z1 * 1000.0, max(tol / 2.0, 1.0))
        d = _point_seg_dist(pts, drawn).min(1)
        off = d > tol
        gap = _longest_run(off) * step
        worst = float(d.max())
        per_label.setdefault(label, []).append((worst, gap, math.hypot(s1 - s0, (z1 - z0) * 1000.0)))
    for label, items in sorted(per_label.items()):
        worst = max(w for w, _, _ in items)
        gap = max(g for _, g, _ in items)
        ok = gap <= max_gap
        note = (f"on drawn linework within {tol:.0f} mm" if worst <= tol else
                f"on drawn linework apart from gaps up to {gap:.0f} mm (dashed or broken line)") if ok else (
            f"{gap:.0f} mm of this edge has no drawn line within {tol:.0f} mm (worst {worst:.0f} mm off): "
            "the section on the sheet is a different shape, or the draft is wrong" + (f". {query}" if query else ""))
        shown = round(worst, 1) if (worst <= tol or not ok) else None  # a dashed line's gaps aren't an offset
        out.append(Result("section", "OK" if ok else bad, f"{tag} section edge {label}", 0.0, shown, "mm", [], note))

    # ---- sleeves crossing the cut against drawn circles
    if cut.circles:
        circ = sh.circles(pdf, page)
        for s, z, radius, name in cut.circles:
            if not len(circ):
                out.append(Result("section", bad, f"{tag} section sleeve {name}", 0.0, None, "mm", [],
                                  "no circle drawn on this page"))
                continue
            cm = np.array([smap.to_model(cx, cy) for cx, cy, _r in circ])
            dd = np.hypot(cm[:, 0] - s, cm[:, 1] - z * 1000.0)
            k = int(dd.argmin())
            r_drawn = circ[k, 2] / abs(smap.scale_h)
            ok = dd[k] <= tol and abs(r_drawn - radius) <= tol
            out.append(Result("section", "OK" if ok else bad, f"{tag} section sleeve {name}", 0.0, float(dd[k]), "mm",
                              [], f"nearest drawn circle {dd[k]:.0f} mm away, radius {r_drawn:.0f} vs {radius:.0f} mm"))

    # ---- drawn -> model: only with a style filter (hatching and dimension lines would swamp it)
    if styled:
        model = np.array([(s0, z0 * 1000.0, s1, z1 * 1000.0) for s0, z0, s1, z1, _ in cut.segments])
        lo = model[:, [0, 2]].min() - tol, model[:, [1, 3]].min() - tol
        hi = model[:, [0, 2]].max() + tol, model[:, [1, 3]].max() + tol
        missing = []
        for s0, z0, s1, z1 in drawn:
            if min(s0, s1) > hi[0] or max(s0, s1) < lo[0] or min(z0, z1) > hi[1] or max(z0, z1) < lo[1]:
                continue
            if math.hypot(s1 - s0, z1 - z0) < 2 * tol:
                continue
            pts, step = _samples(s0, z0, s1, z1, max(tol / 2.0, 1.0))
            d = _point_seg_dist(pts, model).min(1)
            run = _longest_run(d > tol) * step
            if run > max(2 * tol, max_gap):
                i = int(d.argmax())
                missing.append((run, pts[i, 0], pts[i, 1] / 1000.0))
        missing.sort(reverse=True)
        for run, s, z in missing[:5]:
            out.append(Result("section", "WARN", f"{tag} drawn line not in the draft near station {s:.0f} mm, EL {z:.3f}",
                              None, run, "mm", [], "the sheet shows an edge the drafted cut doesn't have "
                              "(a step, key or haunch left out?), or a line in the section style that isn't concrete"))
        if len(missing) > 5:
            out.append(Result("section", "WARN", f"{tag} {len(missing) - 5} more drawn lines not in the draft"))
    return out
