"""Every check, as one flat list of results.

Statuses (the highlighter colours):
    OK         drawing and drafted geometry agree                    green
    MISMATCH   they don't; fix the spec, or it's a drawing error     red
    QUERY      a known drawing discrepancy, raised with the engineer purple (spec says query = "...")
    ERROR      a rule broke: overlap, undeclared gap, bad joint ...  red
    WARN       worth a look, not a fail                              orange
    UNCHECKED  a number on the sheet nothing has checked             amber
    IGNORED    a number on the sheet that isn't a dimension          grey (spec says why)
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

from shapely.geometry import Point, Polygon

from .cad import Pt, angle_deg
from .cad3d import HorizontalEmbed
from .spec import Lift, Ref, pour_at, surface_z
from .expr import SpecError

FAILING = {"MISMATCH", "ERROR", "UNCHECKED"}


@dataclass
class Result:
    kind: str  # dim | elev | grade | tie | joint | overlap | gap | embed | plane | sheet
    status: str
    what: str
    expected: float | None = None
    measured: float | None = None
    unit: str = ""
    sheet: list[str] = field(default_factory=list)
    note: str = ""

    @property
    def delta(self) -> float | None:
        if self.expected is None or self.measured is None:
            return None
        return self.measured - self.expected


def _coord(r: Ref, axis: str) -> float:
    if r.surface == "level":
        raise ValueError(f"{r.label} is an elevation; use axis = 'z'")
    v = r.x if axis == "x" else r.y
    if v is None:
        raise ValueError(f"{r.label} has no {axis} coordinate (it's a grid line in the other direction)")
    return v


def _status(ok: bool, query: str) -> str:
    if query:
        return "QUERY"
    return "OK" if ok else "MISMATCH"


def apply_ignore_boxes(lift: Lift, numbers) -> None:
    """Mark sheet ids whose bbox centre sits in an [[ignore]] box. An id already ignored keeps its reason."""
    boxes = getattr(lift, "ignore_boxes", None) or []
    if not boxes or not numbers:
        return
    for n in numbers:
        cx = (n.bbox[0] + n.bbox[2]) / 2.0
        cy = (n.bbox[1] + n.bbox[3]) / 2.0
        for b in boxes:
            if b.page is not None and int(b.page) != int(getattr(n, "page", b.page)):
                continue
            x0, y0, x1, y1 = b.box
            if min(x0, x1) <= cx <= max(x0, x1) and min(y0, y1) <= cy <= max(y0, y1):
                lift.ignore.setdefault(n.id, b.reason or "inside ignore box")
                break


def run(lift: Lift, sheet_values: dict[str, float] | None = None, numbers=None) -> list[Result]:
    """All checks. sheet_values = {D-id: number printed on the sheet}, from sheet.numbers().

    `numbers` is the SheetNumber list. When the spec has [[ignore]] boxes, any number whose
    centre falls inside is treated as ignored.
    """
    if numbers:
        apply_ignore_boxes(lift, numbers)
    out: list[Result] = []
    sheet_ids = list(sheet_values) if sheet_values is not None else None

    # ---- dimensions (the highlighter)
    for d in lift.dims:
        scale = 1000.0 if d.unit == "m" else 1.0
        try:
            if d.axis == "z":
                m = abs(surface_z(lift, d.b) - surface_z(lift, d.a)) * 1000.0
            elif d.axis == "aligned":
                m = math.hypot(_coord(d.b, "x") - _coord(d.a, "x"), _coord(d.b, "y") - _coord(d.a, "y"))
            else:
                m = abs(_coord(d.b, d.axis) - _coord(d.a, d.axis))
        except (ValueError, SpecError) as e:
            out.append(Result("dim", "ERROR", f"{d.a.label} to {d.b.label}", d.value / scale, None, d.unit, d.sheet, str(e)))
            continue
        out.append(Result("dim", _status(abs(m - d.value) <= d.tol, d.query), f"{d.a.label} to {d.b.label} ({d.axis})",
                          d.value / scale, m / scale, d.unit, d.sheet, d.query or d.note))

    # ---- elevations
    for i, e in enumerate(lift.elevs):
        if e.of in lift.levels:
            z = lift.levels[e.of]
            out.append(Result("elev", _status(abs(z - e.value) <= e.tol, e.query), f"level {e.of}",
                              e.value, z, "m", e.sheet, e.query))
            continue
        label = e.at.label if e.at is not None else e.of
        if e.of == "seat":  # a trench's grate seat at a plan point: pour = the recess name
            rc = lift.recess(e.pour) if e.pour else None
            if rc is None or not rc.rebate_edges or e.at is None or e.at.x is None:
                out.append(Result("elev", "ERROR", label, e.value, None, "m", e.sheet,
                                  "of = \"seat\" needs pour = <recess with a rebate> and a plan point"))
                continue
            from .spec import slab_top
            top = slab_top(lift, rc, e.at.x, e.at.y)
            z = None if top is None else top - rc.rebate_depth / 1000.0
            out.append(Result("elev", _status(z is not None and abs(z - e.value) <= e.tol, e.query),
                              f"grate seat of {rc.name} at {label}", e.value, z, "m", e.sheet, e.query))
            continue
        if e.of == "floor":  # a recess floor at any plan point: pour = the recess name
            rc = lift.recess(e.pour) if e.pour else None
            if rc is None or e.at is None or e.at.x is None:
                out.append(Result("elev", "ERROR", label, e.value, None, "m", e.sheet,
                                  "of = \"floor\" needs pour = <recess name> and a plan point"))
                continue
            z = rc.floor.z(e.at.x, e.at.y)
            out.append(Result("elev", _status(abs(z - e.value) <= e.tol, e.query), f"floor of {rc.name} at {label}",
                              e.value, z, "m", e.sheet, e.query))
            continue
        if e.of in ("invert", "invert_end"):
            em = lift.embed(e.embed) if e.embed else None
            if em is None or em.x2 is None or em.cl_z is None:
                out.append(Result("elev", "ERROR", label, e.value, None, "m", e.sheet,
                                  "invert needs a horizontal sleeve (at_end and invert or cl_z)"))
                continue
            cl = em.cl_z if e.of == "invert" else em.z_end
            z = cl - em.dia / 2000.0
            where = "at the far end" if e.of == "invert_end" else ""
            out.append(Result("elev", _status(abs(z - e.value) <= e.tol, e.query),
                              f"{'top' if em.kind == 'rail' else 'invert'} of {label} {where}".strip(), e.value, z,
                              "m", e.sheet, e.query))
            continue
        if e.of == "top":
            if e.at is None or e.at.x is None:
                out.append(Result("elev", "ERROR", label, e.value, None, "m", e.sheet, "elevation needs a point"))
                continue
            em = lift.embed(e.embed) if e.embed else None
            z = _embed_z(lift, em) if em else None
            if z is None:
                out.append(Result("elev", "ERROR", label, e.value, None, "m", e.sheet, "no top elevation for this"))
                continue
            what = f"top of {label}"
        elif e.of in ("toc", "bot"):
            z, err = _surface_at(lift, e)
            if err:
                out.append(Result("elev", "ERROR", label, e.value, None, "m", e.sheet, err))
                continue
            what = (label if e.at is not None and e.at.surface in ("opening", "recess") else
                    f"U/S at {label}" if e.of == "bot" else f"TOC at {label}")
        else:
            out.append(Result("elev", "ERROR", label, e.value, None, "m", e.sheet, f"unknown elevation {e.of!r}"))
            continue
        note = e.query
        fit = next((f for n, f in lift.plane_fits.items() if f.get("blunder") == i), None)
        if fit is not None and not e.query:
            note = "disagrees with the plane through the other elevations on this pour (likely typo on the sheet)"
        out.append(Result("elev", _status(abs(z - e.value) <= e.tol, e.query), what, e.value, z, "m", e.sheet, note))

    for key, f in lift.plane_fits.items():
        pname = f.get("pour", key)
        surface = f.get("surface", "toc")
        p = lift.pour(pname)
        plane = p.toc if surface == "toc" else p.bot
        word = "TOC" if surface == "toc" else "U/S"
        on = [e for e in lift.elevs if e.of == surface and not e.query and e.at is not None
              and e.at.x is not None and e.at.y is not None and (e.pour == pname or e.pour is None)
              and pour_at(lift, e.at.x, e.at.y) is p]
        worst = max((abs(plane.z(e.at.x, e.at.y) - e.value) for e in on), default=0.0) if plane else 0.0
        tol = max((e.tol for e in on), default=0.001)
        if f["n"] >= 4 and worst > tol and f["blunder"] is None:
            sus = [lift.elevs[i] for i in f.get("suspects", [])]
            why = ("one of these is wrong, and nothing on the sheet says which (cite a grade or another elevation): "
                   + ", ".join(f"{','.join(e.sheet)} {e.at.label} {e.value:.3f}" for e in sus)) if sus else                   "elevations don't fit one sloped plane and no single one explains it: warped top, or several wrong"
            out.append(Result("plane", "ERROR", f"{word} of {pname} is not a plane", None, worst, "m",
                              [s for e in sus for s in e.sheet], why))
        elif f["n"] == 3:
            out.append(Result("plane", "WARN", f"{word} of {pname} from exactly 3 elevations", None, None, "", [],
                              "a plane always fits 3 points, so a typo can't be caught; cite a 4th if the sheet has one"))

    # ---- grades
    for g in lift.grades:
        rc = lift.recess(g.pour)
        if rc is not None:  # a trench floor's fall
            m = rc.floor.grade_pct(g.axis) if rc.floor else None
        else:
            p = lift.pour(g.pour)
            m = p.toc.grade_pct(g.axis) if p.toc else None
        out.append(Result("grade", _status(m is not None and abs(m - g.value) <= g.tol, g.query),
                          f"grade of {g.pour} along +{g.axis}", g.value, m, "%", g.sheet,
                          g.query or g.note or ("" if g.sheet else "assumption, not on the sheet")))

    # ---- numbers used directly as inputs
    for g in lift.givens:
        gscale = 1000.0 if g.unit == "m" else 1.0
        members = [e for e in lift.embeds if e.name == g.embed or e.group == g.embed]
        rc = lift.recess(g.embed)
        if not members and rc is not None and g.attr in ("rebate_width", "rebate_depth"):
            m = rc.rebate_width if g.attr == "rebate_width" else rc.rebate_depth
            m = m if rc.rebate_edges else None
            out.append(Result("given", _status(m is not None and abs(m - g.value) <= 0.5, g.query),
                              f"{g.attr.replace('_', ' ')} of {g.embed}", g.value / gscale,
                              None if m is None else m / gscale, g.unit, g.sheet, g.query))
            continue
        if not members:
            out.append(Result("given", "ERROR", f"no embed {g.embed}", g.value / gscale, None, g.unit, g.sheet))
            continue
        vals = []
        for e in members:
            if g.attr == "dia":
                vals.append(e.dia)
            elif g.attr == "grade":  # percent along at -> at_end, + rising
                vals.append(None if e.x2 is None else (e.z_end - e.cl_z) * 1000.0 / e.length * 100.0)
            elif g.attr == "proj":
                z, p = _embed_z(lift, e), (lift.pour(e.pour) if e.pour else pour_at(lift, e.x, e.y))
                vals.append(None if z is None or p is None or p.toc is None else (z - p.toc.z(e.x, e.y)) * 1000)
        m = vals[0] if vals and all(v is not None and abs(v - vals[0]) < 1e-6 for v in vals) else None
        gtol = 0.005 if g.attr == "grade" else 0.5
        out.append(Result("given", _status(m is not None and abs(m - g.value) <= gtol, g.query),
                          f"{g.attr} of {g.embed}", g.value / gscale, None if m is None else m / gscale, g.unit,
                          g.sheet, g.query))

    # ---- two workpoints: the distance on the sheet against the distance on the ground
    if lift.workpoint_closure_mm is not None:
        d = lift.workpoint_closure_mm
        out.append(Result("tie", "OK" if abs(d) <= lift.tie_tol_mm else "MISMATCH", "workpoint distance",
                          0.0, d, "mm", [], f"closure {d:.2f} mm, tolerance {lift.tie_tol_mm:g} mm"))

    # ---- angles, radii, batters cited off the sheet
    for ang in lift.angles:
        try:
            m = angle_deg(Pt(ang.a.x, ang.a.y), Pt(ang.vertex.x, ang.vertex.y), Pt(ang.b.x, ang.b.y))
        except (TypeError, ValueError) as e:
            out.append(Result("angle", "ERROR", f"angle at {ang.vertex.label}", ang.value, None, "deg", ang.sheet, str(e)))
            continue
        # Two rays make both m and 360 - m; a printed value over 180 is the reflex side.
        if ang.value > 180.0:
            m = 360.0 - m
        out.append(Result("angle", _status(abs(m - ang.value) <= ang.tol, ang.query),
                          f"angle at {ang.vertex.label}", ang.value, m, "deg", ang.sheet, ang.query))
    for rd in lift.radii:
        m, why = _radius_mm(lift, rd)
        scale = 1000.0 if rd.unit == "m" else 1.0
        if m is None:
            out.append(Result("radius", "ERROR", f"radius of {rd.pour or rd.arc} {rd.corner or ''}".strip(),
                              rd.value / scale, None, rd.unit, rd.sheet, why))
        else:
            out.append(Result("radius", _status(abs(m - rd.value) <= rd.tol, rd.query),
                              f"radius of {rd.pour or rd.arc or ''} {rd.corner or ''}".strip(),
                              rd.value / scale, m / scale, rd.unit, rd.sheet, rd.query))
    for bt in lift.batters:
        p = lift.pour(bt.pour)
        m = p.batter_hv
        out.append(Result("batter", _status(m is not None and abs(m - bt.value) <= bt.tol, bt.query),
                          f"batter of {bt.pour}", bt.value, m, "H/V", bt.sheet, bt.query))

    # ---- ties to site coordinates
    for t in lift.ties:
        N, E = lift.site.to_site(t.at.x, t.at.y)
        d = math.hypot(N - t.N, E - t.E) * 1000
        out.append(Result("tie", _status(d <= t.tol, t.query), f"{t.at.label} N {t.N:.3f} E {t.E:.3f}", 0.0, d, "mm",
                          t.sheet, t.query or f"computed N {N:.3f} E {E:.3f}"))

    # ---- Lego: no shared volume; a small gap in a shared Z range must be a declared joint.
    # Toc-only pours stay on the old 2D test. A bottom makes the test 3D: intervals that only
    # touch (or miss) are stacked, not a clash. 0 mm contact is allowed inside a group or [[contact]].
    declared = {frozenset((j.a, j.b)): j for j in lift.joints}
    for p in lift.pours:
        if not p.polygon.is_valid:
            out.append(Result("overlap", "ERROR", f"{p.name} outline crosses itself", note="check vertex order"))
    for p, q in itertools.combinations(lift.pours, 2):
        A, B = p.polygon, q.polygon
        inter = A.intersection(B).area
        j = declared.get(frozenset((p.name, q.name)))
        ip, iq = _z_interval(p), _z_interval(q)
        both_3d = ip is not None and iq is not None
        if inter > 1.0:
            if both_3d and not _z_overlap(ip, iq):
                continue  # stacked: footprints overlap, elevations only touch or are separated
            out.append(Result("overlap", "ERROR", f"{p.name} overlaps {q.name}", 0.0, inter / 1e6, "m²",
                              j.sheet if j else [], "Lego rule: concrete can't occupy the same space twice"))
            continue
        if both_3d and not _z_overlap(ip, iq):
            continue  # no shared Z range, so a horizontal gap is not a missed joint
        gap = A.distance(B)
        if j:
            jscale = 1000.0 if j.unit == "m" else 1.0
            facing = _facing_gaps(A, B, j.width + lift.near_gap)
            bad = [g for g in facing if abs(g - j.width) > 0.5]
            ok = abs(gap - j.width) <= 0.5 and not bad
            note = "" if ok else (f"gap varies {min(facing):.1f} to {max(facing):.1f} mm along the joint" if bad
                                  else "")
            out.append(Result("joint", "OK" if ok else "ERROR", f"joint {p.name} | {q.name}",
                              j.width / jscale, gap / jscale, j.unit, j.sheet, note))
        elif gap <= 0.5 and _may_touch(lift, p, q):
            out.append(Result("contact", "OK", f"monolithic {p.name} | {q.name}", 0.0, gap, "mm", [],
                              "0 mm contact is allowed for this group"))
        elif gap < lift.near_gap:
            out.append(Result("gap", "ERROR", f"{p.name} and {q.name} are {gap:.1f} mm apart", None, gap, "mm", [],
                              "no [[joint]] declared here: a missed expansion joint, or a drafting error"))

    # ---- apron: the offset ring is a uniform buffer, and the thickness gate matches the sheet
    for a in lift.aprons:
        dists = []
        for coords, _z, src in a.parts:
            for (x1, y1), (x2, y2) in zip(coords, coords[1:]):
                dists.append(src.distance(Point((x1 + x2) / 2, (y1 + y2) / 2)))
        if not dists:
            out.append(Result("apron", "ERROR", f"apron {a.name} has no outline", sheet=a.sheet_offset))
            continue
        worst = max(dists, key=lambda d: abs(d - a.offset_mm))
        ok = abs(worst - a.offset_mm) <= 0.5
        out.append(Result("apron", "OK" if ok else "ERROR", f"apron {a.name} offset", a.offset_mm, worst, "mm",
                          a.sheet_offset, "" if ok else "offset ring is not a uniform buffer of the selected pours"))
        if a.min_thickness_mm is not None:
            out.append(Result("apron", "OK", f"apron {a.name} min thickness", a.min_thickness_mm,
                              a.min_thickness_mm, "mm", a.sheet_min))
    for j in lift.joints:
        names = {p.name for p in lift.pours}
        for n in (j.a, j.b):
            if n not in names:
                out.append(Result("joint", "ERROR", f"joint names unknown pour {n}", sheet=j.sheet))

    # ---- embeds: inside concrete, clear of edges and each other
    for e in lift.embeds:
        if e.x2 is not None:
            _check_horizontal(lift, e, out)
            continue
        if e.kind == "plate":
            _check_plate(lift, e, out)
            continue
        p = lift.pour(e.pour) if e.pour else pour_at(lift, e.x, e.y)
        pt = Point(e.x, e.y)
        if p is None or not p.polygon.buffer(0.5).contains(pt):
            out.append(Result("embed", "ERROR", f"{e.name} is not inside {'pour ' + e.pour if e.pour else 'any pour'}",
                              note="in a joint or outside the concrete"))
            continue
        clear = p.polygon.boundary.distance(pt) - e.dia / 2
        if e.min_edge and clear < e.min_edge - 0.5:
            out.append(Result("embed", "ERROR", f"{e.name} edge distance", e.min_edge, clear, "mm", [],
                              "closer to the edge than allowed"))
    plates = [e for e in lift.embeds if e.kind == "plate"]
    for e, f in itertools.combinations(plates, 2):
        if Polygon(e.plate_corners()).intersection(Polygon(f.plate_corners())).area > 1.0:
            out.append(Result("embed", "ERROR", f"plate {e.name} overlaps plate {f.name}"))
    for e, f in itertools.combinations(lift.embeds, 2):
        if e.x2 is not None or f.x2 is not None or "plate" in (e.kind, f.kind):
            continue
        d = math.hypot(e.x - f.x, e.y - f.y)
        if d < (e.dia + f.dia) / 2:
            out.append(Result("embed", "ERROR", f"{e.name} clashes with {f.name}", None, d, "mm"))
    horiz = [e for e in lift.embeds if e.x2 is not None and e.kind != "rail"]
    for e, f in itertools.combinations(horiz, 2):
        gap = _as_sleeve(e).clearance_to_embed(_as_sleeve(f))
        if gap < -0.5:
            out.append(Result("embed", "ERROR", f"{e.name} clashes with {f.name}", 0.0, gap, "mm"))
    _check_vertical_vs_horizontal(lift, horiz, out)
    _check_openings(lift, out)
    _check_recesses(lift, out)
    _check_continuous(lift, out)

    # ---- citations: the number the spec typed is the number printed at that id
    if sheet_values is not None:
        cites = [(r, r.expected) for r in out if r.kind in
                 ("dim", "elev", "grade", "joint", "given", "apron", "angle", "radius", "batter")]
        cites += [(Result("tie", "", t.at.label, sheet=t.sheet), (t.N, t.E)) for t in lift.ties]
        for r, want in cites:
            wants = want if isinstance(want, tuple) else (want,)
            for sid in r.sheet:
                if sid not in sheet_values or want is None:
                    continue
                v = sheet_values[sid]
                if not any(abs(abs(v) - abs(w)) <= 1e-6 * max(1, abs(w)) for w in wants):
                    out.append(Result("cite", "ERROR", f"{sid} cited for {r.what}", wants[0], v, "", [sid],
                                      f"the sheet prints {v:g} at {sid}, the spec says {'/'.join(f'{w:g}' for w in wants)}"
                                      ": wrong id, or misread"))

    # ---- coverage: every number on the sheet is checked, a query, or ignored with a reason
    if sheet_ids is not None:
        cited: dict[str, str] = {}
        for r in out:
            for s in r.sheet:
                cited[s] = _worse(cited.get(s), r.status)
        for s in sheet_ids:
            if s in cited:
                continue
            if s in lift.ignore:
                out.append(Result("sheet", "IGNORED", s, sheet=[s], note=lift.ignore[s]))
            else:
                out.append(Result("sheet", "UNCHECKED", s, sheet=[s], note="nothing in the spec checks this number"))
        known = set(sheet_ids)
        for s in sorted(set(cited) | set(lift.ignore)):
            if s not in known:
                out.append(Result("sheet", "ERROR", f"{s} is cited but isn't on the sheet", sheet=[]))
    return out


_RANK = {"OK": 0, "IGNORED": 0, "WARN": 1, "QUERY": 2, "UNCHECKED": 3, "MISMATCH": 4, "ERROR": 4}


def _worse(a: str | None, b: str) -> str:
    if a is None:
        return b
    return a if _RANK.get(a, 0) >= _RANK.get(b, 0) else b


def sheet_status(results: list[Result]) -> dict[str, str]:
    st: dict[str, str] = {}
    for r in results:
        for s in r.sheet:
            st[s] = _worse(st.get(s), r.status)
    return st


def _facing_gaps(A, B, reach: float) -> list[float]:
    """Distances along edges of A to B (and B to A) within reach: catches tapered joints without corner sqrt(2) false alarms."""
    out = []
    for P, Q in ((A, B), (B, A)):
        for ring in (P.exterior, *P.interiors):
            coords = list(ring.coords)
            for (x1, y1), (x2, y2) in zip(coords, coords[1:]):
                for t in (0.25, 0.5, 0.75):
                    d = Q.distance(Point(x1 + t * (x2 - x1), y1 + t * (y2 - y1)))
                    if d <= reach:
                        out.append(d)
    return out


def _surface_at(lift: Lift, e) -> tuple[float | None, str]:
    """(z, error). `of` is toc or bot. A plan point uses that pour's plane; F1.bot uses the ref."""
    if e.at is not None and e.at.surface and (e.at.x is None or e.at.y is None or e.at.surface == "recess"):
        try:
            return surface_z(lift, e.at), ""
        except SpecError as err:
            return None, str(err)
    if e.at is None or e.at.x is None or e.at.y is None:
        return None, "elevation needs a point"
    p = lift.pour(e.pour) if e.pour else pour_at(lift, e.at.x, e.at.y)
    plane = None if p is None else (p.bot if e.of == "bot" else p.toc)
    if p is None or plane is None:
        return None, "not on a pour with a bottom" if e.of == "bot" else "not on a pour with a TOC"
    return plane.z(e.at.x, e.at.y), ""


# Touching at a shared elevation is not an overlap. 0.5 mm, same band as a joint.
_Z_EPS = 0.0005


def _z_interval(p) -> tuple[float, float] | None:
    if p.bot is None or p.toc is None:
        return None
    los, his = [], []
    verts = list(p.vertices)
    for h in p.holes:
        verts.extend(h)
    for _, x, y in verts:
        los.append(p.bot.z(x, y))
        his.append(p.toc.z(x, y))
    return min(los), max(his)


def _z_overlap(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return min(a[1], b[1]) - max(a[0], b[0]) > _Z_EPS


def _may_touch(lift: Lift, p, q) -> bool:
    if p.group and p.group == q.group:
        return True
    return any(p.name in c and q.name in c for c in lift.contacts)


def _embed_z(lift: Lift, e) -> float | None:
    if e.top is not None:
        return e.top
    p = lift.pour(e.pour) if e.pour else pour_at(lift, e.x, e.y)
    if p is None or p.toc is None:
        return None
    z = p.toc.z(e.x, e.y)
    return z + e.proj / 1000.0 if e.proj is not None else z


embed_z = _embed_z


def _as_sleeve(e) -> HorizontalEmbed:
    return HorizontalEmbed(e.name, Pt(e.x, e.y), Pt(e.x2, e.y2), e.cl_z if e.cl_z is not None else 0.0, e.dia,
                           "LD-EMBED-SLEEVE", e.cl_z2)


def _check_plate(lift: Lift, e, out: list[Result]) -> None:
    """A plate lies inside the concrete in plan, min_edge clear of the edge."""
    poly = Polygon(e.plate_corners())
    p = lift.pour(e.pour) if e.pour else pour_at(lift, e.x, e.y)
    if p is None or not p.polygon.buffer(0.5).covers(poly):
        out.append(Result("embed", "ERROR", f"plate {e.name} is not inside {'pour ' + e.pour if e.pour else 'any pour'}",
                          note="the plate hangs over the edge, sits in a joint, or is off the concrete"))
        return
    clear = p.polygon.boundary.distance(poly) if p.polygon.contains(poly) else 0.0
    if e.min_edge and clear < e.min_edge - 0.5:
        out.append(Result("embed", "ERROR", f"plate {e.name} edge distance", e.min_edge, clear, "mm", [],
                          "plate closer to the edge than allowed"))


def _check_horizontal(lift: Lift, e, out: list[Result]) -> None:
    from shapely.geometry import LineString
    p = lift.pour(e.pour) if e.pour else pour_at(lift, e.x, e.y)
    centre = LineString([(e.x, e.y), (e.x2, e.y2)])
    what = "rail" if e.kind == "rail" else "horizontal sleeve"
    if p is None or not p.polygon.buffer(0.5).covers(centre):
        out.append(Result("embed", "ERROR", f"{e.name} is not inside {'pour ' + e.pour if e.pour else 'any pour'}",
                          note=f"{what} leaves the concrete"))
        return
    clear = p.polygon.boundary.distance(centre) - e.dia / 2
    if e.min_edge and clear < e.min_edge - 0.5:
        out.append(Result("embed", "ERROR", f"{e.name} edge distance", e.min_edge, clear, "mm", [],
                          "closer to the edge than allowed"))
    if e.kind == "rail":
        if p.toc is not None:
            below = [(p.toc.z(x, y) - z) * 1000.0 for x, y, z in ((e.x, e.y, e.cl_z), (e.x2, e.y2, e.z_end))]
            if max(below) > 0.5:
                out.append(Result("embed", "ERROR", f"rail {e.name} is below the concrete", 0.0, -max(below), "mm",
                                  [], "top of rail under TOC: wrong rail elevation, or the pour top is wrong"))
        return
    if p.toc is not None and p.bot is not None and e.cl_z is not None:
        # cover at both ends; planes and a straight pipe are both linear, so the ends are the worst case
        tops, bots = [], []
        for x, y, z in ((e.x, e.y, e.cl_z), (e.x2, e.y2, e.z_end)):
            tops.append((p.toc.z(x, y) - z) * 1000.0 - e.dia / 2)
            bots.append((z - p.bot.z(x, y)) * 1000.0 - e.dia / 2)
        top, bot = min(tops), min(bots)
        if top < -0.5 or bot < -0.5:
            out.append(Result("embed", "ERROR", f"{e.name} vertical cover", 0.0, min(top, bot), "mm", [],
                              "sleeve cuts the top or the bottom of the pour"))


def _check_vertical_vs_horizontal(lift: Lift, horiz: list, out: list[Result]) -> None:
    """A vertical embed whose plan circle touches a horizontal sleeve's bore.

    A vertical sleeve runs the full depth of the pour, so that is a clash. An anchor's
    embedment depth is not in the spec, so it is a warning to confirm it stops above.
    """
    from shapely.geometry import LineString
    for s in horiz:
        bore = LineString([(s.x, s.y), (s.x2, s.y2)])
        top_of_bore = max(s.cl_z, s.z_end) + s.dia / 2000.0 if s.cl_z is not None else None
        for v in lift.embeds:
            if v.x2 is not None or not v.dia or v.kind == "plate":
                continue
            gap = bore.distance(Point(v.x, v.y)) - (s.dia + v.dia) / 2
            if gap >= -0.5:
                continue
            if v.kind == "anchor":
                where = f" (top of bore EL {top_of_bore:.3f})" if top_of_bore is not None else ""
                out.append(Result("embed", "WARN", f"{v.name} is over sleeve {s.name} in plan", 0.0, gap, "mm", [],
                                  f"anchor depth is not in the spec; confirm it stops above the sleeve{where}"))
            else:
                out.append(Result("embed", "ERROR", f"{v.name} clashes with {s.name}", 0.0, gap, "mm", [],
                                  "a vertical embed crosses the horizontal sleeve in plan"))


def _check_continuous(lift: Lift, out: list[Result]) -> None:
    """[[contact]] continuous = true: side-by-side pours whose tops must meet with no step (falls to a drain)."""
    for names in lift.continuous:
        for pn, qn in itertools.combinations(sorted(names), 2):
            p, q = lift.pour(pn), lift.pour(qn)
            if p.toc is None or q.toc is None:
                continue
            A, B = p.polygon, q.polygon
            if A.distance(B) > 0.5 or A.intersection(B).area > 1.0:
                continue  # not side by side
            shared = A.boundary.intersection(B.buffer(0.5))
            pts = []
            for g in getattr(shared, "geoms", [shared]):
                if g.is_empty or g.length < 1.0:
                    continue
                pts += [g.interpolate(t, normalized=True) for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
            if not pts:
                continue
            step = max(abs(p.toc.z(pt.x, pt.y) - q.toc.z(pt.x, pt.y)) for pt in pts) * 1000.0
            ok = step <= lift.tol_elev * 1000.0 + 1e-6
            out.append(Result("plane", "OK" if ok else "ERROR", f"tops of {pn} and {qn} meet", 0.0, step, "mm", [],
                              "" if ok else "the two tops step where they meet: a wrong elevation or grade on one fall"))


def _check_recesses(lift: Lift, out: list[Result]) -> None:
    """A trench or sump: inside its pour, floor below the top, enough concrete under it, no overlaps."""
    from shapely.ops import unary_union

    from .spec import recess_pieces
    for r in lift.recesses:
        bad = "QUERY" if r.query else "ERROR"
        poly = r.polygon
        tag = f"recess {r.name}"
        if not poly.is_valid:
            out.append(Result("recess", "ERROR", f"{tag} outline crosses itself"))
            continue
        hosts = unary_union([lift.pour(n).polygon for n in r.pours]).buffer(0.5)
        if not hosts.covers(r.footprint):
            what = "its rebate leaves" if hosts.covers(poly) else "leaves"
            out.append(Result("recess", bad, f"{tag} {what} pour {'/'.join(r.pours)} in plan", note=r.query))
            continue
        if r.rebate_edges:
            from .spec import bent_line, slab_top
            c = r.corners
            lows = []
            for a_, b_ in r.rebate_edges:
                for x, y in bent_line(lift, r, c[a_], c[b_]):
                    top = slab_top(lift, r, x, y)
                    if top is not None:
                        lows.append(((top - r.rebate_depth / 1000.0) - r.floor.z(x, y)) * 1000.0)
            if lows and min(lows) < 0.5:
                out.append(Result("recess", bad, f"{tag} channel floor is not below the grate seat", 0.0, min(lows),
                                  "mm", [], r.query or "the rebate is as deep as the channel somewhere"))
        # planes are linear, so each piece's corners are the extremes
        depths, covers = [], []
        for p, piece in recess_pieces(lift, r):
            for x, y in list(piece.exterior.coords)[:-1]:
                if p.toc is not None:
                    depths.append((p.toc.z(x, y) - r.floor.z(x, y)) * 1000.0)
                if p.bot is not None:
                    covers.append((r.floor.z(x, y) - p.bot.z(x, y)) * 1000.0)
        if depths and min(depths) < 0.5:
            out.append(Result("recess", bad, f"{tag} floor is not below the top", 0.0, min(depths), "mm", [],
                              r.query or "the floor is at or above TOC somewhere: wrong floor elevation or fall"))
        if covers and (min(covers) < r.min_cover - 0.5 or min(covers) < -0.5):
            out.append(Result("recess", bad, f"{tag} concrete under the floor", r.min_cover, min(covers), "mm", [],
                              r.query or "the floor gets too close to (or through) the underside"))
    for r, s in itertools.combinations(lift.recesses, 2):
        if r.polygon.intersection(s.polygon).area > 1.0:
            out.append(Result("recess", "ERROR", f"recess {r.name} overlaps recess {s.name}"))
    for r in lift.recesses:
        for e in lift.embeds:
            if e.x2 is not None or e.kind == "plate" or not r.polygon.contains(Point(e.x, e.y)):
                continue
            fl = r.floor.z(e.x, e.y)
            if e.top is None:
                out.append(Result("recess", "WARN", f"{e.name} is in recess {r.name}", note=(
                    "its height comes from the slab top (proj), but it stands on the recess floor "
                    f"(EL {fl:.3f}): give top = <m>")))
            elif e.top < fl - 0.0005:
                out.append(Result("recess", "ERROR", f"{e.name} top is below the floor of {r.name}", fl, e.top, "m",
                                  [], "the embed is buried under the recess floor"))


def _check_openings(lift: Lift, out: list[Result]) -> None:
    """Openings sit on their face, inside the concrete, with the cover asked for, and clear of embeds."""
    from shapely.geometry import LineString
    for o in lift.openings:
        bad = "QUERY" if o.query else "ERROR"
        host = lift.pour(o.pour)
        fp = o.footprint
        tag = f"opening {o.name}"
        if o.along < -0.5 or o.along + o.width > o.face_len + 0.5:
            out.append(Result("opening", bad, f"{tag} runs past the end of face {o.face[0]}-{o.face[1]}",
                              o.face_len, o.along + o.width, "mm", [], o.query or
                              f"jambs at {o.along:g} and {o.along + o.width:g} mm on a {o.face_len:.0f} mm face"))
            continue
        if not host.polygon.buffer(0.5).covers(fp):
            out.append(Result("opening", bad, f"{tag} leaves pour {host.name} in plan", note=o.query or
                              "the opening's footprint is not inside the wall: wrong face, or the wall changes shape"))
        if o.depth is not None and o.depth > min(o.thickness) + 0.5:
            out.append(Result("opening", bad, f"{tag} is deeper than the wall", min(o.thickness), o.depth, "mm", [],
                              o.query or "a pocket deeper than the concrete: make it a through opening"))
        if host.bot is not None and host.toc is not None:
            bots = [host.bot.z(x, y) for x, y in fp.exterior.coords]
            tops = [host.toc.z(x, y) for x, y in fp.exterior.coords]
            if not o.notch_bottom and o.sill < max(bots) - 0.0005:
                out.append(Result("opening", bad, f"{tag} sill is below the underside", max(bots), o.sill, "m", [],
                                  o.query or "sill under the bottom of the pour (write sill = \"bot\" for a notch)"))
            if not o.notch_top and o.head > min(tops) + 0.0005:
                out.append(Result("opening", bad, f"{tag} head is above the top", min(tops), o.head, "m", [],
                                  o.query or "head over the top of the pour (write head = \"toc\" for a notch)"))
            if o.min_edge:
                cover = {"end of face at " + o.face[0]: o.along,
                         "end of face at " + o.face[1]: o.face_len - o.along - o.width}
                if not o.notch_bottom:
                    cover["underside"] = (o.sill - max(bots)) * 1000.0
                if not o.notch_top:
                    cover["top"] = (min(tops) - o.head) * 1000.0
                if o.depth is not None:
                    cover["back face"] = min(o.thickness) - o.depth
                for what, have in cover.items():
                    if have < o.min_edge - 0.5:
                        out.append(Result("opening", bad, f"{tag} concrete to the {what}", o.min_edge, have, "mm",
                                          [], o.query or "less concrete around the opening than min_edge"))
    for o, q in itertools.combinations(lift.openings, 2):
        if o.pour != q.pour:
            continue
        if o.footprint.intersection(q.footprint).area > 1.0 and min(o.head, q.head) - max(o.sill, q.sill) > _Z_EPS:
            out.append(Result("opening", "ERROR", f"opening {o.name} overlaps opening {q.name}"))
    for o in lift.openings:
        fp = o.footprint
        for e in lift.embeds:
            if e.x2 is not None:
                if e.kind == "rail":
                    continue
                bore = LineString([(e.x, e.y), (e.x2, e.y2)]).buffer(e.dia / 2 or 0.5)
                if e.cl_z is None or bore.intersection(fp).area <= 1.0:
                    continue
                r = e.dia / 2000.0
                lo, hi = min(e.cl_z, e.z_end) - r, max(e.cl_z, e.z_end) + r
                if min(o.head, hi) - max(o.sill, lo) > _Z_EPS:
                    out.append(Result("opening", "ERROR", f"sleeve {e.name} runs through opening {o.name}", note=(
                        f"bore EL {lo:.3f} to {hi:.3f}, opening {o.sill:.3f} to {o.head:.3f}")))
                continue
            if e.kind == "plate":
                if Polygon(e.plate_corners()).intersection(fp).area > 1.0:
                    out.append(Result("opening", "WARN", f"plate {e.name} is over opening {o.name} in plan",
                                      note="confirm the plate is above the head"))
                continue
            if Point(e.x, e.y).buffer(max(e.dia / 2, 0.5)).intersection(fp).area <= 0.0:
                continue
            if e.kind == "sleeve":
                out.append(Result("opening", "ERROR", f"sleeve {e.name} drops through opening {o.name}",
                                  note="a vertical sleeve runs the full height of the pour"))
            else:
                out.append(Result("opening", "WARN", f"{e.kind} {e.name} is over opening {o.name} in plan", note=(
                    f"its depth is not in the spec; confirm it stops above the head (EL {o.head:.3f})")))


def _radius_mm(lift: Lift, rd) -> tuple[float | None, str]:
    """Measured radius and, when there is none, why.

    With `corner`, only that corner counts: a fillet there, or a bulge typed on the edge
    leaving it. Without `corner`, every arc on the pour must share one radius; otherwise
    the check cannot know which one the sheet means.
    """
    from ezdxf.math import bulge_radius

    if not rd.pour:
        return None, "radius checks need pour = (and corner = when the pour has more than one radius)"
    p = lift.pour(rd.pour)
    fillets = list(p.fillets or [])
    n = len(p.vertices)

    def bulge_r(i: int) -> float:
        a, b = p.vertices[i], p.vertices[(i + 1) % n]
        return abs(float(bulge_radius((a[1], a[2]), (b[1], b[2]), p.bulges[i])))

    if rd.corner:
        hit = [f for f in fillets if f.get("corner") == rd.corner]
        if hit:
            return float(hit[0]["radius"]), ""
        for i, (vn, _x, _y) in enumerate(p.vertices):
            if vn == rd.corner and i < len(p.bulges or []) and abs(p.bulges[i]) > 1e-12:
                return bulge_r(i), ""
        return None, f"pour {p.name} has no fillet or arc at corner {rd.corner!r}"
    radii = [float(f["radius"]) for f in fillets]
    filleted_pcs = {f"{f['corner']}_pc" for f in fillets}
    for i, bulge in enumerate(p.bulges or []):
        if abs(bulge) > 1e-12 and p.vertices[i][0] not in filleted_pcs:
            radii.append(bulge_r(i))
    if not radii:
        return None, f"pour {p.name} has no fillet or arc"
    if max(radii) - min(radii) > 1e-6:
        shown = ", ".join(f"{r:g}" for r in sorted(set(round(r, 3) for r in radii)))
        return None, f"pour {p.name} has arcs of {shown} mm; add corner = to say which one"
    return radii[0], ""
