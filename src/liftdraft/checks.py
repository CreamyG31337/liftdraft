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

from shapely.geometry import Point

from .spec import Lift, Ref, pour_at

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
    v = r.x if axis == "x" else r.y
    if v is None:
        raise ValueError(f"{r.label} has no {axis} coordinate (it's a grid line in the other direction)")
    return v


def _status(ok: bool, query: str) -> str:
    if query:
        return "QUERY"
    return "OK" if ok else "MISMATCH"


def run(lift: Lift, sheet_values: dict[str, float] | None = None) -> list[Result]:
    """All checks. sheet_values = {D-id: number printed on the sheet}, from sheet.numbers()."""
    out: list[Result] = []
    sheet_ids = list(sheet_values) if sheet_values is not None else None

    # ---- dimensions (the highlighter)
    for d in lift.dims:
        scale = 1000.0 if d.unit == "m" else 1.0
        try:
            if d.axis == "aligned":
                m = math.hypot(_coord(d.b, "x") - _coord(d.a, "x"), _coord(d.b, "y") - _coord(d.a, "y"))
            else:
                m = abs(_coord(d.b, d.axis) - _coord(d.a, d.axis))
        except ValueError as e:
            out.append(Result("dim", "ERROR", f"{d.a.label} to {d.b.label}", d.value / scale, None, d.unit, d.sheet, str(e)))
            continue
        out.append(Result("dim", _status(abs(m - d.value) <= d.tol, d.query), f"{d.a.label} to {d.b.label} ({d.axis})",
                          d.value / scale, m / scale, d.unit, d.sheet, d.query or d.note))

    # ---- elevations
    for i, e in enumerate(lift.elevs):
        if e.at.x is None or e.at.y is None:
            out.append(Result("elev", "ERROR", e.at.label, e.value, None, "m", e.sheet, "elevation needs a point"))
            continue
        if e.of == "top":
            em = lift.embed(e.embed) if e.embed else None
            z = _embed_z(lift, em) if em else None
            if z is None:
                out.append(Result("elev", "ERROR", e.at.label, e.value, None, "m", e.sheet, "no top elevation for this"))
                continue
        else:
            p = lift.pour(e.pour) if e.pour else pour_at(lift, e.at.x, e.at.y)
            if p is None or p.toc is None:
                out.append(Result("elev", "ERROR", e.at.label, e.value, None, "m", e.sheet, "not on a pour with a TOC"))
                continue
            z = p.toc.z(e.at.x, e.at.y)
        note = e.query
        fit = next((f for n, f in lift.plane_fits.items() if f.get("blunder") == i), None)
        if fit is not None and not e.query:
            note = "disagrees with the plane through the other elevations on this pour (likely typo on the sheet)"
        out.append(Result("elev", _status(abs(z - e.value) <= e.tol, e.query), f"TOC at {e.at.label}" if e.of == "toc"
                          else f"top of {e.at.label}", e.value, z, "m", e.sheet, note))

    for name, f in lift.plane_fits.items():
        p = lift.pour(name)
        on = [e for e in lift.elevs if e.of == "toc" and not e.query and (e.pour == name or e.pour is None)
              and pour_at(lift, e.at.x, e.at.y) is p]
        worst = max((abs(p.toc.z(e.at.x, e.at.y) - e.value) for e in on), default=0.0)
        tol = max((e.tol for e in on), default=0.001)
        if f["n"] >= 4 and worst > tol and f["blunder"] is None:
            sus = [lift.elevs[i] for i in f.get("suspects", [])]
            why = ("one of these is wrong, and nothing on the sheet says which (cite a grade or another elevation): "
                   + ", ".join(f"{','.join(e.sheet)} {e.at.label} {e.value:.3f}" for e in sus)) if sus else                   "elevations don't fit one sloped plane and no single one explains it: warped top, or several wrong"
            out.append(Result("plane", "ERROR", f"TOC of {name} is not a plane", None, worst, "m",
                              [s for e in sus for s in e.sheet], why))
        elif f["n"] == 3:
            out.append(Result("plane", "WARN", f"TOC of {name} from exactly 3 elevations", None, None, "", [],
                              "a plane always fits 3 points, so a typo can't be caught; cite a 4th if the sheet has one"))

    # ---- grades
    for g in lift.grades:
        p = lift.pour(g.pour)
        m = p.toc.grade_pct(g.axis) if p.toc else None
        out.append(Result("grade", _status(m is not None and abs(m - g.value) <= g.tol, g.query),
                          f"grade of {g.pour} along +{g.axis}", g.value, m, "%", g.sheet,
                          g.query or g.note or ("" if g.sheet else "assumption, not on the sheet")))

    # ---- numbers used directly as inputs
    for g in lift.givens:
        gscale = 1000.0 if g.unit == "m" else 1.0
        members = [e for e in lift.embeds if e.name == g.embed or e.group == g.embed]
        if not members:
            out.append(Result("given", "ERROR", f"no embed {g.embed}", g.value / gscale, None, g.unit, g.sheet))
            continue
        vals = []
        for e in members:
            if g.attr == "dia":
                vals.append(e.dia)
            elif g.attr == "proj":
                z, p = _embed_z(lift, e), (lift.pour(e.pour) if e.pour else pour_at(lift, e.x, e.y))
                vals.append(None if z is None or p is None or p.toc is None else (z - p.toc.z(e.x, e.y)) * 1000)
        m = vals[0] if vals and all(v is not None and abs(v - vals[0]) < 1e-6 for v in vals) else None
        out.append(Result("given", _status(m is not None and abs(m - g.value) <= 0.5, g.query),
                          f"{g.attr} of {g.embed}", g.value / gscale, None if m is None else m / gscale, g.unit,
                          g.sheet, g.query))

    # ---- ties to site coordinates
    for t in lift.ties:
        N, E = lift.site.to_site(t.at.x, t.at.y)
        d = math.hypot(N - t.N, E - t.E) * 1000
        out.append(Result("tie", _status(d <= t.tol, t.query), f"{t.at.label} N {t.N:.3f} E {t.E:.3f}", 0.0, d, "mm",
                          t.sheet, t.query or f"computed N {N:.3f} E {E:.3f}"))

    # ---- Lego: pours must not overlap; any small gap must be a declared joint of the right width
    declared = {frozenset((j.a, j.b)): j for j in lift.joints}
    for p in lift.pours:
        if not p.polygon.is_valid:
            out.append(Result("overlap", "ERROR", f"{p.name} outline crosses itself", note="check vertex order"))
    for p, q in itertools.combinations(lift.pours, 2):
        A, B = p.polygon, q.polygon
        inter = A.intersection(B).area
        j = declared.get(frozenset((p.name, q.name)))
        if inter > 1.0:
            out.append(Result("overlap", "ERROR", f"{p.name} overlaps {q.name}", 0.0, inter / 1e6, "m²",
                              j.sheet if j else [], "Lego rule: concrete can't occupy the same space twice"))
            continue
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
        elif gap < lift.near_gap:
            out.append(Result("gap", "ERROR", f"{p.name} and {q.name} are {gap:.1f} mm apart", None, gap, "mm", [],
                              "no [[joint]] declared here: a missed expansion joint, or a drafting error"))
    for j in lift.joints:
        names = {p.name for p in lift.pours}
        for n in (j.a, j.b):
            if n not in names:
                out.append(Result("joint", "ERROR", f"joint names unknown pour {n}", sheet=j.sheet))

    # ---- embeds: inside concrete, clear of edges and each other
    for e in lift.embeds:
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
    for e, f in itertools.combinations(lift.embeds, 2):
        d = math.hypot(e.x - f.x, e.y - f.y)
        if d < (e.dia + f.dia) / 2:
            out.append(Result("embed", "ERROR", f"{e.name} clashes with {f.name}", None, d, "mm"))

    # ---- citations: the number the spec typed is the number printed at that id
    if sheet_values is not None:
        cites = [(r, r.expected) for r in out if r.kind in ("dim", "elev", "grade", "joint", "given")]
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


def _embed_z(lift: Lift, e) -> float | None:
    if e.top is not None:
        return e.top
    p = lift.pour(e.pour) if e.pour else pour_at(lift, e.x, e.y)
    if p is None or p.toc is None:
        return None
    z = p.toc.z(e.x, e.y)
    return z + e.proj / 1000.0 if e.proj is not None else z


embed_z = _embed_z
