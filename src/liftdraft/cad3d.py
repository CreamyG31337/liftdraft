"""Elevations on plan linework, battered faces, horizontal sleeves, and a section cut.

Plan x, y stay in millimetres. Elevations are metres. A batter of 1H:8V moves the
top outline sideways by height * 1000 * (1/8) millimetres.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from shapely.geometry import LineString, Polygon

from .cad import Polyline2D, Pt, arc_from_bulge, dist, intersect_lines, line, offset_polyline
from .spec import Lift, Plane, Pour, _fit

_SAGITTA_MM = 0.5


@dataclass(frozen=True)
class Pt3:
    """Plan point in local millimetres, elevation in metres."""

    x: float
    y: float
    z: float
    name: str = ""


@dataclass(frozen=True)
class Polyline3D:
    """A plan polyline with an elevation on every vertex.

    `bulges` match the 2D polyline. They are only written as a true DXF arc when every
    vertex shares one elevation; a sloping curve is chorded instead.
    """

    points: list[Pt3]
    closed: bool = False
    layer: str = "LD-POUR"
    bulges: list[float] | None = None
    name: str = ""

    def __post_init__(self) -> None:
        pts = list(self.points)
        n = len(pts)
        need = n if self.closed else max(0, n - 1)
        raw = list(self.bulges) if self.bulges else []
        if len(raw) < need:
            raw.extend([0.0] * (need - len(raw)))
        object.__setattr__(self, "points", pts)
        object.__setattr__(self, "bulges", raw[:need])

    def constant_z(self, tol_m: float = 1e-6) -> bool:
        if not self.points:
            return True
        z0 = self.points[0].z
        return all(abs(p.z - z0) < tol_m for p in self.points)

    def as_2d(self) -> Polyline2D:
        return Polyline2D(
            [Pt(p.x, p.y, p.name) for p in self.points],
            list(self.bulges or []),
            self.closed,
            self.layer,
            self.name,
        )


def _poly3(poly: Polyline2D, zs: list[float]) -> Polyline3D:
    if len(zs) != len(poly.vertices):
        raise ValueError("need one elevation per vertex")
    pts = [Pt3(v.x, v.y, z, v.name) for v, z in zip(poly.vertices, zs)]
    return Polyline3D(pts, poly.closed, poly.layer, list(poly.bulges), poly.name)


def assign_z_const(poly: Polyline2D, z_m: float) -> Polyline3D:
    """Every vertex at one elevation. Bulges are kept."""
    return _poly3(poly, [float(z_m)] * len(poly.vertices))


def assign_z_grade(poly: Polyline2D, ref_pt: Pt, z0_m: float, grade_x_pct: float = 0.0,
                   grade_y_pct: float = 0.0) -> Polyline3D:
    """Plane through `ref_pt` at `z0_m`. Grade is percent along local +x / +y (1% = 10 mm per metre)."""
    gx = float(grade_x_pct) / 100.0 / 1000.0
    gy = float(grade_y_pct) / 100.0 / 1000.0
    ref = ref_pt if isinstance(ref_pt, Pt) else Pt(float(ref_pt[0]), float(ref_pt[1]))
    zs = [float(z0_m) + gx * (v.x - ref.x) + gy * (v.y - ref.y) for v in poly.vertices]
    return _poly3(poly, zs)


def assign_z_plane(poly: Polyline2D, obs: list[tuple[float, float, float]]) -> tuple[Polyline3D, Plane]:
    """Fit a plane through (x, y, z) observations, the same fit the spec uses for a top of concrete."""
    plane = _fit(list(obs), "plane")
    zs = [plane.z(v.x, v.y) for v in poly.vertices]
    return _poly3(poly, zs), plane


def assign_z_interp(poly: Polyline2D, z_start_m: float, z_end_m: float) -> Polyline3D:
    """Linear elevation by 2D length along an open polyline, arcs included."""
    if poly.closed:
        raise ValueError("assign_z_interp needs an open polyline")
    if len(poly.vertices) < 2:
        raise ValueError("need at least two vertices")
    total = poly.length()
    if total < 1e-9:
        return _poly3(poly, [float(z_start_m)] * len(poly.vertices))
    acc = 0.0
    zs = [float(z_start_m)]
    segs = poly.segments()
    for i, (a, b, bulge) in enumerate(segs):
        if abs(bulge) < 1e-15:
            step = dist(a, b)
        else:
            step = arc_from_bulge(a, b, bulge).arc_length
        acc += step
        # the last vertex takes z_end exactly; intermediate vertices follow the length
        if i == len(segs) - 1:
            zs.append(float(z_end_m))
        else:
            t = acc / total
            zs.append(float(z_start_m) + t * (float(z_end_m) - float(z_start_m)))
    return _poly3(poly, zs)


@dataclass
class BatteredSolid:
    """Bottom ring, top ring, and the corner lines that join them."""

    name: str
    us: Polyline3D
    to: Polyline3D
    verts: list[tuple[Pt3, Pt3]]
    layer: str = "WALL"
    color: int | None = None


def batter_outline(base_poly: Polyline2D, z_base_m: float, z_top_m: float, hv_ratio: float,
                   direction: str = "in", layer: str = "WALL", color: int | None = None,
                   name: str = "wall") -> BatteredSolid:
    """Project a closed outline from one elevation to another at a constant H:V batter.

    `hv_ratio` is horizontal per vertical (1H:8V is 0.125). The top (or far) outline shifts
    by abs(dz) * 1000 * hv_ratio millimetres, inward or outward. Corners are paired by
    nearest plan point when the offset changes the vertex count.
    """
    if not base_poly.closed:
        raise ValueError("batter_outline needs a closed outline")
    kind = direction.lower()
    if kind not in ("in", "out"):
        raise ValueError("direction must be 'in' or 'out'")
    shift = abs(float(z_top_m) - float(z_base_m)) * 1000.0 * float(hv_ratio)
    if shift < 1e-9:
        top_2d = base_poly
    else:
        top_2d = offset_polyline(base_poly, shift, side=kind, join="miter")
    us = assign_z_const(base_poly, z_base_m)
    us = Polyline3D(us.points, True, layer, us.bulges, name)
    to = assign_z_const(top_2d, z_top_m)
    to = Polyline3D(to.points, True, layer, to.bulges, name)
    verts = _pair_rings(us, to)
    return BatteredSolid(name, us, to, verts, layer, color)


def _pair_rings(us: Polyline3D, to: Polyline3D) -> list[tuple[Pt3, Pt3]]:
    """Pair each bottom vertex with the nearest still-free top vertex."""
    used: set[int] = set()
    pairs = []
    for p in us.points:
        best_i, best_d = None, 1e300
        for i, q in enumerate(to.points):
            if i in used:
                continue
            d = math.hypot(q.x - p.x, q.y - p.y)
            if d < best_d:
                best_i, best_d = i, d
        if best_i is None:
            break
        used.add(best_i)
        pairs.append((p, to.points[best_i]))
    for i, q in enumerate(to.points):
        if i in used:
            continue
        nearest = min(us.points, key=lambda p: math.hypot(p.x - q.x, p.y - q.y))
        pairs.append((nearest, q))
    return pairs


@dataclass
class HorizontalEmbed:
    """A sleeve or pipe lying in plan, centreline from start (at cl_z) to end (at cl_z2, or level)."""

    name: str
    start: Pt
    end: Pt
    cl_z: float
    dia_mm: float
    layer: str = "LD-EMBED-SLEEVE"
    cl_z2: float | None = None

    @property
    def z_end(self) -> float:
        return self.cl_z if self.cl_z2 is None else self.cl_z2

    def z_at(self, x: float, y: float) -> float:
        """Centreline elevation at the plan point nearest (x, y) on the centreline."""
        L2 = (self.end.x - self.start.x) ** 2 + (self.end.y - self.start.y) ** 2
        if L2 < 1e-12:
            return self.cl_z
        t = ((x - self.start.x) * (self.end.x - self.start.x) + (y - self.start.y) * (self.end.y - self.start.y)) / L2
        t = max(0.0, min(1.0, t))
        return self.cl_z + t * (self.z_end - self.cl_z)

    @classmethod
    def from_invert(cls, name: str, start, end, invert_z: float, dia_mm: float,
                    layer: str = "LD-EMBED-SLEEVE") -> HorizontalEmbed:
        """Invert is the bottom of the bore. The centreline sits half a diameter above it."""
        a = start if isinstance(start, Pt) else Pt(float(start[0]), float(start[1]))
        b = end if isinstance(end, Pt) else Pt(float(end[0]), float(end[1]))
        return cls(name, a, b, float(invert_z) + float(dia_mm) / 2000.0, float(dia_mm), layer)

    def clearance_to_solid(self, solid_xy: Polygon, z_bot: float, z_top: float) -> dict:
        """Clear cover in millimetres to the top, the bottom, and the nearest side face.

        Negative means the bore cuts that face.
        """
        radius = self.dia_mm / 2.0
        centre = LineString([(self.start.x, self.start.y), (self.end.x, self.end.y)])
        if solid_xy.covers(centre):
            side = solid_xy.boundary.distance(centre) - radius
        else:
            side = -(solid_xy.distance(centre) + radius)
        return {
            "top_mm": (float(z_top) - max(self.cl_z, self.z_end)) * 1000.0 - radius,
            "bottom_mm": (min(self.cl_z, self.z_end) - float(z_bot)) * 1000.0 - radius,
            "side_mm": float(side),
        }

    def clearance_to_embed(self, other: HorizontalEmbed) -> float:
        """3D gap between the two bores, millimetres. Negative means they clash."""
        d = _seg_dist_mm(self.start, self.end, self.cl_z, other.start, other.end, other.cl_z, self.z_end, other.z_end)
        return d - (self.dia_mm + other.dia_mm) / 2.0


def _add(p, q):
    return (p[0] + q[0], p[1] + q[1], p[2] + q[2])


def _mul(p, s):
    return (p[0] * s, p[1] * s, p[2] * s)


def _sub(p, q):
    return (p[0] - q[0], p[1] - q[1], p[2] - q[2])


def _dot(p, q) -> float:
    return p[0] * q[0] + p[1] * q[1] + p[2] * q[2]


def _seg_dist_mm(a: Pt, b: Pt, za: float, c: Pt, d: Pt, zc: float, zb: float | None = None,
                 zd: float | None = None) -> float:
    """Minimum distance between two 3D segments. Plan is mm, elevation is m, result is mm.

    za / zc are the elevations at a and c; zb / zd at b and d (default: level)."""
    p = (a.x, a.y, za * 1000.0)
    q = (b.x, b.y, (za if zb is None else zb) * 1000.0)
    r = (c.x, c.y, zc * 1000.0)
    s = (d.x, d.y, (zc if zd is None else zd) * 1000.0)
    u, v, w0 = _sub(q, p), _sub(s, r), _sub(p, r)
    aa, bb, cc = _dot(u, u), _dot(u, v), _dot(v, v)
    dd, ee = _dot(u, w0), _dot(v, w0)
    denom = aa * cc - bb * bb
    if denom < 1e-9:
        sn, sd = 0.0, 1.0
        tn, td = ee, cc
    else:
        sn, sd = bb * ee - cc * dd, denom
        tn, td = aa * ee - bb * dd, denom
        if sn < 0.0:
            sn = 0.0
            tn, td = ee, cc
        elif sn > sd:
            sn = sd
            tn, td = ee + bb, cc
    if tn < 0.0:
        tn = 0.0
        if -dd < 0.0:
            sn = 0.0
        elif -dd > aa:
            sn = sd
        else:
            sn, sd = -dd, aa
    elif tn > td:
        tn = td
        if -dd + bb < 0.0:
            sn = 0.0
        elif -dd + bb > aa:
            sn = sd
        else:
            sn, sd = -dd + bb, aa
    sc = 0.0 if abs(sn) < 1e-15 or abs(sd) < 1e-15 else sn / sd
    tc = 0.0 if abs(tn) < 1e-15 or abs(td) < 1e-15 else tn / td
    delta = _sub(_add(p, _mul(u, sc)), _add(r, _mul(v, tc)))
    return math.sqrt(max(0.0, _dot(delta, delta)))


@dataclass
class SectionCut:
    """A vertical slice. `s` is millimetres along p0 -> p1. `z` is metres.

    `segments` are (s0, z0, s1, z1, label). `circles` are (s, z, radius_mm, name)
    for a sleeve whose centreline crosses the cut.
    """

    p0: Pt
    p1: Pt
    segments: list[tuple[float, float, float, float, str]] = field(default_factory=list)
    circles: list[tuple[float, float, float, str]] = field(default_factory=list)
    owners: list[str] = field(default_factory=list)  # the pour (or solid) each segment belongs to

    @property
    def length_mm(self) -> float:
        return dist(self.p0, self.p1)


def cut_section(pours_or_solids, p0: Pt, p1: Pt, embeds: list[HorizontalEmbed] | None = None,
                openings: list | None = None) -> SectionCut:
    """Cut pours and battered solids with the vertical plane through p0 -> p1.

    A pour becomes the quadrilateral of its bottom and top along the chord; a pour with a
    batter shows its sloping faces. A battered solid shows the bottom chord, the top chord,
    and the sloping ends. A sleeve that crosses the plane becomes a circle at the centreline
    elevation. `openings` (spec Openings) are cut out of their host pour's slice.
    """
    a = p0 if isinstance(p0, Pt) else Pt(float(p0[0]), float(p0[1]))
    b = p1 if isinstance(p1, Pt) else Pt(float(p1[0]), float(p1[1]))
    span = dist(a, b)
    if span < 1e-6:
        raise ValueError("section cut has zero length")
    ux, uy = (b.x - a.x) / span, (b.y - a.y) / span
    cut = line(a, b)

    def station(x: float, y: float) -> float:
        return (x - a.x) * ux + (y - a.y) * uy

    items = _as_items(pours_or_solids)
    sleeves = list(embeds or [])
    segments: list[tuple[float, float, float, float, str]] = []
    owners: list[str] = []
    for item in items:
        if isinstance(item, HorizontalEmbed):
            sleeves.append(item)
        elif isinstance(item, BatteredSolid):
            segs = _slice_batter(item, a, b, station)
            segments.extend(segs)
            owners.extend([item.name] * len(segs))
        elif isinstance(item, Pour) or (hasattr(item, "polygon") and hasattr(item, "name")):
            segs = _slice_pour(item, a, b, station)
            if openings:
                segs = _subtract_openings(segs, openings, item, a, b, station)
            segments.extend(segs)
            owners.extend([item.name] * len(segs))
    circles = []
    for em in sleeves:
        hit = intersect_lines(line(em.start, em.end), cut, infinite=False)
        if hit is None:
            continue
        circles.append((station(hit.x, hit.y), em.z_at(hit.x, hit.y), em.dia_mm / 2.0, em.name))
    return SectionCut(a, b, segments, circles, owners)


def _as_items(src):
    if isinstance(src, Lift):
        return list(src.pours)
    if isinstance(src, (Pour, BatteredSolid, HorizontalEmbed)):
        return [src]
    return list(src)


def _lines_of(geom):
    if geom.is_empty:
        return
    kind = geom.geom_type
    if kind == "LineString":
        yield geom
    elif kind == "MultiLineString":
        yield from geom.geoms
    elif kind == "GeometryCollection":
        for g in geom.geoms:
            yield from _lines_of(g)


def _slice_pour(pour, p0: Pt, p1: Pt, station) -> list[tuple[float, float, float, float, str]]:
    if pour.bot is None and pour.toc is None:
        return []
    cut = LineString([(p0.x, p0.y), (p1.x, p1.y)])
    if getattr(pour, "to_vertices", None) and pour.bot is not None and pour.toc is not None:
        battered = _slice_battered_pour(pour, cut, station)
        if battered:
            return battered
    out = []
    for geom in _lines_of(pour.polygon.intersection(cut)):
        coords = list(geom.coords)
        if len(coords) < 2:
            continue
        (x0, y0), (x1, y1) = coords[0][:2], coords[-1][:2]
        s0, s1 = station(x0, y0), station(x1, y1)
        if s1 < s0:
            s0, s1 = s1, s0
            x0, y0, x1, y1 = x1, y1, x0, y0
        if abs(s1 - s0) < 1e-6:
            continue
        zb0 = pour.bot.z(x0, y0) if pour.bot is not None else pour.toc.z(x0, y0)
        zb1 = pour.bot.z(x1, y1) if pour.bot is not None else pour.toc.z(x1, y1)
        zt0 = pour.toc.z(x0, y0) if pour.toc is not None else zb0
        zt1 = pour.toc.z(x1, y1) if pour.toc is not None else zb1
        name = pour.name
        out.append((s0, zb0, s1, zb1, f"{name}-US"))
        out.append((s1, zb1, s1, zt1, f"{name}-VERT"))
        out.append((s1, zt1, s0, zt0, f"{name}-TO"))
        out.append((s0, zt0, s0, zb0, f"{name}-VERT"))
    return out


def _chords(polygon: Polygon, cut: LineString, station) -> list[tuple[float, float, tuple, tuple]]:
    """(s0, s1, xy0, xy1) for each piece of the cut line inside the polygon, s0 < s1."""
    out = []
    for geom in _lines_of(polygon.intersection(cut)):
        coords = list(geom.coords)
        if len(coords) < 2:
            continue
        a, b = coords[0][:2], coords[-1][:2]
        s0, s1 = station(*a), station(*b)
        if s1 < s0:
            s0, s1, a, b = s1, s0, b, a
        if s1 - s0 > 1e-6:
            out.append((s0, s1, a, b))
    return sorted(out)


def _slice_battered_pour(pour, cut: LineString, station) -> list[tuple[float, float, float, float, str]]:
    """A battered pour cut square or skew: the bottom chord at U/S, the top chord at TOC, sloping ends.

    Each bottom chord is paired with the top chord that overlaps it most. A cut that only
    catches the bottom (it passes outside the battered-in top) returns [] and the caller
    falls back to the plain slice.
    """
    bottom = _chords(pour.polygon, cut, station)
    top = _chords(Polygon([(x, y) for _, x, y in pour.to_vertices]), cut, station)
    if not bottom or not top:
        return []
    name = pour.name
    out = []
    for s0, s1, a, b in bottom:
        best = max(top, key=lambda t: min(s1, t[1]) - max(s0, t[0]))
        t0, t1, ta, tb = best
        zb0, zb1 = pour.bot.z(*a), pour.bot.z(*b)
        zt0, zt1 = pour.toc.z(*ta), pour.toc.z(*tb)
        out.append((s0, zb0, s1, zb1, f"{name}-US"))
        out.append((s1, zb1, t1, zt1, f"{name}-BATTER"))
        out.append((t1, zt1, t0, zt0, f"{name}-TO"))
        out.append((t0, zt0, s0, zb0, f"{name}-BATTER"))
    return out


def _subtract_openings(segments, openings, pour, a: Pt, b: Pt, station):
    """Take openings out of one pour's slice. Segments stay labelled where they survive.

    Works in (station mm, elevation mm). Edges made by an opening are labelled `<opening>-OPENING`.
    """
    from shapely.geometry import box as _box
    from shapely.ops import unary_union

    pour_name = pour.name
    mine = [o for o in openings if pour_name in (getattr(o, "pours", None) or [o.pour])]
    if not mine or not segments:
        return segments
    cut = LineString([(a.x, a.y), (b.x, b.y)])
    holes = []
    for o in mine:
        if getattr(o, "floor", None) is not None:  # a recess: from its floor up through the top
            for s0, s1, pa, pb in _chords(o.polygon, cut, station):
                z0, z1 = o.floor.z(*pa) * 1000.0, o.floor.z(*pb) * 1000.0
                top = max(z0, z1) + 1.0e5
                holes.append((f"{o.name}-RECESS", Polygon([(s0, z0), (s1, z1), (s1, top), (s0, top)])))
            ledge = o.rebate if getattr(o, "rebate_strips", None) else None
            if ledge is not None and getattr(pour, "toc", None) is not None:  # the grate seat, depth below the top
                for s0, s1, pa, pb in _chords(ledge, cut, station):
                    z0 = (pour.toc.z(*pa) * 1000.0) - o.rebate_depth
                    z1 = (pour.toc.z(*pb) * 1000.0) - o.rebate_depth
                    top = max(z0, z1) + 1.0e5
                    holes.append((f"{o.name}-REBATE", Polygon([(s0, z0), (s1, z1), (s1, top), (s0, top)])))
            continue
        for s0, s1, _a, _b in _chords(o.footprint, cut, station):
            lo = getattr(o, "sill_cut", None) or o.sill
            hi = getattr(o, "head_cut", None) or o.head
            holes.append((f"{o.name}-OPENING", _box(s0, lo * 1000.0, s1, hi * 1000.0)))
    if not holes:
        return segments
    # rebuild the slice polygons from the labelled segments: each closed loop of 4+ segments
    loops, cur = [], []
    for seg in segments:
        cur.append(seg)
        s_start, z_start = cur[0][0], cur[0][1]
        if len(cur) >= 3 and abs(seg[2] - s_start) < 1e-6 and abs(seg[3] - z_start) < 1e-9:
            loops.append(cur)
            cur = []
    if cur:
        loops.append(cur)
    out = []
    for loop in loops:
        ring = [(s, z * 1000.0) for s, z, *_ in loop]
        solid = Polygon(ring)
        if not solid.is_valid or solid.area < 1e-6:
            out.extend(loop)
            continue
        cutaway = unary_union([h for _n, h in holes if h.intersects(solid)])
        if cutaway.is_empty:
            out.extend(loop)
            continue
        rest = solid.difference(cutaway)
        polys = list(rest.geoms) if rest.geom_type == "MultiPolygon" else [rest] if rest.geom_type == "Polygon" else []
        for poly in polys:
            for r in (poly.exterior, *poly.interiors):
                pts = list(r.coords)
                for (s0, z0), (s1, z1) in zip(pts, pts[1:]):
                    out.append((s0, z0 / 1000.0, s1, z1 / 1000.0,
                                _label_for((s0, z0), (s1, z1), loop, holes, pour_name)))
    return out


def _label_for(p, q, loop, holes, pour_name: str) -> str:
    """The original segment's label if this edge lies along it, else the opening that made it."""
    m = LineString([p, q]).interpolate(0.5, normalized=True)
    for s0, z0, s1, z1, lab in loop:
        if LineString([(s0, z0 * 1000.0), (s1, z1 * 1000.0)]).distance(m) < 1e-3:
            return lab
    for label, h in holes:
        if h.exterior.distance(m) < 1e-3:
            return label
    return f"{pour_name}-EDGE"


def _ring_hit(poly: Polyline3D, p0: Pt, p1: Pt, station):
    coords = [(p.x, p.y) for p in poly.points]
    if len(coords) < 2:
        return None
    if poly.closed and coords[0] != coords[-1]:
        geom = Polygon(coords)
    else:
        geom = LineString(coords)
    cut = LineString([(p0.x, p0.y), (p1.x, p1.y)])
    hits = []
    for g in _lines_of(geom.intersection(cut)):
        xy = list(g.coords)
        if len(xy) < 2:
            continue
        (x0, y0), (x1, y1) = xy[0][:2], xy[-1][:2]
        s0, s1 = station(x0, y0), station(x1, y1)
        z0 = _z_on_ring(poly, x0, y0)
        z1 = _z_on_ring(poly, x1, y1)
        if s1 < s0:
            s0, s1, z0, z1 = s1, s0, z1, z0
        if abs(s1 - s0) < 1e-6:
            continue
        hits.append((s0, z0, s1, z1))
    return hits[0] if hits else None


def _z_on_ring(poly: Polyline3D, x: float, y: float) -> float:
    if poly.constant_z():
        return poly.points[0].z
    best, best_d = poly.points[0].z, 1e300
    pts = poly.points
    n = len(pts)
    count = n if poly.closed else n - 1
    for i in range(count):
        a, b = pts[i], pts[(i + 1) % n]
        dx, dy = b.x - a.x, b.y - a.y
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((x - a.x) * dx + (y - a.y) * dy) / L2))
        px, py = a.x + t * dx, a.y + t * dy
        d = math.hypot(px - x, py - y)
        if d < best_d:
            best_d = d
            best = a.z + t * (b.z - a.z)
    return best


def _slice_batter(solid: BatteredSolid, p0: Pt, p1: Pt, station):
    us = _ring_hit(solid.us, p0, p1, station)
    to = _ring_hit(solid.to, p0, p1, station)
    if us is None or to is None:
        return []
    s0, z0, s1, z1 = us
    t0, w0, t1, w1 = to
    name = solid.name
    return [
        (s0, z0, s1, z1, f"{name}-US"),
        (t0, w0, t1, w1, f"{name}-TO"),
        (s0, z0, t0, w0, f"{name}-BATTER"),
        (s1, z1, t1, w1, f"{name}-BATTER"),
    ]


def render_section_png(cut: SectionCut, out_png: Path, title: str = "Section", paper: str | None = None) -> Path:
    """True-scale section. Station and elevation share one scale; elevation ticks read in metres.
    paper: None (11 x 6 in plot), "letter" or "11x17" (landscape page)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from matplotlib.ticker import FuncFormatter

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize={"letter": (11, 8.5), "11x17": (17, 11)}.get(paper or "", (11, 6)))
    for s0, z0, s1, z1, label in cut.segments:
        ax.plot([s0, s1], [z0 * 1000.0, z1 * 1000.0], color="black", lw=1.0, solid_capstyle="round")
        if abs(z0 - z1) < 1e-4 and abs(s1 - s0) > 1.0:
            ax.text((s0 + s1) / 2.0, z0 * 1000.0 + 40.0, f"{z0:.3f}", ha="center", va="bottom", fontsize=7)
        elif abs(s1 - s0) < 1.0 and abs(z1 - z0) > 1e-4:
            ax.text(s0 + 30.0, (z0 + z1) * 500.0, f"{abs(z1 - z0) * 1000:.0f}", fontsize=7, va="center")
    for s, z, radius, name in cut.circles:
        ax.add_patch(Circle((s, z * 1000.0), radius, fill=False, ec="tab:blue", lw=1.0))
        ax.text(s, z * 1000.0, name, ha="center", va="center", fontsize=6, color="tab:blue")
    ax.set_aspect("equal")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v / 1000.0:.3f}"))
    ax.set_xlabel("station (mm)")
    ax.set_ylabel("elevation (m)")
    ax.set_title(title)
    ax.grid(True, lw=0.3, color="0.85")
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    return out_png


def render_section_overlay(pdf, page: int, reg_pairs: list[tuple[tuple[float, float], tuple[float, float]]],
                           cut: SectionCut, out_png: Path, dpi: int = 200) -> Path:
    """Draw the cut on a section sheet.

    Each pair is ((pdf_x, pdf_y), (station_mm, elevation_m * 1000)). Horizontal and vertical
    scales are fitted separately. When they differ, the title reports the vertical exaggeration.
    """
    import pymupdf

    from . import sheet as sh

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    mapper, exag, scale_h = _section_mapper(reg_pairs)
    src = pymupdf.open(pdf)
    doc = pymupdf.open()
    doc.insert_pdf(src, from_page=page - 1, to_page=page - 1)
    src.close()
    pg = doc[0]
    shape = pg.new_shape()
    for s0, z0, s1, z1, _label in cut.segments:
        shape.draw_line(pymupdf.Point(*mapper(s0, z0)), pymupdf.Point(*mapper(s1, z1)))
        shape.finish(color=(0.75, 0.05, 0.65), width=0.8)
    for s, z, radius, _name in cut.circles:
        c = pymupdf.Point(*mapper(s, z))
        shape.draw_circle(c, max(radius * abs(scale_h), 0.8))
        shape.finish(color=(0.1, 0.35, 0.8), width=0.6)
    shape.commit()
    note = "section overlay"
    if exag is not None and abs(exag - 1.0) > 0.02:
        note = f"vertical exaggeration {exag:.2f}"
    pg.insert_text((24, 24), note, fontsize=8, fontname="helv", color=(0.55, 0.0, 0.45))
    pg.get_pixmap(dpi=dpi).save(out_png)
    doc.close()
    return out_png


class SectionMap:
    """(station mm, elevation m) <-> PDF points for one registered section view.

    True scale (vertical and horizontal agree within 2 %) uses the same similarity as
    `sheet.register`, so a section drawn slightly rotated still lands. A stretched
    section fits the two axes separately and reports the exaggeration.
    """

    def __init__(self, pairs):
        from . import sheet as sh

        if len(pairs) < 2:
            raise ValueError("section overlay needs at least two registration pairs")
        ss = [p[1][0] for p in pairs]
        zs = [p[1][1] for p in pairs]
        xs = [p[0][0] for p in pairs]
        ys = [p[0][1] for p in pairs]
        ah, bh = _fit_1d(ss, xs)
        if max(zs) - min(zs) > 1.0:
            av, bv = _fit_1d(zs, ys)
            exag = abs(av) / abs(ah) if abs(ah) > 1e-12 else None
        else:
            av = -abs(ah) if ah else -1.0
            bv = ys[0] - av * zs[0]
            exag = 1.0
        self.exag = exag
        self.reg = sh.register(pairs) if exag is not None and abs(exag - 1.0) <= 0.02 else None
        self.ah, self.bh, self.av, self.bv = ah, bh, av, bv
        self.scale_h = self.reg.pt_per_mm if self.reg is not None else ah
        self.scale_v = self.reg.pt_per_mm if self.reg is not None else abs(av)

    def to_pdf(self, s_mm: float, z_m: float) -> tuple[float, float]:
        if self.reg is not None:
            return self.reg.to_pdf(s_mm, z_m * 1000.0)
        return self.ah * s_mm + self.bh, self.av * z_m * 1000.0 + self.bv

    __call__ = to_pdf

    def to_model(self, px: float, py: float) -> tuple[float, float]:
        """PDF point -> (station mm, elevation mm)."""
        if self.reg is not None:
            return self.reg.to_local(px, py)
        return (px - self.bh) / self.ah, (py - self.bv) / self.av


def _section_mapper(pairs):
    """(mapper, exaggeration, horizontal pt per mm). Kept for callers of the old API."""
    m = SectionMap(pairs)
    return m, m.exag, m.scale_h


def _fit_1d(src, dst) -> tuple[float, float]:
    n = len(src)
    if n == 1 or max(src) - min(src) < 1e-9:
        return 0.0, dst[0]
    s_mean = sum(src) / n
    d_mean = sum(dst) / n
    num = sum((s - s_mean) * (d - d_mean) for s, d in zip(src, dst))
    den = sum((s - s_mean) ** 2 for s in src)
    slope = num / den if abs(den) > 1e-12 else 0.0
    return slope, d_mean - slope * s_mean
