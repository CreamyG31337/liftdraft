"""2D COGO for local lift drawings.

Local plan coordinates are millimetres. Elevations and site northing/easting are metres.
Bearings are clockwise from local +y (the same grid bearing `Site.to_site` uses):

    dx = dist * sin(bearing)
    dy = dist * cos(bearing)

A left turn is counter-clockwise, so it decreases that bearing. `rotate` is the
math convention: counter-clockwise positive. Bulge follows DXF: tan(sweep/4),
positive when the arc runs counter-clockwise from the start vertex to the next.

Nothing in this module knows about a real site. Callers pass the frame.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import ezdxf
from ezdxf.math import bulge_center, bulge_radius
from shapely.geometry import LineString, Polygon

from .spec import Site

EPS = 1e-9  # mm, well under the 0.001 mm acceptance band
TRIMBLE_NAME = "TrimbleName"  # TBC reads an object's Name from this XDATA app (one 1000 string)


def trimble_name(entity, name: str) -> None:
    """Name a DXF entity the way TBC exports and imports it: XDATA app TrimbleName, one string."""
    if not name:
        return
    doc = entity.doc
    if doc is not None and TRIMBLE_NAME not in doc.appids:
        doc.appids.new(TRIMBLE_NAME)
    entity.set_xdata(TRIMBLE_NAME, [(1000, str(name)[:255])])
_JOIN = {"miter": 2, "mitre": 2, "round": 1, "bevel": 3}


def _pt(p, name: str = "") -> Pt:
    if isinstance(p, Pt):
        return p if not name or p.name else Pt(p.x, p.y, name)
    if isinstance(p, (list, tuple)) and len(p) >= 2:
        label = name
        if not label and len(p) > 2 and isinstance(p[2], str):
            label = p[2]
        return Pt(float(p[0]), float(p[1]), label)
    raise TypeError(f"expected a point, got {p!r}")


def _xy(p) -> tuple[float, float]:
    if isinstance(p, Pt):
        return p.x, p.y
    if isinstance(p, (list, tuple)) and len(p) >= 2:
        return float(p[0]), float(p[1])
    raise TypeError(f"expected a point, got {p!r}")


def _norm_bearing(deg: float) -> float:
    deg = deg % 360.0
    if deg < 0.0:
        deg += 360.0
    if deg < 1e-12 or abs(deg - 360.0) < 1e-12:
        return 0.0
    return deg


def _unit(dx: float, dy: float) -> tuple[float, float]:
    length = math.hypot(dx, dy)
    if length < EPS:
        raise ValueError("zero-length direction")
    return dx / length, dy / length


def _left_normal(ux: float, uy: float) -> tuple[float, float]:
    """+90 degrees counter-clockwise from a unit direction."""
    return -uy, ux


# ---------------------------------------------------------------- points and curves


@dataclass(frozen=True)
class Pt:
    """A plan point in local millimetres."""

    x: float
    y: float
    name: str = ""

    def __iter__(self):
        yield self.x
        yield self.y


@dataclass(frozen=True)
class Seg:
    """A straight segment. `bearing_deg` is clockwise from local +y, from a toward b."""

    a: Pt
    b: Pt
    layer: str = "LD-LINE"
    name: str = ""

    @property
    def length(self) -> float:
        return math.hypot(self.b.x - self.a.x, self.b.y - self.a.y)

    @property
    def bearing_deg(self) -> float:
        dx = self.b.x - self.a.x
        dy = self.b.y - self.a.y
        if math.hypot(dx, dy) < EPS:
            return 0.0
        return _norm_bearing(math.degrees(math.atan2(dx, dy)))

    @property
    def midpoint(self) -> Pt:
        return Pt((self.a.x + self.b.x) / 2.0, (self.a.y + self.b.y) / 2.0)

    @property
    def unit_vec(self) -> tuple[float, float]:
        if self.length < EPS:
            return 0.0, 0.0
        return _unit(self.b.x - self.a.x, self.b.y - self.a.y)

    def point_at(self, dist_mm: float) -> Pt:
        """Point `dist_mm` from `a` toward `b`. Extrapolates past the ends."""
        if dist_mm <= 0.0 or self.length < EPS:
            return self.a
        if abs(dist_mm - self.length) <= 1e-9:
            return self.b
        ux, uy = self.unit_vec
        return Pt(self.a.x + ux * dist_mm, self.a.y + uy * dist_mm)


@dataclass(frozen=True)
class Arc:
    """Circular arc. `ccw` True runs counter-clockwise from `start` to `end`."""

    start: Pt
    end: Pt
    center: Pt
    radius: float
    ccw: bool = True
    layer: str = "LD-LINE"
    name: str = ""

    def _ang(self, p: Pt) -> float:
        return math.atan2(p.y - self.center.y, p.x - self.center.x)

    @property
    def sweep_rad(self) -> float:
        if self.radius <= EPS:
            return 0.0
        a0, a1 = self._ang(self.start), self._ang(self.end)
        if self.ccw:
            return (a1 - a0) % (2.0 * math.pi)
        return (a0 - a1) % (2.0 * math.pi)

    @property
    def sweep_deg(self) -> float:
        return math.degrees(self.sweep_rad)

    @property
    def bulge(self) -> float:
        """DXF bulge, tan(sweep/4). Positive is counter-clockwise."""
        sweep = self.sweep_rad
        if sweep < 1e-15:
            return 0.0
        if abs(sweep - 2.0 * math.pi) < 1e-9:
            raise ValueError("a full circle has no finite bulge; split it")
        mag = math.tan(sweep / 4.0)
        return mag if self.ccw else -mag

    @property
    def arc_length(self) -> float:
        return abs(self.radius) * self.sweep_rad

    @property
    def midpoint(self) -> Pt:
        return self.point_at_frac(0.5)

    def point_at_frac(self, t: float) -> Pt:
        if t <= 0.0:
            return self.start
        if t >= 1.0:
            return self.end
        sweep = self.sweep_rad
        a0 = self._ang(self.start)
        ang = a0 + t * sweep if self.ccw else a0 - t * sweep
        return Pt(self.center.x + self.radius * math.cos(ang), self.center.y + self.radius * math.sin(ang))

    def sample(self, max_sagitta_mm: float = 0.5) -> list[Pt]:
        """Chord the arc so each chord's sagitta is at most `max_sagitta_mm`."""
        sweep = self.sweep_rad
        if sweep < 1e-12 or self.radius <= EPS:
            return [self.start, self.end]
        if max_sagitta_mm <= 0:
            raise ValueError("max_sagitta_mm must be positive")
        ratio = min(2.0, max_sagitta_mm / self.radius)
        if ratio >= 2.0:
            step = math.pi
        else:
            step = 2.0 * math.acos(1.0 - ratio)
        n = max(1, math.ceil(sweep / step - 1e-12))
        return [self.point_at_frac(i / n) for i in range(n + 1)]


def arc_from_bulge(start: Pt, end: Pt, bulge: float, layer: str = "LD-LINE", name: str = "") -> Arc:
    """Arc whose DXF bulge on start->end is `bulge` (positive counter-clockwise)."""
    if abs(bulge) < 1e-15:
        raise ValueError("bulge is zero")
    centre = bulge_center((start.x, start.y), (end.x, end.y), bulge)
    radius = abs(float(bulge_radius((start.x, start.y), (end.x, end.y), bulge)))
    return Arc(start, end, Pt(float(centre.x), float(centre.y)), radius, bulge > 0.0, layer, name)


@dataclass(frozen=True)
class Polyline2D:
    """Vertex list. `bulges[i]` is the DXF bulge on the segment leaving vertex i (0 = straight)."""

    vertices: list[Pt]
    bulges: list[float] = field(default_factory=list)
    closed: bool = False
    layer: str = "LD-POUR"
    name: str = ""

    def __post_init__(self) -> None:
        verts = list(self.vertices)
        n = len(verts)
        need = n if self.closed else max(0, n - 1)
        bulges = list(self.bulges)
        if len(bulges) < need:
            bulges.extend([0.0] * (need - len(bulges)))
        object.__setattr__(self, "vertices", verts)
        object.__setattr__(self, "bulges", bulges[:need])

    def segments(self) -> list[tuple[Pt, Pt, float]]:
        n = len(self.vertices)
        if n == 0:
            return []
        count = n if self.closed else n - 1
        out = []
        for i in range(count):
            a = self.vertices[i]
            b = self.vertices[(i + 1) % n]
            bulge = self.bulges[i] if i < len(self.bulges) else 0.0
            out.append((a, b, bulge))
        return out

    def to_shapely(self, max_sagitta_mm: float = 0.5):
        """Polygon when closed, LineString when open. Arcs are chorded to `max_sagitta_mm`."""
        coords: list[tuple[float, float]] = []
        for a, b, bulge in self.segments():
            if abs(bulge) < 1e-15:
                piece = [a, b]
            else:
                piece = arc_from_bulge(a, b, bulge).sample(max_sagitta_mm)
            if not coords:
                coords.extend((p.x, p.y) for p in piece)
            else:
                coords.extend((p.x, p.y) for p in piece[1:])
        if self.closed:
            if len(coords) < 3:
                raise ValueError("closed polyline needs at least 3 points")
            if coords[0] != coords[-1]:
                coords.append(coords[0])
            return Polygon(coords)
        if len(coords) < 2:
            raise ValueError("polyline needs at least 2 points")
        return LineString(coords)

    def area_mm2(self, max_sagitta_mm: float = 0.5) -> float:
        if not self.closed:
            return 0.0
        return abs(float(self.to_shapely(max_sagitta_mm).area))

    def length(self) -> float:
        total = 0.0
        for a, b, bulge in self.segments():
            if abs(bulge) < 1e-15:
                total += dist(a, b)
            else:
                total += arc_from_bulge(a, b, bulge).arc_length
        return total

    def closure_gap_mm(self) -> float:
        """Gap from the last vertex back to the first. A flagged-closed ring is 0."""
        if self.closed or len(self.vertices) < 2:
            return 0.0
        return dist(self.vertices[0], self.vertices[-1])

    def point_at(self, dist_mm: float) -> Pt:
        if not self.vertices:
            raise ValueError("empty polyline")
        if dist_mm <= 0.0:
            return self.vertices[0]
        remain = dist_mm
        segs = self.segments()
        if not segs:
            return self.vertices[0]
        for a, b, bulge in segs:
            if abs(bulge) < 1e-15:
                step = dist(a, b)
                if remain <= step + 1e-9:
                    if step < EPS:
                        return a
                    ux, uy = _unit(b.x - a.x, b.y - a.y)
                    return Pt(a.x + ux * remain, a.y + uy * remain)
                remain -= step
            else:
                arc = arc_from_bulge(a, b, bulge)
                step = arc.arc_length
                if remain <= step + 1e-9:
                    if step < EPS:
                        return a
                    return arc.point_at_frac(remain / step)
                remain -= step
        return segs[-1][1]


# ---------------------------------------------------------------- frame and drawing


@dataclass
class Frame:
    """Local millimetres <-> site metres. `to_site` matches `Site.to_site` exactly.

    `scale_factor`, `closure_mm` and `scale_ppm` describe a two-workpoint tie.
    They are not applied to coordinates: a bad tie is reported, not absorbed.
    """

    site: Site
    scale_factor: float = 1.0
    closure_mm: float = 0.0
    scale_ppm: float = 0.0
    max_closure_mm: float = 5.0

    @classmethod
    def from_origin(cls, local_xy, N: float, E: float, bearing_deg: float = 0.0) -> Frame:
        ox, oy = _xy(local_xy)
        return cls(Site(ox, oy, float(N), float(E), float(bearing_deg)))

    @classmethod
    def from_workpoints(cls, local_1, ne_1, local_2, ne_2, max_closure_mm: float = 5.0) -> Frame:
        """Bearing that maps the local vector onto the site vector, plus the distance misclose.

        Raises ValueError when the local points are closer than 0.001 mm.
        A distance error is stored on `closure_mm` (site minus local, millimetres) and
        `scale_ppm`; it does not raise. `max_closure_mm` is the tie tolerance a later
        check compares against.
        """
        x1, y1 = _xy(local_1)
        x2, y2 = _xy(local_2)
        n1, e1 = float(ne_1[0]), float(ne_1[1])
        n2, e2 = float(ne_2[0]), float(ne_2[1])
        dx, dy = x2 - x1, y2 - y1
        d_local_m = math.hypot(dx, dy) / 1000.0
        if d_local_m < 1e-6:
            raise ValueError("workpoints are coincident in local coordinates")
        d_north, d_east = n2 - n1, e2 - e1
        d_site_m = math.hypot(d_north, d_east)
        # (E, N) is local (dx, dy) rotated clockwise by the bearing. Recover that angle
        # from the two directions: site_angle = local_angle - bearing, both CCW from +x / +E.
        bearing = _norm_bearing(math.degrees(math.atan2(dy, dx) - math.atan2(d_north, d_east)))
        closure = (d_site_m - d_local_m) * 1000.0
        scale = d_site_m / d_local_m
        return cls(
            Site(x1, y1, n1, e1, bearing),
            scale_factor=scale,
            closure_mm=closure,
            scale_ppm=(scale - 1.0) * 1e6,
            max_closure_mm=float(max_closure_mm),
        )

    def to_site(self, x: float, y: float) -> tuple[float, float]:
        """Local mm -> (N, E) metres. Same formulas as `Site.to_site`."""
        return self.site.to_site(x, y)

    def to_local(self, N: float, E: float) -> tuple[float, float]:
        """(N, E) metres -> local mm. Inverse of `to_site` (bearing only, no scale)."""
        r = math.radians(self.site.bearing_deg)
        east_mm = (E - self.site.E0) * 1000.0
        north_mm = (N - self.site.N0) * 1000.0
        dx = east_mm * math.cos(r) - north_mm * math.sin(r)
        dy = east_mm * math.sin(r) + north_mm * math.cos(r)
        return self.site.ox + dx, self.site.oy + dy


class Drawing2D:
    """Named points and 2D entities in one local frame, plus ACI DXF and stake CSV."""

    def __init__(self, frame: Frame):
        self.frame = frame
        self.points: dict[str, Pt] = {}
        self.entities: list[Seg | Arc | Polyline2D] = []

    def add_point(self, name: str, pt) -> Pt:
        p = _pt(pt, name)
        if p.name != name:
            p = Pt(p.x, p.y, name)
        self.points[name] = p
        return p

    def add(self, *entities: Seg | Arc | Polyline2D) -> None:
        for ent in entities:
            if not isinstance(ent, (Seg, Arc, Polyline2D)):
                raise TypeError(f"cannot add {type(ent).__name__}")
            self.entities.append(ent)

    def by_name(self, name: str):
        if name in self.points:
            return self.points[name]
        hits = [e for e in self.entities if getattr(e, "name", "") == name]
        if not hits:
            raise KeyError(name)
        if len(hits) == 1:
            return hits[0]
        return hits

    def stake_points(self, mode: str = "vertices", z: float | None = None,
                     first_point: int = 1000, code: str = "PT") -> list[tuple[int, float, float, float | None, str]]:
        """Stake rows (P, N, E, Z, Code).

        mode:
            vertices     every vertex, plus named points
            ends         segment and polyline endpoints, arc start/end
            midpoints    segment, arc and polyline midpoints
            arc_centers  centres of arcs and of bulged polyline segments
            pc_pt        tangent points (start and end) of arcs and bulged segments
        """
        raw: list[Pt] = []

        def push(p: Pt, fallback: str = "") -> None:
            if not isinstance(p, Pt):
                p = _pt(p)
            if not p.name and fallback:
                p = Pt(p.x, p.y, fallback)
            raw.append(p)

        if mode == "vertices":
            for name, p in self.points.items():
                push(p, name)
            for ent in self.entities:
                if isinstance(ent, Seg):
                    push(ent.a, f"{ent.name}.a" if ent.name else "")
                    push(ent.b, f"{ent.name}.b" if ent.name else "")
                elif isinstance(ent, Arc):
                    push(ent.start, f"{ent.name}.pc" if ent.name else "")
                    push(ent.end, f"{ent.name}.pt" if ent.name else "")
                elif isinstance(ent, Polyline2D):
                    for i, v in enumerate(ent.vertices):
                        push(v, f"{ent.name}.v{i}" if ent.name else "")
        elif mode == "ends":
            for ent in self.entities:
                if isinstance(ent, Seg):
                    push(ent.a, f"{ent.name}.a" if ent.name else "")
                    push(ent.b, f"{ent.name}.b" if ent.name else "")
                elif isinstance(ent, Arc):
                    push(ent.start, f"{ent.name}.pc" if ent.name else "")
                    push(ent.end, f"{ent.name}.pt" if ent.name else "")
                elif isinstance(ent, Polyline2D) and ent.vertices:
                    push(ent.vertices[0], f"{ent.name}.start" if ent.name else "")
                    if not ent.closed:
                        push(ent.vertices[-1], f"{ent.name}.end" if ent.name else "")
        elif mode == "midpoints":
            for ent in self.entities:
                if isinstance(ent, Seg):
                    push(ent.midpoint, f"{ent.name}.mid" if ent.name else code)
                elif isinstance(ent, Arc):
                    push(ent.midpoint, f"{ent.name}.mid" if ent.name else code)
                elif isinstance(ent, Polyline2D):
                    push(ent.point_at(ent.length() / 2.0), f"{ent.name}.mid" if ent.name else code)
        elif mode == "arc_centers":
            for ent in self.entities:
                if isinstance(ent, Arc):
                    push(ent.center, f"{ent.name}.center" if ent.name else code)
                elif isinstance(ent, Polyline2D):
                    for i, (a, b, bulge) in enumerate(ent.segments()):
                        if abs(bulge) >= 1e-15:
                            push(arc_from_bulge(a, b, bulge).center, f"{ent.name}.c{i}" if ent.name else code)
        elif mode == "pc_pt":
            for ent in self.entities:
                if isinstance(ent, Arc):
                    push(ent.start, f"{ent.name}.pc" if ent.name else "PC")
                    push(ent.end, f"{ent.name}.pt" if ent.name else "PT")
                elif isinstance(ent, Polyline2D):
                    for i, (a, b, bulge) in enumerate(ent.segments()):
                        if abs(bulge) >= 1e-15:
                            push(a, f"{ent.name}.pc{i}" if ent.name else "PC")
                            push(b, f"{ent.name}.pt{i}" if ent.name else "PT")
        else:
            raise ValueError(f"unknown stake mode {mode!r}")

        seen: set[tuple[int, int]] = set()
        rows = []
        n = int(first_point)
        for p in raw:
            key = (round(p.x * 1e6), round(p.y * 1e6))
            if key in seen:
                continue
            seen.add(key)
            north, east = self.frame.to_site(p.x, p.y)
            rows.append((n, north, east, z, p.name or code))
            n += 1
        return rows

    def write_dxf(self, path: str | Path, z: float = 0.0) -> Path:
        """R2013 DXF, metres, $INSUNITS=6, ACI colours BYLAYER only (no RGB).

        Straight segments are LINE. Arcs and polylines are LWPOLYLINE at a constant
        elevation, with the DXF bulge on each curved segment, so the arc is exact.
        """
        path = Path(path)
        doc = ezdxf.new("R2013", setup=True)
        doc.header["$INSUNITS"] = 6
        msp = doc.modelspace()
        bylayer = {"color": 256}

        def ensure(layer: str) -> str:
            if not layer:
                layer = "LD-LINE"
            if layer not in doc.layers:
                doc.layers.add(layer, color=_layer_color(layer))
            return layer

        def EN(x: float, y: float) -> tuple[float, float]:
            north, east = self.frame.to_site(x, y)
            return east, north

        for ent in self.entities:
            layer = ensure(getattr(ent, "layer", "") or "LD-LINE")
            if isinstance(ent, Seg):
                out = msp.add_line((*EN(ent.a.x, ent.a.y), z), (*EN(ent.b.x, ent.b.y), z),
                                   dxfattribs={"layer": layer, **bylayer})
            elif isinstance(ent, Arc):
                bulge = ent.bulge
                e1, n1 = EN(ent.start.x, ent.start.y)
                e2, n2 = EN(ent.end.x, ent.end.y)
                out = msp.add_lwpolyline([(e1, n1, bulge), (e2, n2, 0.0)], format="xyb", close=False,
                                         dxfattribs={"layer": layer, "elevation": z, **bylayer})
            elif isinstance(ent, Polyline2D):
                pts = []
                for i, v in enumerate(ent.vertices):
                    east, north = EN(v.x, v.y)
                    bulge = ent.bulges[i] if i < len(ent.bulges) else 0.0
                    pts.append((east, north, bulge))
                if not pts:
                    continue
                out = msp.add_lwpolyline(pts, format="xyb", close=ent.closed,
                                         dxfattribs={"layer": layer, "elevation": z, **bylayer})
            else:
                continue
            trimble_name(out, getattr(ent, "name", ""))
        for p in self.points.values():
            layer = ensure("LD-STAKE")
            east, north = EN(p.x, p.y)
            trimble_name(msp.add_point((east, north, z), dxfattribs={"layer": layer, **bylayer}), p.name)
        doc.saveas(path)
        return path

    def write_csv(self, path: str | Path, mode: str = "vertices", z: float | None = None,
                  first_point: int = 1000, code: str = "PT") -> Path:
        path = Path(path)
        rows = self.stake_points(mode=mode, z=z, first_point=first_point, code=code)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["P", "N", "E", "Z", "Code"])
            for num, north, east, zz, cd in rows:
                w.writerow([num, f"{north:.4f}", f"{east:.4f}", "" if zz is None else f"{zz:.4f}", cd])
        return path


def _layer_color(name: str) -> int:
    table = {
        "LD-LINE": 7,
        "LD-POUR": 3,
        "LD-ARC": 1,
        "LD-OFFSET": 4,
        "LD-EMBED": 5,
        "LD-EMBED-ANCHOR": 1,
        "LD-EMBED-SLEEVE": 5,
        "LD-STAKE": 4,
        "LD-TEXT": 7,
        "LD-POINT": 2,
    }
    if name in table:
        return table[name]
    return 1 + (sum(ord(c) for c in name) % 255)


# ---------------------------------------------------------------- construct


def line(a, b, layer: str = "LD-LINE", name: str = "") -> Seg:
    return Seg(_pt(a), _pt(b), layer, name)


def line_bearing(start, bearing_deg: float, dist_mm: float, layer: str = "LD-LINE", name: str = "") -> Seg:
    """Line of length `dist_mm`. Bearing is clockwise from local +y: dx = d*sin, dy = d*cos."""
    p = _pt(start)
    r = math.radians(bearing_deg)
    end = Pt(p.x + dist_mm * math.sin(r), p.y + dist_mm * math.cos(r))
    return Seg(p, end, layer, name)


def line_turn(base: Seg, angle_deg: float, dist_mm: float, from_end: bool = True, turn: str = "left",
              layer: str | None = None, name: str = "") -> Seg:
    """Turn off `base` and run `dist_mm`.

    `from_end` True starts at `base.b` travelling the same way as `base`. False starts at
    `base.a` as if you had arrived there along `base` (incoming bearing is base + 180).

    `turn`:
        left, right              deflection from the straight-ahead line. Left is
                                 counter-clockwise (bearing decreases). Right increases it.
        interior_left,           the interior angle on that side of the corner. A straight
        interior_right           wall is 180. Deflection = 180 - interior, toward that side.
    """
    kind = turn.lower().replace("-", "_")
    if from_end:
        origin = base.b
        incoming = base.bearing_deg
    else:
        origin = base.a
        incoming = _norm_bearing(base.bearing_deg + 180.0)
    if kind in ("left", "ccw"):
        delta = -float(angle_deg)
    elif kind in ("right", "cw"):
        delta = float(angle_deg)
    elif kind in ("interior_left", "int_left"):
        delta = -(180.0 - float(angle_deg))
    elif kind in ("interior_right", "int_right"):
        delta = 180.0 - float(angle_deg)
    else:
        raise ValueError(f"turn must be left, right, interior_left or interior_right, got {turn!r}")
    return line_bearing(origin, incoming + delta, dist_mm, base.layer if layer is None else layer, name)


def arc_3pt(p1, p2, p3, layer: str = "LD-LINE", name: str = "") -> Arc:
    """Unique arc through three points, from p1 through p2 to p3. Collinear points raise."""
    a, b, c = _pt(p1), _pt(p2), _pt(p3)
    d = 2.0 * (a.x * (b.y - c.y) + b.x * (c.y - a.y) + c.x * (a.y - b.y))
    if abs(d) < 1e-8:
        raise ValueError("three points are collinear")
    a2, b2, c2 = a.x * a.x + a.y * a.y, b.x * b.x + b.y * b.y, c.x * c.x + c.y * c.y
    ux = (a2 * (b.y - c.y) + b2 * (c.y - a.y) + c2 * (a.y - b.y)) / d
    uy = (a2 * (c.x - b.x) + b2 * (a.x - c.x) + c2 * (b.x - a.x)) / d
    centre = Pt(ux, uy)
    radius = dist(centre, a)
    signed = a.x * (b.y - c.y) + b.x * (c.y - a.y) + c.x * (a.y - b.y)
    return Arc(a, c, centre, radius, signed > 0.0, layer, name)


def arc_center(center, radius: float, start_deg: float, end_deg: float, ccw: bool = True,
               layer: str = "LD-LINE", name: str = "") -> Arc:
    """Arc about `center`. Angles are degrees counter-clockwise from local +x (DXF convention)."""
    c = _pt(center)
    r = float(radius)
    if r <= 0:
        raise ValueError("radius must be positive")

    def on(deg: float) -> Pt:
        rad = math.radians(deg)
        return Pt(c.x + r * math.cos(rad), c.y + r * math.sin(rad))

    return Arc(on(start_deg), on(end_deg), c, r, ccw, layer, name)


# ---------------------------------------------------------------- intersect


def intersect_lines(s1: Seg, s2: Seg, infinite: bool = True) -> Pt | None:
    """Intersection of two lines. Parallel and coincident lines return None.

    `infinite` False keeps the hit only when it lies on both finite segments.
    """
    x1, y1, x2, y2 = s1.a.x, s1.a.y, s1.b.x, s1.b.y
    x3, y3, x4, y4 = s2.a.x, s2.a.y, s2.b.x, s2.b.y
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-12:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
    u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / den
    if not infinite and not (-1e-9 <= t <= 1.0 + 1e-9 and -1e-9 <= u <= 1.0 + 1e-9):
        return None
    return Pt(x1 + t * (x2 - x1), y1 + t * (y2 - y1))


def intersect_line_circle(s: Seg, center: Pt, radius: float, infinite: bool = True) -> list[Pt]:
    """0, 1 or 2 hits, ordered along `s` from `a` toward `b`. Tangent returns one point."""
    c = _pt(center)
    radius = float(radius)
    if s.length < EPS:
        if abs(dist(s.a, c) - radius) <= 1e-6:
            return [s.a]
        return []
    ux, uy = s.unit_vec
    fx, fy = s.a.x - c.x, s.a.y - c.y
    bb = 2.0 * (fx * ux + fy * uy)
    cc = fx * fx + fy * fy - radius * radius
    disc = bb * bb - 4.0 * cc
    if disc < -1e-6:
        return []
    root = math.sqrt(max(0.0, disc))
    ts = [(-bb - root) / 2.0, (-bb + root) / 2.0]
    hits: list[Pt] = []
    last_t = None
    for t in ts:
        if not infinite and not (-1e-8 <= t <= s.length + 1e-8):
            continue
        if last_t is not None and abs(t - last_t) < 1e-7:
            continue
        last_t = t
        hits.append(Pt(s.a.x + ux * t, s.a.y + uy * t))
    return hits


def intersect_circles(c1, r1: float, c2, r2: float) -> list[Pt]:
    """0, 1 or 2 hits. Two hits are ordered left then right of c1 -> c2.

    Concentric circles (including identical circles) return no points.
    """
    a, b = _pt(c1), _pt(c2)
    r1, r2 = float(r1), float(r2)
    d = dist(a, b)
    if d < 1e-9:
        return []
    if d > r1 + r2 + 1e-6 or d < abs(r1 - r2) - 1e-6:
        return []
    along = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d)
    h2 = r1 * r1 - along * along
    ux, uy = (b.x - a.x) / d, (b.y - a.y) / d
    px, py = a.x + along * ux, a.y + along * uy
    if h2 <= 1e-8:
        return [Pt(px, py)]
    h = math.sqrt(h2)
    # Left of c1 -> c2 is the +90 CCW normal (-uy, ux).
    left = Pt(px + (-uy) * h, py + ux * h)
    right = Pt(px + uy * h, py + (-ux) * h)
    return [left, right]


# ---------------------------------------------------------------- modify


def offset_seg(s: Seg, dist_mm: float, side: str = "left") -> Seg:
    """Parallel segment. `left` is +90 degrees counter-clockwise from a -> b; `right` is the other way."""
    if s.length < EPS:
        raise ValueError("zero-length segment")
    kind = side.lower()
    ux, uy = s.unit_vec
    if kind == "left":
        nx, ny = _left_normal(ux, uy)
    elif kind == "right":
        nx, ny = -_left_normal(ux, uy)[0], -_left_normal(ux, uy)[1]
    else:
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    d = float(dist_mm)
    # New geometry: do not reuse the source point names (those points did not move).
    return Seg(Pt(s.a.x + nx * d, s.a.y + ny * d), Pt(s.b.x + nx * d, s.b.y + ny * d), s.layer, s.name)


def offset_polyline(poly: Polyline2D, dist_mm: float, side: str = "out", join: str = "miter",
                    mitre_limit: float = 5.0, max_sagitta_mm: float = 0.5) -> Polyline2D:
    """Offset a polyline.

    Closed rings with side `out` / `in` use a polygon buffer (positive expands the ring).
    Open polylines, and closed rings with side `left` / `right`, use `offset_curve`.
    Positive is to the left of the vertex order. For an open polyline, `out` means left
    and `in` means right.

    Arc bulges are chorded to `max_sagitta_mm` first. The offset is returned as straight
    segments (bulge 0); a circular offset is not re-fit to one bulge.
    """
    kind = side.lower()
    if join.lower() not in _JOIN:
        raise ValueError(f"join must be miter, round or bevel, got {join!r}")
    js = _JOIN[join.lower()]
    if poly.closed and kind in ("out", "in"):
        geom = poly.to_shapely(max_sagitta_mm)
        if geom.geom_type != "Polygon":
            raise ValueError("closed polyline did not form a polygon")
        if not geom.exterior.is_ccw:
            geom = Polygon(list(geom.exterior.coords)[::-1])
        grown = geom.buffer(float(dist_mm) if kind == "out" else -float(dist_mm),
                            join_style=js, mitre_limit=float(mitre_limit))
        if grown.is_empty or grown.geom_type != "Polygon":
            raise ValueError("offset collapsed the loop")
        return _polyline_from_coords(list(grown.exterior.coords), True, poly.layer, poly.name)
    signed = float(dist_mm)
    if kind in ("right", "in"):
        signed = -signed
    elif kind not in ("left", "out"):
        raise ValueError(f"side must be out, in, left or right, got {side!r}")
    geom = poly.to_shapely(max_sagitta_mm)
    if geom.geom_type == "Polygon":
        geom = LineString(geom.exterior.coords)
    shifted = geom.offset_curve(signed, join_style=js, mitre_limit=float(mitre_limit))
    if shifted.is_empty:
        raise ValueError("offset is empty")
    if shifted.geom_type == "MultiLineString":
        shifted = max(shifted.geoms, key=lambda g: g.length)
    if shifted.geom_type != "LineString":
        raise ValueError(f"offset returned {shifted.geom_type}")
    return _polyline_from_coords(list(shifted.coords), False, poly.layer, poly.name)


def _polyline_from_coords(coords, closed: bool, layer: str, name: str) -> Polyline2D:
    pts = [Pt(float(x), float(y)) for x, y, *_ in coords]
    cleaned = [pts[0]] if pts else []
    for p in pts[1:]:
        if dist(p, cleaned[-1]) > 1e-6:
            cleaned.append(p)
    if closed and len(cleaned) >= 2 and dist(cleaned[0], cleaned[-1]) <= 1e-6:
        cleaned = cleaned[:-1]
    if len(cleaned) < (3 if closed else 2):
        raise ValueError("offset has too few points")
    return Polyline2D(cleaned, [], closed, layer, name)


def _corner_travel(s1: Seg, s2: Seg) -> tuple[Pt, Pt, Pt, tuple[float, float], tuple[float, float]]:
    """Shared corner of two lines: vertex, far end of s1, far end of s2, unit in, unit out.

    Travel runs from s1's free end toward the corner, then away along s2. The returned
    units follow that travel even if a stored segment points the other way.
    """
    vertex = intersect_lines(s1, s2, infinite=True)
    if vertex is None:
        raise ValueError("lines are parallel")
    if dist(s1.a, vertex) <= dist(s1.b, vertex):
        far1 = s1.b
    else:
        far1 = s1.a
    if dist(s2.a, vertex) <= dist(s2.b, vertex):
        far2 = s2.b
    else:
        far2 = s2.a
    if dist(far1, vertex) < EPS or dist(far2, vertex) < EPS:
        raise ValueError("zero-length segment")
    u_in = _unit(vertex.x - far1.x, vertex.y - far1.y)
    u_out = _unit(far2.x - vertex.x, far2.y - vertex.y)
    return vertex, far1, far2, u_in, u_out


def _turn_ccw(u_in: tuple[float, float], u_out: tuple[float, float]) -> float:
    """Signed turn in radians, counter-clockwise positive, from the incoming direction to the outgoing."""
    cross = u_in[0] * u_out[1] - u_in[1] * u_out[0]
    dot = u_in[0] * u_out[0] + u_in[1] * u_out[1]
    return math.atan2(cross, dot)


def fillet(s1: Seg, s2: Seg, radius_mm: float, layer: str | None = None) -> tuple[Seg, Arc, Seg]:
    """Round the corner where s1 meets s2. Returns (trimmed s1, arc, trimmed s2) in travel order.

    The arc is tangent at PC and PT. Raises ValueError when the lines are parallel or the
    radius does not fit on the two legs.
    """
    radius = float(radius_mm)
    if radius <= 0:
        raise ValueError("radius must be positive")
    vertex, far1, far2, u_in, u_out = _corner_travel(s1, s2)
    turn = _turn_ccw(u_in, u_out)
    if abs(turn) < 1e-8 or abs(abs(turn) - math.pi) < 1e-8:
        raise ValueError("lines are parallel")
    tangent = radius * math.tan(abs(turn) / 2.0)
    if dist(far1, vertex) < tangent - 1e-6 or dist(far2, vertex) < tangent - 1e-6:
        raise ValueError("radius does not fit")
    pc = Pt(vertex.x - u_in[0] * tangent, vertex.y - u_in[1] * tangent)
    pt = Pt(vertex.x + u_out[0] * tangent, vertex.y + u_out[1] * tangent)
    if turn > 0:
        nx, ny = _left_normal(*u_in)
        ccw = True
    else:
        lx, ly = _left_normal(*u_in)
        nx, ny = -lx, -ly
        ccw = False
    centre = Pt(pc.x + nx * radius, pc.y + ny * radius)
    use = s1.layer if layer is None else layer
    arc_name = f"{s1.name}-{s2.name}-fillet" if s1.name and s2.name else (s1.name or s2.name or "fillet")
    return (
        Seg(far1, pc, s1.layer, s1.name),
        Arc(pc, pt, centre, radius, ccw, use, arc_name),
        Seg(pt, far2, s2.layer, s2.name),
    )


def chamfer(s1: Seg, s2: Seg, d1_mm: float, d2_mm: float | None = None) -> tuple[Seg, Seg, Seg]:
    """Cut d1 back along s1 and d2 along s2 and join the cuts. Returns (trimmed s1, chamfer, trimmed s2).

    `d2_mm` defaults to `d1_mm`. Raises ValueError when the lines are parallel or a cut is longer than the leg.
    """
    d1 = float(d1_mm)
    d2 = d1 if d2_mm is None else float(d2_mm)
    if d1 < 0 or d2 < 0:
        raise ValueError("chamfer distance must be >= 0")
    vertex, far1, far2, u_in, u_out = _corner_travel(s1, s2)
    turn = _turn_ccw(u_in, u_out)
    if abs(turn) < 1e-8 or abs(abs(turn) - math.pi) < 1e-8:
        raise ValueError("lines are parallel")
    if dist(far1, vertex) < d1 - 1e-6 or dist(far2, vertex) < d2 - 1e-6:
        raise ValueError("chamfer does not fit")
    p1 = Pt(vertex.x - u_in[0] * d1, vertex.y - u_in[1] * d1)
    p2 = Pt(vertex.x + u_out[0] * d2, vertex.y + u_out[1] * d2)
    return Seg(far1, p1, s1.layer, s1.name), Seg(p1, p2, s1.layer, "chamfer"), Seg(p2, far2, s2.layer, s2.name)


def trim(target: Seg, cutter: Seg, keep_side: str = "start") -> Seg:
    """Cut `target` at its intersection with `cutter` and keep the start side or the end side."""
    hit = intersect_lines(target, cutter, infinite=True)
    if hit is None:
        raise ValueError("lines are parallel")
    # The cutter must actually cross the infinite target; the hit may lie off the finite cutter
    # only when the cutter segment itself contains it. Require the hit on the cutter segment.
    on_cutter = intersect_lines(target, cutter, infinite=False)
    if on_cutter is None:
        # Allow a cutter that is a long line stored short: if the infinite hit falls on the
        # cutter's infinite line we already know it does. Require it on the finite cutter.
        raise ValueError("cutter does not cross the target")
    if keep_side == "start":
        return Seg(target.a, on_cutter, target.layer, target.name)
    if keep_side == "end":
        return Seg(on_cutter, target.b, target.layer, target.name)
    raise ValueError(f"keep_side must be 'start' or 'end', got {keep_side!r}")


def extend(target: Seg, boundary: Seg, end: str = "end") -> Seg:
    """Lengthen (or shorten) one end of `target` to the infinite `boundary` line."""
    hit = intersect_lines(target, boundary, infinite=True)
    if hit is None:
        raise ValueError("lines are parallel")
    if end == "end":
        return Seg(target.a, hit, target.layer, target.name)
    if end == "start":
        return Seg(hit, target.b, target.layer, target.name)
    raise ValueError(f"end must be 'start' or 'end', got {end!r}")


def _length_of(entity) -> float:
    if isinstance(entity, Seg):
        return entity.length
    if isinstance(entity, Arc):
        return entity.arc_length
    if isinstance(entity, Polyline2D):
        return entity.length()
    raise TypeError(f"cannot measure {type(entity).__name__}")


def _point_at_dist(entity, dist_mm: float) -> Pt:
    if isinstance(entity, Seg):
        return entity.point_at(dist_mm)
    if isinstance(entity, Arc):
        span = entity.arc_length
        if span < EPS:
            return entity.start
        return entity.point_at_frac(dist_mm / span)
    if isinstance(entity, Polyline2D):
        return entity.point_at(dist_mm)
    raise TypeError(f"cannot measure {type(entity).__name__}")


def _end_point(entity) -> Pt:
    if isinstance(entity, Seg):
        return entity.b
    if isinstance(entity, Arc):
        return entity.end
    if isinstance(entity, Polyline2D):
        if entity.closed:
            return entity.vertices[0]
        return entity.vertices[-1]
    raise TypeError


def divide(entity: Seg | Arc | Polyline2D, n: int) -> list[Pt]:
    """`n + 1` points, including both ends, equally spaced along the length (arc length for curves)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    span = _length_of(entity)
    return [_point_at_dist(entity, span * i / n) for i in range(n + 1)]


def station(entity: Seg | Arc | Polyline2D, step_mm: float, include_end: bool = True) -> list[tuple[float, Pt]]:
    """(station mm, point) every `step_mm` from the start. The end station is included by default."""
    step = float(step_mm)
    if step <= 0:
        raise ValueError("step_mm must be positive")
    span = _length_of(entity)
    out: list[tuple[float, Pt]] = []
    dist_mm = 0.0
    while dist_mm < span - 1e-8:
        out.append((dist_mm, _point_at_dist(entity, dist_mm)))
        dist_mm += step
    if include_end and (not out or abs(out[-1][0] - span) > 1e-6):
        out.append((span, _end_point(entity)))
    return out


def _reflect(p: Pt, axis: Seg) -> Pt:
    if axis.length < EPS:
        raise ValueError("zero-length segment")
    ux, uy = axis.unit_vec
    dx, dy = p.x - axis.a.x, p.y - axis.a.y
    along = dx * ux + dy * uy
    fx, fy = axis.a.x + along * ux, axis.a.y + along * uy
    return Pt(2.0 * fx - p.x, 2.0 * fy - p.y, p.name)


def _rotate_pt(p: Pt, center: Pt, angle_deg: float) -> Pt:
    rad = math.radians(angle_deg)
    dx, dy = p.x - center.x, p.y - center.y
    c, s = math.cos(rad), math.sin(rad)
    return Pt(center.x + dx * c - dy * s, center.y + dx * s + dy * c, p.name)


def _translate_pt(p: Pt, dx: float, dy: float) -> Pt:
    return Pt(p.x + dx, p.y + dy, p.name)


def mirror(entity, axis: Seg):
    """Reflect through the infinite line of `axis`. Arcs reverse hand (bulge sign flips)."""
    if isinstance(entity, Pt):
        return _reflect(entity, axis)
    if isinstance(entity, Seg):
        return Seg(_reflect(entity.a, axis), _reflect(entity.b, axis), entity.layer, entity.name)
    if isinstance(entity, Arc):
        return Arc(_reflect(entity.start, axis), _reflect(entity.end, axis), _reflect(entity.center, axis),
                   entity.radius, not entity.ccw, entity.layer, entity.name)
    if isinstance(entity, Polyline2D):
        return Polyline2D([_reflect(p, axis) for p in entity.vertices], [-b for b in entity.bulges],
                          entity.closed, entity.layer, entity.name)
    if isinstance(entity, (list, tuple)):
        return [mirror(e, axis) for e in entity]
    raise TypeError(f"cannot mirror {type(entity).__name__}")


def rotate(entity, center: Pt, angle_deg: float):
    """Rotate counter-clockwise about `center` (math angles, not survey bearings). Bulge is unchanged."""
    c = _pt(center)

    def rp(p: Pt) -> Pt:
        return _rotate_pt(p, c, angle_deg)

    if isinstance(entity, Pt):
        return rp(entity)
    if isinstance(entity, Seg):
        return Seg(rp(entity.a), rp(entity.b), entity.layer, entity.name)
    if isinstance(entity, Arc):
        return Arc(rp(entity.start), rp(entity.end), rp(entity.center), entity.radius, entity.ccw,
                   entity.layer, entity.name)
    if isinstance(entity, Polyline2D):
        return Polyline2D([rp(p) for p in entity.vertices], list(entity.bulges), entity.closed, entity.layer, entity.name)
    if isinstance(entity, (list, tuple)):
        return [rotate(e, c, angle_deg) for e in entity]
    raise TypeError(f"cannot rotate {type(entity).__name__}")


def _translate(entity, dx: float, dy: float):
    def tp(p: Pt) -> Pt:
        return _translate_pt(p, dx, dy)

    if isinstance(entity, Pt):
        return tp(entity)
    if isinstance(entity, Seg):
        return Seg(tp(entity.a), tp(entity.b), entity.layer, entity.name)
    if isinstance(entity, Arc):
        return Arc(tp(entity.start), tp(entity.end), tp(entity.center), entity.radius, entity.ccw,
                   entity.layer, entity.name)
    if isinstance(entity, Polyline2D):
        return Polyline2D([tp(p) for p in entity.vertices], list(entity.bulges), entity.closed, entity.layer, entity.name)
    raise TypeError(f"cannot translate {type(entity).__name__}")


def array_linear(entity, count: int, dx: float, dy: float) -> list:
    """`count` copies. The first is the original; each step adds (dx, dy) millimetres."""
    if count < 1:
        raise ValueError("count must be >= 1")
    return [_translate(entity, i * dx, i * dy) for i in range(count)]


def array_grid(entity, nx: int, ny: int, dx: float, dy: float) -> list:
    """`nx` by `ny` copies, row-major, x fastest. (0, 0) is the original."""
    if nx < 1 or ny < 1:
        raise ValueError("nx and ny must be >= 1")
    return [_translate(entity, i * dx, j * dy) for j in range(ny) for i in range(nx)]


@dataclass
class _Edge:
    a: Pt
    b: Pt
    bulge: float
    layer: str
    name: str


def _as_edges(entity) -> list[_Edge]:
    if isinstance(entity, Seg):
        return [_Edge(entity.a, entity.b, 0.0, entity.layer, entity.name)]
    if isinstance(entity, Arc):
        return [_Edge(entity.start, entity.end, entity.bulge, entity.layer, entity.name)]
    if isinstance(entity, Polyline2D):
        return [_Edge(a, b, bulge, entity.layer, entity.name) for a, b, bulge in entity.segments()]
    raise TypeError(f"cannot chain {type(entity).__name__}")


def _reverse_edge(e: _Edge) -> _Edge:
    return _Edge(e.b, e.a, -e.bulge, e.layer, e.name)


def join_close(segments: list, tol_mm: float = 0.5) -> tuple[Polyline2D, float]:
    """Chain unordered segments and arcs that meet within `tol_mm`.

    Returns the polyline (bulges kept, reversed when an arc is flipped) and the gap in
    millimetres between the end of the chain and its start. The ring is flagged closed
    when that gap is within tolerance. Raises ValueError if a piece does not meet the chain.
    """
    edges: list[_Edge] = []
    for ent in segments:
        edges.extend(_as_edges(ent))
    if not edges:
        return Polyline2D([], [], False), 0.0
    used = [False] * len(edges)
    chain = [edges[0]]
    used[0] = True

    def take_append() -> bool:
        end = chain[-1].b
        for i, e in enumerate(edges):
            if used[i]:
                continue
            if dist(e.a, end) <= tol_mm:
                piece = e
            elif dist(e.b, end) <= tol_mm:
                piece = _reverse_edge(e)
            else:
                continue
            used[i] = True
            chain.append(piece)
            return True
        return False

    def take_prepend() -> bool:
        start = chain[0].a
        for i, e in enumerate(edges):
            if used[i]:
                continue
            if dist(e.b, start) <= tol_mm:
                piece = e
            elif dist(e.a, start) <= tol_mm:
                piece = _reverse_edge(e)
            else:
                continue
            used[i] = True
            chain.insert(0, piece)
            return True
        return False

    while take_append() or take_prepend():
        pass
    left = sum(1 for u in used if not u)
    if left:
        raise ValueError(f"{left} segments do not connect within {tol_mm:g} mm")
    gap = dist(chain[-1].b, chain[0].a)
    closed = gap <= tol_mm
    layer = chain[0].layer
    name = chain[0].name
    if closed:
        return Polyline2D([e.a for e in chain], [e.bulge for e in chain], True, layer, name), gap
    verts = [e.a for e in chain] + [chain[-1].b]
    bulges = [e.bulge for e in chain]
    return Polyline2D(verts, bulges, False, layer, name), gap


# ---------------------------------------------------------------- queries


def dist(a, b) -> float:
    ax, ay = _xy(a)
    bx, by = _xy(b)
    return math.hypot(bx - ax, by - ay)


def angle_deg(a, vertex, c) -> float:
    """Interior angle at `vertex` between `a` and `c`, in degrees, in [0, 180]."""
    vx, vy = _xy(vertex)
    ax, ay = _xy(a)
    cx, cy = _xy(c)
    v1x, v1y = ax - vx, ay - vy
    v2x, v2y = cx - vx, cy - vy
    n1, n2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
    if n1 < EPS or n2 < EPS:
        raise ValueError("zero-length segment")
    cosv = (v1x * v2x + v1y * v2y) / (n1 * n2)
    cosv = max(-1.0, min(1.0, cosv))
    return math.degrees(math.acos(cosv))


def perp_dist(p, s: Seg, infinite: bool = False) -> tuple[float, Pt]:
    """Perpendicular distance in mm and the foot of the perpendicular.

    `infinite` False clamps the foot to the finite segment. The distance is unsigned.
    """
    pt = _pt(p)
    dx, dy = s.b.x - s.a.x, s.b.y - s.a.y
    L2 = dx * dx + dy * dy
    if L2 < EPS * EPS:
        return dist(pt, s.a), s.a
    t = ((pt.x - s.a.x) * dx + (pt.y - s.a.y) * dy) / L2
    if not infinite:
        t = min(1.0, max(0.0, t))
    foot = Pt(s.a.x + t * dx, s.a.y + t * dy)
    return dist(pt, foot), foot


def closure_gap(entities) -> float:
    """Closing gap in mm.

    A closed polyline is 0. A sequence that meets end to end (in any order, within 0.5 mm)
    reports the gap of that chain. Pieces that do not meet are measured in the order given.
    """
    if isinstance(entities, Polyline2D):
        return entities.closure_gap_mm()
    if isinstance(entities, (Seg, Arc)):
        entities = [entities]
    else:
        entities = list(entities)
    try:
        _poly, gap = join_close(entities, tol_mm=0.5)
        return gap
    except ValueError:
        edges: list[_Edge] = []
        for ent in entities:
            edges.extend(_as_edges(ent))
        if not edges:
            return 0.0
        chain = [edges[0]]
        for e in edges[1:]:
            if dist(e.a, chain[-1].b) <= dist(e.b, chain[-1].b):
                chain.append(e)
            else:
                chain.append(_reverse_edge(e))
        return dist(chain[-1].b, chain[0].a)
