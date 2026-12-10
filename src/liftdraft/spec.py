"""Read a lift spec (TOML) into a model: grids, pours, embeds, joints, and the checks cited from the sheet.

Plan units are millimetres in the drawing's local grid frame (x along the lettered grids, y along the numbered
ones, as drawn). Elevations are metres. Site coordinates come from [site].

The spec says WHAT the drawing says (dimensions, offsets, elevations), with a `sheet` id for every number that
came off the sheet. Code computes the geometry; nobody types coordinates.
"""
from __future__ import annotations

import math
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from .expr import SpecError, evaluate

# ---------------------------------------------------------------- model


@dataclass
class Plane:
    """z = z0 + gx*(x - x0) + gy*(y - y0); gx, gy in metres per millimetre."""

    z0: float
    x0: float = 0.0
    y0: float = 0.0
    gx: float = 0.0
    gy: float = 0.0

    def z(self, x: float, y: float) -> float:
        return self.z0 + self.gx * (x - self.x0) + self.gy * (y - self.y0)

    def grade_pct(self, bearing_axis: str) -> float:
        """Grade in % along +x or +y (negative = falling)."""
        return (self.gx if bearing_axis == "x" else self.gy) * 1000.0 * 100.0


@dataclass
class Pour:
    name: str
    vertices: list[tuple[str, float, float]]  # (vertex name, x, y)
    toc_spec: object = None
    toc: Plane | None = None
    note: str = ""
    holes: list[list[tuple[str, float, float]]] = field(default_factory=list)
    bot_spec: object = None
    bot: Plane | None = None
    thickness_mm: float | None = None
    layer: str = "LD-POUR"
    color: int | None = None  # ACI 1..255; None keeps the default for that layer
    code: str = ""  # stake-code stem when a bottom exists (FTG-US / FTG-TO)
    group: str = ""  # shared group may meet at 0 mm (monolithic / stepped)
    bulges: list[float] = field(default_factory=list)  # DXF bulge leaving each outline vertex
    extras: dict[str, tuple[float, float]] = field(default_factory=dict)  # v_pc, v_center, ...
    fillets: list = field(default_factory=list)  # {corner, radius, center}
    to_vertices: list | None = None  # battered top outline, local mm
    batter_hv: float | None = None
    batter_direction: str = "in"
    tolerance: object = None
    tol: Tol | None = None

    @property
    def polygon(self) -> Polygon:
        holes = [[(x, y) for _, x, y in h] for h in self.holes]
        if not any(abs(b) > 1e-12 for b in (self.bulges or [])):
            return Polygon([(x, y) for _, x, y in self.vertices], holes)
        from .cad import Polyline2D, Pt
        shell = Polyline2D([Pt(x, y) for _, x, y in self.vertices], list(self.bulges), True).to_shapely(0.5)
        if holes:
            return Polygon(list(shell.exterior.coords), holes)
        return shell

    def vertex(self, name: str) -> tuple[float, float]:
        for n, x, y in self.vertices:
            if n == name:
                return x, y
        for h in self.holes:
            for n, x, y in h:
                if n == name:
                    return x, y
        if name in self.extras:
            return self.extras[name]
        if self.to_vertices:
            for n, x, y in self.to_vertices:
                if n == name:
                    return x, y
        raise SpecError(f"pour {self.name} has no vertex {name!r} (has {', '.join(n for n, _, _ in self.vertices)})")


@dataclass
class Embed:
    name: str
    kind: str  # anchor | sleeve | point
    x: float
    y: float
    dia: float = 0.0
    top: float | None = None  # absolute elevation (m)
    proj: float | None = None  # mm above TOC
    min_edge: float = 0.0
    pour: str | None = None
    group: str = ""
    x2: float | None = None  # far end of a horizontal sleeve, pipe or rail
    y2: float | None = None
    cl_z: float | None = None  # centreline (a rail: top of rail) at the start
    invert: float | None = None
    cl_z2: float | None = None  # at the far end; None = level
    size: tuple[float, float] | None = None  # plate: width along its x, length along its y (mm)
    rotate: float = 0.0  # plate / pattern: degrees counter-clockwise from local +x
    stake_every: float | None = None  # linear embed: stake points every this many mm along it
    tolerance: object = None  # class name or table, resolved to `tol`
    tol: Tol | None = None

    @property
    def z_end(self) -> float | None:
        return self.cl_z2 if self.cl_z2 is not None else self.cl_z

    @property
    def length(self) -> float:
        return math.hypot(self.x2 - self.x, self.y2 - self.y) if self.x2 is not None else 0.0

    def plate_corners(self) -> list[tuple[float, float]]:
        """Plate outline, counter-clockwise, centred on (x, y)."""
        w, l = self.size or (0.0, 0.0)
        c, s = math.cos(math.radians(self.rotate)), math.sin(math.radians(self.rotate))
        return [(self.x + u * c - v * s, self.y + u * s + v * c)
                for u, v in ((-w / 2, -l / 2), (w / 2, -l / 2), (w / 2, l / 2), (-w / 2, l / 2))]


@dataclass
class Tol:
    """Setting-out tolerance, millimetres, plus or minus.

    `h` is radial in plan. `along` / `across` split plan error on an axis (a gate guide's line, a
    rail): `axis_deg` is that axis, counter-clockwise from local +x. `v` is vertical. `relative`
    applies within a group after the group is best-fitted as a whole (an anchor template: the
    bolts must sit right relative to each other, the template as a whole has `h`).
    """

    name: str = ""
    h: float | None = None
    along: float | None = None
    across: float | None = None
    axis_deg: float | None = None
    v: float | None = None
    relative: float | None = None

    def label(self) -> str:
        """Short text for a stake code, e.g. "H3 V2", "A5 X2 V2 R1"."""
        parts = []
        if self.h is not None:
            parts.append(f"H{self.h:g}")
        if self.along is not None:
            parts.append(f"A{self.along:g}")
        if self.across is not None:
            parts.append(f"X{self.across:g}")
        if self.v is not None:
            parts.append(f"V{self.v:g}")
        if self.relative is not None:
            parts.append(f"R{self.relative:g}")
        return " ".join(parts)


@dataclass
class Opening:
    """A window, door, notch or blind pocket in one face of a host pour.

    Plan: the face runs from host corner `face[0]` to `face[1]`. The near jamb is `along` mm from
    face[0], the far jamb `width` mm further. `a`, `b` are the jambs on that face; `d`, `c` the
    same jambs on the back (through the wall) or `depth` mm in (a blind pocket). Elevations are
    metres: `sill` and `head`, either of which can be the host's bot/toc (a notch).
    """

    name: str
    pour: str
    face: tuple[str, str]
    along: float
    width: float
    depth: float | None  # None = through
    sill_spec: object
    head_spec: object
    height: float | None = None  # mm, instead of head
    min_edge: float = 0.0
    layer: str = "LD-OPENING"
    color: int = 6
    code: str = ""
    query: str = ""
    corners: dict[str, tuple[float, float]] = field(default_factory=dict)  # a, b, c, d
    face_len: float = 0.0
    thickness: tuple[float, float] = (0.0, 0.0)  # host thickness behind a and b, mm
    sill: float = 0.0
    head: float = 0.0
    sill_cut: float = 0.0  # what the section subtracts (past the concrete for a notch)
    head_cut: float = 0.0
    notch_top: bool = False
    notch_bottom: bool = False
    tolerance: object = None
    tol: Tol | None = None

    @property
    def footprint(self) -> Polygon:
        return Polygon([self.corners[k] for k in "abcd"])


@dataclass
class EdgeAngle:
    """An L angle cast into a trench's rebate: the grate seat.

    Plan: `outer` is the back of the vertical leg (the rebate's outer face, where the angle's top
    sits flush with the slab), `nose` is the inner edge of the horizontal leg (the channel edge).
    Elevations follow the slab top: top = TOC, seat = TOC - rebate depth.
    """

    name: str  # T1.A1
    edge: tuple[str, str]  # the channel corners it runs along
    outer: tuple[tuple[float, float], tuple[float, float]]
    nose: tuple[tuple[float, float], tuple[float, float]]
    tol: Tol | None = None

    @property
    def axis_deg(self) -> float:
        (x0, y0), (x1, y1) = self.outer
        return math.degrees(math.atan2(y1 - y0, x1 - x0))

    @property
    def length(self) -> float:
        (x0, y0), (x1, y1) = self.outer
        return math.hypot(x1 - x0, y1 - y0)


@dataclass
class Recess:
    """A trench, sump or pocket cut down into the top of a pour, with its own (sloping) floor."""

    name: str
    pours: list[str]  # the pour(s) it is cut into; a trench may cross a joint between falls
    vertices: list[tuple[str, float, float]]
    floor_spec: object
    floor: Plane | None = None
    min_cover: float = 0.0  # mm of concrete under the floor
    layer: str = "LD-RECESS"
    color: int = 5
    code: str = "RCS"
    query: str = ""
    tolerance: object = None
    tol: Tol | None = None
    rebate_width: float = 0.0  # mm: the grate ledge, outward from the channel edge
    rebate_depth: float = 0.0  # mm below the slab top
    rebate_edges: list[tuple[str, str]] = field(default_factory=list)
    rebate_strips: list[Polygon] = field(default_factory=list)
    angle_raw: object = None
    angles: list[EdgeAngle] = field(default_factory=list)
    angle_stake_every: float | None = None
    angle_code: str = "ANGLE"

    @property
    def polygon(self) -> Polygon:
        return Polygon([(x, y) for _, x, y in self.vertices])

    @property
    def rebate(self) -> Polygon | None:
        """The grate ledge in plan (outside the channel), or None."""
        if not self.rebate_strips:
            return None
        return unary_union(self.rebate_strips).difference(self.polygon)

    @property
    def footprint(self) -> Polygon:
        """Channel plus rebate: everything cut out of the slab top."""
        return self.polygon if not self.rebate_strips else unary_union([self.polygon, *self.rebate_strips])

    def on_rebated_edge(self, x: float, y: float, tol: float = 0.5) -> bool:
        from shapely.geometry import LineString
        c = self.corners
        return any(LineString([c[a], c[b]]).distance(Point(x, y)) <= tol for a, b in self.rebate_edges)

    @property
    def corners(self) -> dict[str, tuple[float, float]]:
        return {n: (x, y) for n, x, y in self.vertices}

    @property
    def pour(self) -> str:
        return self.pours[0]


def recess_pieces(lift: "Lift", r: Recess) -> list[tuple[Pour, Polygon]]:
    """The part of the recess inside each of its pours."""
    out = []
    for pn in r.pours:
        p = lift.pour(pn)
        piece = r.polygon.intersection(p.polygon)
        for g in getattr(piece, "geoms", [piece]):
            if g.geom_type == "Polygon" and g.area > 1.0:
                out.append((p, g))
    return out


def recess_ring(lift: "Lift", r: Recess) -> list[tuple[float, float]]:
    """The outline, with a point added wherever an edge crosses into another of its pours.

    Each pour's top is its own plane, so the top edge of a trench that crosses a valley bends
    at the joint; without the extra point a 3D polyline would cut straight across.
    """
    from shapely.geometry import LineString
    pts = [(x, y) for _, x, y in r.vertices]
    out = []
    for i, a in enumerate(pts):
        b = pts[(i + 1) % len(pts)]
        out.append(a)
        if len(r.pours) < 2:
            continue
        edge = LineString([a, b])
        hits = []
        for pn in r.pours:
            inter = edge.intersection(lift.pour(pn).polygon.boundary)
            for g in getattr(inter, "geoms", [inter]):
                if g.geom_type == "Point":
                    d = edge.project(g)
                    if 0.5 < d < edge.length - 0.5:
                        hits.append((d, (g.x, g.y)))
        for _d, q in sorted(set(hits)):
            out.append(q)
    return out


def recess_top(lift: "Lift", r: Recess, x: float, y: float, seat: bool = True) -> float | None:
    """Where the channel's wall stops at a plan point: the slab top, or the grate seat on a rebated edge."""
    z = slab_top(lift, r, x, y)
    if z is not None and seat and r.rebate_depth and r.on_rebated_edge(x, y):
        z -= r.rebate_depth / 1000.0
    return z


def slab_top(lift: "Lift", r: Recess, x: float, y: float) -> float | None:
    """TOC at a plan point, from whichever of the recess's pours is there."""
    pt = Point(x, y)
    for pn in r.pours:
        p = lift.pour(pn)
        if p.toc is not None and p.polygon.buffer(0.5).contains(pt):
            return p.toc.z(x, y)
    return None


def bent_line(lift: "Lift", r: Recess, a: tuple[float, float], b: tuple[float, float]) -> list[tuple[float, float]]:
    """a -> b with a point added wherever it crosses from one of the recess's pours into another."""
    from shapely.geometry import LineString
    out = [a]
    if len(r.pours) > 1:
        edge = LineString([a, b])
        hits = []
        for pn in r.pours:
            inter = edge.intersection(lift.pour(pn).polygon.boundary)
            for g in getattr(inter, "geoms", [inter]):
                if g.geom_type == "Point":
                    d = edge.project(g)
                    if 0.5 < d < edge.length - 0.5:
                        hits.append((d, (g.x, g.y)))
        out += [q for _d, q in sorted(set(hits))]
    return out + [b]


@dataclass
class Joint:
    a: str
    b: str
    width: float
    sheet: list[str] = field(default_factory=list)
    unit: str = "mm"


@dataclass
class Ref:
    """A dimension end: a point, a grid line, a pour elevation (bot / toc), or a named level."""

    label: str
    x: float | None
    y: float | None
    z: float | None = None
    pour: str | None = None
    surface: str | None = None  # bot | toc, evaluated when the planes exist
    vertex: str | None = None


@dataclass
class DimCheck:
    value: float
    a: Ref
    b: Ref
    axis: str  # x | y | aligned
    sheet: list[str]
    tol: float
    query: str = ""
    note: str = ""
    unit: str = "mm"


@dataclass
class ElevCheck:
    value: float
    at: Ref | None
    pour: str | None
    of: str  # toc | bot | top | a [levels] name
    sheet: list[str]
    tol: float
    query: str = ""
    embed: str | None = None


@dataclass
class GradeCheck:
    pour: str
    axis: str
    value: float  # percent, signed (+ rising toward +axis)
    sheet: list[str]
    tol: float
    query: str = ""
    note: str = ""


@dataclass
class GivenCheck:
    """A number used directly as an input (bolt diameter, projection): check the model carries what the sheet says."""

    embed: str  # embed name or pattern group
    attr: str  # dia | proj
    value: float
    sheet: list[str]
    query: str = ""
    unit: str = "mm"


@dataclass
class TieCheck:
    at: Ref
    N: float
    E: float
    sheet: list[str]
    tol: float  # mm
    query: str = ""


@dataclass
class AngleCheck:
    value: float  # degrees
    a: Ref
    vertex: Ref
    b: Ref
    sheet: list[str]
    tol: float = 0.05
    query: str = ""


@dataclass
class RadiusCheck:
    value: float  # millimetres, after the unit scale
    pour: str | None
    corner: str | None
    arc: str | None
    sheet: list[str]
    tol: float
    query: str = ""
    unit: str = "mm"


@dataclass
class BatterCheck:
    value: float  # horizontal per vertical (1H:8V is 0.125)
    pour: str
    sheet: list[str]
    tol: float = 0.005
    query: str = ""


@dataclass
class Site:
    ox: float = 0.0
    oy: float = 0.0
    N0: float = 0.0
    E0: float = 0.0
    bearing_deg: float = 0.0  # grid bearing of local +y

    def to_site(self, x: float, y: float) -> tuple[float, float]:
        """local mm -> (N, E) metres."""
        r = math.radians(self.bearing_deg)
        dx, dy = x - self.ox, y - self.oy
        E = self.E0 + (dx * math.cos(r) + dy * math.sin(r)) / 1000.0
        N = self.N0 + (-dx * math.sin(r) + dy * math.cos(r)) / 1000.0
        return N, E

    def to_local(self, N: float, E: float) -> tuple[float, float]:
        """(N, E) metres -> local mm. Inverse of `to_site`."""
        r = math.radians(self.bearing_deg)
        de, dn = (E - self.E0) * 1000.0, (N - self.N0) * 1000.0
        return self.ox + de * math.cos(r) - dn * math.sin(r), self.oy + de * math.sin(r) + dn * math.cos(r)

    def local_delta(self, dN_mm: float, dE_mm: float) -> tuple[float, float]:
        """A small (dN, dE) on the ground in mm, as (dx, dy) in the local frame."""
        r = math.radians(self.bearing_deg)
        return dE_mm * math.cos(r) - dN_mm * math.sin(r), dE_mm * math.sin(r) + dN_mm * math.cos(r)


@dataclass
class SheetPage:
    """One page of the source PDF. `id` is the citation prefix ("" , "P2", "S2")."""

    page: int
    id: str = ""
    file: Path | None = None
    scale: str = ""
    register: list[tuple[tuple[float, float], tuple[float, float]]] = field(default_factory=list)
    section_cut: dict | None = None


@dataclass
class Apron:
    """Outward 2D offset of selected pours (mud slab / infill), not itself a pour."""

    name: str
    pour_names: list[str]
    group: str
    offset_mm: float
    min_thickness_mm: float | None = None
    layer: str = "LD-INFILL"
    color: int | None = None
    at: str = "bot"  # bot | elev
    elev: float | None = None
    stake: bool = True
    sheet_offset: list[str] = field(default_factory=list)
    sheet_min: list[str] = field(default_factory=list)
    # (ring coords in local mm, z metres, source polygon that was buffered)
    parts: list = field(default_factory=list)


@dataclass
class IgnoreRegion:
    """A PDF-point rectangle. Numbers whose bbox centre falls inside are ignored."""

    box: tuple[float, float, float, float]  # x0, y0, x1, y1
    page: int | None = None
    reason: str = ""


@dataclass
class SheetCfg:
    file: Path | None = None
    page: int = 1
    scale: str = ""
    register: list[tuple[tuple[float, float], tuple[float, float]]] = field(default_factory=list)  # (pdf, local)
    snap: bool = True
    units: str = "mm"  # "mm" | "m" (plan dimension units printed on the sheet)
    pages: list[SheetPage] = field(default_factory=list)


@dataclass
class Lift:
    path: Path
    name: str
    grids_x: dict[str, float]
    grids_y: dict[str, float]
    vars: dict[str, float]
    pours: list[Pour]
    embeds: list[Embed]
    joints: list[Joint]
    dims: list[DimCheck]
    elevs: list[ElevCheck]
    grades: list[GradeCheck]
    ties: list[TieCheck]
    givens: list[GivenCheck]
    ignore: dict[str, str]  # sheet id -> reason
    site: Site
    sheet: SheetCfg
    near_gap: float = 50.0
    first_point: int = 1000
    grid_layer: str = "LD-GRID"  # [output] grid_layer; gridlines are named "<grid_layer> <grid>"
    label: str = ""  # [output] label: one red text at the grid centre, along the long gridlines
    grid_labels: bool = False  # [output] grid_labels: orange grid names past one end of each gridline
    plane_fits: dict[str, dict] = field(default_factory=dict)  # pour -> fit info (residuals, blunder)
    contacts: list[set[str]] = field(default_factory=list)  # pour-name sets that may touch at 0 mm
    aprons: list[Apron] = field(default_factory=list)
    levels: dict[str, float] = field(default_factory=dict)
    ignore_boxes: list[IgnoreRegion] = field(default_factory=list)
    points: dict[str, tuple[float, float]] = field(default_factory=dict)
    workpoint_closure_mm: float | None = None
    tie_tol_mm: float = 5.0
    angles: list[AngleCheck] = field(default_factory=list)
    radii: list[RadiusCheck] = field(default_factory=list)
    batters: list[BatterCheck] = field(default_factory=list)
    openings: list[Opening] = field(default_factory=list)
    recesses: list[Recess] = field(default_factory=list)
    tol_classes: dict[str, Tol] = field(default_factory=dict)  # [tolerance.class.NAME]
    tol_default: Tol | None = None  # [tolerance.setout]: everything without its own
    tol_in_code: bool = False  # [output] tol_in_code: append "H3 V2" to each stake code
    continuous: list[set[str]] = field(default_factory=list)  # [[contact]] continuous = true: tops must meet
    tol_elev: float = 0.001

    def pour(self, name: str) -> Pour:
        for p in self.pours:
            if p.name == name:
                return p
        raise SpecError(f"no pour named {name!r}")

    def embed(self, name: str) -> Embed | None:
        for e in self.embeds:
            if e.name == name:
                return e
        return None

    def opening(self, name: str) -> Opening | None:
        for o in self.openings:
            if o.name == name:
                return o
        return None

    def recess(self, name: str) -> Recess | None:
        for r in self.recesses:
            if r.name == name:
                return r
        return None


# ---------------------------------------------------------------- parsing helpers


def _ids(v) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        return _expand_ids(v)
    out: list[str] = []
    for s in v:
        out += _expand_ids(s)
    return out


def _expand_ids(s: str) -> list[str]:
    """'D012' -> [D012]; 'D012-D015' -> D012..D015."""
    s = s.strip()
    if "-" in s:
        a, b = (t.strip() for t in s.split("-", 1))
        pa, na = a.rstrip("0123456789"), a[len(a.rstrip("0123456789")):]
        pb, nb = b.rstrip("0123456789"), b[len(b.rstrip("0123456789")):]
        if pa == pb and na and nb:
            w = len(na)
            return [f"{pa}{i:0{w}d}" for i in range(int(na), int(nb) + 1)]
    return [s]


class _Ctx:
    def __init__(self):
        self.gx: dict[str, float] = {}
        self.gy: dict[str, float] = {}
        self.vars: dict[str, float] = {}

    def grid(self, name: str) -> float:
        inx, iny = name in self.gx, name in self.gy
        if inx and iny:
            raise SpecError(f"grid {name!r} is both an x and a y grid; rename one")
        if inx:
            return self.gx[name]
        if iny:
            return self.gy[name]
        raise SpecError(f"unknown grid @{name} (known: {', '.join([*self.gx, *self.gy]) or 'none'})")

    def var(self, name: str) -> float:
        if name not in self.vars:
            raise SpecError(f"unknown variable ${name}")
        return self.vars[name]

    def ev(self, e, where: str) -> float:
        try:
            return evaluate(e, self.grid, self.var)
        except SpecError as err:
            raise SpecError(f"{where}: {err}") from None


def _xy(ctx: _Ctx, v, where: str) -> tuple[float, float]:
    if isinstance(v, dict):
        return ctx.ev(v["x"], where), ctx.ev(v["y"], where)
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return ctx.ev(v[0], where), ctx.ev(v[1], where)
    raise SpecError(f"{where}: expected [x, y], got {v!r}")


def _aci(v, where: str) -> int:
    try:
        n = int(v)
    except (TypeError, ValueError):
        raise SpecError(f"{where}: ACI colour must be an integer 1..255, got {v!r}") from None
    if not 1 <= n <= 255:
        raise SpecError(f"{where}: ACI colour must be 1..255, got {n}")
    return n


def _resolve_file(base: Path, f) -> Path | None:
    if not f:
        return None
    p = Path(str(f))
    return p if p.is_absolute() else base / p


def _sheet_entries(raw) -> tuple[str, list]:
    """('none'|'table'|'list', entries). [sheet] and [[sheet]] cannot be mixed in one file."""
    sh = raw.get("sheet")
    if sh is None:
        return "none", []
    if isinstance(sh, list):
        return "list", sh
    if isinstance(sh, dict):
        return "table", [sh]
    raise SpecError("[sheet] must be a table or [[sheet]] an array of tables")


def _sheet_units_of(kind: str, entries: list) -> str:
    if kind == "none":
        return "mm"
    src = entries[0]
    units = str(src.get("units", "mm")).strip().lower()
    if units not in ("mm", "m"):
        raise SpecError(f"sheet.units: expected 'mm' or 'm', got {units!r}")
    if kind == "list":
        for e in entries[1:]:
            if "units" in e and str(e["units"]).strip().lower() != units:
                raise SpecError("[[sheet]] entries disagree on units")
    return units


def _sheet_specs(kind: str, entries: list) -> list[dict]:
    """Page descriptors before register points are resolved (that needs pours)."""
    if kind == "none":
        return [{"page": 1, "id": "", "file": None, "scale": "", "register": [], "snap": True, "section_cut": None}]
    if kind == "table":
        sh = entries[0]
        pages = sh.get("pages")
        primary = int(sh.get("page", pages[0] if pages else 1))
        if pages:
            nums = [int(n) for n in pages]
            if primary not in nums:
                raise SpecError(f"sheet.page {primary} is not in pages {nums}")
            multi = len(nums) > 1
            return [{
                "page": n,
                "id": f"P{n}" if multi else "",
                "file": sh.get("file"),
                "scale": str(sh.get("scale", "")) if n == primary else "",
                "register": list(sh.get("register", [])) if n == primary else [],
                "snap": bool(sh.get("snap", True)),
                "section_cut": sh.get("section_cut") if (not multi or n != primary) else None,
            } for n in nums]
        return [{
            "page": primary,
            "id": "",
            "file": sh.get("file"),
            "scale": str(sh.get("scale", "")),
            "register": list(sh.get("register", [])),
            "snap": bool(sh.get("snap", True)),
            "section_cut": sh.get("section_cut"),
        }]
    specs = []
    reg = 0
    multi = len(entries) > 1
    for i, e in enumerate(entries):
        if e.get("register"):
            reg += 1
        pg = int(e.get("page", 1))
        ident = str(e["id"]) if e.get("id") else (f"P{pg}" if multi else "")
        specs.append({
            "page": pg,
            "id": ident,
            "file": e.get("file"),
            "scale": str(e.get("scale", "")),
            "register": list(e.get("register", [])),
            "snap": bool(e.get("snap", True)),
            "section_cut": e.get("section_cut"),
        })
    if reg > 1:
        raise SpecError("only one [[sheet]] entry may set register (the plan page)")
    ids = [s["id"] for s in specs if s["id"]]
    if len(ids) != len(set(ids)):
        raise SpecError(f"duplicate sheet ids: {', '.join(sorted({i for i in ids if ids.count(i) > 1}))}")
    return specs


def qualify_sheet_id(sid: str, page, pages: list[SheetPage], where: str) -> str:
    """Bare D014 stays bare on a single unprefixed page. Otherwise it needs a page or a prefix."""
    sid = sid.strip()
    if ":" in sid:
        return sid
    if len(pages) <= 1 and not (pages and pages[0].id):
        return sid
    if len(pages) == 1:
        return f"{pages[0].id}:{sid}"
    if page is None:
        raise SpecError(f"{where}: {sid} needs page = N, or a prefixed id like P2:{sid}")
    try:
        pg = int(page)
    except (TypeError, ValueError):
        raise SpecError(f"{where}: page must be an integer, got {page!r}") from None
    match = [sp for sp in pages if sp.page == pg]
    if not match:
        known = ", ".join(str(sp.page) for sp in pages) or "none"
        raise SpecError(f"{where}: page {pg} is not a sheet page ({known})")
    if len(match) > 1:
        raise SpecError(f"{where}: page {pg} is listed more than once; use a prefixed id")
    pre = match[0].id or f"P{pg}"
    return f"{pre}:{sid}"


def qualify_ids(item: dict, pages: list[SheetPage], where: str, key: str = "sheet") -> list[str]:
    return [qualify_sheet_id(s, item.get("page"), pages, where) for s in _ids(item.get(key))]


def pour_layer_specs(p: Pour) -> list[tuple[str, int, str]]:
    """(layer name, ACI colour, role). Toc-only stays on `layer`. A bottom splits US / TO / VERT.

    Entities are drawn BYLAYER. Colour is ACI only: callers must not set a true-colour override.
    """
    if p.bot is None:
        return [(p.layer, 7 if p.color is None else p.color, "plain")]
    base = p.layer
    if p.color is not None:
        return [(f"{base}-US", p.color, "us"), (f"{base}-TO", p.color, "to"), (f"{base}-VERT", p.color, "vert")]
    return [(f"{base}-US", 2, "us"), (f"{base}-TO", 3, "to"), (f"{base}-VERT", 8, "vert")]


# ---------------------------------------------------------------- load


def load(path: str | Path) -> Lift:
    path = Path(path)
    raw = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    ctx = _Ctx()

    for k, v in raw.get("vars", {}).items():
        ctx.vars[k] = ctx.ev(v, f"vars.{k}")
    grids = raw.get("grids", {})
    for k, v in grids.get("x", {}).items():
        ctx.gx[str(k)] = ctx.ev(v, f"grids.x.{k}")
    for k, v in grids.get("y", {}).items():
        ctx.gy[str(k)] = ctx.ev(v, f"grids.y.{k}")

    pours: list[Pour] = []
    for i, p in enumerate(raw.get("pour", [])):
        name = p.get("name") or f"P{i + 1}"
        meta = []
        for j, v in enumerate(p.get("outline", [])):
            if isinstance(v, dict):
                vn = v.get("n") or f"v{j}"
                x, y = _xy(ctx, v, f"pour {name} vertex {vn}")
                bulge = float(v["bulge"]) if "bulge" in v else 0.0
                fillet_r = float(v["fillet"]) if "fillet" in v else None
            else:
                vn = f"v{j}"
                x, y = _xy(ctx, v, f"pour {name} vertex {j}")
                bulge, fillet_r = 0.0, None
            meta.append((vn, x, y, bulge, fillet_r))
        if len(meta) < 3:
            raise SpecError(f"pour {name}: outline needs at least 3 vertices")
        verts, bulges, extras, fillet_info = _expand_outline(name, meta)
        holes = []
        for hi, hraw in enumerate(p.get("holes", [])):
            hverts = []
            for j, v in enumerate(hraw):
                if isinstance(v, dict):
                    vn = v.get("n") or f"h{hi}_{j}"
                    x, y = _xy(ctx, v, f"pour {name} hole {hi} vertex {vn}")
                else:
                    vn = f"h{hi}_{j}"
                    x, y = _xy(ctx, v, f"pour {name} hole {hi} vertex {j}")
                hverts.append((vn, x, y))
            if len(hverts) < 3:
                raise SpecError(f"pour {name} hole {hi}: needs at least 3 vertices")
            holes.append(hverts)
        if "code" in p:
            code = str(p["code"])
        elif "layer" in p:
            code = str(p["layer"])
        else:
            code = name
        layer = str(p["layer"]) if "layer" in p else "LD-POUR"
        if not layer.strip():
            raise SpecError(f"pour {name}: layer is empty")
        batter = p.get("batter") or {}
        if batter and not isinstance(batter, dict):
            raise SpecError(f"pour {name}: batter must be a table with hv and direction")
        pours.append(Pour(
            name, verts, p.get("toc"), note=p.get("note", ""), holes=holes,
            bot_spec=p.get("bot"),
            thickness_mm=ctx.ev(p["thickness"], f"pour {name} thickness") if "thickness" in p else None,
            layer=layer,
            color=_aci(p["color"], f"pour {name} color") if "color" in p else None,
            code=code,
            group=str(p.get("group") or ""),
            bulges=bulges,
            extras=extras,
            fillets=fillet_info,
            batter_hv=_batter_hv(batter.get("hv")) if batter else None,
            batter_direction=str(batter.get("direction") or "in"),
            tolerance=p.get("tolerance"),
        ))

    embeds: list[Embed] = []
    for i, e in enumerate(raw.get("embed", [])):
        name = e.get("name") or f"E{i + 1}"
        x, y = _embed_xy(ctx, pours, e["at"], f"embed {name}")
        kind = e.get("kind", "point")
        kw = dict(
            kind=kind,
            dia=ctx.ev(e.get("dia", 0), f"embed {name} dia"),
            top=float(e["top"]) if "top" in e else None,
            proj=ctx.ev(e["proj"], f"embed {name} proj") if "proj" in e else None,
            min_edge=ctx.ev(e.get("min_edge", 0), f"embed {name} min_edge"),
            pour=e.get("pour"),
            rotate=ctx.ev(e.get("rotate", 0), f"embed {name} rotate"),
            tolerance=e.get("tolerance"),
        )
        if kind == "plate":
            sz = e.get("size")
            if not isinstance(sz, (list, tuple)) or len(sz) != 2:
                raise SpecError(f"embed {name}: a plate needs size = [width, length] in mm")
            kw["size"] = (ctx.ev(sz[0], f"embed {name} size"), ctx.ev(sz[1], f"embed {name} size"))
        elif "size" in e:
            raise SpecError(f"embed {name}: size is for kind = \"plate\"")
        if kind == "rail" and "at_end" not in e:
            raise SpecError(f"embed {name}: a rail needs at_end")
        if "at_end" in e:
            x2, y2 = _embed_xy(ctx, pours, e["at_end"], f"embed {name} at_end")
            dia = kw["dia"]
            L = math.hypot(x2 - x, y2 - y)
            if L < 1.0:
                raise SpecError(f"embed {name}: at and at_end are the same point")
            inv = None
            if kind == "rail":
                if "top" not in e:
                    raise SpecError(f"embed {name}: a rail needs top (top of rail at `at`, metres)")
                cl = float(e["top"])
                kw["top"] = None
                end_key = "top_end"
            elif "cl_z" in e:
                cl = ctx.ev(e["cl_z"], f"embed {name} cl_z")
                end_key = "cl_z_end"
            elif "invert" in e:
                inv = ctx.ev(e["invert"], f"embed {name} invert")
                cl = inv + dia / 2000.0
                end_key = "invert_end"
            else:
                raise SpecError(f"embed {name}: a horizontal sleeve needs invert or cl_z")
            cl2 = None
            if end_key in e and "grade" in e:
                raise SpecError(f"embed {name}: give {end_key} or grade, not both")
            if end_key in e:
                z_end = ctx.ev(e[end_key], f"embed {name} {end_key}")
                cl2 = z_end + (dia / 2000.0 if end_key == "invert_end" else 0.0)
            elif "grade" in e:  # percent along at -> at_end, + rising
                cl2 = cl + ctx.ev(e["grade"], f"embed {name} grade") / 100.0 * L / 1000.0
            kw.update(x2=x2, y2=y2, cl_z=cl, invert=inv, cl_z2=cl2,
                      stake_every=ctx.ev(e["stake_every"], f"embed {name} stake_every") if "stake_every" in e else None)
        pat = e.get("pattern")
        if pat:
            if "x2" in kw:
                raise SpecError(f"embed {name}: patterns are for point embeds, not sleeves or rails")
            for k, (px, py) in enumerate(_pattern(ctx, pours, pat, x, y, name), start=1):
                embeds.append(Embed(f"{name}-{k}", x=px, y=py, group=name, **kw))
        else:
            embeds.append(Embed(name, x=x, y=y, **kw))

    openings = [_parse_opening(ctx, pours, o, i) for i, o in enumerate(raw.get("opening", []))]
    recesses = [_parse_recess(ctx, pours, r, i) for i, r in enumerate(raw.get("recess", []))]

    sheet_kind, sheet_entries = _sheet_entries(raw)
    sheet_units = _sheet_units_of(sheet_kind, sheet_entries)
    sheet_specs = _sheet_specs(sheet_kind, sheet_entries)

    def _unit_scale(u: str, where: str) -> tuple[str, float]:
        u = str(u).strip().lower()
        if u == "mm":
            return "mm", 1.0
        if u == "m":
            return "m", 1000.0
        raise SpecError(f"{where}: expected unit 'mm' or 'm', got {u!r}")

    pages_prelim = [SheetPage(s["page"], s["id"]) for s in sheet_specs]
    joints = []
    for j in raw.get("joint", []):
        ju, jscale = _unit_scale(j.get("unit", sheet_units), "joint unit")
        joints.append(Joint(j["between"][0], j["between"][1], ctx.ev(j["width"], "joint width") * jscale,
                            qualify_ids(j, pages_prelim, "joint"), unit=ju))

    tol = raw.get("tolerance", {})
    tol_dim = float(tol.get("dim_mm", 0.5))
    tol_elev = float(tol.get("elev_mm", 1.0)) / 1000.0
    tol_grade = float(tol.get("grade_pct", 0.05))
    tol_tie = float(tol.get("tie_mm", 5.0))

    lift = Lift(
        path=path,
        name=raw.get("name", path.stem),
        grids_x=ctx.gx,
        grids_y=ctx.gy,
        vars=ctx.vars,
        pours=pours,
        embeds=embeds,
        joints=joints,
        dims=[],
        elevs=[],
        grades=[],
        ties=[],
        givens=[],
        ignore={},
        site=Site(),
        sheet=SheetCfg(
            units=sheet_units,
            pages=[SheetPage(s["page"], s["id"], _resolve_file(path.parent, s["file"]), s["scale"]) for s in sheet_specs],
            snap=bool(sheet_specs[0]["snap"]) if sheet_specs else True,
        ),
        near_gap=float(tol.get("near_gap_mm", 50.0)),
        first_point=int(raw.get("output", {}).get("first_point", 1000)),
        grid_layer=str(raw.get("output", {}).get("grid_layer", "LD-GRID")).strip() or "LD-GRID",
        label=str(raw.get("output", {}).get("label", "")).strip(),
        grid_labels=bool(raw.get("output", {}).get("grid_labels", False)),
        tol_in_code=bool(raw.get("output", {}).get("tol_in_code", False)),
        tie_tol_mm=tol_tie,
        contacts=[],
        openings=openings,
        recesses=recesses,
        tol_elev=tol_elev,
        levels={str(k): float(v) for k, v in raw.get("levels", {}).items()},
    )
    for name in lift.levels:
        if name in ("toc", "top", "bot"):
            raise SpecError(f"level {name!r} is reserved (use it as elev.of, not as a [levels] name)")
    known_pours = {p.name for p in pours}
    for i, c in enumerate(raw.get("contact", [])):
        names = [str(n) for n in c.get("pours", [])]
        if len(names) < 2:
            raise SpecError(f"contact #{i + 1}: pours needs at least 2 names")
        missing = [n for n in names if n not in known_pours]
        if missing:
            raise SpecError(f"contact #{i + 1}: unknown pours {', '.join(missing)}")
        lift.contacts.append(set(names))
        if c.get("continuous"):
            lift.continuous.append(set(names))
    names = [p.name for p in pours] + [e.name for e in embeds] + [o.name for o in openings] + [r.name for r in recesses]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        raise SpecError(f"duplicate names: {', '.join(sorted(dup))}")

    # named plan points, so a dimension can cite a point that is not a pour corner
    for key, val in raw.get("points", {}).items():
        lift.points[str(key)] = _resolve_drafted_point(ctx, lift.points, val, f"points.{key}")

    # site: two workpoints set the bearing and report the distance misclose
    s = raw.get("site", {})
    if s and s.get("workpoints"):
        wps = s["workpoints"]
        if len(wps) != 2:
            raise SpecError("[site] workpoints needs exactly two points")
        l1 = _xy(ctx, wps[0]["at"], "workpoint 1")
        l2 = _xy(ctx, wps[1]["at"], "workpoint 2")
        from .cad import Frame
        fr = Frame.from_workpoints(l1, (float(wps[0]["N"]), float(wps[0]["E"])),
                                   l2, (float(wps[1]["N"]), float(wps[1]["E"])), max_closure_mm=tol_tie)
        lift.site = fr.site
        lift.workpoint_closure_mm = fr.closure_mm
    elif s:
        o = s.get("origin", {})
        ox, oy = _xy(ctx, o.get("at", [0, 0]), "site.origin")
        lift.site = Site(ox, oy, float(o.get("N", 0)), float(o.get("E", 0)), float(s.get("bearing_deg", 0)))

    def ref(v, where: str) -> Ref:
        """'grid:A' / '@A', 'P1.sw', 'F1.bot', 'F1.sw.toc', 'level:FF', 'AB-1' (embed), or [x, y]."""
        if isinstance(v, str):
            t = v.strip()
            if t.startswith("level:"):
                name = t.split(":", 1)[1].strip()
                if not name or name not in lift.levels:
                    known = ", ".join(sorted(lift.levels)) or "none"
                    raise SpecError(f"{where}: unknown level {name!r} (known: {known}; write level:FF)")
                return Ref(t, None, None, z=lift.levels[name], surface="level")
            if t.startswith("grid:") or (t.startswith("@") and all(c not in t for c in "+-*/ ")):
                g = t.split(":", 1)[1] if t.startswith("grid:") else t[1:]
                if g in ctx.gx and g in ctx.gy:
                    raise SpecError(f"{where}: grid {g} is ambiguous")
                if g in ctx.gx:
                    return Ref(f"grid {g}", ctx.gx[g], None)
                if g in ctx.gy:
                    return Ref(f"grid {g}", None, ctx.gy[g])
                raise SpecError(f"{where}: unknown grid {g!r}")
            parts = t.split(".")
            if len(parts) in (2, 3) and parts[-1] in ("bot", "toc"):
                pn = parts[0]
                vn = parts[1] if len(parts) == 3 else None
                try:
                    pour = lift.pour(pn)
                except SpecError:
                    pour = None
                if pour is not None:
                    if vn:
                        try:
                            x, y = pour.vertex(vn)
                        except SpecError as err:
                            raise SpecError(f"{where}: {err}") from None
                    else:
                        x = y = None
                    return Ref(t, x, y, pour=pn, surface=parts[-1], vertex=vn)
            if "." in t and lift.recess(t.split(".", 1)[0]):
                rn, part = t.split(".", 1)
                rc = lift.recess(rn)
                ang = next((g for g in rc.angles if part.startswith(g.name.split(".", 1)[1] + ".")), None)
                if ang is not None:
                    end = part.split(".", 1)[1]
                    pts = {"s": ang.outer[0], "e": ang.outer[1], "ns": ang.nose[0], "ne": ang.nose[1]}
                    if end not in pts:
                        raise SpecError(f"{where}: angle {ang.name} has .s .e (outer top) and .ns .ne (nose), "
                                        f"not {end!r}")
                    return Ref(t, *pts[end])
                floor = part.endswith(".floor")
                vn = part[:-len(".floor")] if floor else part
                if vn not in rc.corners:
                    raise SpecError(f"{where}: recess {rn} has corners {', '.join(rc.corners)}, not {vn!r}")
                x, y = rc.corners[vn]
                return Ref(t, x, y, pour=rn, surface="recess", vertex=vn) if floor else Ref(t, x, y)
            if "." in t and lift.opening(t.split(".", 1)[0]):
                on, part = t.split(".", 1)
                o = lift.opening(on)
                if part in ("sill", "head"):
                    return Ref(t, None, None, pour=on, surface="opening", vertex=part)
                if part in o.corners:
                    x, y = o.corners[part]
                    return Ref(t, x, y)
                raise SpecError(f"{where}: opening {on} has a, b, c, d, sill and head, not {part!r}")
            em = lift.embed(t)
            if em:
                return Ref(t, em.x, em.y)
            if t in lift.points:
                x, y = lift.points[t]
                return Ref(t, x, y)
            if "." in t:
                pn, vn = t.split(".", 1)
                try:
                    x, y = lift.pour(pn).vertex(vn)
                except SpecError as err:
                    raise SpecError(f"{where}: {err}") from None
                return Ref(t, x, y)
            raise SpecError(
                f"{where}: can't find {t!r} (use grid:A, P1.sw, F1.bot, F1.sw.toc, level:FF, an embed name, or [x, y])")
        x, y = _xy(ctx, v, where)
        return Ref(f"({x:.1f}, {y:.1f})", x, y)

    pages = lift.sheet.pages

    for i, d in enumerate(raw.get("dim", [])):
        where = f"dim #{i + 1} ({d.get('sheet', '')})"
        a, b = ref(d["a"], where + " a"), ref(d["b"], where + " b")
        axis = d.get("axis")
        if axis is None:
            if a.surface or b.surface:
                axis = "z"
            elif a.y is None or b.y is None:
                axis = "x"
            elif a.x is None or b.x is None:
                axis = "y"
            else:
                raise SpecError(f"{where}: say axis = 'x', 'y', 'z' or 'aligned'")
        if axis not in ("x", "y", "z", "aligned"):
            raise SpecError(f"{where}: axis must be x, y, z or aligned, got {axis!r}")
        du, dscale = _unit_scale(d.get("unit", sheet_units), where + " unit")
        lift.dims.append(
            DimCheck(
                ctx.ev(d["value"], where) * dscale, a, b, axis, qualify_ids(d, pages, where),
                float(d.get("tol", tol_dim)), d.get("query", ""), d.get("note", ""), unit=du,
            )
        )

    for i, e in enumerate(raw.get("elev", [])):
        where = f"elev #{i + 1} ({e.get('sheet', '')})"
        of = e.get("of", "toc")
        if of in lift.levels:
            at = ref(e["at"], where) if "at" in e else None
            em_name = None
        elif of in ("toc", "bot", "top", "invert", "invert_end", "floor", "seat"):
            if "at" not in e:
                raise SpecError(f"{where}: at is required")
            at = ref(e["at"], where)
            em = lift.embed(e["at"]) if isinstance(e["at"], str) else None
            em_name = em.name if em else None
        else:
            known = ", ".join(sorted(lift.levels)) or "none"
            raise SpecError(f"{where}: of = {of!r} is not toc, bot, top, invert, invert_end, floor, seat, "
                            f"or a [levels] name ({known})")
        lift.elevs.append(
            ElevCheck(
                float(e["value"]), at, e.get("pour"), of, qualify_ids(e, pages, where),
                float(e.get("tol_mm", tol_elev * 1000)) / 1000.0, e.get("query", ""), em_name,
            )
        )

    for g in raw.get("grade", []):
        where = f"grade of {g.get('pour', '?')}"
        lift.grades.append(
            GradeCheck(g["pour"], g.get("axis", "x"), float(g["value"]), qualify_ids(g, pages, where),
                       float(g.get("tol", tol_grade)), g.get("query", ""), g.get("note", ""))
        )

    for i, t in enumerate(raw.get("tie", [])):
        where = f"tie #{i + 1}"
        lift.ties.append(
            TieCheck(ref(t["at"], where), float(t["N"]), float(t["E"]), qualify_ids(t, pages, where),
                     float(t.get("tol_mm", tol_tie)), t.get("query", ""))
        )

    for g in raw.get("given", []):
        gu, gscale = _unit_scale(g.get("unit", "mm"), "given unit")
        if "embed" not in g and "recess" not in g:
            raise SpecError("given: name the embed (embed = ...) or the recess (recess = ...)")
        lift.givens.append(GivenCheck(g.get("embed") or g["recess"], g["attr"], ctx.ev(g["value"], "given value") * gscale,
                                      qualify_ids(g, pages, "given"), g.get("query", ""), unit=gu))

    for i, ang in enumerate(raw.get("angle", [])):
        where = f"angle #{i + 1}"
        lift.angles.append(AngleCheck(
            ctx.ev(ang["value"], where), ref(ang["a"], where), ref(ang["vertex"], where), ref(ang["b"], where),
            qualify_ids(ang, pages, where), float(ang.get("tol", 0.05)), ang.get("query", ""),
        ))
    for i, rd in enumerate(raw.get("radius", [])):
        where = f"radius #{i + 1}"
        ru, rscale = _unit_scale(rd.get("unit", "mm"), where + " unit")
        lift.radii.append(RadiusCheck(
            ctx.ev(rd["value"], where) * rscale, rd.get("pour"), rd.get("corner"), rd.get("arc"),
            qualify_ids(rd, pages, where), float(rd.get("tol", tol_dim)), rd.get("query", ""), unit=ru,
        ))
    for i, bt in enumerate(raw.get("batter", [])):
        where = f"batter #{i + 1}"
        lift.batters.append(BatterCheck(
            _batter_hv(bt["value"]), bt["pour"], qualify_ids(bt, pages, where),
            float(bt.get("tol", 0.005)), bt.get("query", ""),
        ))

    for ig in raw.get("ignore", []):
        reason = str(ig.get("reason", ""))
        if "box" in ig:
            box = ig["box"]
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                raise SpecError("ignore.box must be [x0, y0, x1, y1] in PDF points")
            try:
                coords = tuple(float(v) for v in box)
            except (TypeError, ValueError):
                raise SpecError(f"ignore.box must be four numbers, got {box!r}") from None
            page = ig.get("page")
            if page is not None:
                try:
                    page = int(page)
                except (TypeError, ValueError):
                    raise SpecError(f"ignore.page must be an integer, got {page!r}") from None
            lift.ignore_boxes.append(IgnoreRegion(coords, page, reason))
        for sid in qualify_ids(ig, pages, "ignore"):
            lift.ignore[sid] = reason

    for i, a in enumerate(raw.get("apron", [])):
        where = f"apron #{i + 1}"
        name = str(a.get("name") or f"apron{i + 1}")
        pour_names = [str(n) for n in a.get("pours", [])]
        group = str(a.get("group") or "")
        if not pour_names and not group:
            raise SpecError(f"{where} ({name}): set pours or group")
        for n in pour_names:
            if n not in known_pours:
                raise SpecError(f"{where} ({name}): unknown pour {n!r}")
        if "offset_mm" not in a and "offset" not in a:
            raise SpecError(f"{where} ({name}): set offset_mm")
        at = str(a.get("at", "bot"))
        if at not in ("bot", "elev"):
            raise SpecError(f"{where} ({name}): at must be 'bot' or 'elev', got {at!r}")
        elev = float(a["elev"]) if "elev" in a else None
        if at == "elev" and elev is None:
            raise SpecError(f"{where} ({name}): at = 'elev' needs elev (metres)")
        lift.aprons.append(Apron(
            name=name,
            pour_names=pour_names,
            group=group,
            offset_mm=ctx.ev(a["offset_mm"] if "offset_mm" in a else a["offset"], f"{where} offset"),
            min_thickness_mm=ctx.ev(a["min_thickness_mm"], f"{where} min_thickness_mm") if "min_thickness_mm" in a else None,
            layer=str(a.get("layer") or "LD-INFILL"),
            color=_aci(a["color"], f"{where} color") if "color" in a else None,
            at=at,
            elev=elev,
            stake=bool(a.get("stake", True)),
            sheet_offset=qualify_ids(a, pages, where, "sheet_offset"),
            sheet_min=qualify_ids(a, pages, where, "sheet_min"),
        ))

    _apply_sheet(lift, path, sheet_specs, sheet_units, ref)
    _build_planes(lift)
    _apply_batters(lift)
    _build_openings(lift)
    _build_recesses(lift)
    _build_aprons(lift)
    _validate_layers(lift)
    _resolve_tolerances(lift, tol, ref)
    return lift


def _embed_xy(ctx, pours: list[Pour], v, where: str) -> tuple[float, float]:
    """[x, y] (expressions and @grids), or a pour corner such as "WALL.a"."""
    if isinstance(v, str) and "." in v:
        pn, vn = v.split(".", 1)
        host = next((p for p in pours if p.name == pn), None)
        if host is not None:
            try:
                return host.vertex(vn)
            except SpecError as err:
                raise SpecError(f"{where}: {err}") from None
    return _xy(ctx, v, where)


def _pattern(ctx, pours: list[Pour], pat: dict, x: float, y: float, name: str) -> list[tuple[float, float]]:
    """Points of a pattern starting at (x, y).

    Grid: nx, ny, dx, dy, optional rotate (degrees counter-clockwise from local +x).
    Row: n, spacing, toward = a point the row heads for ([x, y] or "POUR.corner").
    """
    where = f"embed {name} pattern"
    if "n" in pat or "toward" in pat:
        if not ("n" in pat and "spacing" in pat and "toward" in pat):
            raise SpecError(f"{where}: a row needs n, spacing and toward")
        n = int(pat["n"])
        sp = ctx.ev(pat["spacing"], f"{where} spacing")
        tx, ty = _embed_xy(ctx, pours, pat["toward"], f"{where} toward")
        L = math.hypot(tx - x, ty - y)
        if L < 1.0:
            raise SpecError(f"{where}: toward is the start point")
        ux, uy = (tx - x) / L, (ty - y) / L
        return [(x + ux * sp * k, y + uy * sp * k) for k in range(n)]
    nx, ny = int(pat.get("nx", 1)), int(pat.get("ny", 1))
    dx = ctx.ev(pat.get("dx", 0), f"{where} dx")
    dy = ctx.ev(pat.get("dy", 0), f"{where} dy")
    r = math.radians(ctx.ev(pat.get("rotate", 0), f"{where} rotate"))
    c, s = math.cos(r), math.sin(r)
    out = []
    for jy in range(ny):
        for jx in range(nx):
            u, v = jx * dx, jy * dy
            out.append((x + u * c - v * s, y + u * s + v * c))
    return out


_RECESS_KEYS = {"name", "pour", "outline", "floor", "min_cover", "layer", "color", "code", "query", "note", "tolerance",
                "rebate", "edge_angle"}


def _parse_recess(ctx, pours: list[Pour], raw: dict, i: int) -> Recess:
    name = str(raw.get("name") or f"RCS{i + 1}")
    where = f"recess {name}"
    extra = set(raw) - _RECESS_KEYS
    if extra:
        raise SpecError(f"{where}: unknown key(s) {', '.join(sorted(extra))}")
    for k in ("pour", "outline", "floor"):
        if k not in raw:
            raise SpecError(f"{where}: needs {k}")
    host_names = [str(n) for n in (raw["pour"] if isinstance(raw["pour"], list) else [raw["pour"]])]
    for hn in host_names:
        if not any(p.name == hn for p in pours):
            raise SpecError(f"{where}: no pour named {hn!r}")
    verts = []
    for j, v in enumerate(raw["outline"]):
        vn = (v.get("n") if isinstance(v, dict) else None) or f"v{j}"
        x, y = _embed_xy(ctx, pours, v if not isinstance(v, dict) or "x" in v else v.get("at"), f"{where} vertex {vn}")
        verts.append((str(vn), x, y))
    if len(verts) < 3:
        raise SpecError(f"{where}: outline needs at least 3 corners")
    r = Recess(name, host_names, verts, raw["floor"],
               min_cover=ctx.ev(raw.get("min_cover", 0), f"{where} min_cover"),
               layer=str(raw.get("layer") or "LD-RECESS"),
               color=_aci(raw["color"], f"{where} color") if "color" in raw else 5,
               code=str(raw.get("code") or "RCS"), query=str(raw.get("query") or ""),
               tolerance=raw.get("tolerance"))
    reb = raw.get("rebate")
    if reb is not None:
        if not isinstance(reb, dict) or "width" not in reb or "depth" not in reb:
            raise SpecError(f"{where}: rebate = {{ width = mm, depth = mm, edges = [\"a-b\", ...] }}")
        extra = set(reb) - {"width", "depth", "edges"}
        if extra:
            raise SpecError(f"{where}: rebate has unknown key(s) {', '.join(sorted(extra))}")
        r.rebate_width = ctx.ev(reb["width"], f"{where} rebate width")
        r.rebate_depth = ctx.ev(reb["depth"], f"{where} rebate depth")
        if r.rebate_width <= 0 or r.rebate_depth <= 0:
            raise SpecError(f"{where}: rebate width and depth must be positive")
        names = [n for n, _x, _y in verts]
        ring = list(zip(names, names[1:] + names[:1]))
        if "edges" in reb:
            want = []
            for e in reb["edges"]:
                a, _, b = str(e).partition("-")
                if (a, b) in ring:
                    want.append((a, b))
                elif (b, a) in ring:
                    want.append((b, a))
                else:
                    raise SpecError(f"{where}: rebate edge {e!r} is not a side of the outline "
                                    f"({', '.join(f'{p}-{q}' for p, q in ring)})")
            r.rebate_edges = want
        else:
            r.rebate_edges = ring
    ang = raw.get("edge_angle")
    if ang is not None:
        if reb is None:
            raise SpecError(f"{where}: edge_angle sits in the rebate; give rebate too")
        if ang is not True and not isinstance(ang, dict):
            raise SpecError(f"{where}: edge_angle = true or {{ tolerance, stake_every, code }}")
        a = ang if isinstance(ang, dict) else {}
        extra = set(a) - {"tolerance", "stake_every", "code"}
        if extra:
            raise SpecError(f"{where}: edge_angle has unknown key(s) {', '.join(sorted(extra))}")
        r.angle_raw = a.get("tolerance")
        r.angle_stake_every = ctx.ev(a["stake_every"], f"{where} edge_angle stake_every") if "stake_every" in a else None
        r.angle_code = str(a.get("code") or "ANGLE")
        r.angles = [EdgeAngle(f"{name}.A{k}", e, ((0, 0), (0, 0)), ((0, 0), (0, 0)))
                    for k, e in enumerate(r.rebate_edges, start=1)]
    _build_rebate(r)  # plan geometry only, so dimensions can cite the angles
    return r


def _build_rebate(r: Recess) -> None:
    """The grate ledge and its angles.

    Each rebated channel edge gets a strip `width` wide on the outside. Where two rebated edges meet,
    their outer faces run on to the point where they cross (a mitre), and the corner between is filled.
    Each angle's nose is the channel edge; its outer face is that offset line, mitre to mitre.
    """
    if not r.rebate_edges or not r.polygon.is_valid:
        return
    poly, w, c = r.polygon, r.rebate_width, r.corners
    off = {}  # edge -> (outer start, outer end, outward normal)
    for a, b in r.rebate_edges:
        (x0, y0), (x1, y1) = c[a], c[b]
        L = math.hypot(x1 - x0, y1 - y0)
        nx, ny = (y1 - y0) / L, -(x1 - x0) / L
        if poly.contains(Point((x0 + x1) / 2 + nx, (y0 + y1) / 2 + ny)):
            nx, ny = -nx, -ny
        off[(a, b)] = [(x0 + nx * w, y0 + ny * w), (x1 + nx * w, y1 + ny * w), (nx, ny)]
        r.rebate_strips.append(Polygon([(x0, y0), (x1, y1), off[(a, b)][1], off[(a, b)][0]]))
    ends = {a: (a, b) for a, b in r.rebate_edges}  # edge starting at a corner
    for (a, b), (o0, o1, _n) in list(off.items()):
        nxt = ends.get(b)
        if nxt is None:
            continue
        p0, p1, _n2 = off[nxt]
        m = _cross(o0, o1, p0, p1)
        if m is None:  # straight on: nothing to mitre
            continue
        r.rebate_strips.append(Polygon([c[b], o1, m, p0]).buffer(0))
        off[(a, b)][1] = m
        off[nxt][0] = m
    for ang in r.angles:
        o0, o1, _n = off[ang.edge]
        ang.outer = (tuple(o0), tuple(o1))
        ang.nose = (c[ang.edge[0]], c[ang.edge[1]])


def _cross(a0, a1, b0, b1):
    """Where the infinite lines a0-a1 and b0-b1 cross, or None if parallel."""
    dax, day = a1[0] - a0[0], a1[1] - a0[1]
    dbx, dby = b1[0] - b0[0], b1[1] - b0[1]
    den = dax * dby - day * dbx
    if abs(den) < 1e-9:
        return None
    t = ((b0[0] - a0[0]) * dby - (b0[1] - a0[1]) * dbx) / den
    return (a0[0] + t * dax, a0[1] + t * day)


def _build_recesses(lift: Lift) -> None:
    """Floor plane: a number (level), or { at = corner | [x, y], z, grade_x, grade_y } (% , + rising)."""
    for r in lift.recesses:
        spec = r.floor_spec
        if isinstance(spec, (int, float)):
            r.floor = Plane(float(spec))
            continue
        if not isinstance(spec, dict) or "z" not in spec:
            raise SpecError(f"recess {r.name}: floor must be an elevation or {{ at, z, grade_x, grade_y }}")
        at = spec.get("at")
        if at is None:
            x0, y0 = r.vertices[0][1], r.vertices[0][2]
        elif isinstance(at, str) and at in r.corners:
            x0, y0 = r.corners[at]
        else:
            c = _Ctx()
            c.gx, c.gy, c.vars = lift.grids_x, lift.grids_y, lift.vars
            x0, y0 = _embed_xy(c, lift.pours, at, f"recess {r.name} floor.at")
        r.floor = Plane(float(spec["z"]), x0, y0, float(spec.get("grade_x", 0)) / 100 / 1000,
                        float(spec.get("grade_y", 0)) / 100 / 1000)


_OPENING_KEYS = {"name", "pour", "face", "from", "width", "depth", "sill", "head", "height", "min_edge", "layer",
                 "color", "code", "query", "note", "tolerance"}


def _parse_opening(ctx, pours: list[Pour], raw: dict, i: int) -> Opening:
    name = str(raw.get("name") or f"OPN{i + 1}")
    where = f"opening {name}"
    extra = set(raw) - _OPENING_KEYS
    if extra:
        raise SpecError(f"{where}: unknown key(s) {', '.join(sorted(extra))}")
    for k in ("pour", "face", "from", "width", "sill"):
        if k not in raw:
            raise SpecError(f"{where}: needs {k}")
    if "head" not in raw and "height" not in raw:
        raise SpecError(f"{where}: needs head (m, or \"toc\") or height (mm)")
    host = next((p for p in pours if p.name == raw["pour"]), None)
    if host is None:
        raise SpecError(f"{where}: no pour named {raw['pour']!r}")
    face = raw["face"]
    if not isinstance(face, (list, tuple)) or len(face) != 2:
        raise SpecError(f"{where}: face = [\"a\", \"b\"], two corners of {host.name}")
    try:
        A, B = host.vertex(str(face[0])), host.vertex(str(face[1]))
    except SpecError as err:
        raise SpecError(f"{where}: {err}") from None
    L = math.hypot(B[0] - A[0], B[1] - A[1])
    if L < 1.0:
        raise SpecError(f"{where}: face {face[0]}-{face[1]} has no length")
    poly = host.polygon
    ux, uy = (B[0] - A[0]) / L, (B[1] - A[1]) / L
    mid = ((A[0] + B[0]) / 2, (A[1] + B[1]) / 2)
    if poly.boundary.distance(Point(mid)) > 0.5:
        raise SpecError(f"{where}: {face[0]}-{face[1]} is not a face of {host.name} (its midpoint is inside or off it)")
    nx, ny = -uy, ux
    if not poly.contains(Point(mid[0] + nx, mid[1] + ny)):
        nx, ny = uy, -ux
        if not poly.contains(Point(mid[0] + nx, mid[1] + ny)):
            raise SpecError(f"{where}: can't tell which side of {face[0]}-{face[1]} the concrete is on")
    along = ctx.ev(raw["from"], f"{where} from")
    width = ctx.ev(raw["width"], f"{where} width")
    if width <= 0:
        raise SpecError(f"{where}: width must be positive")
    a = (A[0] + ux * along, A[1] + uy * along)
    b = (a[0] + ux * width, a[1] + uy * width)
    depth_raw = raw.get("depth", "through")
    depth = None if depth_raw == "through" else ctx.ev(depth_raw, f"{where} depth")
    ta, tb = _depth_into(poly, a, (nx, ny)), _depth_into(poly, b, (nx, ny))
    da = depth if depth is not None else ta
    db = depth if depth is not None else tb
    corners = {"a": a, "b": b, "c": (b[0] + nx * db, b[1] + ny * db), "d": (a[0] + nx * da, a[1] + ny * da)}
    return Opening(
        name, host.name, (str(face[0]), str(face[1])), along, width, depth,
        raw["sill"], raw.get("head"),
        height=ctx.ev(raw["height"], f"{where} height") if "height" in raw else None,
        min_edge=ctx.ev(raw.get("min_edge", 0), f"{where} min_edge"),
        layer=str(raw.get("layer") or "LD-OPENING"),
        color=_aci(raw["color"], f"{where} color") if "color" in raw else 6,
        code=str(raw.get("code") or "OPN"),
        query=str(raw.get("query") or ""),
        corners=corners, face_len=L, thickness=(ta, tb), tolerance=raw.get("tolerance"),
    )


def _depth_into(poly: Polygon, pt: tuple[float, float], n: tuple[float, float]) -> float:
    """How far the concrete goes from a face point straight in (mm): where the inward ray leaves the pour."""
    from shapely.geometry import LineString
    ray = LineString([(pt[0] + n[0] * 0.5, pt[1] + n[1] * 0.5), (pt[0] + n[0] * 1e7, pt[1] + n[1] * 1e7)])
    hit = ray.intersection(poly.boundary)
    pts = [hit] if hit.geom_type == "Point" else [g for g in getattr(hit, "geoms", []) if g.geom_type == "Point"]
    ds = [math.hypot(q.x - pt[0], q.y - pt[1]) for q in pts]
    ds = [d for d in ds if d > 0.5]
    return min(ds) if ds else 0.0


def _build_openings(lift: Lift) -> None:
    """Sill and head elevations once the host's planes exist. bot / toc make a notch."""
    for o in lift.openings:
        host = lift.pour(o.pour)
        cx = (o.corners["a"][0] + o.corners["b"][0]) / 2
        cy = (o.corners["a"][1] + o.corners["b"][1]) / 2
        pts = [o.corners[k] for k in "abcd"]
        if o.sill_spec == "bot":
            if host.bot is None:
                raise SpecError(f"opening {o.name}: sill = \"bot\" but pour {host.name} has no bottom")
            o.sill, o.notch_bottom = host.bot.z(cx, cy), True
            o.sill_cut = min(host.bot.z(x, y) for x, y in pts) - 0.01
        else:
            try:
                o.sill = float(o.sill_spec)
            except (TypeError, ValueError):
                raise SpecError(f"opening {o.name}: sill must be an elevation in metres or \"bot\"") from None
            o.sill_cut = o.sill
        if o.head_spec == "toc":
            if host.toc is None:
                raise SpecError(f"opening {o.name}: head = \"toc\" but pour {host.name} has no top")
            o.head, o.notch_top = host.toc.z(cx, cy), True
            o.head_cut = max(host.toc.z(x, y) for x, y in pts) + 0.01
        elif o.head_spec is not None:
            try:
                o.head = float(o.head_spec)
            except (TypeError, ValueError):
                raise SpecError(f"opening {o.name}: head must be an elevation in metres or \"toc\"") from None
            o.head_cut = o.head
        else:
            o.head = o.sill + o.height / 1000.0
            o.head_cut = o.head
        if o.head <= o.sill:
            raise SpecError(f"opening {o.name}: head {o.head:.3f} is not above sill {o.sill:.3f}")


_TOL_KEYS = {"h", "along", "across", "axis", "v", "relative"}


def _make_tol(raw, name: str, where: str, ref) -> Tol:
    if not isinstance(raw, dict):
        raise SpecError(f"{where}: a tolerance is a table of h, along, across, axis, v, relative (mm)")
    extra = set(raw) - _TOL_KEYS
    if extra:
        raise SpecError(f"{where}: unknown tolerance key(s) {', '.join(sorted(extra))}")
    t = Tol(name, **{k: float(raw[k]) for k in ("h", "along", "across", "v", "relative") if k in raw})
    for k in ("h", "along", "across", "v", "relative"):
        val = getattr(t, k)
        if val is not None and val <= 0:
            raise SpecError(f"{where}: {k} must be positive")
    if t.h is not None and (t.along is not None or t.across is not None):
        raise SpecError(f"{where}: give h, or along/across, not both")
    ax = raw.get("axis")
    if isinstance(ax, (int, float)):
        t.axis_deg = float(ax)
    elif isinstance(ax, (list, tuple)) and len(ax) == 2:
        a, b = ref(ax[0], where + " axis"), ref(ax[1], where + " axis")
        if None in (a.x, a.y, b.x, b.y):
            raise SpecError(f"{where}: axis needs two plan points")
        t.axis_deg = math.degrees(math.atan2(b.y - a.y, b.x - a.x))
    elif ax is not None:
        raise SpecError(f"{where}: axis = degrees (counter-clockwise from local +x) or two points")
    return t


def _resolve_tolerances(lift: Lift, tol_raw: dict, ref) -> None:
    """[tolerance.class.NAME] tables, [tolerance.setout] default, and each object's `tolerance`."""
    for name, raw in (tol_raw.get("class") or {}).items():
        lift.tol_classes[str(name)] = _make_tol(raw, str(name), f"tolerance class {name}", ref)
    if tol_raw.get("setout"):
        lift.tol_default = _make_tol(tol_raw["setout"], "setout", "[tolerance.setout]", ref)
    owners = ([("pour", p) for p in lift.pours] + [("embed", e) for e in lift.embeds]
              + [("opening", o) for o in lift.openings] + [("recess", r) for r in lift.recesses])
    for kind, obj in owners:
        raw = obj.tolerance
        if raw is None:
            continue
        where = f"{kind} {obj.name} tolerance"
        if isinstance(raw, str):
            if raw not in lift.tol_classes:
                known = ", ".join(sorted(lift.tol_classes)) or "none"
                raise SpecError(f"{where}: no class {raw!r} (known: {known})")
            base = lift.tol_classes[raw]
            obj.tol = Tol(**{**base.__dict__})
        else:
            obj.tol = _make_tol(raw, "", where, ref)
        if kind == "embed" and obj.x2 is not None and obj.tol.axis_deg is None:
            obj.tol.axis_deg = math.degrees(math.atan2(obj.y2 - obj.y, obj.x2 - obj.x))  # a rail's own line
        if (obj.tol.along is not None or obj.tol.across is not None) and obj.tol.axis_deg is None:
            raise SpecError(f"{where}: along/across need an axis (degrees or two points; a rail or pipe "
                            "uses its own line)")
    for r in lift.recesses:
        for ang in r.angles:
            raw = r.angle_raw
            if raw is None:
                continue
            where = f"recess {r.name} edge_angle tolerance"
            if isinstance(raw, str):
                if raw not in lift.tol_classes:
                    raise SpecError(f"{where}: no class {raw!r}")
                ang.tol = Tol(**{**lift.tol_classes[raw].__dict__})
            else:
                ang.tol = _make_tol(raw, "", where, ref)
            if ang.tol.axis_deg is None:
                ang.tol.axis_deg = ang.axis_deg  # each angle along its own edge
    d = lift.tol_default
    if d is not None and (d.along is not None or d.across is not None) and d.axis_deg is None:
        raise SpecError("[tolerance.setout]: along/across need an axis")


def tolerance_of(lift: Lift, owner) -> Tol | None:
    return getattr(owner, "tol", None) or lift.tol_default


def _batter_hv(value) -> float:
    """1H:8V or 0.125 both mean 0.125 horizontal per vertical."""
    if isinstance(value, str):
        text = value.strip().upper().replace(" ", "")
        m = re.fullmatch(r"(\d+(?:\.\d+)?)H:(\d+(?:\.\d+)?)V", text)
        if not m:
            raise SpecError(f"batter value {value!r} should be a ratio like 0.125 or '1H:8V'")
        h, v = float(m.group(1)), float(m.group(2))
        if v == 0:
            raise SpecError(f"batter {value!r} has zero vertical")
        return h / v
    return float(value)


def _resolve_drafted_point(ctx, points: dict, val, where: str) -> tuple[float, float]:
    if isinstance(val, dict) and "from" in val:
        src = val["from"]
        if src not in points:
            raise SpecError(f"{where}: point {src!r} is not defined yet")
        from .cad import Pt, line_bearing
        dist_mm = float(val["dist"] if "dist" in val else val["dist_mm"])
        seg = line_bearing(Pt(*points[src]), float(val["bearing_deg"]), dist_mm)
        return seg.b.x, seg.b.y
    return _xy(ctx, val, where)


def _expand_outline(pour_name: str, meta: list):
    """Turn fillet = R on a corner into the tangent points and the arc bulge.

    The corner's own name stays citable as the PI (where the two straight edges meet),
    because that is the point a drawing dimensions to. `<corner>_pc`, `_pt` and `_center`
    are the tangent points and the arc centre. Two fillets that need more than the edge
    between them, or a fillet next to a typed bulge, raise SpecError.
    """
    if not any(fr for *_, fr in meta):
        return [(n, x, y) for n, x, y, _, _ in meta], [b for *_, b, _ in meta], {}, []
    from .cad import Pt, dist, fillet, line
    n = len(meta)
    pts = [Pt(x, y, name) for name, x, y, _, _ in meta]
    cuts = {}
    tangent = [0.0] * n
    extras: dict[str, tuple[float, float]] = {}
    info = []
    for i, (name, x, y, _b, fr) in enumerate(meta):
        if not fr:
            continue
        i0, i1 = (i - 1) % n, (i + 1) % n
        if abs(meta[i0][3]) > 1e-12 or abs(meta[i][3]) > 1e-12:
            raise SpecError(f"pour {pour_name} fillet at {name}: an edge next to this corner already has a bulge; "
                            "draw the corner with fillet or with bulges, not both")
        try:
            _s1, arc, _s2 = fillet(line(pts[i0], pts[i]), line(pts[i], pts[i1]), float(fr))
        except ValueError as err:
            raise SpecError(f"pour {pour_name} fillet at {name}: {err}") from None
        cuts[i] = arc
        tangent[i] = dist(pts[i], arc.start)
        centre = (arc.center.x, arc.center.y)
        extras[name] = (x, y)
        extras[f"{name}_pc"] = (arc.start.x, arc.start.y)
        extras[f"{name}_pt"] = (arc.end.x, arc.end.y)
        extras[f"{name}_center"] = centre
        info.append({"corner": name, "radius": float(fr), "center": centre})
    for i in range(n):
        j = (i + 1) % n
        need = tangent[i] + tangent[j]
        have = dist(pts[i], pts[j])
        if need > have + 1e-6 and tangent[i] > 0 and tangent[j] > 0:
            raise SpecError(f"pour {pour_name}: fillets at {meta[i][0]} and {meta[j][0]} need {need:.1f} mm of the "
                            f"{meta[i][0]}-{meta[j][0]} edge, which is only {have:.1f} mm")
    out, bulges = [], []
    for i, (name, x, y, bulge, _fr) in enumerate(meta):
        if i in cuts:
            arc = cuts[i]
            out.append((f"{name}_pc", arc.start.x, arc.start.y))
            bulges.append(arc.bulge)
            out.append((f"{name}_pt", arc.end.x, arc.end.y))
            bulges.append(0.0)
        else:
            out.append((name, x, y))
            bulges.append(bulge)
    return out, bulges, extras, info


def _resolve_section_cut(raw, ref):
    if not raw:
        return None
    p0 = ref(raw["p0"], "section_cut.p0")
    p1 = ref(raw["p1"], "section_cut.p1")
    if p0.x is None or p1.x is None:
        raise SpecError("section_cut p0 and p1 need both x and y")
    pairs = []
    for rp in raw.get("register", []):
        pairs.append((tuple(float(v) for v in rp["pdf"]), tuple(float(v) for v in rp["at"])))
    out = {"p0": (p0.x, p0.y), "p1": (p1.x, p1.y), "register": pairs}
    known = {"p0", "p1", "register", "tol_mm", "max_gap", "box", "width", "color", "skip", "check", "query"}
    extra = set(raw) - known
    if extra:
        raise SpecError(f"section_cut: unknown key(s) {', '.join(sorted(extra))} (known: {', '.join(sorted(known))})")
    for k in ("tol_mm", "max_gap", "box", "width", "color", "skip", "check", "query"):
        if k in raw:
            out[k] = raw[k]
    return out


def _apply_batters(lift: Lift) -> None:
    """Build the shifted top outline once both planes exist."""
    from .cad import Polyline2D, Pt
    from .cad3d import batter_outline
    for p in lift.pours:
        if p.batter_hv is None:
            continue
        if p.bot is None or p.toc is None:
            raise SpecError(f"pour {p.name}: batter needs both bot and toc")
        c = p.polygon.centroid
        base = Polyline2D([Pt(x, y, n) for n, x, y in p.vertices], list(p.bulges or []), True, p.layer, p.name)
        solid = batter_outline(base, p.bot.z(c.x, c.y), p.toc.z(c.x, c.y), p.batter_hv,
                               p.batter_direction, p.layer, p.color, p.name)
        p.to_vertices = _match_top_ring(p, [(q.x, q.y) for q in solid.to.points])


def _match_top_ring(p: Pour, top: list[tuple[float, float]]) -> list[tuple[str, float, float]]:
    """Top corners in bottom-corner order, named `<corner>_top`.

    The offset library starts the ring wherever it likes, and the DXF writer joins bottom
    and top corners by position, so the order matters. Each bottom corner must have its
    own nearest top corner; anything else (arcs, a corner that vanishes) raises.
    """
    if any(abs(b) > 1e-12 for b in (p.bulges or [])):
        raise SpecError(f"pour {p.name}: batter on an outline with arcs is not supported yet")
    if len(top) != len(p.vertices):
        raise SpecError(f"pour {p.name}: the battered top has {len(top)} corners, the bottom has "
                        f"{len(p.vertices)}; the batter closes a corner off")
    out, used = [], set()
    for n, x, y in p.vertices:
        j = min(range(len(top)), key=lambda k: math.hypot(top[k][0] - x, top[k][1] - y))
        if j in used:
            raise SpecError(f"pour {p.name}: two bottom corners map to one top corner near {n}")
        used.add(j)
        out.append((f"{n}_top", top[j][0], top[j][1]))
    return out


def _apply_sheet(lift: Lift, path: Path, specs: list[dict], units: str, ref) -> None:
    """Resolve registration points now that pour vertices exist. Plan page = the one with register, else the first."""
    pages: list[SheetPage] = []
    primary: SheetPage | None = None
    for s in specs:
        reg_pts = []
        for r in s["register"]:
            pt = ref(r["at"], "sheet.register")
            if pt.x is None or pt.y is None:
                raise SpecError(f"sheet.register: {pt.label} needs both x and y")
            reg_pts.append((tuple(r["pdf"]), (pt.x, pt.y)))
        sp = SheetPage(s["page"], s["id"], _resolve_file(path.parent, s["file"]), s["scale"], reg_pts,
                       _resolve_section_cut(s.get("section_cut"), ref))
        pages.append(sp)
        if reg_pts and primary is None:
            primary = sp
    if primary is None and pages:
        primary = pages[0]
    lift.sheet = SheetCfg(
        file=primary.file if primary else None,
        page=primary.page if primary else 1,
        scale=(primary.scale if primary else "") or next((sp.scale for sp in pages if sp.scale), ""),
        register=primary.register if primary else [],
        snap=bool(specs[0]["snap"]) if specs else True,
        units=units,
        pages=pages or [SheetPage(1, "")],
    )


# ---------------------------------------------------------------- TOC planes


def _fit(pts: list[tuple[float, float, float]], what: str = "TOC") -> Plane:
    a = np.array([[1.0, x, y] for x, y, _ in pts])
    z = np.array([p[2] for p in pts])
    x0, y0 = float(a[:, 1].mean()), float(a[:, 2].mean())
    a[:, 1] -= x0
    a[:, 2] -= y0
    if len(pts) == 1:
        return Plane(float(z[0]), x0, y0)
    if len(pts) == 2 or np.linalg.matrix_rank(a) < 3:
        raise SpecError(f"{what}: need 3 elevations not in a line (or give a grade)")
    c, *_ = np.linalg.lstsq(a, z, rcond=None)
    return Plane(float(c[0]), x0, y0, float(c[1]), float(c[2]))


def _shift(pl: Plane, dz: float) -> Plane:
    """Vertical offset in metres. Grade is unchanged."""
    return Plane(pl.z0 + dz, pl.x0, pl.y0, pl.gx, pl.gy)


def horizontal(pl: Plane) -> bool:
    return abs(pl.gx) < 1e-15 and abs(pl.gy) < 1e-15


def surface_z(lift: Lift, r: Ref) -> float:
    """Elevation in metres for an F1.bot / F1.sw.toc ref, or a level:FF ref."""
    if r.surface == "level":
        if r.z is None:
            raise SpecError(f"{r.label} has no elevation")
        return r.z
    if r.surface == "opening":
        o = lift.opening(r.pour)
        return o.sill if r.vertex == "sill" else o.head
    if r.surface == "recess":
        return lift.recess(r.pour).floor.z(r.x, r.y)
    if not r.surface or not r.pour:
        raise SpecError(f"{r.label} is not an elevation (use F1.bot, F1.toc, F1.sw.bot, or level:FF)")
    p = lift.pour(r.pour)
    plane = p.bot if r.surface == "bot" else p.toc
    if plane is None:
        raise SpecError(f"{r.label}: pour {p.name} has no {r.surface}")
    if r.vertex:
        x, y = p.vertex(r.vertex)
        return plane.z(x, y)
    if not horizontal(plane):
        raise SpecError(f"{r.label} is sloped; use a vertex ({p.name}.sw.{r.surface})")
    return plane.z(0.0, 0.0)


def _plane_from_spec(lift: Lift, p: Pour, spec, surface: str) -> Plane:
    """surface is 'toc' or 'bot'. A fitted toc is stored under the pour name, as before."""
    label = "TOC" if surface == "toc" else "U/S"
    if isinstance(spec, (int, float)):
        return Plane(float(spec))
    if not isinstance(spec, dict):
        raise SpecError(f"pour {p.name}: {surface} must be a number or a table")
    if spec.get("fit") == "elev":
        pts, idx = [], []
        for i, e in enumerate(lift.elevs):
            if e.of == surface and e.at is not None and e.at.x is not None and e.at.y is not None and (
                    e.pour == p.name or (e.pour is None and _inside(p, e.at))) and not e.query:
                pts.append((e.at.x, e.at.y, e.value))
                idx.append(i)
        if not pts:
            raise SpecError(f"pour {p.name}: {surface} fit = 'elev' but no [[elev]] of = {surface!r} lies on it")
        plane = _fit(pts, label)
        info = {"n": len(pts), "blunder": None, "suspects": [], "pour": p.name, "surface": surface}
        res = [abs(plane.z(x, y) - z) for x, y, z in pts]
        tol = max((lift.elevs[i].tol for i in idx), default=0.001)
        if len(pts) >= 4 and max(res) > tol:
            # Which single elevation, left out, lets the rest form a plane? With 4 corners every one does
            # (3 points always fit), so the cited grades break the tie - like isolating a blunder needs redundancy.
            grades = [g for g in lift.grades if g.pour == p.name and not g.query] if surface == "toc" else []
            cands = []
            for k in range(len(pts)):
                rest = pts[:k] + pts[k + 1:]
                try:
                    pl = _fit(rest, label)
                except SpecError:
                    continue
                if max(abs(pl.z(x, y) - z) for x, y, z in rest) <= tol:
                    cands.append((k, pl))
            fits_grades = [(k, pl) for k, pl in cands
                           if grades and all(abs(pl.grade_pct(g.axis) - g.value) <= g.tol for g in grades)]
            if len(fits_grades) == 1:
                k, plane = fits_grades[0]
                info["blunder"] = idx[k]
            else:
                info["suspects"] = [idx[k] for k, _ in (fits_grades or cands)]
        lift.plane_fits[p.name if surface == "toc" else f"{p.name}:bot"] = info
        return plane
    if "at" in spec:
        at = spec["at"]
        if isinstance(at, str) and "." not in at:
            x0, y0 = p.vertex(at)
        elif isinstance(at, str):
            pn, vn = at.split(".", 1)
            x0, y0 = lift.pour(pn).vertex(vn)
        else:
            c = _Ctx()
            c.gx, c.gy, c.vars = lift.grids_x, lift.grids_y, lift.vars
            x0, y0 = _xy(c, at, f"pour {p.name} {surface}.at")
        return Plane(float(spec["z"]), x0, y0, float(spec.get("grade_x", 0)) / 100 / 1000,
                     float(spec.get("grade_y", 0)) / 100 / 1000)
    raise SpecError(f"pour {p.name}: {surface} table needs fit = 'elev' or at/z/grade_x/grade_y")


def _ring_vertices(p: Pour):
    yield from p.vertices
    for h in p.holes:
        yield from h


def _build_planes(lift: Lift) -> None:
    for p in lift.pours:
        has_toc, has_bot = p.toc_spec is not None, p.bot_spec is not None
        has_th = p.thickness_mm is not None
        if not has_toc and not has_bot and not has_th:
            continue
        if has_th and not has_toc and not has_bot:
            raise SpecError(f"pour {p.name}: thickness needs toc or bot")
        if has_bot and not has_toc and not has_th:
            raise SpecError(f"pour {p.name}: bot needs toc or thickness")
        if has_toc:
            p.toc = _plane_from_spec(lift, p, p.toc_spec, "toc")
        if has_bot:
            p.bot = _plane_from_spec(lift, p, p.bot_spec, "bot")
        if p.toc is not None and p.bot is not None and has_th:
            for _, x, y in _ring_vertices(p):
                dz = (p.toc.z(x, y) - p.bot.z(x, y)) * 1000.0
                if abs(dz - p.thickness_mm) > 0.5:
                    raise SpecError(
                        f"pour {p.name}: thickness {p.thickness_mm:g} mm does not match toc - bot ({dz:.1f} mm)")
        elif p.toc is not None and has_th and p.bot is None:
            p.bot = _shift(p.toc, -p.thickness_mm / 1000.0)
        elif p.bot is not None and has_th and p.toc is None:
            p.toc = _shift(p.bot, p.thickness_mm / 1000.0)


def thickness_mm(p: Pour) -> float | None:
    """Vertical thickness in mm, from the given thickness or from toc - bot."""
    if p.toc is None or p.bot is None:
        return p.thickness_mm
    ds = [(p.toc.z(x, y) - p.bot.z(x, y)) * 1000.0 for _, x, y in p.vertices]
    if p.thickness_mm is not None:
        return p.thickness_mm
    return sum(ds) / len(ds) if ds else None


def _bot_elev(p: Pour) -> float:
    c = p.polygon.centroid
    return round(p.bot.z(c.x, c.y), 3)  # 1 mm


def _build_aprons(lift: Lift) -> None:
    for a in lift.aprons:
        if a.pour_names:
            selected = [lift.pour(n) for n in a.pour_names]
        else:
            selected = [p for p in lift.pours if p.group == a.group]
            if not selected:
                raise SpecError(f"apron {a.name}: no pours in group {a.group!r}")
        if a.min_thickness_mm is not None:
            kept = []
            for p in selected:
                th = thickness_mm(p)
                if th is not None and th > a.min_thickness_mm + 1e-6:
                    kept.append(p)
            selected = kept
        if not selected:
            raise SpecError(f"apron {a.name}: no pours left after the thickness filter")
        if a.at == "elev":
            groups: dict[float, list[Pour]] = {float(a.elev): selected}
        else:
            groups = {}
            for p in selected:
                if p.bot is None:
                    raise SpecError(
                        f"apron {a.name}: pour {p.name} has no bottom (set bot or thickness, or elev = ...)")
                groups.setdefault(_bot_elev(p), []).append(p)
        parts = []
        for z, ps in groups.items():
            uni = unary_union([p.polygon for p in ps])
            if uni.is_empty:
                continue
            buf = uni.buffer(a.offset_mm, join_style=2, mitre_limit=5.0)
            geoms = list(buf.geoms) if buf.geom_type == "MultiPolygon" else [buf]
            for g in geoms:
                if g.geom_type != "Polygon":
                    continue
                parts.append((list(g.exterior.coords), float(z), uni))
                for ring in g.interiors:
                    parts.append((list(ring.coords), float(z), uni))
        a.parts = parts


def _validate_layers(lift: Lift) -> None:
    seen: dict[str, int] = {}

    def take(name: str, color: int, where: str) -> None:
        prev = seen.get(name)
        if prev is not None and prev != color:
            raise SpecError(f"layer {name} is ACI {prev} and ACI {color} ({where})")
        seen[name] = color

    for p in lift.pours:
        for lname, color, _role in pour_layer_specs(p):
            take(lname, color, f"pour {p.name}")
    for a in lift.aprons:
        take(a.layer, 4 if a.color is None else a.color, f"apron {a.name}")


def _inside(p: Pour, r: Ref) -> bool:
    if r.x is None or r.y is None:
        return False
    return p.polygon.buffer(0.5).contains(Point(r.x, r.y))


def pour_at(lift: Lift, x: float, y: float) -> Pour | None:
    for p in lift.pours:
        if p.polygon.buffer(0.5).contains(Point(x, y)):
            return p
    return None
