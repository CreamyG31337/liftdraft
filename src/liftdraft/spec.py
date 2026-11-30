"""Read a lift spec (TOML) into a model: grids, pours, embeds, joints, and the checks cited from the sheet.

Plan units are millimetres in the drawing's local grid frame (x along the lettered grids, y along the numbered
ones, as drawn). Elevations are metres. Site coordinates come from [site].

The spec says WHAT the drawing says (dimensions, offsets, elevations), with a `sheet` id for every number that
came off the sheet. Code computes the geometry; nobody types coordinates.
"""
from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from shapely.geometry import Point, Polygon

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

    @property
    def polygon(self) -> Polygon:
        return Polygon(
            [(x, y) for _, x, y in self.vertices],
            [[(x, y) for _, x, y in h] for h in self.holes],
        )

    def vertex(self, name: str) -> tuple[float, float]:
        for n, x, y in self.vertices:
            if n == name:
                return x, y
        for h in self.holes:
            for n, x, y in h:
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


@dataclass
class Joint:
    a: str
    b: str
    width: float
    sheet: list[str] = field(default_factory=list)
    unit: str = "mm"


@dataclass
class Ref:
    """A dimension end: a point, or a grid line (only one coordinate known)."""

    label: str
    x: float | None
    y: float | None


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
    at: Ref
    pour: str | None
    of: str  # toc | top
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


@dataclass
class SheetCfg:
    file: Path | None = None
    page: int = 1
    scale: str = ""
    register: list[tuple[tuple[float, float], tuple[float, float]]] = field(default_factory=list)  # (pdf, local)
    snap: bool = True
    units: str = "mm"  # "mm" | "m" (plan dimension units printed on the sheet)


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
    plane_fits: dict[str, dict] = field(default_factory=dict)  # pour -> fit info (residuals, blunder)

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
        verts = []
        for j, v in enumerate(p.get("outline", [])):
            if isinstance(v, dict):
                vn = v.get("n") or f"v{j}"
                x, y = _xy(ctx, v, f"pour {name} vertex {vn}")
            else:
                vn = f"v{j}"
                x, y = _xy(ctx, v, f"pour {name} vertex {j}")
            verts.append((vn, x, y))
        if len(verts) < 3:
            raise SpecError(f"pour {name}: outline needs at least 3 vertices")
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
        pours.append(Pour(name, verts, p.get("toc"), note=p.get("note", ""), holes=holes))

    embeds: list[Embed] = []
    for i, e in enumerate(raw.get("embed", [])):
        name = e.get("name") or f"E{i + 1}"
        x, y = _xy(ctx, e["at"], f"embed {name}")
        kw = dict(
            kind=e.get("kind", "point"),
            dia=ctx.ev(e.get("dia", 0), f"embed {name} dia"),
            top=float(e["top"]) if "top" in e else None,
            proj=ctx.ev(e["proj"], f"embed {name} proj") if "proj" in e else None,
            min_edge=ctx.ev(e.get("min_edge", 0), f"embed {name} min_edge"),
            pour=e.get("pour"),
        )
        pat = e.get("pattern")
        if pat:
            nx, ny = int(pat.get("nx", 1)), int(pat.get("ny", 1))
            dx = ctx.ev(pat.get("dx", 0), f"embed {name} pattern dx")
            dy = ctx.ev(pat.get("dy", 0), f"embed {name} pattern dy")
            k = 0
            for jy in range(ny):
                for jx in range(nx):
                    k += 1
                    embeds.append(Embed(f"{name}-{k}", x=x + jx * dx, y=y + jy * dy, group=name, **kw))
        else:
            embeds.append(Embed(name, x=x, y=y, **kw))

    sh = raw.get("sheet", {})
    sheet_units = str(sh.get("units", "mm")).strip().lower()
    if sheet_units not in ("mm", "m"):
        raise SpecError(f"sheet.units: expected 'mm' or 'm', got {sheet_units!r}")

    def _unit_scale(u: str, where: str) -> tuple[str, float]:
        u = str(u).strip().lower()
        if u == "mm":
            return "mm", 1.0
        if u == "m":
            return "m", 1000.0
        raise SpecError(f"{where}: expected unit 'mm' or 'm', got {u!r}")

    joints = []
    for j in raw.get("joint", []):
        ju, jscale = _unit_scale(j.get("unit", sheet_units), "joint unit")
        joints.append(Joint(j["between"][0], j["between"][1], ctx.ev(j["width"], "joint width") * jscale,
                            _ids(j.get("sheet")), unit=ju))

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
        sheet=SheetCfg(),
        near_gap=float(tol.get("near_gap_mm", 50.0)),
        first_point=int(raw.get("output", {}).get("first_point", 1000)),
    )
    names = [p.name for p in pours] + [e.name for e in embeds]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        raise SpecError(f"duplicate names: {', '.join(sorted(dup))}")

    # site
    s = raw.get("site", {})
    if s:
        o = s.get("origin", {})
        ox, oy = _xy(ctx, o.get("at", [0, 0]), "site.origin")
        lift.site = Site(ox, oy, float(o.get("N", 0)), float(o.get("E", 0)), float(s.get("bearing_deg", 0)))

    def ref(v, where: str) -> Ref:
        """'grid:A' / '@A', 'P1.sw', 'AB-1' (embed), or [x, y]."""
        if isinstance(v, str):
            t = v.strip()
            if t.startswith("grid:") or (t.startswith("@") and all(c not in t for c in "+-*/ ")):
                g = t.split(":", 1)[1] if t.startswith("grid:") else t[1:]
                if g in ctx.gx and g in ctx.gy:
                    raise SpecError(f"{where}: grid {g} is ambiguous")
                if g in ctx.gx:
                    return Ref(f"grid {g}", ctx.gx[g], None)
                if g in ctx.gy:
                    return Ref(f"grid {g}", None, ctx.gy[g])
                raise SpecError(f"{where}: unknown grid {g!r}")
            em = lift.embed(t)
            if em:
                return Ref(t, em.x, em.y)
            if "." in t:
                pn, vn = t.split(".", 1)
                try:
                    x, y = lift.pour(pn).vertex(vn)
                except SpecError as err:
                    raise SpecError(f"{where}: {err}") from None
                return Ref(t, x, y)
            raise SpecError(f"{where}: can't find {t!r} (use grid:A, P1.sw, an embed name, or [x, y])")
        x, y = _xy(ctx, v, where)
        return Ref(f"({x:.1f}, {y:.1f})", x, y)

    for i, d in enumerate(raw.get("dim", [])):
        where = f"dim #{i + 1} ({d.get('sheet', '')})"
        a, b = ref(d["a"], where + " a"), ref(d["b"], where + " b")
        axis = d.get("axis")
        if axis is None:
            if a.y is None or b.y is None:
                axis = "x"
            elif a.x is None or b.x is None:
                axis = "y"
            else:
                raise SpecError(f"{where}: say axis = 'x', 'y' or 'aligned'")
        du, dscale = _unit_scale(d.get("unit", sheet_units), where + " unit")
        lift.dims.append(
            DimCheck(
                ctx.ev(d["value"], where) * dscale, a, b, axis, _ids(d.get("sheet")), float(d.get("tol", tol_dim)),
                d.get("query", ""), d.get("note", ""), unit=du,
            )
        )

    for i, e in enumerate(raw.get("elev", [])):
        where = f"elev #{i + 1} ({e.get('sheet', '')})"
        at = ref(e["at"], where)
        em = lift.embed(e["at"]) if isinstance(e["at"], str) else None
        lift.elevs.append(
            ElevCheck(
                float(e["value"]), at, e.get("pour"), e.get("of", "toc"), _ids(e.get("sheet")),
                float(e.get("tol_mm", tol_elev * 1000)) / 1000.0, e.get("query", ""), em.name if em else None,
            )
        )

    for g in raw.get("grade", []):
        lift.grades.append(
            GradeCheck(g["pour"], g.get("axis", "x"), float(g["value"]), _ids(g.get("sheet")),
                       float(g.get("tol", tol_grade)), g.get("query", ""), g.get("note", ""))
        )

    for i, t in enumerate(raw.get("tie", [])):
        lift.ties.append(
            TieCheck(ref(t["at"], f"tie #{i + 1}"), float(t["N"]), float(t["E"]), _ids(t.get("sheet")),
                     float(t.get("tol_mm", tol_tie)), t.get("query", ""))
        )

    for g in raw.get("given", []):
        gu, gscale = _unit_scale(g.get("unit", "mm"), "given unit")
        lift.givens.append(GivenCheck(g["embed"], g["attr"], ctx.ev(g["value"], "given value") * gscale,
                                      _ids(g.get("sheet")), g.get("query", ""), unit=gu))

    for ig in raw.get("ignore", []):
        for sid in _ids(ig.get("sheet")):
            lift.ignore[sid] = ig.get("reason", "")

    if sh:
        f = sh.get("file")
        reg_pts = []
        for r in sh.get("register", []):
            pt = ref(r["at"], "sheet.register")
            if pt.x is None or pt.y is None:
                raise SpecError(f"sheet.register: {pt.label} needs both x and y")
            reg_pts.append((tuple(r["pdf"]), (pt.x, pt.y)))
        lift.sheet = SheetCfg(
            file=(path.parent / f) if f else None,
            page=int(sh.get("page", 1)),
            scale=str(sh.get("scale", "")),
            register=reg_pts,
            snap=bool(sh.get("snap", True)),
            units=sheet_units,
        )

    _build_planes(lift)
    return lift


# ---------------------------------------------------------------- TOC planes


def _fit(pts: list[tuple[float, float, float]]) -> Plane:
    a = np.array([[1.0, x, y] for x, y, _ in pts])
    z = np.array([p[2] for p in pts])
    x0, y0 = float(a[:, 1].mean()), float(a[:, 2].mean())
    a[:, 1] -= x0
    a[:, 2] -= y0
    if len(pts) == 1:
        return Plane(float(z[0]), x0, y0)
    if len(pts) == 2 or np.linalg.matrix_rank(a) < 3:
        raise SpecError("TOC: need 3 elevations not in a line (or give a grade)")
    c, *_ = np.linalg.lstsq(a, z, rcond=None)
    return Plane(float(c[0]), x0, y0, float(c[1]), float(c[2]))


def _build_planes(lift: Lift) -> None:
    for p in lift.pours:
        t = p.toc_spec
        if t is None:
            continue
        if isinstance(t, (int, float)):
            p.toc = Plane(float(t))
            continue
        if not isinstance(t, dict):
            raise SpecError(f"pour {p.name}: toc must be a number or a table")
        if t.get("fit") == "elev":
            # plane from this pour's cited elevations, with blunder detection
            pts, idx = [], []
            for i, e in enumerate(lift.elevs):
                if e.of == "toc" and (e.pour == p.name or (e.pour is None and _inside(p, e.at))) and not e.query:
                    pts.append((e.at.x, e.at.y, e.value))
                    idx.append(i)
            if not pts:
                raise SpecError(f"pour {p.name}: toc fit = 'elev' but no [[elev]] lies on it")
            plane = _fit(pts)
            info = {"n": len(pts), "blunder": None, "suspects": []}
            res = [abs(plane.z(x, y) - z) for x, y, z in pts]
            tol = max((lift.elevs[i].tol for i in idx), default=0.001)
            if len(pts) >= 4 and max(res) > tol:
                # Which single elevation, left out, lets the rest form a plane? With 4 corners every one does
                # (3 points always fit), so the cited grades break the tie - like isolating a blunder needs redundancy.
                grades = [g for g in lift.grades if g.pour == p.name and not g.query]
                cands = []
                for k in range(len(pts)):
                    rest = pts[:k] + pts[k + 1:]
                    try:
                        pl = _fit(rest)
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
            p.toc = plane
            lift.plane_fits[p.name] = info
        elif "at" in t:
            at = t["at"]
            if isinstance(at, str) and "." not in at:
                x0, y0 = p.vertex(at)
            elif isinstance(at, str):
                pn, vn = at.split(".", 1)
                x0, y0 = lift.pour(pn).vertex(vn)
            else:
                c = _Ctx()
                c.gx, c.gy, c.vars = lift.grids_x, lift.grids_y, lift.vars
                x0, y0 = _xy(c, at, f"pour {p.name} toc.at")
            p.toc = Plane(float(t["z"]), x0, y0, float(t.get("grade_x", 0)) / 100 / 1000,
                          float(t.get("grade_y", 0)) / 100 / 1000)
        else:
            raise SpecError(f"pour {p.name}: toc table needs fit = 'elev' or at/z/grade_x/grade_y")


def _inside(p: Pour, r: Ref) -> bool:
    if r.x is None or r.y is None:
        return False
    return p.polygon.buffer(0.5).contains(Point(r.x, r.y))


def pour_at(lift: Lift, x: float, y: float) -> Pour | None:
    for p in lift.pours:
        if p.polygon.buffer(0.5).contains(Point(x, y)):
            return p
    return None
