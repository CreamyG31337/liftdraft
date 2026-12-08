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
class SheetPage:
    """One page of the source PDF. `id` is the citation prefix ("" , "P2", "S2")."""

    page: int
    id: str = ""
    file: Path | None = None
    scale: str = ""
    register: list[tuple[tuple[float, float], tuple[float, float]]] = field(default_factory=list)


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
    plane_fits: dict[str, dict] = field(default_factory=dict)  # pour -> fit info (residuals, blunder)
    contacts: list[set[str]] = field(default_factory=list)  # pour-name sets that may touch at 0 mm
    aprons: list[Apron] = field(default_factory=list)
    levels: dict[str, float] = field(default_factory=dict)
    ignore_boxes: list[IgnoreRegion] = field(default_factory=list)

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
        return [{"page": 1, "id": "", "file": None, "scale": "", "register": [], "snap": True}]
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
            } for n in nums]
        return [{
            "page": primary,
            "id": "",
            "file": sh.get("file"),
            "scale": str(sh.get("scale", "")),
            "register": list(sh.get("register", [])),
            "snap": bool(sh.get("snap", True)),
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
        if "code" in p:
            code = str(p["code"])
        elif "layer" in p:
            code = str(p["layer"])
        else:
            code = name
        layer = str(p["layer"]) if "layer" in p else "LD-POUR"
        if not layer.strip():
            raise SpecError(f"pour {name}: layer is empty")
        pours.append(Pour(
            name, verts, p.get("toc"), note=p.get("note", ""), holes=holes,
            bot_spec=p.get("bot"),
            thickness_mm=ctx.ev(p["thickness"], f"pour {name} thickness") if "thickness" in p else None,
            layer=layer,
            color=_aci(p["color"], f"pour {name} color") if "color" in p else None,
            code=code,
            group=str(p.get("group") or ""),
        ))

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
        contacts=[],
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
        elif of in ("toc", "bot", "top"):
            if "at" not in e:
                raise SpecError(f"{where}: at is required")
            at = ref(e["at"], where)
            em = lift.embed(e["at"]) if isinstance(e["at"], str) else None
            em_name = em.name if em else None
        else:
            known = ", ".join(sorted(lift.levels)) or "none"
            raise SpecError(f"{where}: of = {of!r} is not toc, bot, top, or a [levels] name ({known})")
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
        lift.givens.append(GivenCheck(g["embed"], g["attr"], ctx.ev(g["value"], "given value") * gscale,
                                      qualify_ids(g, pages, "given"), g.get("query", ""), unit=gu))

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
    _build_aprons(lift)
    _validate_layers(lift)
    return lift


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
        sp = SheetPage(s["page"], s["id"], _resolve_file(path.parent, s["file"]), s["scale"], reg_pts)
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
