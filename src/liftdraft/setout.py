"""Setting-out tolerances on every stake point, and the as-built check against them.

A gate guide, a sill beam or a crane rail has to be set to a few millimetres, often tighter across
its line than along it, and an anchor template has to be right relative to itself even when the
template as a whole is allowed more. The spec says so per embed (or per class); this module

- writes `<lift>-setout.csv`: every stake point with its group and its tolerance, the across/along
  axis given as a grid bearing, ready for the field and for QC;
- checks an as-built shot file (P,N,E,Z,Code) against the design: each design point is matched to a
  shot (by code, by point name, by number, or nearest in 3D), its miss is split into along / across
  / radial / vertical and compared with its tolerance, and groups with a `relative` tolerance are
  best-fitted as a whole (translation + rotation) and their residuals compared with it.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .spec import Lift, Tol, tolerance_of


@dataclass
class SetoutPoint:
    p: int
    N: float
    E: float
    z: float | None
    code: str
    name: str  # first word of the code: P1.sw, AB-3, W1.a, R1+3000
    kind: str  # pour | embed | opening | recess | other
    owner: str
    group: str  # what a relative tolerance is fitted over
    tol: Tol | None


def _owner(lift: Lift, name: str):
    """(kind, object) a stake point belongs to, from its name."""
    stem = name
    for sep in ("+", "-END"):
        if sep in stem and lift.embed(stem.split(sep)[0]):
            stem = stem.split(sep)[0]
    e = lift.embed(stem)
    if e is not None:
        return "embed", e
    head = name.split(".", 1)[0]
    for kind, finder in (("opening", lift.opening), ("recess", lift.recess), ("embed", lift.embed)):
        obj = finder(head)
        if obj is not None:
            return kind, obj
    try:
        return "pour", lift.pour(head)
    except Exception:
        return "other", None


def setout_points(lift: Lift) -> list[SetoutPoint]:
    from .outputs import stake_points

    out = []
    for p, N, E, z, code in stake_points(lift):
        name = code.split()[0] if code else str(p)
        kind, obj = _owner(lift, name)
        tol = tolerance_of(lift, obj) if obj is not None else lift.tol_default
        group = (getattr(obj, "group", "") or getattr(obj, "name", "")) if obj is not None else ""
        if kind == "recess" and name.count(".") >= 1:
            stem = name.split("+")[0].rsplit(".", 1)[0] if "+" not in name else name.split("+")[0]
            ang = next((g for g in obj.angles if g.name == stem), None)
            if ang is not None:  # an edge angle has its own tolerance, along its own edge
                tol, group = ang.tol or tol, ang.name
        out.append(SetoutPoint(p, N, E, z, code, name, kind, getattr(obj, "name", ""), group, tol))
    return out


def has_tolerances(lift: Lift) -> bool:
    return bool(lift.tol_default or any(getattr(o, "tol", None) for o in
                                        [*lift.pours, *lift.embeds, *lift.openings, *lift.recesses]))


def axis_azimuth(lift: Lift, axis_deg: float) -> float:
    """A local axis direction as a grid bearing (degrees clockwise from grid north)."""
    x0, y0 = lift.site.ox, lift.site.oy
    a = math.radians(axis_deg)
    N0, E0 = lift.site.to_site(x0, y0)
    N1, E1 = lift.site.to_site(x0 + 1000 * math.cos(a), y0 + 1000 * math.sin(a))
    return math.degrees(math.atan2(E1 - E0, N1 - N0)) % 360.0


def write_setout_csv(lift: Lift, path: Path) -> Path:
    def f(v):
        return "" if v is None else f"{v:g}"

    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["P", "N", "E", "Z", "Code", "Group", "Tol_H_mm", "Tol_Along_mm", "Tol_Across_mm",
                    "Axis_Bearing_deg", "Tol_V_mm", "Tol_Relative_mm", "Class"])
        for s in setout_points(lift):
            t = s.tol
            w.writerow([s.p, f"{s.N:.4f}", f"{s.E:.4f}", "" if s.z is None else f"{s.z:.4f}", s.code, s.group,
                        f(t and t.h), f(t and t.along), f(t and t.across),
                        "" if not t or t.axis_deg is None else f"{axis_azimuth(lift, t.axis_deg):.4f}",
                        f(t and t.v), f(t and t.relative), (t.name if t else "")])
    return path


# ---------------------------------------------------------------- as-built


@dataclass
class Shot:
    p: str
    N: float
    E: float
    z: float | None
    code: str


def read_shots(path: str | Path, order: str = "PNEZD") -> list[Shot]:
    """A P,N,E,Z,Code CSV. A header row naming the columns is used if present; otherwise `order`."""
    rows = list(csv.reader(open(path, encoding="utf-8-sig")))
    rows = [r for r in rows if r and any(c.strip() for c in r)]
    if not rows:
        return []
    names = {"P": ("p", "point", "pt", "name", "id"), "N": ("n", "northing", "north", "y"),
             "E": ("e", "easting", "east", "x"), "Z": ("z", "elevation", "elev", "h"),
             "D": ("d", "code", "desc", "description", "feature")}
    head = [c.strip().lower() for c in rows[0]]
    cols = {}
    for key, aliases in names.items():
        for i, h in enumerate(head):
            if h in aliases:
                cols.setdefault(key, i)
    if {"N", "E"} <= set(cols):
        rows = rows[1:]
    else:
        cols = {k: i for i, k in enumerate(order.upper())}
    out = []
    for r in rows:
        def get(k):
            i = cols.get(k)
            return r[i].strip() if i is not None and i < len(r) else ""
        try:
            N, E = float(get("N")), float(get("E"))
        except ValueError:
            continue
        z = get("Z")
        out.append(Shot(get("P"), N, E, float(z) if z else None, get("D")))
    return out


@dataclass
class Miss:
    design: SetoutPoint
    shot: Shot | None
    how: str = ""  # code | name | number | nearest
    dN: float = 0.0  # mm, shot - design
    dE: float = 0.0
    dz: float | None = None
    radial: float = 0.0
    along: float | None = None
    across: float | None = None
    status: str = "NOT SHOT"  # OK | OUT | NO TOL | NOT SHOT
    why: str = ""


def _norm(s: str) -> str:
    return " ".join(s.split()).upper()


def match(design: list[SetoutPoint], shots: list[Shot], radius_mm: float = 100.0,
          by_number: bool = False) -> tuple[list[Miss], list[Shot]]:
    """Pair design points with shots. Each shot is used once. Unmatched shots are returned."""
    free = list(range(len(shots)))
    misses = [Miss(d, None) for d in design]

    def take(i_d, i_s, how):
        misses[i_d].shot = shots[i_s]
        misses[i_d].how = how
        free.remove(i_s)

    if by_number:
        for i, d in enumerate(design):
            hit = [j for j in free if shots[j].p == str(d.p)]
            if len(hit) == 1:
                take(i, hit[0], "number")
    by_code: dict[str, list[int]] = {}
    for j in free:
        by_code.setdefault(_norm(shots[j].code), []).append(j)
    for i, d in enumerate(design):
        if misses[i].shot is None:
            hit = [j for j in by_code.get(_norm(d.code), []) if j in free]
            if len(hit) == 1:
                take(i, hit[0], "code")
    name_count: dict[str, int] = {}
    for d in design:
        name_count[_norm(d.name)] = name_count.get(_norm(d.name), 0) + 1
    for i, d in enumerate(design):
        if misses[i].shot is not None or name_count[_norm(d.name)] != 1:
            continue
        hit = [j for j in free if _norm(shots[j].code.split()[0] if shots[j].code else "") == _norm(d.name)
               or _norm(shots[j].p) == _norm(d.name)]
        if len(hit) == 1:
            take(i, hit[0], "name")

    # nearest in 3D, both ways: the shot's nearest unmatched design point must be this one
    def dist(d, s):
        dz = 0.0 if d.z is None or s.z is None else (s.z - d.z) * 1000.0
        return math.sqrt(((s.N - d.N) * 1000.0) ** 2 + ((s.E - d.E) * 1000.0) ** 2 + dz * dz)

    open_d = [i for i, m in enumerate(misses) if m.shot is None]
    for i in open_d:
        if not free:
            break
        j = min(free, key=lambda k: dist(design[i], shots[k]))
        if dist(design[i], shots[j]) > radius_mm:
            continue
        back = min((k for k in open_d if misses[k].shot is None), key=lambda k: dist(design[k], shots[j]))
        if back == i:
            take(i, j, "nearest")
    return misses, [shots[j] for j in free]


def assess(lift: Lift, misses: list[Miss]) -> list[Miss]:
    for m in misses:
        if m.shot is None:
            continue
        d, s, t = m.design, m.shot, m.design.tol
        m.dN, m.dE = (s.N - d.N) * 1000.0, (s.E - d.E) * 1000.0
        m.dz = None if d.z is None or s.z is None else (s.z - d.z) * 1000.0
        dx, dy = lift.site.local_delta(m.dN, m.dE)
        m.radial = math.hypot(dx, dy)
        if t is not None and t.axis_deg is not None:
            ux, uy = math.cos(math.radians(t.axis_deg)), math.sin(math.radians(t.axis_deg))
            m.along, m.across = dx * ux + dy * uy, -dx * uy + dy * ux
        if t is None:
            m.status = "NO TOL"
            continue
        bad = []
        if t.h is not None and m.radial > t.h + 1e-9:
            bad.append(f"plan {m.radial:.1f} > {t.h:g}")
        if t.along is not None and abs(m.along) > t.along + 1e-9:
            bad.append(f"along {m.along:+.1f} > {t.along:g}")
        if t.across is not None and abs(m.across) > t.across + 1e-9:
            bad.append(f"across {m.across:+.1f} > {t.across:g}")
        if t.v is not None:
            if m.dz is None:
                bad.append("no elevation shot")
            elif abs(m.dz) > t.v + 1e-9:
                bad.append(f"level {m.dz:+.1f} > {t.v:g}")
        m.status = "OUT" if bad else "OK"
        m.why = "; ".join(bad)
    return misses


@dataclass
class GroupFit:
    group: str
    n: int
    shift_mm: float  # centroid miss in plan
    rotation_deg: float
    worst_residual_mm: float
    worst_point: str
    tol: float
    status: str
    out_of_shape: list[tuple[str, float]] | None = None  # (point, residual mm) over the relative tolerance


def group_fits(lift: Lift, misses: list[Miss]) -> list[GroupFit]:
    """Rigid 2D best fit (rotation + translation) of each group with a relative tolerance."""
    groups: dict[str, list[Miss]] = {}
    for m in misses:
        t = m.design.tol
        if m.shot is not None and t is not None and t.relative is not None and m.design.group:
            groups.setdefault(m.design.group, []).append(m)
    out = []
    for g, ms in sorted(groups.items()):
        tol = ms[0].design.tol.relative
        if len(ms) < 2:
            out.append(GroupFit(g, len(ms), 0.0, 0.0, 0.0, "", tol, "TOO FEW"))
            continue
        D = np.array([lift.site.to_local(m.design.N, m.design.E) for m in ms])
        S = np.array([lift.site.to_local(m.shot.N, m.shot.E) for m in ms])
        # Least squares spreads one bad point over the rest and hides a second one. So: fit, set the
        # worst point aside while it is out, refit on the others (keeping at least 3), then measure
        # every point against that fit.
        keep = np.ones(len(ms), dtype=bool)
        while True:
            R, dc, sc = _rigid(D[keep], S[keep])
            res = np.hypot(*(((S - sc) @ R.T + dc) - D).T)
            worst = int(np.where(keep, res, -1.0).argmax())
            if res[worst] <= tol + 1e-9 or keep.sum() <= 3:
                break
            keep[worst] = False
        k = int(res.argmax())
        over = [(ms[i].design.name, float(res[i])) for i in np.argsort(-res) if res[i] > tol + 1e-9]
        # R turns the shots back onto the design; the template as built is turned the other way
        out.append(GroupFit(g, len(ms), float(np.hypot(*(sc - dc))), -math.degrees(math.atan2(R[1, 0], R[0, 0])),
                            float(res[k]), ms[k].design.name, tol, "OK" if res[k] <= tol + 1e-9 else "OUT", over))
    return out


def _rigid(D: np.ndarray, S: np.ndarray):
    """Rotation R and centroids so that (S - sc) @ R.T + dc best fits D (Kabsch, no mirror)."""
    dc, sc = D.mean(0), S.mean(0)
    U, _sv, Vt = np.linalg.svd((S - sc).T @ (D - dc))
    R = (U @ Vt).T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = (U @ Vt).T
    return R, dc, sc


def write_asbuilt(lift: Lift, misses: list[Miss], extra: list[Shot], fits: list[GroupFit], out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    csv_path = out / f"{lift.name}-asbuilt.csv"

    def f(v, nd=1):
        return "" if v is None else f"{v:.{nd}f}"

    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Design_P", "Code", "Group", "Shot_P", "Shot_Code", "Matched_By", "dN_mm", "dE_mm", "dZ_mm",
                    "Plan_mm", "Along_mm", "Across_mm", "Tolerance", "Status", "Why"])
        for m in misses:
            d = m.design
            w.writerow([d.p, d.code, d.group, m.shot.p if m.shot else "", m.shot.code if m.shot else "", m.how,
                        f(m.dN) if m.shot else "", f(m.dE) if m.shot else "", f(m.dz),
                        f(m.radial) if m.shot else "", f(m.along), f(m.across),
                        d.tol.label() if d.tol else "", m.status, m.why])
    files["as-built table"] = csv_path

    counts: dict[str, int] = {}
    for m in misses:
        counts[m.status] = counts.get(m.status, 0) + 1
    outs = [m for m in misses if m.status == "OUT"]
    bad_fits = [g for g in fits if g.status == "OUT"]
    lines = [f"# As-built check: {lift.name}", "",
             ("**PASS**: every shot point is inside its tolerance." if not outs and not bad_fits else
              f"**OUT OF TOLERANCE**: {len(outs)} point(s), {len(bad_fits)} group(s)."), "",
             "  ".join(f"{k} {v}" for k, v in sorted(counts.items())), "",
             "Misses are shot minus design, millimetres. Along / across are on the tolerance's axis.", ""]
    if outs:
        lines += ["## Out of tolerance", "", "| point | code | plan | along | across | level | tolerance | why |",
                  "|---|---|---|---|---|---|---|---|"]
        for m in outs:
            lines.append(f"| {m.design.name} | {m.design.code} | {f(m.radial)} | {f(m.along)} | {f(m.across)} | "
                         f"{f(m.dz)} | {m.design.tol.label()} | {m.why} |")
        lines.append("")
    if fits:
        lines += ["## Groups fitted as a whole (relative tolerance)", "",
                  "Each group is moved and turned onto the design as one piece; what is left over at each point is",
                  "how far the group is out of shape there.", "",
                  "| group | points | shift | rotation | worst residual | out of shape (residual) | relative tol | status |",
                  "|---|---|---|---|---|---|---|---|"]
        for g in fits:
            shape = ", ".join(f"{n} {r:.1f}" for n, r in (g.out_of_shape or [])) or "-"
            lines.append(f"| {g.group} | {g.n} | {g.shift_mm:.1f} mm | {g.rotation_deg:+.3f}° | "
                         f"{g.worst_residual_mm:.1f} mm | {shape} | {g.tol:g} mm | {g.status} |")
        lines.append("")
    lines += ["## Every point", "", "| point | matched by | plan | along | across | level | tolerance | status |",
              "|---|---|---|---|---|---|---|---|"]
    for m in misses:
        lines.append(f"| {m.design.name} | {m.how or '-'} | {f(m.radial) if m.shot else '-'} | {f(m.along)} | "
                     f"{f(m.across)} | {f(m.dz)} | {m.design.tol.label() if m.design.tol else '-'} | {m.status} |")
    if extra:
        lines += ["", "## Shots that match no design point", ""]
        lines += [f"- {s.p} {s.code} N {s.N:.3f} E {s.E:.3f}" + (f" Z {s.z:.3f}" if s.z is not None else "")
                  for s in extra]
    rep = out / f"{lift.name}-asbuilt.md"
    rep.write_text("\n".join(lines) + "\n", encoding="utf-8")
    files["as-built report"] = rep
    shape = {n for g in fits for n, _r in (g.out_of_shape or [])}
    try:
        files["as-built plot"] = _plot(lift, misses, out / f"{lift.name}-asbuilt.png", shape=shape)
    except Exception:  # the plot is a convenience
        pass
    return files


def _plot(lift: Lift, misses: list[Miss], png: Path, exaggerate: float = 100.0, shape: set | None = None) -> Path:
    """Plan of the design points with each miss drawn as an arrow, `exaggerate` times its size."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(17, 11))
    for p in lift.pours:
        xs, ys = zip(*[lift.site.to_site(x, y)[::-1] for x, y in p.polygon.exterior.coords])
        ax.plot(xs, ys, color="0.6", lw=0.8)
    col = {"OK": "tab:green", "OUT": "tab:red", "NO TOL": "tab:blue", "NOT SHOT": "0.6"}
    shape = shape or set()
    for m in misses:
        d = m.design
        c = col.get(m.status, "k")
        if m.status == "OK" and d.name in shape:  # fine on its own, but its group is out of shape here
            c = "tab:orange"
            ax.annotate(f"{d.name}\nout of shape", (d.E, d.N), fontsize=6, color=c, xytext=(4, -10),
                        textcoords="offset points")
        ax.plot(d.E, d.N, "o", ms=3, color=c)
        if m.shot is not None:
            ax.annotate("", xy=(d.E + m.dE / 1000.0 * exaggerate, d.N + m.dN / 1000.0 * exaggerate), xytext=(d.E, d.N),
                        arrowprops=dict(arrowstyle="->", color=c, lw=1.0))
        if m.status == "OUT":
            ax.annotate(f"{d.name}\n{m.why}", (d.E, d.N), fontsize=6, color="tab:red", xytext=(4, 4),
                        textcoords="offset points")
    ax.set_aspect("equal")
    ax.set_xlabel("E (m)")
    ax.set_ylabel("N (m)")
    ax.set_title(f"{lift.name}: as-built misses, arrows x{exaggerate:g} "
                 "(green in tolerance, red out, orange group out of shape, grey not shot)")
    ax.grid(True, lw=0.3, color="0.85")
    fig.tight_layout()
    fig.savefig(png, dpi=150)
    plt.close(fig)
    return png
