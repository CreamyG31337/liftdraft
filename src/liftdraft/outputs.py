"""What a check run writes: DXF + stake CSV (site coordinates), plan PNG, the highlighted sheet PDF, report.md."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import ezdxf
import numpy as np
import pymupdf

from . import sheet as sh
from .checks import FAILING, Result, embed_z, sheet_status
from .spec import Lift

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


def stake_points(lift: Lift) -> list[tuple[int, float, float, float | None, str]]:
    rows = []
    n = lift.first_point
    for p in lift.pours:
        for vn, x, y in p.vertices:
            N, E = lift.site.to_site(x, y)
            z = p.toc.z(x, y) if p.toc else None
            rows.append((n, N, E, z, f"{p.name}.{vn} TOC"))
            n += 1
        for h in p.holes:
            for vn, x, y in h:
                N, E = lift.site.to_site(x, y)
                z = p.toc.z(x, y) if p.toc else None
                rows.append((n, N, E, z, f"{p.name}.{vn} TOC"))
                n += 1
    for e in lift.embeds:
        N, E = lift.site.to_site(e.x, e.y)
        z = embed_z(lift, e)
        label = {"anchor": "AB", "sleeve": "SLV"}.get(e.kind, e.kind.upper())
        rows.append((n, N, E, z, f"{e.name} {label}" + (f" D{e.dia:g}" if e.dia else "")))
        n += 1
    return rows


def write_csv(lift: Lift, path: Path) -> Path:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["P", "N", "E", "Z", "Code"])
        for p, N, E, z, code in stake_points(lift):
            w.writerow([p, f"{N:.4f}", f"{E:.4f}", "" if z is None else f"{z:.4f}", code])
    return path


def write_dxf(lift: Lift, path: Path) -> Path:
    doc = ezdxf.new("R2013", setup=True)
    doc.header["$INSUNITS"] = 6  # metres
    msp = doc.modelspace()
    for name, color in [("LD-POUR", 7), ("LD-EMBED-ANCHOR", 1), ("LD-EMBED-SLEEVE", 5), ("LD-EMBED", 3),
                        ("LD-GRID", 8), ("LD-TEXT", 7), ("LD-STAKE", 4)]:
        doc.layers.add(name, color=color)

    def EN(x, y):
        N, E = lift.site.to_site(x, y)
        return E, N

    zmin = min((p.toc.z(x, y) for p in lift.pours if p.toc for _, x, y in p.vertices), default=0.0)
    for p in lift.pours:
        pts = [(*EN(x, y), p.toc.z(x, y) if p.toc else zmin) for _, x, y in p.vertices]
        msp.add_polyline3d(pts, close=True, dxfattribs={"layer": "LD-POUR"})
        for h in p.holes:
            hpts = [(*EN(x, y), p.toc.z(x, y) if p.toc else zmin) for _, x, y in h]
            msp.add_polyline3d(hpts, close=True, dxfattribs={"layer": "LD-POUR"})
        c = p.polygon.centroid
        msp.add_text(p.name, height=0.25, dxfattribs={"layer": "LD-TEXT"}).set_placement((*EN(c.x, c.y), zmin))
    for e in lift.embeds:
        z = embed_z(lift, e) or zmin
        layer = {"anchor": "LD-EMBED-ANCHOR", "sleeve": "LD-EMBED-SLEEVE"}.get(e.kind, "LD-EMBED")
        E_, N_ = EN(e.x, e.y)
        if e.dia:
            msp.add_circle((E_, N_, z), e.dia / 2000.0, dxfattribs={"layer": layer})
        msp.add_point((E_, N_, z), dxfattribs={"layer": layer})
        msp.add_text(e.name, height=0.08, dxfattribs={"layer": "LD-TEXT"}).set_placement(
            (E_ + 0.05, N_ + 0.05, z))
    xs = [x for p in lift.pours for _, x, _ in p.vertices]
    ys = [y for p in lift.pours for _, _, y in p.vertices]
    if xs:
        x0, x1, y0, y1 = min(xs) - 1000, max(xs) + 1000, min(ys) - 1000, max(ys) + 1000
        for g, x in lift.grids_x.items():
            msp.add_line((*EN(x, y0), zmin), (*EN(x, y1), zmin), dxfattribs={"layer": "LD-GRID"})
            msp.add_text(g, height=0.3, dxfattribs={"layer": "LD-GRID"}).set_placement((*EN(x, y1 + 300), zmin))
        for g, y in lift.grids_y.items():
            msp.add_line((*EN(x0, y), zmin), (*EN(x1, y), zmin), dxfattribs={"layer": "LD-GRID"})
            msp.add_text(g, height=0.3, dxfattribs={"layer": "LD-GRID"}).set_placement((*EN(x0 - 600, y), zmin))
    doc.saveas(path)
    return path


def render_dxf(dxf: Path, png: Path) -> Path:
    """Plan view of a DXF, so the agent (and you) can see what was written."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ezdxf.addons.drawing import Frontend, RenderContext
    from ezdxf.addons.drawing.config import BackgroundPolicy, Configuration
    from ezdxf.addons.drawing.matplotlib import MatplotlibBackend

    doc = ezdxf.readfile(dxf)
    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_axes([0, 0, 1, 1])
    cfg = Configuration(background_policy=BackgroundPolicy.WHITE)
    Frontend(RenderContext(doc), MatplotlibBackend(ax), config=cfg).draw_layout(doc.modelspace())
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
    src = pymupdf.open(lift.sheet.file)
    doc = pymupdf.open()
    doc.insert_pdf(src, from_page=lift.sheet.page - 1, to_page=lift.sheet.page - 1)
    pg = doc[0]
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
        rect = pymupdf.Rect(n.bbox)
        a = pg.add_highlight_annot(rect.quad)
        a.set_colors(stroke=COLORS.get(status, (1, 1, 0)))
        a.set_info(title=f"liftdraft {status}", content=f"{sid} {n.text}\n" + "\n".join(detail.get(sid, [])))
        a.update(opacity=0.45)

    if reg is not None:
        ocg = doc.add_ocg("LIFTDRAFT DRAFTED LINEWORK", on=True)
        shape = pg.new_shape()
        for p in lift.pours:
            pts = [pymupdf.Point(*reg.to_pdf(x, y)) for _, x, y in p.vertices]
            shape.draw_polyline(pts + [pts[0]])
        for e in lift.embeds:
            c = pymupdf.Point(*reg.to_pdf(e.x, e.y))
            rad = max(e.dia / 2 * reg.pt_per_mm, 1.2)
            shape.draw_circle(c, rad)
        shape.finish(color=OVERLAY, width=0.5, oc=ocg)
        shape.commit()

    _summary_pages(doc, lift, results)
    doc.save(path, garbage=3, deflate=True)
    return path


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
