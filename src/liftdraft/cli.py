"""liftdraft command line.

    python -m liftdraft dims    lift.pdf [--page 1] [--pages 1,2] [--out folder]   number every dimension on the sheet
    python -m liftdraft snap    lift.pdf X Y [--page 1]                 nearest grid intersection (PDF points)
    python -m liftdraft check   lift.toml [--out folder]                build + check + highlighted sheet
    python -m liftdraft compare a.dxf b.dxf [--tol-mm 1] [--z]          two drafters, vertex by vertex
    python -m liftdraft view    lift.toml [--at P1.sw] [--radius-mm 2000]   overlay drafted linework on the sheet
    python -m liftdraft inspect lift.toml [--dist A B] [--angle A V B] [--perp P A B]
    python -m liftdraft asbuilt lift.toml shots.csv [--radius-mm 100] [--by-number] [--out folder]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import checks, compare as cmp, outputs, sheet as sh, view
from .expr import SpecError
from .spec import load


def cmd_dims(a) -> int:
    out = Path(a.out or Path(a.pdf).with_suffix("").as_posix() + "-liftdraft")
    if a.pages:
        pages = [int(p) for p in a.pages.split(",") if p.strip()]
        js, png, nums = sh.write_numbers_pages(a.pdf, pages, out)
        where = "pages " + ",".join(str(p) for p in pages)
    else:
        js, png, nums = sh.write_numbers(a.pdf, a.page, out)
        where = f"page {a.page}"
    kinds = {}
    for n in nums:
        kinds[n.kind] = kinds.get(n.kind, 0) + 1
    print(f"{len(nums)} numbers on {where}: " + ", ".join(f"{v} {k}" for k, v in kinds.items()))
    print(f"labelled sheet: {png}\ntable: {js.with_suffix('.md')}\njson: {js}")
    if not nums:
        print("No text layer: this looks like a scan. Cite dimensions by description instead (see README).")
    return 0


def cmd_snap(a) -> int:
    p = sh.snap(a.pdf, a.page, (a.x, a.y), radius=a.radius)
    print("no intersection of long lines nearby" if p is None else f"{p[0]:.3f} {p[1]:.3f}")
    return 0 if p else 1


def cmd_check(a) -> int:
    try:
        lift = load(a.spec)
    except (SpecError, KeyError) as e:
        print(f"spec problem: {e}", file=sys.stderr)
        return 2
    out = Path(a.out) if a.out else lift.path.parent / f"{lift.path.stem}-out"
    out.mkdir(parents=True, exist_ok=True)
    nums = sh.numbers_for_sheet(lift.sheet) if lift.sheet.file else []
    results = checks.run(lift, {n.id: n.value for n in nums} if lift.sheet.file else None,
                         nums if lift.sheet.file else None)
    reg, reg_res = outputs.registration(lift)
    results += reg_res
    if reg is not None:
        results += outputs.overlay_fit(lift, reg)
    from . import seccheck
    results += seccheck.check_sections(lift)

    files = {}
    files["DXF (site coords)"] = outputs.write_dxf(lift, out / f"{lift.name}.dxf")
    files["stake points P,N,E,Z,Code"] = outputs.write_csv(lift, out / f"{lift.name}-points.csv")
    from . import setout
    if setout.has_tolerances(lift):
        files["setting-out sheet with tolerances"] = setout.write_setout_csv(lift, out / f"{lift.name}-setout.csv")
    try:
        files["plan PNG of the DXF"] = outputs.render_dxf(files["DXF (site coords)"], out / f"{lift.name}-plan.png",
                                                            paper=getattr(a, "paper", "letter"))
    except Exception as e:  # rendering is a convenience; never block the check on it
        print(f"(plan render skipped: {e})", file=sys.stderr)
    if lift.sheet.file:
        files["highlighted sheet"] = outputs.write_check_pdf(lift, results, nums, reg, out / f"{lift.name}-check.pdf")
        try:
            import pymupdf

            pdf = pymupdf.open(files["highlighted sheet"])
            pdf[0].get_pixmap(dpi=150).save(out / f"{lift.name}-check.png")
            files["highlighted sheet PNG"] = out / f"{lift.name}-check.png"
            if len(lift.sheet.pages) > 1:
                for i, sp in enumerate(lift.sheet.pages):
                    if i < pdf.page_count:
                        png = out / f"{lift.name}-check-p{sp.page}.png"
                        pdf[i].get_pixmap(dpi=150).save(png)
                        files[f"highlighted page {sp.page}"] = png
        except Exception:
            pass
    rep = outputs.write_report(lift, results, out / f"{lift.name}-report.md", files)

    counts = {}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    print("  ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    for r in results:
        if r.status in checks.FAILING or r.status in ("QUERY", "WARN"):
            d = r.delta
            print(f"  {r.status:9} {','.join(r.sheet):10} {r.what}"
                  + (f"  sheet {outputs._fmt(r.expected, r.unit)} drafted {outputs._fmt(r.measured, r.unit)}"
                     if r.expected is not None or r.measured is not None else "")
                  + (f"  diff {outputs._fmt(d, r.unit)} {r.unit}" if d is not None else "")
                  + (f"  -- {r.note}" if r.note else ""))
    print(f"report: {rep}")
    return 1 if any(r.status in checks.FAILING for r in results) else 0


def _load_or_die(path: str):
    try:
        return load(path)
    except (SpecError, KeyError) as e:
        print(f"spec problem: {e}", file=sys.stderr)
        return None


def cmd_view(a) -> int:
    lift = _load_or_die(a.spec)
    if lift is None:
        return 2
    if not lift.sheet.file:
        print("spec has no sheet file to draw on", file=sys.stderr)
        return 2
    reg, _res = outputs.registration(lift)
    if reg is None:
        print("need at least two sheet.register points to place the linework", file=sys.stderr)
        return 2
    out = Path(a.out) if a.out else lift.path.parent / f"{lift.path.stem}-view.png"
    page = a.page or lift.sheet.page
    if a.at:
        view.render_detail_crop(lift.sheet.file, page, reg, lift, a.at, radius_mm=a.radius_mm, out_png=out,
                                dpi=a.dpi or 300)
    else:
        view.render_overlay(lift.sheet.file, page, reg, lift, out, dpi=a.dpi)
    print(f"overlay: {out}")
    return 0


def cmd_inspect(a) -> int:
    lift = _load_or_die(a.spec)
    if lift is None:
        return 2
    if a.dist:
        print(view.measure(lift, "dist", a.dist))
    if a.angle:
        print(view.measure(lift, "angle", a.angle))
    if a.perp:
        print(view.measure(lift, "perp", a.perp))
    if not (a.dist or a.angle or a.perp):
        print(view.inspect_geometry(lift))
    return 0


def cmd_compare(a) -> int:
    if a.mode == "edges":
        ea = cmp.read_edges(a.a, a.layer_a or a.layer, a.exclude_layer)
        eb = cmp.read_edges(a.b, a.layer_b or a.layer, a.exclude_layer)
        tol = a.tol_mm / 1000
        summary = cmp.compare_edges(ea, eb, tol=tol, ztol=(a.ztol_mm / 1000) if a.z else None,
                                    sample_step=a.sample_step)
        out = Path(a.out) if a.out else Path(a.a).with_name(Path(a.a).stem + "-vs-" + Path(a.b).stem)
        out.mkdir(parents=True, exist_ok=True)
        cmp.write_edges(summary, out / "compare-edges.csv", out / "compare-markers.dxf")
        print(f"edges: max A->B {summary.max_a_to_b_mm:.2f} mm, max B->A {summary.max_b_to_a_mm:.2f} mm, "
              f"p95 {summary.p95_mm:.2f} mm, {summary.pct_within_tol:.1f}% within {a.tol_mm:g} mm")
        print(f"details: {out / 'compare-edges.csv'}  markers: {out / 'compare-markers.dxf'}")
        limit = a.tol_mm
        return 0 if summary.max_a_to_b_mm <= limit + 1e-6 and summary.max_b_to_a_mm <= limit + 1e-6 else 1
    va = cmp.read_vertices(a.a, a.layer_a or a.layer, a.exclude_layer)
    vb = cmp.read_vertices(a.b, a.layer_b or a.layer, a.exclude_layer)
    tol = a.tol_mm / 1000
    pairs = cmp.compare(va, vb, tol=tol, ztol=(a.ztol_mm / 1000) if a.z else None, search=a.search)
    out = Path(a.out) if a.out else Path(a.a).with_name(Path(a.a).stem + "-vs-" + Path(a.b).stem)
    out.mkdir(parents=True, exist_ok=True)
    counts = cmp.write(pairs, out / "compare.csv", out / "compare-markers.dxf", tol)
    print(f"{len(va)} vertices in A, {len(vb)} in B: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    rank = {"OFF": 0, "ONLY_A": 1, "ONLY_B": 2}
    offs = sorted((p for p in pairs if p.status != "MATCH"),
                  key=lambda p: (rank.get(p.status, 9), -(p.dxy or 0), -abs(p.dz or 0)))
    for p in offs[:20]:
        v = p.a or p.b
        if p.status == "OFF":
            print(f"  OFF     {p.dxy * 1000:7.1f} mm  dz {p.dz * 1000:6.1f} mm  at E {v.x:.3f} N {v.y:.3f}  ({v.src})")
        else:
            other = "B" if p.status == "ONLY_A" else "A"
            print(f"  {p.status}  at E {v.x:.3f} N {v.y:.3f}  ({v.src}); nearest in {other} "
                  f"{p.dxy * 1000:.1f} mm away")
    print(f"details: {out / 'compare.csv'}  markers: {out / 'compare-markers.dxf'}")
    return 0 if counts.get("OFF", 0) + counts.get("ONLY_A", 0) + counts.get("ONLY_B", 0) == 0 else 1


def cmd_asbuilt(a) -> int:
    from . import setout
    try:
        lift = load(a.spec)
    except (SpecError, KeyError) as e:
        print(f"spec problem: {e}", file=sys.stderr)
        return 2
    shots = setout.read_shots(a.shots, a.order)
    if not shots:
        print(f"no shots read from {a.shots}", file=sys.stderr)
        return 2
    design = setout.setout_points(lift)
    if a.only:
        design = [d for d in design if d.group in a.only or d.owner in a.only]
    misses, extra = setout.match(design, shots, a.radius_mm, a.by_number)
    setout.assess(lift, misses)
    fits = setout.group_fits(lift, misses)
    out = Path(a.out) if a.out else lift.path.parent / f"{lift.path.stem}-asbuilt"
    files = setout.write_asbuilt(lift, misses, extra, fits, out)
    counts: dict[str, int] = {}
    for m in misses:
        counts[m.status] = counts.get(m.status, 0) + 1
    print(f"{len(shots)} shots, {len(design)} design points: " + "  ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    for m in misses:
        if m.status == "OUT":
            print(f"  OUT  {m.design.name:14} {m.why}")
    for g in fits:
        shape = ", ".join(f"{n} {r:.1f}" for n, r in (g.out_of_shape or []))
        print(f"  group {g.group}: shift {g.shift_mm:.1f} mm, rotation {g.rotation_deg:+.3f} deg, relative {g.tol:g}: "
              f"{g.status}" + (f" (out of shape: {shape})" if shape else ""))
    if extra:
        print(f"  {len(extra)} shot(s) match no design point (listed in the report)")
    for k, v in files.items():
        print(f"{k}: {v}")
    bad = any(m.status == "OUT" for m in misses) or any(g.status == "OUT" for g in fits)
    if a.require_all and any(m.status == "NOT SHOT" for m in misses if m.design.tol is not None):
        bad = True
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="liftdraft", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dims", help="number every dimension/elevation on a sheet")
    p.add_argument("pdf")
    p.add_argument("--page", type=int, default=1)
    p.add_argument("--pages", help="comma-separated pages, e.g. 1,2 (ids become P1:D001)")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_dims)
    p = sub.add_parser("snap", help="nearest grid-line intersection to an approximate PDF point")
    p.add_argument("pdf")
    p.add_argument("x", type=float)
    p.add_argument("y", type=float)
    p.add_argument("--page", type=int, default=1)
    p.add_argument("--radius", type=float, default=15.0)
    p.set_defaults(fn=cmd_snap)
    p = sub.add_parser("check", help="build the lift from a spec and check it against the sheet")
    p.add_argument("spec")
    p.add_argument("--out")
    p.add_argument("--paper", choices=("letter", "11x17"), default="letter",
                   help="page size of the plan PNG, landscape (default letter)")
    p.set_defaults(fn=cmd_check)
    p = sub.add_parser("view", help="draw the drafted linework on the sheet (full page or a zoomed crop)")
    p.add_argument("spec")
    p.add_argument("--out", help="PNG path")
    p.add_argument("--at", help="named point to zoom to, e.g. P1.sw")
    p.add_argument("--radius-mm", type=float, default=2000.0, help="half-width of the crop, local mm")
    p.add_argument("--dpi", type=int, default=None)
    p.add_argument("--page", type=int, default=None)
    p.set_defaults(fn=cmd_view)
    p = sub.add_parser("inspect", help="list drafted points and measure dist / angle / perp")
    p.add_argument("spec")
    p.add_argument("--dist", nargs=2, metavar=("A", "B"))
    p.add_argument("--angle", nargs=3, metavar=("A", "V", "B"))
    p.add_argument("--perp", nargs=3, metavar=("P", "A", "B"))
    p.set_defaults(fn=cmd_inspect)
    p = sub.add_parser("asbuilt", help="check as-built shots against the design points and their tolerances")
    p.add_argument("spec")
    p.add_argument("shots", help="CSV of P,N,E,Z,Code (header row optional)")
    p.add_argument("--order", default="PNEZD", help="column order when the CSV has no header (default PNEZD)")
    p.add_argument("--radius-mm", type=float, default=100.0, help="nearest-shot search radius, 3D mm (default 100)")
    p.add_argument("--by-number", action="store_true", help="match shot P to the design point number first")
    p.add_argument("--only", action="append", help="only this group or object (repeatable), e.g. --only AB")
    p.add_argument("--require-all", action="store_true", help="fail when a point with a tolerance was not shot")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_asbuilt)
    p = sub.add_parser("compare", help="vertex-by-vertex comparison of two DXF/CSV files")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--mode", choices=("vertices", "edges"), default="vertices",
                   help="vertices matches corners; edges measures point-to-line distance")
    p.add_argument("--sample-step", type=float, default=0.05, help="edge sample spacing, metres")
    p.add_argument("--tol-mm", type=float, default=1.0)
    p.add_argument("--z", action="store_true", help="also compare elevations")
    p.add_argument("--ztol-mm", type=float, default=1.0)
    p.add_argument("--search", type=float, default=0.5, help="max pairing distance, metres (default 0.5)")
    p.add_argument("--layer", action="append", help="only these layers in both files (repeatable)")
    p.add_argument("--layer-a", action="append", help="only these layers in file A (repeatable)")
    p.add_argument("--layer-b", action="append", help="only these layers in file B (repeatable)")
    p.add_argument("--exclude-layer", action="append", help="skip these layers (repeatable)")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_compare)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
