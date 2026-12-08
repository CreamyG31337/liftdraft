"""Two drafters, same linework: put a point on every vertex and see if they match to the mm.

Works on any DXF (lines, polylines, 3D polylines, points, circles, blocks, 3D faces) or P,N,E,Z CSV,
so it also checks a human's TBC linework against an LLM's, or this lift's outline against the last one.
"""
from __future__ import annotations

import csv
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import ezdxf
import numpy as np
from scipy.spatial import cKDTree


@dataclass
class Vertex:
    x: float  # E
    y: float  # N
    z: float
    src: str  # layer / point name


def read_vertices(path: str | Path, layers: list[str] | None = None,
                  exclude_layers: list[str] | None = None) -> list[Vertex]:
    path = Path(path)
    if path.suffix.lower() in (".csv", ".txt"):
        return _read_csv(path)
    if path.suffix.lower() == ".dwg":
        path = _convert_dwg(path)
    doc = ezdxf.readfile(path)
    out: list[Vertex] = []
    want = {l.upper() for l in layers} if layers else None
    skip = {l.upper() for l in exclude_layers} if exclude_layers else None
    for e in doc.modelspace():
        _collect_points(e, want, skip, out, None)
    return _dedupe(out)


def read_dwg_or_dxf(path: str | Path, converter: str | None = None, layers: list[str] | None = None,
                    exclude_layers: list[str] | None = None) -> list[Vertex]:
    """Read vertices from a DXF, or from a DWG through an external converter (see `_convert_dwg`)."""
    path = Path(path)
    if path.suffix.lower() == ".dwg":
        path = _convert_dwg(path, converter)
    return read_vertices(path, layers, exclude_layers)


_DWG_TOOLS = ("behin-dwg", "dwg2dxf")


def _find_dwg_converter(converter: str | None = None) -> str | None:
    """`converter=`, else $LIFTDRAFT_DWG_CONVERTER, else behin-dwg / dwg2dxf on PATH or in ~/.cargo/bin."""
    wanted = converter or os.environ.get("LIFTDRAFT_DWG_CONVERTER")
    if wanted:
        return wanted if Path(wanted).is_file() else shutil.which(wanted)
    cargo = Path.home() / ".cargo" / "bin"
    for name in _DWG_TOOLS:
        hit = shutil.which(name) or shutil.which(name, path=str(cargo))
        if hit:
            return hit
    return None


def _dwg_command(exe: str, src: Path, dest: Path) -> list[str]:
    """behin-dwg (GPL, run as a separate program, never linked): `convert in out`.
    LibreDWG dwg2dxf: `-o out in`."""
    if Path(exe).stem.lower().startswith("behin-dwg"):
        return [exe, "convert", str(src), str(dest)]
    return [exe, "-o", str(dest), str(src)]


def _convert_dwg(path: Path, converter: str | None = None) -> Path:
    """DWG -> a fresh DXF in a temp folder.

    Neither converter turns ACIS 3DSOLID / REGION / BODY into edges that ezdxf can read
    (LibreDWG drops them). Explode solids to lines first when the reference is a 3D model.
    """
    exe = _find_dwg_converter(converter)
    if not exe:
        raise RuntimeError(
            "This file is DWG and no converter was found. Put behin-dwg or LibreDWG's dwg2dxf on PATH, "
            "set LIFTDRAFT_DWG_CONVERTER to the program, or pass converter=."
        )
    out_dir = Path(tempfile.mkdtemp(prefix="liftdraft-dwg-"))
    dest = out_dir / (path.stem + ".dxf")
    try:
        subprocess.run(_dwg_command(exe, path, dest), check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError) as err:
        raise RuntimeError(f"DWG converter {exe} failed: {err}") from err
    if not dest.is_file():
        raise RuntimeError(f"DWG converter {exe} did not write {dest.name}")
    return dest


def _layer_ok(layer: str, want: set | None, skip: set | None) -> bool:
    name = (layer or "0").upper()
    if skip and name in skip:
        return False
    if want and name not in want:
        return False
    return True


def _xyz(p) -> tuple[float, float, float]:
    return (float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0)


def _collect_points(e, want, skip, out: list[Vertex], insert_layer: str | None) -> None:
    t = e.dxftype()
    layer = e.dxf.get("layer", "0") or "0"
    if layer == "0" and insert_layer:
        layer = insert_layer
    if t == "INSERT":
        if skip and layer.upper() in skip:
            return
        try:
            children = list(e.virtual_entities())
        except Exception:
            children = []
        if not children:
            if _layer_ok(layer, want, skip):
                p = e.ocs().to_wcs(e.dxf.insert)
                out.append(Vertex(*_xyz(p), f"{layer}/{t}"))
            return
        for child in children:
            cl = child.dxf.get("layer", "0") or "0"
            if cl == "0":
                cl = layer
            if skip and cl.upper() in skip:
                continue
            # keep the child when the insert itself was requested, or the child layer was
            if want and layer.upper() not in want and cl.upper() not in want:
                continue
            _collect_points(child, None, skip, out, layer)
        return
    if not _layer_ok(layer, want, skip):
        return
    pts = []
    if t == "LINE":
        pts = [e.dxf.start, e.dxf.end]
    elif t == "LWPOLYLINE":
        if e.has_arc:
            for virt in e.virtual_entities():
                _collect_points(virt, None, skip, out, layer)
            return
        z = e.dxf.get("elevation", 0.0)
        ocs = e.ocs()
        pts = [ocs.to_wcs((x, y, z)) for x, y, *_ in e.get_points()]
    elif t == "POLYLINE":
        if e.is_2d_polyline:
            ocs = e.ocs()
            pts = [ocs.to_wcs(v.dxf.location) for v in e.vertices]
        else:
            pts = [v.dxf.location for v in e.vertices]
    elif t == "POINT":
        pts = [e.dxf.location]
    elif t == "CIRCLE":
        pts = [e.ocs().to_wcs(e.dxf.center)]
    elif t == "ARC":
        tool = e.construction_tool()
        mid = next(iter(tool.vertices([tool.start_angle + tool.angle_span / 2.0])))
        z = float(e.start_point[2])
        pts = [e.start_point, e.end_point, (float(mid.x), float(mid.y), z)]
    elif t == "3DFACE":
        pts = [e.dxf.vtx0, e.dxf.vtx1, e.dxf.vtx2, e.dxf.vtx3]
    elif t in ("SPLINE", "ELLIPSE"):
        try:
            pts = list(e.flattening(0.001))
        except Exception:
            pts = []
    for p in pts:
        out.append(Vertex(*_xyz(p), f"{layer}/{t}"))


def _arc_mid_ocs(e):
    """Kept for callers that want the OCS mid-angle. Prefer construction_tool for WCS."""
    span = (e.dxf.end_angle - e.dxf.start_angle) % 360.0
    ang = math.radians(e.dxf.start_angle + span / 2.0)
    c, r = e.dxf.center, e.dxf.radius
    return (c[0] + r * math.cos(ang), c[1] + r * math.sin(ang), c[2] if len(c) > 2 else 0.0)


def _read_csv(path: Path) -> list[Vertex]:
    out = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if len(row) < 3:
                continue
            try:
                n, e = float(row[1]), float(row[2])
            except ValueError:
                continue  # header
            z = float(row[3]) if len(row) > 3 and row[3].strip() else 0.0
            out.append(Vertex(e, n, z, row[0] + (f" {row[4]}" if len(row) > 4 else "")))
    return out


def _dedupe(vs: list[Vertex], eps: float = 1e-6) -> list[Vertex]:
    seen, out = set(), []
    for v in vs:
        k = (round(v.x / eps), round(v.y / eps), round(v.z / eps))
        if k not in seen:
            seen.add(k)
            out.append(v)
    return out


@dataclass
class Pair:
    a: Vertex | None
    b: Vertex | None
    dxy: float | None
    dz: float | None
    status: str  # MATCH | OFF | ONLY_A | ONLY_B


def _collapse_xy(vs: list[Vertex], eps: float = 1e-6) -> list[Vertex]:
    """One point per plan position. Stacked top and bottom vertices are the same place in 2D."""
    seen, out = set(), []
    for v in vs:
        k = (round(v.x / eps), round(v.y / eps))
        if k not in seen:
            seen.add(k)
            out.append(v)
    return out


def compare(a: list[Vertex], b: list[Vertex], tol: float = 0.001, ztol: float | None = None,
            search: float = 0.5) -> list[Pair]:
    """Mutual-nearest matching in plan (or 3D when ztol is set). Metres in, metres out.

    Plan-only matching collapses identical XY first, so a top and a bottom at the same
    place are not reported as only-in-one-file.
    """
    if ztol is None:
        a, b = _collapse_xy(a), _collapse_xy(b)
    out: list[Pair] = []
    if not a or not b:
        return [Pair(v, None, None, None, "ONLY_A") for v in a] + [Pair(None, v, None, None, "ONLY_B") for v in b]
    if ztol is not None:
        A = np.array([[v.x, v.y, v.z] for v in a])
        B = np.array([[v.x, v.y, v.z] for v in b])
    else:
        A = np.array([[v.x, v.y] for v in a])
        B = np.array([[v.x, v.y] for v in b])
    ta, tb = cKDTree(A), cKDTree(B)
    dab, iab = tb.query(A)
    dba, iba = ta.query(B)
    used_b = set()
    for i, (d, j) in enumerate(zip(dab, iab)):
        dxy = math.hypot(b[j].x - a[i].x, b[j].y - a[i].y)
        if d <= search and iba[j] == i:
            used_b.add(j)
            dz = b[j].z - a[i].z
            ok = dxy <= tol and (ztol is None or abs(dz) <= ztol)
            out.append(Pair(a[i], b[j], float(dxy), float(dz), "MATCH" if ok else "OFF"))
        else:  # keep the distance to the nearest vertex in B: "only in A, 12.5 mm from B's nearest"
            out.append(Pair(a[i], None, float(dxy), None, "ONLY_A"))
    for j in range(len(b)):
        if j not in used_b:
            i = int(iba[j])
            dxy = math.hypot(b[j].x - a[i].x, b[j].y - a[i].y)
            out.append(Pair(None, b[j], float(dxy), None, "ONLY_B"))
    return out


def write(pairs: list[Pair], csv_path: Path, dxf_path: Path | None = None, tol: float = 0.001) -> dict:
    counts: dict[str, int] = {}
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["status", "E_a", "N_a", "Z_a", "src_a", "E_b", "N_b", "Z_b", "src_b", "dxy_mm", "dz_mm"])
        for p in sorted(pairs, key=lambda p: ({"OFF": 0, "ONLY_A": 1, "ONLY_B": 2, "MATCH": 3}[p.status],
                                              -(p.dxy or 0))):
            counts[p.status] = counts.get(p.status, 0) + 1
            a, b = p.a, p.b
            w.writerow([p.status,
                        *(("%.4f" % a.x, "%.4f" % a.y, "%.4f" % a.z, a.src) if a else ("", "", "", "")),
                        *(("%.4f" % b.x, "%.4f" % b.y, "%.4f" % b.z, b.src) if b else ("", "", "", "")),
                        "" if p.dxy is None else f"{p.dxy * 1000:.1f}", "" if p.dz is None else f"{p.dz * 1000:.1f}"])
    if dxf_path:
        doc = ezdxf.new("R2013")
        msp = doc.modelspace()
        doc.layers.add("CMP-OFF", color=1)
        doc.layers.add("CMP-ONLY-A", color=6)
        doc.layers.add("CMP-ONLY-B", color=4)
        for p in pairs:
            if p.status == "MATCH":
                continue
            v = p.a or p.b
            layer = {"OFF": "CMP-OFF", "ONLY_A": "CMP-ONLY-A", "ONLY_B": "CMP-ONLY-B"}[p.status]
            msp.add_circle((v.x, v.y, v.z), 0.1, dxfattribs={"layer": layer})
            if p.status == "OFF":
                msp.add_line((p.a.x, p.a.y, p.a.z), (p.b.x, p.b.y, p.b.z), dxfattribs={"layer": layer})
                msp.add_text(f"{p.dxy * 1000:.1f}mm", height=0.08, dxfattribs={"layer": layer}).set_placement(
                    (v.x + 0.12, v.y, v.z))
        doc.saveas(dxf_path)
    return counts


@dataclass
class Seg3:
    ax: float
    ay: float
    az: float
    bx: float
    by: float
    bz: float
    src: str = ""


@dataclass
class EdgeCompareSummary:
    max_a_to_b_mm: float
    max_b_to_a_mm: float
    p95_mm: float
    pct_within_tol: float
    outliers: list = field(default_factory=list)  # (x, y, z, dist_m, side)


def read_edges(path: str | Path, layers: list[str] | None = None,
               exclude_layers: list[str] | None = None) -> list[Seg3]:
    """Edges of the linework. Arcs and bulges are chorded to 0.5 mm sagitta."""
    path = Path(path)
    if path.suffix.lower() == ".dwg":
        path = _convert_dwg(path)
    doc = ezdxf.readfile(path)
    out: list[Seg3] = []
    want = {l.upper() for l in layers} if layers else None
    skip = {l.upper() for l in exclude_layers} if exclude_layers else None
    for e in doc.modelspace():
        _collect_edges(e, want, skip, out, None)
    return out


def _collect_edges(e, want, skip, out: list[Seg3], insert_layer: str | None) -> None:
    t = e.dxftype()
    layer = e.dxf.get("layer", "0") or "0"
    if layer == "0" and insert_layer:
        layer = insert_layer
    if t == "INSERT":
        if skip and layer.upper() in skip:
            return
        try:
            children = list(e.virtual_entities())
        except Exception:
            children = []
        for child in children:
            cl = child.dxf.get("layer", "0") or "0"
            if cl == "0":
                cl = layer
            if skip and cl.upper() in skip:
                continue
            if want and layer.upper() not in want and cl.upper() not in want:
                continue
            _collect_edges(child, None, skip, out, layer)
        return
    if not _layer_ok(layer, want, skip):
        return
    if t == "LINE":
        a, b = _xyz(e.dxf.start), _xyz(e.dxf.end)
        out.append(Seg3(*a, *b, f"{layer}/{t}"))
    elif t == "ARC":
        pts = _chord_arc(e)
        _chain(out, pts, False, layer, t)
    elif t == "CIRCLE":
        return
    elif t == "LWPOLYLINE":
        if e.has_arc:
            for virt in e.virtual_entities():
                _collect_edges(virt, None, skip, out, layer)
            return
        z = e.dxf.get("elevation", 0.0)
        ocs = e.ocs()
        pts = [_xyz(ocs.to_wcs((x, y, z))) for x, y, *_ in e.get_points()]
        _chain(out, pts, bool(e.closed), layer, t)
    elif t == "POLYLINE":
        if e.is_2d_polyline:
            ocs = e.ocs()
            pts = [_xyz(ocs.to_wcs(v.dxf.location)) for v in e.vertices]
        else:
            pts = [_xyz(v.dxf.location) for v in e.vertices]
        _chain(out, pts, bool(e.is_closed), layer, t)
    elif t in ("SPLINE", "ELLIPSE"):
        try:
            pts = [_xyz(p) for p in e.flattening(0.001)]
        except Exception:
            pts = []
        _chain(out, pts, False, layer, t)


def _chain(out, pts, closed, layer, kind) -> None:
    for a, b in zip(pts, pts[1:]):
        out.append(Seg3(*a, *b, f"{layer}/{kind}"))
    if closed and len(pts) >= 3:
        out.append(Seg3(*pts[-1], *pts[0], f"{layer}/{kind}"))


def _chord_arc(e, max_sagitta: float = 0.0005) -> list[tuple[float, float, float]]:
    tool = e.construction_tool()
    z = float(e.start_point[2])
    pts = [(float(p.x), float(p.y), z) for p in tool.flattening(max_sagitta)]
    if not pts:
        pts = [_xyz(e.start_point), _xyz(e.end_point)]
    return pts


def _point_seg_dist(p, seg: Seg3, use_z: bool) -> float:
    ax, ay, az = seg.ax, seg.ay, seg.az
    bx, by, bz = seg.bx, seg.by, seg.bz
    if not use_z:
        az = bz = p[2]
    abx, aby, abz = bx - ax, by - ay, bz - az
    L2 = abx * abx + aby * aby + abz * abz
    if L2 < 1e-18:
        return math.dist(p, (ax, ay, az if use_z else p[2]))
    t = ((p[0] - ax) * abx + (p[1] - ay) * aby + ((p[2] if use_z else az) - az) * abz) / L2
    t = min(1.0, max(0.0, t))
    q = (ax + t * abx, ay + t * aby, (az + t * abz) if use_z else p[2])
    pp = p if use_z else (p[0], p[1], q[2])
    return math.dist(pp, q)


def _samples(seg: Seg3, step: float, use_z: bool) -> list[tuple[float, float, float]]:
    length = math.dist((seg.ax, seg.ay, seg.az if use_z else 0.0), (seg.bx, seg.by, seg.bz if use_z else 0.0))
    n = max(1, math.ceil(length / step)) if length > 1e-9 else 1
    return [(seg.ax + (seg.bx - seg.ax) * i / n,
             seg.ay + (seg.by - seg.ay) * i / n,
             seg.az + (seg.bz - seg.az) * i / n) for i in range(n + 1)]


def compare_edges(edges_a: list[Seg3], edges_b: list[Seg3], tol: float = 0.001, ztol: float | None = None,
                  sample_step: float = 0.05) -> EdgeCompareSummary:
    """Point-to-segment distances both ways. `tol` and `sample_step` are metres."""
    use_z = ztol is not None
    ab, bad_ab = _edge_distances(edges_a, edges_b, use_z, sample_step, tol, "A")
    ba, bad_ba = _edge_distances(edges_b, edges_a, use_z, sample_step, tol, "B")
    all_d = ab + ba
    if not all_d:
        return EdgeCompareSummary(0.0, 0.0, 0.0, 100.0, [])
    within = sum(1 for d in all_d if d <= tol + 1e-12)
    p95 = float(np.percentile(all_d, 95)) * 1000.0
    return EdgeCompareSummary(
        max(ab, default=0.0) * 1000.0,
        max(ba, default=0.0) * 1000.0,
        p95,
        100.0 * within / len(all_d),
        bad_ab + bad_ba,
    )


def _edge_distances(src, dst, use_z, step, tol, side):
    if not src or not dst:
        return [], []
    cloud, owners = [], []
    for i, seg in enumerate(dst):
        for p in _samples(seg, step, use_z):
            cloud.append(p if use_z else (p[0], p[1]))
            owners.append(i)
    tree = cKDTree(np.array(cloud, dtype=float))
    k = min(16, len(cloud))
    dists, bad = [], []
    for seg in src:
        for p in _samples(seg, step, use_z):
            q = p if use_z else (p[0], p[1])
            _d, idx = tree.query(q, k=k)
            idxs = [int(idx)] if k == 1 else [int(i) for i in idx]
            best = min(_point_seg_dist(p, dst[owners[j]], use_z) for j in idxs)
            dists.append(best)
            if best > tol + 1e-12:
                bad.append((p[0], p[1], p[2], best, side))
    return dists, bad


def write_edges(summary: EdgeCompareSummary, csv_path: Path, dxf_path: Path | None = None) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["max_a_to_b_mm", "max_b_to_a_mm", "p95_mm", "pct_within_tol"])
        w.writerow([f"{summary.max_a_to_b_mm:.3f}", f"{summary.max_b_to_a_mm:.3f}",
                    f"{summary.p95_mm:.3f}", f"{summary.pct_within_tol:.2f}"])
        w.writerow([])
        w.writerow(["side", "E", "N", "Z", "dist_mm"])
        for x, y, z, dist_m, side in summary.outliers:
            w.writerow([side, f"{x:.4f}", f"{y:.4f}", f"{z:.4f}", f"{dist_m * 1000:.2f}"])
    if dxf_path:
        doc = ezdxf.new("R2013")
        doc.header["$INSUNITS"] = 6
        msp = doc.modelspace()
        doc.layers.add("CMP-OFF", color=1)
        for x, y, z, dist_m, _side in summary.outliers:
            msp.add_circle((x, y, z), 0.05, dxfattribs={"layer": "CMP-OFF", "color": 256})
            msp.add_text(f"{dist_m * 1000:.1f}mm", height=0.08,
                         dxfattribs={"layer": "CMP-OFF", "color": 256}).set_placement((x + 0.08, y, z))
        doc.saveas(dxf_path)
