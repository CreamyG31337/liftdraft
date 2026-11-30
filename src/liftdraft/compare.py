"""Two drafters, same linework: put a point on every vertex and see if they match to the mm.

Works on any DXF (lines, polylines, 3D polylines, points, circles, blocks, 3D faces) or P,N,E,Z CSV,
so it also checks a human's TBC linework against an LLM's, or this lift's outline against the last one.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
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
    doc = ezdxf.readfile(path)
    out: list[Vertex] = []
    want = {l.upper() for l in layers} if layers else None
    skip = {l.upper() for l in exclude_layers} if exclude_layers else None
    for e in doc.modelspace():
        layer = e.dxf.get("layer", "0")
        if want and layer.upper() not in want:
            continue
        if skip and layer.upper() in skip:
            continue
        t = e.dxftype()
        pts = []
        if t == "LINE":
            pts = [e.dxf.start, e.dxf.end]
        elif t == "LWPOLYLINE":
            z = e.dxf.get("elevation", 0.0)
            ocs = e.ocs()
            pts = [ocs.to_wcs((x, y, z)) for x, y, *_ in e.get_points()]
        elif t == "POLYLINE":
            if e.is_2d_polyline:
                ocs = e.ocs()
                pts = [ocs.to_wcs(v.dxf.location) for v in e.vertices]
            else:
                pts = [v.dxf.location for v in e.vertices]
        elif t in ("POINT",):
            pts = [e.dxf.location]
        elif t in ("CIRCLE", "ARC"):
            pts = [e.ocs().to_wcs(e.dxf.center)]
        elif t == "INSERT":
            pts = [e.ocs().to_wcs(e.dxf.insert)]
        elif t == "3DFACE":
            pts = [e.dxf.vtx0, e.dxf.vtx1, e.dxf.vtx2, e.dxf.vtx3]
        for p in pts:
            out.append(Vertex(float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0, f"{layer}/{t}"))
    return _dedupe(out)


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


def compare(a: list[Vertex], b: list[Vertex], tol: float = 0.001, ztol: float | None = None,
            search: float = 0.5) -> list[Pair]:
    """Mutual-nearest matching in plan (or 3D when ztol is set). Metres in, metres out."""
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
