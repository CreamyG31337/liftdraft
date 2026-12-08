"""The source drawing: number every dimension/elevation on the sheet, snap to grid intersections, register.

Works on vector PDFs (what CAD plots to). A scanned drawing has no text layer: `numbers()` returns nothing,
and the agent has to cite by description instead (see README).
"""
from __future__ import annotations

import cmath
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pymupdf

_NUM = re.compile(r"(?:^-)?\d[\d,]*(?:\.\d+)?")
_DIA = re.compile(r"[Ø⌀]\s*(\d+(?:\.\d+)?)")


@dataclass
class SheetNumber:
    id: str
    text: str
    value: float
    kind: str  # dim | elev | grade | dia | number
    bbox: tuple[float, float, float, float]  # PDF points, y down
    vertical: bool
    page: int = 1


def _kind(text: str, value: float) -> str:
    t = text.upper()
    if "%" in t:
        return "grade"
    if "Ø" in t or "DIA" in t or "⌀" in t:
        return "dia"
    if t.startswith("EL") or re.fullmatch(r"-?\d{2,4}\.\d{3}", text.replace(",", "")):
        return "elev"
    return "dim" if value >= 1 else "number"


def numbers(pdf: str | Path, page: int = 1) -> list[SheetNumber]:
    """Every word on the page containing a number, numbered D001.. top-to-bottom, left-to-right."""
    doc = pymupdf.open(pdf)
    pg = doc[page - 1]
    lines = []  # (rect, vertical)
    for block in pg.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            lines.append((pymupdf.Rect(line["bbox"]), abs(line["dir"][0]) < 0.5))
    out: list[SheetNumber] = []
    for x0, y0, x1, y1, word, *_ in pg.get_text("words"):
        nm = _DIA.search(word) or _NUM.search(word)
        if not nm:
            continue
        try:
            val = float((nm.group(1) if nm.re is _DIA else nm.group(0)).replace(",", ""))
        except ValueError:
            continue
        c = pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2)
        vertical = next((v for r, v in lines if r.contains(c)), (y1 - y0) > (x1 - x0))
        out.append(SheetNumber("", word, val, _kind(word, val), (x0, y0, x1, y1), vertical, page))
    out.sort(key=lambda n: (round(n.bbox[1] / 4), n.bbox[0]))
    for i, n in enumerate(out, 1):
        n.id = f"D{i:03d}"
    return out


def write_numbers(pdf: str | Path, page: int, out_dir: str | Path) -> tuple[Path, Path, list[SheetNumber]]:
    """dims.json + a labelled PNG (each number tagged with its D-id) for the agent to look at."""
    return _write_numbered(pdf, [(page, "")], Path(out_dir))


def write_numbers_pages(pdf: str | Path, pages: list[int], out_dir: str | Path) -> tuple[Path, Path, list[SheetNumber]]:
    """Same as write_numbers for several pages. More than one page prefixes ids P1:D001, P2:D001, ..."""
    multi = len(pages) > 1
    jobs = [(pg, f"P{pg}" if multi else "") for pg in pages]
    return _write_numbered(pdf, jobs, Path(out_dir))


def numbers_for_sheet(sheet) -> list[SheetNumber]:
    """Every cited page of a loaded spec, ids prefixed the same way the spec qualifies them."""
    pages = list(getattr(sheet, "pages", []) or [])
    if not pages and getattr(sheet, "file", None):
        pages = [type("P", (), {"page": sheet.page, "id": "", "file": sheet.file})()]
    out: list[SheetNumber] = []
    for sp in pages:
        f = sp.file or getattr(sheet, "file", None)
        if f is None:
            continue
        nums = numbers(f, sp.page)
        for n in nums:
            n.page = sp.page
            if sp.id:
                n.id = f"{sp.id}:{n.id}"
        out.extend(nums)
    return out


def _write_numbered(pdf: str | Path, jobs: list[tuple[int, str]], out_dir: Path) -> tuple[Path, Path, list[SheetNumber]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    nums: list[SheetNumber] = []
    src = pymupdf.open(pdf)
    doc = pymupdf.open()
    for page, prefix in jobs:
        page_nums = numbers(pdf, page)
        for n in page_nums:
            n.page = page
            if prefix:
                n.id = f"{prefix}:{n.id}"
        nums.extend(page_nums)
        doc.insert_pdf(src, from_page=page - 1, to_page=page - 1)
        pg = doc[-1]
        for n in page_nums:
            r = pymupdf.Rect(n.bbox)
            pg.draw_rect(r, color=(0.9, 0.1, 0.6), width=0.4)
            pg.insert_text((r.x0, r.y0 - 0.8), n.id, fontsize=4.5, color=(0.9, 0.1, 0.6))
    js = out_dir / "sheet-numbers.json"
    js.write_text(json.dumps([asdict(n) for n in nums], indent=1), encoding="utf-8")
    png = out_dir / "sheet-numbers.png"
    if doc.page_count:
        doc[0].get_pixmap(dpi=200).save(png)
        if len(jobs) > 1:
            doc.save(out_dir / "sheet-numbers.pdf")
            for i, (page, _prefix) in enumerate(jobs):
                doc[i].get_pixmap(dpi=200).save(out_dir / f"sheet-numbers-p{page}.png")
    multi = len(jobs) > 1
    md = out_dir / "sheet-numbers.md"
    if multi:
        lines = ["| id | page | text | value | kind | vertical |", "|---|---|---|---|---|---|"]
        lines += [f"| {n.id} | {n.page} | `{n.text}` | {n.value:g} | {n.kind} | {'yes' if n.vertical else ''} |"
                  for n in nums]
    else:
        lines = ["| id | text | value | kind | vertical |", "|---|---|---|---|---|"]
        lines += [f"| {n.id} | `{n.text}` | {n.value:g} | {n.kind} | {'yes' if n.vertical else ''} |" for n in nums]
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return js, png, nums


# ---------------------------------------------------------------- vector geometry on the sheet


def segments(pdf: str | Path, page: int = 1) -> np.ndarray:
    """All straight line segments on the page as an (n, 4) array x0 y0 x1 y1 (PDF points)."""
    doc = pymupdf.open(pdf)
    pg = doc[page - 1]
    segs = []
    for path in pg.get_drawings():
        for it in path["items"]:
            if it[0] == "l":
                segs.append((it[1].x, it[1].y, it[2].x, it[2].y))
            elif it[0] == "re":
                r = it[1]
                segs += [(r.x0, r.y0, r.x1, r.y0), (r.x1, r.y0, r.x1, r.y1),
                         (r.x1, r.y1, r.x0, r.y1), (r.x0, r.y1, r.x0, r.y0)]
            elif it[0] == "qu":
                q = it[1]
                pts = [q.ul, q.ur, q.lr, q.ll, q.ul]
                segs += [(a.x, a.y, b.x, b.y) for a, b in zip(pts, pts[1:])]
    return np.array(segs, dtype=float).reshape(-1, 4)


def circles(pdf: str | Path, page: int = 1) -> np.ndarray:
    """Centres and radii (n, 3) of closed curved paths (circles drawn as Beziers)."""
    doc = pymupdf.open(pdf)
    pg = doc[page - 1]
    out = []
    for path in pg.get_drawings():
        if any(it[0] == "c" for it in path["items"]):
            r = path["rect"]
            if r.width > 0 and abs(r.width - r.height) < 0.1 * max(r.width, r.height):
                out.append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, r.width / 2))
    return np.array(out, dtype=float).reshape(-1, 3)


def _seg_dist(p: np.ndarray, s: np.ndarray) -> np.ndarray:
    a, b = s[:, :2], s[:, 2:]
    ab = b - a
    L2 = (ab ** 2).sum(1)
    t = np.where(L2 > 0, ((p - a) * ab).sum(1) / np.where(L2 > 0, L2, 1), 0).clip(0, 1)
    proj = a + ab * t[:, None]
    return np.hypot(*(p - proj).T)


def snap(pdf: str | Path, page: int, pt: tuple[float, float], radius: float = 15.0, min_len: float = 40.0):
    """Nearest intersection of two long lines (grid lines) to an approximate PDF point. None if none found."""
    s = segments(pdf, page)
    if not len(s):
        return None
    L = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])
    s = s[L >= min_len]
    p = np.array(pt, dtype=float)
    near = s[_seg_dist(p, s) <= radius] if len(s) else s
    best, bd = None, radius
    for i in range(len(near)):
        for j in range(i + 1, len(near)):
            x = _intersect(near[i], near[j])
            if x is None:
                continue
            d = math.hypot(x[0] - p[0], x[1] - p[1])
            if d < bd:
                best, bd = x, d
    return best


def _intersect(s1, s2):
    x1, y1, x2, y2 = s1
    x3, y3, x4, y4 = s2
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-9:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
    u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / den
    if -1e-6 <= t <= 1 + 1e-6 and -1e-6 <= u <= 1 + 1e-6:
        return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
    return None


# ---------------------------------------------------------------- registration (local mm <-> PDF points)


@dataclass
class Registration:
    a: complex  # q = a*z + b, z = x + iy (local mm), q = px - i*py (PDF, y flipped)
    b: complex
    residuals_mm: list[float]

    @property
    def pt_per_mm(self) -> float:
        return abs(self.a)

    def to_pdf(self, x: float, y: float) -> tuple[float, float]:
        q = self.a * complex(x, y) + self.b
        return q.real, -q.imag

    def to_local(self, px: float, py: float) -> tuple[float, float]:
        z = (complex(px, -py) - self.b) / self.a
        return z.real, z.imag

    @property
    def rotation_deg(self) -> float:
        return math.degrees(cmath.phase(self.a))


def register(pairs: list[tuple[tuple[float, float], tuple[float, float]]]) -> Registration:
    """Similarity transform from >= 2 (pdf point, local point) pairs."""
    if len(pairs) < 2:
        raise ValueError("need at least 2 registration points")
    z = np.array([complex(*loc) for _, loc in pairs])
    q = np.array([complex(p[0], -p[1]) for p, _ in pairs])
    A = np.stack([z, np.ones_like(z)], 1)
    (a, b), *_ = np.linalg.lstsq(A, q, rcond=None)
    res = [abs(a * zi + b - qi) / abs(a) for zi, qi in zip(z, q)]
    return Registration(complex(a), complex(b), [float(r) for r in res])


def paper_scale(scale: str) -> float | None:
    """'1:50' -> PDF points per real millimetre."""
    m = re.search(r"1\s*:\s*(\d+(?:\.\d+)?)", scale or "")
    if not m:
        return None
    return 72.0 / 25.4 / float(m.group(1))
