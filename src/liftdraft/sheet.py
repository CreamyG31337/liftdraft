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
_EL_WORD = re.compile(r"^(?:EL\.?|ELEV\.)$", re.IGNORECASE)
_RADIUS_WORD = re.compile(r"^[Rr]\s*=?\s*(\d+(?:\.\d+)?)\s*(?:mm)?$")
_ANGLE_WORD = re.compile(r"^(-?\d+(?:\.\d+)?)\s*(?:°|deg)$", re.IGNORECASE)
_BATTER_WORD = re.compile(r"^(\d+(?:\.\d+)?)\s*H\s*:\s*(\d+(?:\.\d+)?)\s*V$", re.IGNORECASE)
_RATIO_WORD = re.compile(r"^(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)$")
_COMPOUND = re.compile(r"^(\d+(?:\.\d+)?)\s*[xX×]\s*(\d+(?:\.\d+)?)(?:\s*mm)?$")
_ELEV_DEC = re.compile(r"^-?\d{2,}\.\d{2,3}m?$", re.IGNORECASE)
_THOUSANDS_HEAD = re.compile(r"^\d{1,3}$")
_THOUSANDS_TAIL = re.compile(r"^\d{3}$")
_CODE_WORD = (
    re.compile(r"^[A-Za-z]{2,}(?:-[A-Za-z]{2,})+-\d+$"),  # AB-CD-0015
    re.compile(r"^[A-Za-z]+\d{4,}-[A-Za-z]+$"),  # APRIL2026-BLDG
    re.compile(r"^[A-Za-z]{2,}-\d{2,}$"),  # SK-03
)


@dataclass
class SheetNumber:
    id: str
    text: str
    value: float
    kind: str  # dim | elev | grade | dia | number | radius | angle | batter | code
    bbox: tuple[float, float, float, float]  # PDF points, y down
    vertical: bool
    page: int = 1


def _kind(text: str, value: float) -> str:
    """Classify one token. Newer kinds (radius, angle, batter, code, 2-decimal elev) win when they match."""
    t = text.upper().strip()
    if "%" in t:
        return "grade"
    if "Ø" in text or "DIA" in t or "⌀" in text:
        return "dia"
    if _RADIUS_WORD.match(text):
        return "radius"
    if _ANGLE_WORD.match(text) or t.endswith("°") or t.endswith(" DEG"):
        return "angle"
    if _BATTER_WORD.match(text):
        return "batter"
    if _ELEV_DEC.match(text) or t.startswith("EL") or re.fullmatch(r"-?\d{2,4}\.\d{3}", text.replace(",", "")):
        return "elev"
    if any(p.match(text) for p in _CODE_WORD):
        return "code"
    return "dim" if value >= 1 else "number"


def _number_in(word: str) -> float | None:
    nm = _DIA.search(word) or _NUM.search(word)
    if not nm:
        return None
    raw = nm.group(1) if nm.re is _DIA else nm.group(0)
    try:
        return float(raw.replace(",", ""))
    except ValueError:
        return None


def _gap(a, b) -> float:
    """Clear space between two word boxes, along the axis they are separated on.

    Words on one baseline overlap in y, so the gap is the horizontal space. Stacked
    words overlap in x, so the gap is the vertical space. A small negative value
    means the boxes touch or slightly overlap.
    """
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    y_overlap = min(ay1, by1) - max(ay0, by0)
    x_overlap = min(ax1, bx1) - max(ax0, bx0)
    if y_overlap >= -1.0:
        return (bx0 - ax1) if bx0 >= ax0 else (ax0 - bx1)
    if x_overlap >= -1.0:
        return (by0 - ay1) if by0 >= ay0 else (ay0 - by1)
    dx = max(0.0, max(ax0, bx0) - min(ax1, bx1))
    dy = max(0.0, max(ay0, by0) - min(ay1, by1))
    return max(dx, dy)


def numbers(pdf: str | Path, page: int = 1) -> list[SheetNumber]:
    """Every number on the page, numbered D001.. top-to-bottom, left-to-right.

    Words on the same line that sit within 0.6 of a font height are read together, so
    `4 250` is one dimension, `EL. 104.50` is an elevation, and `1520x1520mm` is two.
    D-ids are stable across reader versions: every word that holds a number gets the id the
    one-word-per-number reader gave it. A reading built from several words keeps the id of
    its first numbered word (the other words' ids are left unused), and the second half of a
    split such as `1520x1520mm` gets a new id after the last one. Specs written against an
    older reading keep pointing at the same numbers.
    """
    doc = pymupdf.open(pdf)
    pg = doc[page - 1]
    line_dirs = []  # (rect, vertical)
    for block in pg.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            line_dirs.append((pymupdf.Rect(line["bbox"]), abs(line["dir"][0]) < 0.5))
    raw_words = pg.get_text("words")
    words = []
    for native, (x0, y0, x1, y1, word, block_no, line_no, word_no) in enumerate(raw_words):
        words.append((block_no, line_no, word_no, word, (x0, y0, x1, y1), native))
    words.sort(key=lambda w: (w[0], w[1], w[2]))
    legacy = _legacy_ids(raw_words)

    def vertical_of(bbox) -> bool:
        x0, y0, x1, y1 = bbox
        c = pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2)
        return next((v for r, v in line_dirs if r.contains(c)), (y1 - y0) > (x1 - x0))

    sources: list[list[int]] = []  # native word indices behind each reading

    def emit(text, value, bbox, kind=None, src=()):
        out.append(SheetNumber("", text, float(value), kind or _kind(text, float(value)), bbox, vertical_of(bbox), page))
        sources.append([words[j][5] for j in src])

    out: list[SheetNumber] = []
    i = 0
    while i < len(words):
        _b, line_no, _wn, word, bbox, _nat = words[i]
        nxt = words[i + 1] if i + 1 < len(words) and words[i + 1][1] == line_no and words[i + 1][0] == words[i][0] else None
        size = max(bbox[3] - bbox[1], bbox[2] - bbox[0], 1.0)
        close = nxt is not None and _gap(bbox, nxt[4]) <= 0.6 * size

        comp = _COMPOUND.match(word.replace(" ", ""))
        if comp:
            v1, v2 = float(comp.group(1)), float(comp.group(2))
            x0, y0, x1, y1 = bbox
            frac = max(word.lower().find("x"), word.find("×"))
            frac = (frac + 0.5) / max(len(word), 1)
            split = x0 + (x1 - x0) * frac
            emit(comp.group(1), v1, (x0, y0, split, y1), "dim", [i])
            emit(comp.group(2), v2, (split, y0, x1, y1), "dim", [i])
            i += 1
            continue

        rad = _RADIUS_WORD.match(word)
        if rad:
            emit(word, float(rad.group(1)), bbox, "radius", [i])
            i += 1
            continue
        if close and re.fullmatch(r"[Rr]=?", word) and _number_in(nxt[3]) is not None and _RADIUS_WORD.match(word + nxt[3]):
            emit(f"{word} {nxt[3]}", _number_in(nxt[3]), (bbox[0], bbox[1], nxt[4][2], max(bbox[3], nxt[4][3])), "radius", [i, i + 1])
            i += 2
            continue

        ang = _ANGLE_WORD.match(word)
        if ang:
            emit(word, float(ang.group(1)), bbox, "angle", [i])
            i += 1
            continue
        if close and _number_in(word) is not None and nxt[3].strip().upper() in {"DEG", "°"}:
            emit(f"{word} {nxt[3]}", _number_in(word), (bbox[0], bbox[1], nxt[4][2], max(bbox[3], nxt[4][3])), "angle", [i, i + 1])
            i += 2
            continue

        bat = _BATTER_WORD.match(word)
        if bat:
            h, v = float(bat.group(1)), float(bat.group(2))
            emit(word, h / v if v else 0.0, bbox, "batter", [i])
            i += 1
            continue
        ratio = _RATIO_WORD.match(word)
        prev = words[i - 1] if i > 0 and words[i - 1][1] == line_no and words[i - 1][0] == words[i][0] else None
        prev_tag = (prev[3].upper() if prev else "")
        next_tag = (nxt[3].upper() if close else "")
        scale_near = prev_tag.startswith("SCALE") or next_tag.startswith("SCALE") or "SCALE" in prev_tag
        if ratio and not scale_near and (prev_tag in {"H", "V", "HV", "BATTER"} or next_tag in {"H", "V", "HV", "BATTER", "H:V"}):
            h, v = float(ratio.group(1)), float(ratio.group(2))
            emit(word, h / v if v else 0.0, bbox, "batter", [i])
            i += 1
            continue

        if (close and _THOUSANDS_HEAD.match(word) and _THOUSANDS_TAIL.match(nxt[3])
                and _gap(bbox, nxt[4]) <= 0.6 * size and _gap(bbox, nxt[4]) >= -1.0):
            emit(f"{word} {nxt[3]}", float(word + nxt[3]),
                 (bbox[0], min(bbox[1], nxt[4][1]), nxt[4][2], max(bbox[3], nxt[4][3])), "dim", [i, i + 1])
            i += 2
            continue

        val = _number_in(word)
        if val is None:
            i += 1
            continue
        kind = _kind(word, val)
        if prev is not None and _EL_WORD.match(prev[3]) and _gap(prev[4], bbox) <= 0.6 * max(size, 1):
            kind = "elev"
        emit(word, val, bbox, kind, [i])
        i += 1

    taken: set[int] = set()
    extra: list[SheetNumber] = []
    for n, src in zip(out, sources):
        lid = next((legacy[w] for w in src if w in legacy and legacy[w] not in taken), None)
        if lid is None:
            extra.append(n)
            continue
        taken.add(lid)
        n.id = f"D{lid:03d}"
    nxt_id = len(legacy) + 1
    for n in sorted(extra, key=lambda n: (round(n.bbox[1] / 4), n.bbox[0])):
        n.id = f"D{nxt_id:03d}"
        nxt_id += 1
    out.sort(key=lambda n: (round(n.bbox[1] / 4), n.bbox[0]))
    return out


def _legacy_ids(raw_words) -> dict[int, int]:
    """Native word index -> the D number the one-word-per-number reader gave it.

    That reader kept every word containing a number, in native order, then sorted
    top-to-bottom, left-to-right (a stable sort). Do not change this: specs cite these ids.
    """
    kept = []
    for native, (x0, y0, x1, y1, word, *_rest) in enumerate(raw_words):
        if _number_in(word) is not None:
            kept.append((native, y0, x0))
    kept.sort(key=lambda k: (round(k[1] / 4), k[2]))
    return {native: i for i, (native, _y, _x) in enumerate(kept, 1)}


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


def strokes(pdf: str | Path, page: int = 1, clip: tuple[float, float, float, float] | None = None):
    """Stroked linework as (segments (n, 4) x0 y0 x1 y1, widths (n,), colours list of rgb or None).

    Unlike `segments`, Bezier curves are flattened (8 chords each) so drawn arcs take part,
    and each segment keeps its line width and stroke colour for filtering. Fill-only paths
    (hatch solids, text-like glyph fills) are skipped. `clip` keeps paths whose box touches it.
    """
    doc = pymupdf.open(pdf)
    pg = doc[page - 1]
    segs, widths, cols = [], [], []
    cr = pymupdf.Rect(*clip) if clip else None
    for path in pg.get_drawings():
        if path.get("type") == "f":
            continue
        if cr is not None:
            r = pymupdf.Rect(path["rect"]) + (-1, -1, 1, 1)  # a pure horizontal/vertical line has a zero-size box
            if not r.intersects(cr):
                continue
        w = float(path.get("width") or 0.0)
        c = path.get("color")
        here = []
        for it in path["items"]:
            if it[0] == "l":
                here.append((it[1].x, it[1].y, it[2].x, it[2].y))
            elif it[0] == "re":
                r = it[1]
                here += [(r.x0, r.y0, r.x1, r.y0), (r.x1, r.y0, r.x1, r.y1),
                         (r.x1, r.y1, r.x0, r.y1), (r.x0, r.y1, r.x0, r.y0)]
            elif it[0] == "qu":
                q = it[1]
                pts = [q.ul, q.ur, q.lr, q.ll, q.ul]
                here += [(a.x, a.y, b.x, b.y) for a, b in zip(pts, pts[1:])]
            elif it[0] == "c":
                p0, c1, c2, p3 = it[1], it[2], it[3], it[4]
                prev = (p0.x, p0.y)
                for k in range(1, 9):
                    t = k / 8
                    u = 1 - t
                    x = u ** 3 * p0.x + 3 * u * u * t * c1.x + 3 * u * t * t * c2.x + t ** 3 * p3.x
                    y = u ** 3 * p0.y + 3 * u * u * t * c1.y + 3 * u * t * t * c2.y + t ** 3 * p3.y
                    here.append((prev[0], prev[1], x, y))
                    prev = (x, y)
        segs += here
        widths += [w] * len(here)
        cols += [tuple(c) if c else None] * len(here)
    doc.close()
    return np.array(segs, dtype=float).reshape(-1, 4), np.array(widths, dtype=float), cols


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
