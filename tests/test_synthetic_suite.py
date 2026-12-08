"""The made-up abutment and filleted slab both check clean, and the slab's arcs survive an edge compare."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

from liftdraft import compare as cmp
from liftdraft.cli import main

EX = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EX))
import make_abutment  # noqa: E402
import make_curved_slab  # noqa: E402


def test_abutment_checks_and_views(tmp_path: Path):
    spec = tmp_path / "abutment.toml"
    shutil.copy(EX / "synthetic" / "abutment.toml", spec)
    make_abutment.main(tmp_path / "abutment.pdf", spec)
    out = tmp_path / "out"
    assert main(["check", str(spec), "--out", str(out)]) == 0
    png = tmp_path / "overlay.png"
    assert main(["view", str(spec), "--out", str(png), "--dpi", "72"]) == 0
    assert png.stat().st_size > 1000
    crop = tmp_path / "crop.png"
    assert main(["view", str(spec), "--at", "FTG.b", "--radius-mm", "2000", "--out", str(crop), "--dpi", "72"]) == 0
    assert crop.stat().st_size > 1000


def test_curved_slab_checks_and_edge_compare(tmp_path: Path):
    spec = tmp_path / "curved_slab.toml"
    shutil.copy(EX / "synthetic" / "curved_slab.toml", spec)
    make_curved_slab.main(tmp_path / "curved_slab.pdf", spec)
    out = tmp_path / "out"
    assert main(["check", str(spec), "--out", str(out)]) == 0
    dxf = out / "synthetic-slab.dxf"
    assert dxf.is_file()
    stroked = tmp_path / "stroked.dxf"
    make_curved_slab.write_stroked(dxf, stroked, segments=64)
    edges = cmp.read_edges(dxf, ["LD-POUR-US"])
    assert len(edges) > 8
    summary = cmp.compare_edges(edges, cmp.read_edges(stroked, ["LD-POUR-US"]), tol=0.001, ztol=0.001)
    assert summary.pct_within_tol == 100.0
    assert summary.max_a_to_b_mm <= 1.0
    assert main(["compare", str(dxf), str(stroked), "--mode", "edges", "--z", "--tol-mm", "1",
                 "--layer", "LD-POUR-US", "--out", str(tmp_path / "cmp")]) == 0
