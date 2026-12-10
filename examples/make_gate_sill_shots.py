"""Made-up as-built shots for the synthetic gate sill, with known misses.

    python examples/make_gate_sill_shots.py
    python -m liftdraft asbuilt examples/synthetic/gate_sill.toml examples/synthetic/gate_sill_shots.csv

What is wrong on purpose (millimetres, in the local frame):
- AB-7 is 12 off in plan (each anchor may be 10 off).
- The anchor row is set 6 east as a whole and turned a little (fine: 10 each), but AB-9 is a further
  5 off on its own, so the template is out of shape (relative 3; the best fit absorbs about a fifth).
- SL1+2400 is 2.0 across the sill line (1.5 allowed), and 4 along it (5 allowed: fine).
- SL1-END is 1.4 high (1 allowed).
- PL2.3 was not shot. CHK1 is a check shot on something else.
Codes the way field files come: some carry the design code, some only the point name, the sill
points carry none (they are matched to the nearest design point).
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

from liftdraft.setout import setout_points
from liftdraft.spec import load

HERE = Path(__file__).parent / "synthetic"


def main(spec: Path = HERE / "gate_sill.toml", out: Path = HERE / "gate_sill_shots.csv") -> Path:
    lift = load(spec)
    rot = math.radians(0.02)  # the anchor row turned 0.02 degrees about AB-6
    ab6 = lift.embed("AB-6")
    rows = []
    n = 5000
    for d in setout_points(lift):
        if d.kind == "pour" or d.owner == "SS1":
            continue
        x, y = lift.site.to_local(d.N, d.E)
        dx = dy = dz = 0.0
        code = d.code
        if d.group == "AB":
            rx, ry = x - ab6.x, y - ab6.y
            dx = 6.0 + rx * math.cos(rot) - ry * math.sin(rot) - rx
            dy = rx * math.sin(rot) + ry * math.cos(rot) - ry
            if d.name == "AB-7":
                dx += 12.0 * math.cos(math.radians(30)) - 6.0
                dy += 12.0 * math.sin(math.radians(30))
            if d.name == "AB-9":
                dy += 5.0
            code = d.name  # the crew typed the point name only
            dz = 2.0
        elif d.owner == "SL1":
            dx, dy, dz = 0.6, -0.4, 0.3
            if d.name == "SL1+2400":
                dx, dy = 4.0, 2.0
            if d.name == "SL1-END":
                dz = 1.4
            code = ""  # no code: matched to the nearest design point
        elif d.owner in ("PL1", "PL2"):
            if d.name == "PL2.3":
                continue
            dx, dy, dz = 0.8, -0.5, 0.4
        N, E = lift.site.to_site(x + dx, y + dy)
        rows.append([n, f"{N:.4f}", f"{E:.4f}", f"{d.z + dz / 1000.0:.4f}", code])
        n += 1
    N, E = lift.site.to_site(3000, 2700)
    rows.append([n, f"{N:.4f}", f"{E:.4f}", "100.0020", "CHK1"])
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["P", "N", "E", "Z", "Code"])
        w.writerows(rows)
    return out


if __name__ == "__main__":
    print(main())
