# liftdraft

Draft simple lift drawings (slabs and pours, expansion joints, anchor bolts, sleeves, sloped top of concrete)
from an IFC or lift drawing, and **check every number on the sheet against what was drafted**: the
highlighter method, done by the computer.

An AI agent (or a person) never types coordinates. They write a short **spec** that says what the drawing
says, citing each number by its id on the sheet. liftdraft builds the geometry, measures it back, and colours
every number on the sheet:

| colour | status | meaning |
|---|---|---|
| green | OK | the drafted geometry measures to what the sheet says |
| red | MISMATCH / ERROR | it doesn't: fix the spec, or it's an error on the drawing |
| purple | QUERY | a known drawing error, raised with the engineer (goes on the RFI list) |
| amber | UNCHECKED | a number on the sheet nothing has checked yet |
| grey | IGNORED | not a dimension (grid bubble, note number, title block); the spec says why |

You're done when nothing is red or amber.

![highlighted sheet](docs/check-example.png)

## What it checks

- **Every dimension**, chained and overall. Building from grids and offsets leaves the overall dimensions,
  pour widths and chains as independent closure checks, like a traverse.
- **Citations:** the number the spec typed is the number printed at that id. This catches misreads and wrong ids.
- **Top of concrete:** a plane fitted through the cited elevations. With 5 or more observations (4 corners plus a
  grade), a single wrong elevation is isolated and named. With only 4 it says "one of these is wrong" rather than guess.
- **The Lego rule:** pours can't overlap, and any gap under 50 mm must be a declared joint of the right width,
  constant along its length. A missed 12.5 mm expansion joint is an error, not a surprise on the next lift.
- **Embeds:** inside the concrete, not in a joint, minimum edge distance, no clashes.
- **Site ties:** grid coordinates printed on the sheet against the site transform.
- **Overlay:** the drafted linework is drawn on its own toggleable layer over the source PDF, registered to two grid
  intersections, with a scale check against the title block. Corners that don't land on drawn linework are flagged.

Outputs: DXF in site coordinates (3D polylines at TOC, embeds at their top elevation), a stake-out CSV
(`P,N,E,Z,Code`), the highlighted sheet PDF (highlights carry comments: open it in Bluebeam), a plan PNG of the
DXF, and `report.md` with the RFI list.

## Two drafters: `compare`

Puts a point on every vertex of two DXF/CSV files and matches them to the mm. It works on any linework: a
person's TBC export against an agent's, a blind second draft against the first, or this lift against the last.
It writes a CSV and a marker DXF (red = off, magenta/cyan = only in one file, with the distance to the nearest).

## Commands

```
python -m liftdraft dims    lift.pdf [--page 1]                number every number on the sheet -> labelled PNG + table
python -m liftdraft snap    lift.pdf X Y                       nearest grid intersection to a rough PDF point
python -m liftdraft check   lift.toml [--out folder]           build + check + highlighted sheet; exit 1 while red/amber
python -m liftdraft compare a.dxf b.dxf [--tol-mm 1] [--z] [--layer L] [--exclude-layer L]
```

Try it on the synthetic sheet (made-up coordinates, two planted drawing errors):

```
python examples/make_synthetic.py
python -m liftdraft check examples/synthetic/lift2.toml
```

## Workflow for an agent

1. `dims` the sheet. Look at the labelled PNG **and** the plain sheet. Read every note, detail and section
   that applies.
2. Write the spec (see `examples/synthetic/lift2.toml`). Grids first, then pours from grids and edge offsets,
   embeds, then one `[[dim]]` / `[[elev]]` / `[[grade]]` / `[[given]]` / `[[tie]]` per number on the sheet, each with its
   `sheet` id. Build the geometry from the fewest numbers, so the rest stay as independent checks.
3. `check`. Look at the highlighted PNG.
4. For each red, re-read the sheet. If you misread it, fix the spec. If the **drawing** is wrong (the dimensions don't
   close, an elevation doesn't fit the plane), add `query = "..."` saying what's wrong and what you used. Never
   change a value just to turn it green.
5. Repeat until nothing is red or amber. Report the queries to the person as an RFI list. They decide.
6. For anything going to the field, a person opens the highlighted PDF and signs off. Optionally, a blind second
   draft (a fresh agent, not shown the first spec) plus `compare` covers the two-drafter check.

Assumptions not printed on the sheet (e.g. "no cross-fall shown, so 0%") go in with `note = "assumption: ..."`
and no `sheet` id, so they are visible in the report.

## Spec reference

```toml
name = "..."
[sheet]            file, page, scale = "1:50", units = "mm"|"m", register = [{ pdf = [x, y], at = "P1.sw"|["@A", "@1"] }, ...], snap = true
[site]             origin = { at = ["@A", "@1"], N = ..., E = ... }, bearing_deg = (grid bearing of local +y)
[vars]             joint = 12.5                    -> "$joint" in expressions
[grids.x] / [grids.y]   A = 0, B = "@A+6000"
[tolerance]        dim_mm = 0.5, elev_mm = 1, grade_pct = 0.05, tie_mm = 5, near_gap_mm = 50
[[pour]]           name, outline = [{ n = "sw", x = "@A-300", y = "@1-300" }, ...], toc = 181.25 | { fit = "elev" } |
                   { at = "sw", z = 181.25, grade_x = -1.0, grade_y = 0 }
[[joint]]          between = ["P1", "P2"], width, sheet
[[embed]]          name, kind = anchor|sleeve|point, at = [x, y], dia, proj (mm above TOC) | top (m), min_edge,
                   pattern = { nx, ny, dx, dy }  -> names AB-1, AB-2, ...
[[dim]]            sheet, value, a, b, axis = x|y|aligned   (a/b: "grid:A", "P1.sw", "AB-1", or [x, y])
[[elev]]           sheet, value, at, of = toc|top, pour
[[grade]]          sheet, pour, axis, value (% , + rising toward +axis), note
[[given]]          sheet, embed, attr = dia|proj, value
[[tie]]            sheet = [N id, E id], at, N, E
[[ignore]]         sheet = ["D001", "D044-D046"], reason
any check:         query = "..." (known drawing error), tol = ...
```

Plan values are mm in the drawing's grid frame; elevations are metres. Expressions allow `+ - * / ( )`,
`@grid` and `$var`.

## Limits (prototype)

- Plan-view slabs/pours with straight edges, vertical sleeves, point embeds. Not yet: arcs, walls, blockouts,
  horizontal pipes, sections/details, rotated grids within one sheet.
- Needs a vector PDF (what CAD plots). For a scan, `dims` finds nothing; cite numbers by description instead
  and coverage can't be checked.
- The overlay check assumes the drawing is to scale; treat its warnings as hints.
