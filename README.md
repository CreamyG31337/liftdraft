# liftdraft

Draft lift drawings (slabs, stepped foundations, expansion joints, anchor bolts, sleeves, sloped top of concrete)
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
- **Top and bottom of concrete:** a plane fitted through the cited elevations. With 5 or more observations (4 corners plus a
  grade), a single wrong elevation is isolated and named. With only 4 it says "one of these is wrong" rather than guess.
  A pour can also carry a bottom (`bot` or `thickness`). The section sheet then cites that underside, the thickness,
  and a named level such as finished floor (`level:FF` on a vertical dimension).
- **The Lego rule:** pours can't overlap, and any gap under 50 mm must be a declared joint of the right width,
  constant along its length. A missed 12.5 mm expansion joint is an error, not a surprise on the next lift.
  With a bottom elevation the test is 3D: pours that only touch in Z are stacked, and a 0 mm touch inside a
  `group` or `[[contact]]` is monolithic. A non-zero gap in a shared Z range is still an error.
- **Embeds:** inside the concrete, not in a joint, minimum edge distance, no clashes.
- **Falls and trenches:** a slab split into falls (`[[contact]] continuous = true`) must have its tops meet along
  each shared edge with no step; a `[[recess]]` (trench, sump, pocket in the top) must sit inside its pour(s), with
  its floor below the top everywhere and `min_cover` of concrete under it. A grate `rebate` must stay in the slab
  and above the channel floor; its L `edge_angle`s are generated (top flush with the slab, following the falls
  and bending at the valley) instead of drafted by hand.
- **Openings** (windows, doors, blind pockets, notches in a wall face): on their face, inside the wall, sill above
  the underside and head below the top (unless it's a notch), `min_edge` of concrete all round, no two openings
  in the same space, and no sleeve running through one. Jambs (`W1.a`, `W1.b`, back `W1.d`, `W1.c`) and
  `W1.sill` / `W1.head` can be cited like any other point or elevation.
- **Sections are measured, not just drawn.** Every edge of the drafted cut on a `section_cut` page must sit on a
  line drawn there (within 0.5 mm on paper by default, dashed lines allowed); sleeves crossing the cut must match a
  drawn circle. A section that is a different shape is red, even if every number on it is right. Name the
  section's stroke width or colour and drawn lines missing from the draft are flagged too. Faces inside one
  monolith (pours sharing a `group` or `[[contact]]`) aren't drawn on sections, so they aren't asked for.
- **Site ties:** grid coordinates printed on the sheet against the site transform.
- **Overlay:** the drafted linework is drawn on its own toggleable layer over the source PDF, registered to two grid
  intersections, with a scale check against the title block. Corners that don't land on drawn linework are flagged.

Outputs: DXF in site coordinates (3D polylines at TOC, or a US / TO / VERT wireframe when a pour has a bottom;
ACI colours, no RGB override), a stake-out CSV (`P,N,E,Z,Code`), the highlighted sheet PDF (one page or several;
highlights carry comments: open it in Bluebeam), a plan PNG of the DXF, and `report.md` with the RFI list.

## Setting-out tolerances and as-builts: `asbuilt`

Every stake point can carry a tolerance: radial in plan (`h`), or split `along` / `across` an axis (a gate
line, a rail: tight across, looser along), vertical (`v`), and `relative` for a group set as a template (each
anchor may be 10 mm off, but they must sit within 3 mm of each other). Name classes once and give each embed,
opening, recess or pour a `tolerance`; `[tolerance.setout]` covers everything else.

- `check` writes `<lift>-setout.csv`: P, N, E, Z, code, group and the tolerance, the axis as a grid bearing.
  `[output] tol_in_code = true` also appends it to the stake codes (`AB-3 AB D25 H10 V10 R3`), so it shows on the
  data collector.
- `asbuilt lift.toml shots.csv` matches each design point to a shot (by code, by point name, by number with
  `--by-number`, or nearest in 3D, so the sill and head of a jamb are told apart), splits each miss into along /
  across / plan / level, and compares it with that point's tolerance. Groups with a `relative` tolerance are moved
  and turned onto the design as one piece and what's left at each point is compared with it; a point that is far
  out is set aside so it can't hide a second bad one. Writes a table, a report and a plan with the misses drawn
  100x. Exit 1 when anything is out (`--require-all`: also when a point with a tolerance wasn't shot).

```
python -m liftdraft check   examples/synthetic/gate_sill.toml
python -m liftdraft asbuilt examples/synthetic/gate_sill.toml examples/synthetic/gate_sill_shots.csv
```

## Two drafters: `compare`

Puts a point on every vertex of two DXF/CSV files and matches them to the mm. It works on any linework: a
person's TBC export against an agent's, a blind second draft against the first, or this lift against the last.
It writes a CSV and a marker DXF (red = off, magenta/cyan = only in one file, with the distance to the nearest).

## Commands

```
python -m liftdraft dims    lift.pdf [--page 1] [--pages 1,2]   number every number on the sheet -> labelled PNG + table
python -m liftdraft snap    lift.pdf X Y                       nearest grid intersection to a rough PDF point
python -m liftdraft view    lift.toml [--at P1.sw] [--radius-mm 2000] [--dpi 300]
python -m liftdraft inspect lift.toml [--dist A B] [--angle A V B] [--perp P A B]
python -m liftdraft check   lift.toml [--out folder]           build + check + highlighted sheet; exit 1 while red/amber
python -m liftdraft compare a.dxf b.dxf [--tol-mm 1] [--z] [--mode vertices|edges] [--layer L] [--exclude-layer L]
python -m liftdraft asbuilt lift.toml shots.csv [--radius-mm 100] [--by-number] [--only GROUP] [--require-all]
```

`view` draws the drafted linework on the sheet. `--at` zooms to one corner. `inspect` prints lengths, bearings,
areas, and one-off measurements while the spec is still open. `compare --mode edges` measures point-to-line
distance, so a true arc and a stroked arc can agree even when their vertices do not. `--mode vertices` is the default.

Try it on the synthetic sheet (made-up coordinates, two planted drawing errors):

```
python examples/make_synthetic.py
python -m liftdraft check examples/synthetic/lift2.toml
```

A stepped foundation (plan plus section, still made-up coordinates):

```
python examples/make_foundation.py
python -m liftdraft check examples/synthetic/foundation.toml
```

A skewed abutment (two 135° wings, a 1H:8V stem, plan and section) and a filleted slab:

```
python examples/make_abutment.py
python -m liftdraft check examples/synthetic/abutment.toml
python examples/make_curved_slab.py
```

A 4 m wall lift with a window, a beam-seat pocket, a notch and a sleeve: plan 1:50, elevation 1:50 and a section
through the window at 1:20, each view registered on its own:

```
python examples/make_wall.py
python -m liftdraft check examples/synthetic/wall.toml
```

A slab in two falls meeting at a valley, draining to a trench that crosses both, with sections at 5x vertical
exaggeration:

```
python examples/make_drained_slab.py
python -m liftdraft check examples/synthetic/drained_slab.toml
python -m liftdraft check examples/synthetic/curved_slab.toml
```

## Workflow for an agent

1. **Register and number.** `dims` the sheet (`--pages 1,2` when a section is on another page). Look at the labelled
   PNG and the plain sheet. Pick two grid intersections or workpoints and put them in `sheet.register`.
2. **Build with COGO.** Write the spec from grids, offsets, bearings, fillets and batters
   (`examples/synthetic/lift2.toml`, `foundation.toml`, `abutment.toml`, `curved_slab.toml`). One check per number
   on the sheet. Build the geometry from the fewest numbers, so the rest stay independent.
3. **Look.** `view` the overlay, and `view --at` a corner or a wing. On a section page, `section_cut` draws the
   live cut on that page. `inspect --dist` / `--angle` / `--perp` while you are still drafting.
4. **Check to nothing red or amber.** `check`. If you misread a number, fix the spec. If the drawing is wrong,
   add `query = "..."` and do not change the value just to turn it green. Title-block noise can sit in an
   `[[ignore]]` box. Repeat until the run exits 0.
5. **Optional second draft.** A fresh draft, not shown the first spec, plus `compare` (use `--mode edges --z` when
   the linework has arcs or a top and a bottom at the same plan point). A person opens the highlighted PDF before
   anything goes to the field.

Assumptions not printed on the sheet (e.g. "no cross-fall shown, so 0%") go in with `note = "assumption: ..."`
and no `sheet` id, so they are visible in the report.

## Spec reference

```toml
name = "..."
[sheet]            file, page, scale = "1:50", units = "mm"|"m", register = [{ pdf = [x, y], at = "P1.sw"|["@A", "@1"] }, ...], snap = true
                   pages = [1, 2] writes ids P1:D014, P2:D014. page = is the plan page (register and overlay).
                   [[sheet]] is the other form (do not mix it with [sheet]): each entry has file, page, optional id = "S2"
                   a section page may set section_cut = { p0 = [x, y], p1 = [x, y], register = [{ pdf = [x, y], at = [station_mm, elev_mm] }, ...] }
                   section_cut options: tol_mm (default 0.5 mm on paper), max_gap (paper mm, 3), box = [x0, y0, x1, y1],
                   width = w | [min, max] and/or color = [r, g, b] (the section's stroke; turns on "drawn but not drafted"),
                   skip = ["STEM-US"], check = false, query = "..."
                   Several [[sheet]] entries may name the same page (one per view, own id and register); cite with the id.
[site]             origin = { at = ["@A", "@1"], N = ..., E = ... }, bearing_deg = (grid bearing of local +y)
                   or workpoints = [{ at = [x, y], N = ..., E = ... }, { at = ..., N = ..., E = ... }]
                   two workpoints set the bearing and check the distance against tolerance.tie_mm
[points]           A = [x, y], B = { from = "A", bearing_deg = 45, dist = 3000 }
[vars]             joint = 12.5                    -> "$joint" in expressions
[levels]           FF = 102.500                    a named elevation that is not a pour surface
[grids.x] / [grids.y]   A = 0, B = "@A+6000"
[tolerance]        dim_mm = 0.5, elev_mm = 1, grade_pct = 0.05, tie_mm = 5, near_gap_mm = 50
[tolerance.class.NAME]   setting-out tolerance, mm +/-: h (plan, radial) or along / across with axis =
                   degrees (ccw from local +x) or two points (a rail or pipe uses its own line); v; relative
[tolerance.setout] the same keys: the tolerance of every stake point without its own
any [[pour]] / [[embed]] / [[opening]] / [[recess]]:  tolerance = "NAME" or { h = 3, v = 2 }
[output]           tol_in_code = true: stake codes end with the tolerance (H3 V2, A5 X1.5 V1, R3)
[[pour]]           name, outline = [{ n = "sw", x = "@A-300", y = "@1-300" }, ...], toc = 181.25 | { fit = "elev" } |
                   { at = "sw", z = 181.25, grade_x = -1.0, grade_y = 0 }
                   bot = 100.000 (m) and/or thickness = 1000 (mm). toc only is unchanged.
                   a vertex may set bulge = <dxf bulge> or fillet = <R mm> (the corner becomes pc / pt + an arc)
                   batter = { hv = 0.125, direction = "in" } when both bot and toc exist (1H:8V is 0.125)
                   layer = "FTG", color = 30 (ACI 1..255, no RGB), code = "FTG", group = "fdn"
[[contact]]        pours = ["F1", "TB1", ...]      these may meet at 0 mm. A non-zero gap under near_gap_mm is still an error.
                   continuous = true: side-by-side pours whose tops must meet with no step (a slab split into falls)
[[recess]]         name, pour = "S1" or ["S1", "S2"] (a trench may cross a joint), outline = [{ n, x, y }, ...],
                   floor = <m> or { at = corner | [x, y], z, grade_x, grade_y } (% , + rising), min_cover (mm under
                   the floor), layer = "LD-RECESS", color = 5, code = "RCS", query
                   -> points T1.a ..., floor elevations T1.a.floor; [[elev]] of = "floor", pour = "T1", at = any point;
                   [[grade]] pour = "T1" for the floor's fall; DXF: edge at TOC (bent at pour joints), floor, corners;
                   stake: TOP and INV at each corner
                   rebate = { width, depth, edges = ["a-b", "c-d"] } (default every side): the grate ledge, depth
                   below the slab top (it follows the falls), mitred where two rebated sides meet
                   edge_angle = true | { tolerance, stake_every, code = "ANGLE" }: an L angle in each rebated side,
                   top flush with the slab. Points T1.A1.s / .e (back of the angle, top) and .ns / .ne (nose);
                   DXF lines TOP / HEEL / NOSE on LD-EDGE-ANGLE, bent at pour joints; stake ANGLE-TOP along the back
                   (every stake_every) and ANGLE-SEAT at the nose ends; tolerance along / across each angle's own edge
                   cite them: [[given]] recess = "T1", attr = "rebate_width" | "rebate_depth";
                   [[elev]] of = "seat", pour = "T1", at = point
[[joint]]          between = ["P1", "P2"], width, sheet
[[apron]]          name, group = "fdn" | pours = [...], offset_mm, min_thickness_mm, layer = "LD-INFILL",
                   color, at = "bot" | elev = 100.0, stake, sheet_offset, sheet_min
[[embed]]          name, kind = anchor|sleeve|point|plate|rail, at = [x, y] or "POUR.corner", dia,
                   proj (mm above TOC) | top (m), min_edge,
                   pattern = { nx, ny, dx, dy, rotate = deg }  or  { n, spacing, toward = [x, y] | "POUR.corner" }
                   -> names AB-1, AB-2, ...  (rotate: counter-clockwise from local +x)
                   a horizontal sleeve or pipe also sets at_end = [x, y] and invert = <m> or cl_z = <m>;
                   sloped: invert_end / cl_z_end = <m>, or grade = % along at -> at_end (+ rising)
                   plate: size = [width, length] mm, rotate = deg; top (m), default flush with TOC; stake = 4 corners
                   rail: at, at_end, top = top of rail (m), top_end or grade, stake_every = mm (crane rails,
                   runway beams); it must not be below the concrete
[[dim]]            sheet, value, a, b, axis = x|y|z|aligned   (a/b: "grid:A", "P1.sw", "F1.bot", "F1.sw.toc", "level:FF", "AB-1", or [x, y])
                   page = 2   qualifies a bare id when the sheet has more than one page
[[opening]]        name, pour, face = ["a", "b"] (the corners at the two ends of one face; `from` is measured from the first),
                   from (mm), width (mm), sill (m | "bot"), head (m | "toc") or height (mm),
                   depth (mm; omit = through), min_edge (mm), layer = "LD-OPENING", color = 6, code = "OPN", query
                   -> points W1.a W1.b (face) W1.d W1.c (back), elevations W1.sill W1.head; DXF: a box on `layer`;
                   stake: SILL and HEAD at each jamb (both faces when through)
[[elev]]           sheet, value, at, of = toc|bot|top|invert|invert_end|<level>, pour
                   (invert / invert_end: at = a horizontal sleeve, pipe or rail; for a rail it is the top of rail)
[[grade]]          sheet, pour, axis, value (% , + rising toward +axis), note
[[given]]          sheet, embed, attr = dia|proj|grade, value    (grade: % of a sloped pipe or rail)
[[tie]]            sheet = [N id, E id], at, N, E
[[angle]]          sheet, value (degrees), a, vertex, b, tol = 0.05
[[radius]]         sheet, value, pour + corner (or arc), tol defaults to dim_mm, unit = mm|m
[[batter]]         sheet, value = 0.125 or "1H:8V", pour, tol = 0.005
[[ignore]]         sheet = ["D001", "D044-D046"], reason, page
                   or box = [x0, y0, x1, y1] in PDF points, page, reason (the title block)
any check:         query = "..." (known drawing error), tol = ...
```

A pour with only `toc` is exactly the old slab: one polyline on `layer` (default `LD-POUR`), stake code
`{name}.{vertex} TOC`, and the 2D Lego rule. `bot` or `thickness` adds a bottom. The DXF then has
`{layer}-US`, `{layer}-TO` and `{layer}-VERT` (ACI colour, entities BYLAYER) and the CSV has
`{code}-US` and `{code}-TO`. Pours that share a `group` (or a `[[contact]]` list) may touch at 0 mm.
Anything thicker than a touch, and under `near_gap_mm`, still has to be a `[[joint]]`. Two pours whose
`[bot, top]` only meet at one elevation, or miss each other, are stacked, not a clash. An `[[apron]]` is
the outward offset of those pours (a mud-slab border). It is not a pour, so the Lego rule ignores it.

Plan values are mm in the drawing's grid frame; elevations are metres. Expressions allow `+ - * / ( )`,
`@grid` and `$var`. On a multi-page sheet a bare `D014` needs `page = 2`, or write `P2:D014` / `S2:D014`.
A `[levels]` name is also a Z endpoint: `a = "F1.toc"` `b = "level:FF"` `axis = "z"`.

## Limits (prototype)

- Plan pours may include fillets and a constant H:V batter. A section page can carry `section_cut` so the
  check PDF draws that cut on the section. Horizontal sleeves are a centreline plus a diameter.
  Openings are boxes square to their face; a through opening in a battered wall uses the plan thickness.
  Not yet: several different bearings on one sheet, or openings with sloped sills.
- Needs a vector PDF (what CAD plots). For a scan, `dims` finds nothing; cite numbers by description instead
  and coverage can't be checked.
- The overlay check assumes the drawing is to scale; treat its warnings as hints.
