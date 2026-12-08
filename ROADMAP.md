# liftdraft Roadmap: COGO Workbench + Highlighter Verifier

Turn `liftdraft` from a fixed-shape slab/footing checker into a general-purpose **drafting workbench and verifier** that can handle arbitrary concrete and civil lift drawings — without building a monolithic CAD engine from scratch.

The core idea is to separate **how geometry is built** (small, reusable COGO tools + visual "eyes") from **how it is verified** (the highlighter method, closure checks, and two-drafter comparison).

---

## Architecture: three small layers

| Layer | Role | Built on |
|---|---|---|
| **1. Drafting tools (`cad` / COGO)** | ~15–20 exact geometric commands (offset, intersect, divide, fillet, batter, points at ends) | `shapely`, `numpy`, `ezdxf` |
| **2. Eyes (`view` / inspect)** | Overlay live linework on the source PDF in plan and section, zoom into details, measure as you go | `pymupdf`, `matplotlib` |
| **3. Verifier (`liftdraft` core)** | Highlight every number on the sheet green/red/purple, check closures & clearances, compare drafts, write field DXF/CSV | Existing `checks.py`, `outputs.py`, `compare.py` |

---

## Phase 1 — Core 2D Drafting & COGO Toolkit (the "hands")

**Goal:** Provide the same ~15–20 reusable CAD commands a drafter uses in Civil 3D / TBC, so neither a person nor an LLM has to write throwaway trig from scratch.

**Tools to build:**
- **Coordinate frame:** define a local drafting frame from **two workpoints (N, E)** — automatically compute bearing and check the workpoint distance against the drawing's grid spacing (catches scale or coordinate typos immediately) — or work directly in site N/E.
- **Construct:** line from two points; line from point + bearing/distance; line turned by an interior or deflection angle off an existing line (handles skewed walls, bent wing walls, chamfers).
- **Intersect:** line–line, line–circle/arc, circle–circle (bearing–bearing, bearing–distance, distance–distance).
- **Modify:**
  - **Offset** a line or polyline left/right by `d`, and offset closed loops inward/outward (mitered or rounded corners).
  - **Trim / extend** a line to another line or boundary.
  - **Fillet / chamfer** a corner by radius `R` or chamfer distance, keeping true arc geometry rather than coarse chords.
  - **Divide / station:** split a line or arc into *N* equal segments, or place marks every `d` m (anchor bolts, dowels, waterstop stations).
  - **Mirror / rotate / linear & grid array.**
  - **Join / close** segments into a closed polyline and report any closure gap.
- **Stake points & output:** create stake points at line ends, vertices, midpoints, arc centres, tangent points (PC/PT), or divided stations -> `P,N,E,Z,Code` CSV and clean ACI-coloured (no RGB) DXF.

**Done when:**
- Every operation has unit tests accurate to 0.001 mm (including edge cases: parallel lines, zero-length segments, left/right sign conventions).
- A non-square synthetic structure (e.g. an abutment with bent wing walls, a chamfer, a filleted corner, and evenly spaced anchors) can be drafted in ~30 readable lines with zero hand-computed coordinates.

---

## Phase 2 — Live Visual Inspection (the "eyes")

**Goal:** Let the drafter (or agent) *see* what is being drafted directly on top of the source drawing while working, not only at the end.

**Tools to build:**
- **Live PDF overlay:** register drafted linework to two grid intersections or workpoints and render it over the source PDF page at high DPI, with vertex labels and layer colours.
- **Zoom / detail crop (`view`):** render a zoomed crop around any named point, corner, grid intersection, or bounding box (e.g. ±2 m around a bend or step) so a 25 mm mistake or flipped fillet is immediately visible.
- **CAD-style query commands:** `dist`, `angle`, `perp` (point-to-line offset), `area`, `closure`, `list` (print coordinates, lengths, bearings) so geometry can be checked mid-draft.
- **Stronger `dims` extraction on real CAD PDFs:** handle real vector-PDF text quirks (thousands spaces like `4 250`, `EL. 104.50`, `R=1500`, `135°`, `106.250m`) and allow ignoring title-block / elevation-tick regions with a bounding box instead of listing dozens of IDs one by one.

**Done when:**
- On a multi-detail sheet, a drafter/agent can build a corner, render a zoomed overlay on top of the PDF, spot a deliberate 30 mm offset error visually, fix it, and re-render cleanly.

---

## Phase 3 — 3D / 2.5D Drafting & Section Views

**Goal:** Handle vertical geometry (walls, steps, slopes, batters, horizontal penetrations) and verify cross-sections visually against the source PDF, not just plans.

**Tools to build:**
- **Elevations on any linework:** constant Z, grade `%` along a line, sloped plane fitted through points (reusing `liftdraft`'s blunder isolation), and linear Z interpolation along a polyline or arc.
- **Batter / sloped faces (`H:V`):** project a plan outline from one elevation to another at a given batter (e.g. `1H:8V` wall, tapered abutment, sloped footing) to produce clean `US` / `TO` / `VERT` wireframe linework.
- **Horizontal sleeves / embeds:** line embeds through a wall or footing defined by plan start/end + invert or CL elevation + diameter, with clearance checks to concrete faces and other embeds.
- **Live section cutter:** cut a vertical plane along any line (e.g. Section A-A), project all intersected 3D linework onto a 2D section view with elevations and thicknesses labelled — and optionally overlay that cut directly onto the section view of the source PDF.

**Done when:**
- A stepped/battered synthetic structure with a horizontal pipe penetration can be drafted in 3D, cut on two sections, overlaid on both the plan and section pages of a multi-page sheet, and exported to a 3D DXF (`US` / `TO` / `VERT`) + stake CSV.

---

## Phase 4 — Connect the Workbench to the Highlighter & `compare`

**Goal:** Keep `liftdraft`'s verification gate working on *arbitrary* drafted geometry, and make `compare` reliable on real 3D CAD exports.

**Upgrades:**
- **Check any drafted geometry:** let the highlighter check named points, lines, arcs, and polygons built with the Phase 1–3 toolkit, not only rigid TOML `[[pour]]` boxes.
- **New check types:**
  - `[[angle]]` — verify interior or deflection angles printed on the sheet (e.g. `135°`).
  - `[[radius]]` — verify arc/fillet radii printed on the sheet (e.g. `R = 1500`).
  - `[[batter]]` / `[[slope]]` — verify face batters (`1H:8V`) or slopes.
- **Upgrade `compare`:**
  - Fix 3D Z-matching so top corners do not pair with bottom corners below them.
  - Add **point-to-linework distance** mode so comparing a true arc against a stroked polyline or exploded solid does not flood the diff with false "missing vertex" flags.
  - Support optional DWG / 3D-solid edge reading (when an external reader is installed) so a fresh draft can be compared straight against a reference `.dwg`.

**Done when:**
- A drawing with angles, arcs, and battered faces produces a full green/red/purple sign-off PDF, and `compare` diffs it cleanly against a second draft or reference CAD file without Z-pairing or stroked-curve noise.

---

## Phase 5 — Real-Sheet Stress Testing & Agent Playbook

**Goal:** Prove the workflow on varied real drawing families (kept locally in gitignored `local/`, never committed) and lock in a repeatable drafting loop.

**Target drawing families to verify against (synthetic equivalents go in `examples/synthetic/` and `tests/`):**
1. **Stepped building foundation + dado walls** — multi-page plan/section, workpoint tie, strips/pads, horizontal penetrations, comparison against reference DXF.
2. **Skewed bridge abutment** — bent wing walls, interior angle checks, battered faces, section overlays.
3. **Curved heavy-civil slab / wall pour** — arcs/fillets without explicit equations, waterstop/dowel stations, comparison against reference 3D DWG.

**Agent playbook:**
1. Register the PDF (two grid intersections or workpoints) and run `dims`.
2. Build geometry step-by-step using the COGO tools — never hand-typed coordinates.
3. Render zoomed plan and section overlays over the PDF to visually check every corner and step.
4. Run `check` until nothing is red or amber (turning genuine drawing errors into `query` RFI items).
5. Optionally run a blind second draft + `compare` before exporting field DXF + stake CSV + sign-off PDF.

---

## Guardrails

- **No GUI, no custom 3D solid kernel, no constraint solver.** Stick to 2D/2.5D survey geometry (points, lines, arcs, polylines, planes, batters, section cuts).
- **No drawing-specific modes.** Never add "abutment mode" or "dado wall mode." When a drawing hits a wall, ask: *what basic CAD operation is missing?*
- **Every tool earns its keep.** Build the ~15 core operations first; add new ones only when a real drawing needs them.
- **Public repo hygiene:** keep all code, docs, examples, and tests generic with made-up local coordinates (e.g. N 1000 / E 2000). Real project drawings, specs, and outputs stay in gitignored `local/`.
