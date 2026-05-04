# Custom Elevation Generation

A Python solution for the **Custom Elevation Generation** assignment: parse an
agricultural-field XML, build elevation profiles, detect curvature-based
critical points, and generate a constraint-satisfying goal line.

The solution implements **all three levels** of the assignment.

## Repository layout

```
.
├── main.py                       # CLI entry point
├── src/
│   ├── config.py                 # Default parameters
│   ├── parser.py                 # XML loader + id/name resolver
│   ├── profile.py                # Distance, m→ft, resampling, depth curves
│   ├── critical_points.py        # Curvature → suppression → suffix-min → spacing
│   ├── goal_line.py              # QP (cvxpy/OSQP) + bounded-isotonic fallback
│   ├── validation.py             # Per-line metrics + summary.csv
│   └── plotting.py               # Three Matplotlib figures
├── outputs/                      # Generated PNGs and CSVs (created at runtime)
├── requirements.txt
├── README.md
├── REPORT.md                     # 2–4 page algorithm write-up
└── FieldLevel.xml                # Provided input
```

## Install

The repository ships a Python 3.12 virtual environment at `.venv/`. To
recreate it from scratch:

```bash
python3.12 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

Dependencies: `numpy`, `scipy`, `matplotlib`, `pandas`, `cvxpy` (uses the OSQP
solver under the hood; CLARABEL is also pulled in as a fallback).

## Run

### Single section line
```bash
.venv/bin/python main.py --xml FieldLevel.xml \
    --section-line-id FW180469209 --output outputs/
```

### Multiple section lines
```bash
.venv/bin/python main.py --xml FieldLevel.xml \
    --section-line-ids FW180469209,FW1349880593,FW3976000706 --output outputs/
```

### Every section line in the file
```bash
.venv/bin/python main.py --xml FieldLevel.xml --all --output outputs/
```

### By human name
```bash
.venv/bin/python main.py --xml FieldLevel.xml \
    --section-line-name L7 --output outputs/
```

### Tunable parameters
| Flag | Default | Spec page | Effect |
|---|---|---|---|
| `--spacing` | `0.5` ft | 5 | Resampling spacing along distance axis |
| `--curvature-factor` | `2.0` | 9 | Threshold multiplier on `median(|curvature|)` |
| `--suppression-radius` | `10.0` ft | 9 | Local non-max-suppression radius |
| `--min-spacing` | `50.0` ft | 9 | Minimum spacing between final critical points |
| `--no-cvxpy` | off | — | Skip the QP and use the bounded-isotonic fallback |
| `-v/--verbose` | off | — | Debug-level logging |

## Outputs

For each processed section line:

```
outputs/<id>_curves.png            # Level 1
outputs/<id>_critical_points.png   # Level 2
outputs/<id>_goal_line.png         # Level 3
outputs/<id>_profile.csv           # Combined per-sample data
```

CSV columns (matching the spec exactly):
`distance_ft, surface_elevation_ft, minimum_depth_elevation_ft,
optimal_elevation_ft, maximum_depth_elevation_ft, goal_line_elevation_ft,
is_critical_point, is_anchor_point`.

A single roll-up file is also written:

```
outputs/summary.csv
```

with one row per processed line, containing all eleven validation fields
(`section_line_id`, `section_line_name`, `number_of_original_points`,
`number_of_sampled_points`, `number_of_selected_critical_points`,
`maximum_upper_bound_violation_ft`, `maximum_lower_bound_violation_ft`,
`minimum_slope`, `rmse_to_optimal_curve_ft`, `feasible`, `notes`).

The validation summary is also pretty-printed to stdout for each line in the
exact format shown on spec pages 16–17.

## What the code does

1. **Parse** the XML with streaming `xml.etree.ElementTree.iterparse`, indexing
   every `<section_line>` by id (and by name).
2. **Convert** all coordinates from meters to feet (factor `3.28084`).
3. **Cumulative distance** along each section line uses *both* x and y:
   `dist[i] = dist[i-1] + sqrt((dx)² + (dy)²)`.
4. **Resample** the elevation onto a regular distance grid (default 0.5 ft).
5. **Build depth curves** as constant offsets of the surface:
   `surface − 3.5`, `surface − 4.6`, `surface − 8.5`.
6. **Detect critical points** on the optimal curve using the spec's
   curvature → suppression → suffix-min → distance-spacing pipeline, then
   prepend/append the first and last samples as anchors.
7. **Generate the goal line** as a QP that stays inside the corridor, has
   strictly positive slope, and minimises a weighted distance to the optimal
   curve plus a strong pull through the critical points. Solved with `cvxpy`
   (OSQP / CLARABEL); a pure-NumPy bounded-isotonic projection acts as a
   fallback if cvxpy isn't available.
8. **Validate** the result numerically: bound violations, minimum slope,
   RMSE-to-optimal, and feasibility verdict.

See `REPORT.md` for the algorithm explanation.

## Assumptions

- Coordinates are interpreted as meters per spec page 3 even though the source
  XML doesn't tag units.
- The spec example `FW2330313022` from `FieldLevel2.xml` is **not present** in
  the provided `FieldLevel.xml`. The provided file contains 199 section lines
  (L1, L7–L11, L13–L20, L23–L25, …). Pass any id from this file via
  `--section-line-id`, or use `--all`.
- Spec page 4 references "the following section lines" but no enumerated list
  is included in the PDF; the CLI accepts whichever ids the user requests.
- Spec page 9's curvature formula is implemented verbatim, including the
  factor of 2 in the numerator.
- Spec page 10's *suffix-minima filtering* is interpreted as "remove a
  candidate if any later point on the optimal curve has a *strictly* lower
  elevation". Equal elevations are not disqualifying.
- The "0.0000 ft" violation tolerance shown in the spec example is treated as
  `1e-6` for floating-point safety.

## Limitations / known edge cases

- One of the 199 lines (`FW909044991` / L1, ~10 064 ft long) genuinely cannot
  satisfy Rule 1 *and* Rule 2 simultaneously: the surface drops more than the
  5-ft corridor allows. The pipeline correctly flags this with `feasible=no`
  and a detailed note, and emits a best-effort line (clipped to the corridor)
  for inspection.
- For section lines too short to support 50 ft spacing between critical
  points, the only "critical points" will be the two anchors. This is
  expected — the spec parameters are tuned for longer runs.
- If `cvxpy` solvers fail to converge on a particular line, the code logs the
  failure and switches to the isotonic fallback automatically. Pass
  `--no-cvxpy` to force the fallback explicitly.
- A line with exactly two original points has no curvature signal; only the
  anchors are returned as critical points.

## Reproducing the smoke tests

```bash
# Feasible mid-length line (clean QP solve, RMSE ~0.5 ft):
.venv/bin/python main.py --xml FieldLevel.xml \
    --section-line-id FW180469209 --output outputs/

# The infeasible long line (correctly reported):
.venv/bin/python main.py --xml FieldLevel.xml \
    --section-line-id FW909044991 --output outputs/

# Five lines at once:
.venv/bin/python main.py --xml FieldLevel.xml --section-line-ids \
    FW180469209,FW1349880593,FW3976000706,FW1547500392,FW909044991 \
    --output outputs/
```
