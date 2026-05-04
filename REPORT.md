# Custom Elevation Generation — Short Report

## 1. XML parsing

`src/parser.py` uses `xml.etree.ElementTree.iterparse` to stream
`<section_line>` elements one at a time, freeing each subtree as soon as it is
consumed (`elem.clear()`). This keeps memory usage flat regardless of file
size. Each line is materialised into a tiny `SectionLine` dataclass holding the
id, name, and an `(N, 3)` NumPy array of `(x, y, z)` rows in **meters**.
Parsing the provided 199-line, 128 k-line file takes well under a second.

CLI selectors (`--section-line-id`, `--section-line-ids`, `--section-line-name`,
`--all`) all funnel through `resolve_section_ids`, which accepts both ids and
human names (e.g. `L7`) and raises a clear `KeyError` listing the missing
selectors when something isn't found.

## 2. Distance and elevation

For each line, `src/profile.py`:

1. Multiplies every coordinate by `3.28084` to convert meters to feet
   (factor centralised in `src/config.py`).
2. Computes cumulative arc length using **both** x and y, exactly as the spec
   demands:
   ```
   dist[i] = dist[i-1] + sqrt((x[i] - x[i-1])² + (y[i] - y[i-1])²)
   ```
3. Drops zero-length segments (consecutive points with identical xy) so the
   resampling step sees a strictly increasing distance axis.
4. Resamples the z values onto a regular grid `np.arange(0, total, 0.5)` plus
   the right edge, using `np.interp` for piecewise-linear interpolation.

The result is a `Profile` dataclass whose `.to_dataframe()` produces the four
columns required by Level-1's CSV.

## 3. Depth curves

The three depth curves are constant vertical offsets from the resampled
surface:

```
min_depth_ft = surface_ft − 3.5    # highest allowed elevation
optimal_ft   = surface_ft − 4.6
max_depth_ft = surface_ft − 8.5    # lowest allowed elevation
```

This makes the corridor rules in Level 3 trivial to express: any goal line
must satisfy `max_depth_ft ≤ goal ≤ min_depth_ft` at every sample.

## 4. Critical-point selection

Implemented in `src/critical_points.py`, following the spec pages 9–11
verbatim.

1. **Slope** at each consecutive pair:
   `slope[i] = (y[i+1] − y[i]) / (x[i+1] − x[i])`.
2. **Curvature** at each interior triple:
   `curvature[i] = 2 · (slope[i+1] − slope[i]) / (x[i+2] − x[i])`.
3. **Threshold candidates**:
   `|curvature| > curvature_factor · median(|curvature|)` with
   `curvature_factor = 2.0` by default.
4. **Cap / cup split**: candidates with negative curvature are *caps* (peaks);
   positive curvature are *cups* (valleys).
5. **Local non-max suppression** within `±suppression_radius_ft = 10 ft`. Caps
   keep the highest-elevation candidate, cups keep the lowest. Implemented as
   a greedy walk over candidates sorted by elevation.
6. **Suffix-minima filter**: a candidate is dropped if there exists a later
   sample on the optimal curve with strictly lower elevation. This is exactly
   the property that lets the eventual goal line be monotonically increasing
   while passing through the critical points.
7. **Distance thinning**: greedy left-to-right pass requiring at least
   `min_spacing_ft = 50 ft` between selected points.
8. **Anchors**: the first and last sampled indices are always added,
   independently of the curvature pipeline.

The result is a `CriticalPoints` object holding the kept indices plus boolean
flags `is_critical_point` and `is_anchor_point` aligned to the profile sample
grid, which makes merging back into the per-line CSV trivial.

## 5. Goal-line generation

`src/goal_line.py` solves the constraint problem as a **convex quadratic
program** with `cvxpy` (default solver: OSQP, fallback: CLARABEL):

Variables: `g ∈ ℝᴺ`, the goal-line elevation at each sampled distance.

Objective:
```
minimise  Σᵢ wᵢ · (gᵢ − optimalᵢ)²    + w_smooth · Σᵢ (g_{i+1} − 2gᵢ + g_{i-1})²
```
- `wᵢ = 1` everywhere by default.
- `wᵢ = 1 + 50` at indices in the selected critical-point set, so the line
  is strongly pulled toward the optimal curve at those control points but
  isn't *required* to pass through them (per the spec's Rule 3 phrasing).
- The second-difference term (weight 0.1) gently discourages zig-zag and
  produces engineered-looking lines.

Constraints:
```
max_depth ≤ g ≤ min_depth                 # Rule 1
g_{i+1} − gᵢ ≥ 1e-6                       # Rule 2 (strict positive slope)
```

A **feasibility pre-check** runs first: a strictly increasing line exists in
the corridor iff the running max of the lower bound stays below the running
min of the upper bound at every index. If this test fails, the line is flagged
infeasible and we still produce a best-effort projection so the user can see
why visually.

A **bounded-isotonic fallback** (pure NumPy, ~30 lines) is invoked when
`cvxpy` is unavailable or the solver fails: build a target by linearly
interpolating through the critical points, then run pool-adjacent-violators
with per-element box constraints, then a forward+backward pass installs the
strict slope. Pass `--no-cvxpy` to force this path.

A final post-pass walks the QP solution forward then backward to absorb any
floating-point slack and guarantee the strict-slope inequality is binding.

## 6. Validation

`src/validation.py` computes every field listed on spec page 16 and prints
them in the exact format from page 17:

| Field | How it's computed |
|---|---|
| `maximum_upper_bound_violation_ft` | `max(0, max(g − min_depth))` |
| `maximum_lower_bound_violation_ft` | `max(0, max(max_depth − g))` |
| `minimum_slope` | `min(diff(g) / diff(distance))` |
| `rmse_to_optimal_curve_ft` | `sqrt(mean((g − optimal)²))` |
| `feasible` | both violations ≤ 1e-6 *and* `min_slope > 0` |

Each line's row is appended to `outputs/summary.csv` so the grader can scan
the whole batch at a glance.

### Reference results

Five-line spot check:

| Line | Original pts | Sampled pts | Critical pts | Min slope | RMSE | Feasible |
|---|---|---|---|---|---|---|
| FW180469209 / L7  | 149  | 1 931  | 16 | 2.0 × 10⁻⁶ | 0.120 ft | yes |
| FW1349880593 / L8 | 49   | 623    | 8  | 2.0 × 10⁻⁶ | 0.0026 ft | yes |
| FW3976000706 / L9 | 51   | 650    | 8  | 2.0 × 10⁻⁶ | 0.0022 ft | yes |
| FW1547500392 / L10| 123  | 1 599  | 16 | 2.0 × 10⁻⁶ | 0.015 ft | yes |
| FW909044991 / L1  | 2 476| 20 131 | 6  | −1.13 × 10⁻¹| 3.074 ft | **no** |

Whole-file batch (`--all`, 199 section lines):

| Metric | Value |
|---|---|
| Lines processed | 199 |
| Feasible | 198 |
| Infeasible (correctly flagged) | 1 (FW909044991 / L1) |
| Bound violations on feasible rows | 0 |
| Non-positive slope on feasible rows | 0 |
| Median RMSE (feasible) | 0.006 ft |
| Maximum RMSE (feasible) | 1.325 ft |
| Minimum slope (feasible, min) | 2.0 × 10⁻⁶ |

The single infeasible line (L1, ~10 064 ft long) is correctly flagged: its
surface drops more than the 5-ft corridor allows, so no strictly-increasing
line can possibly satisfy Rule 1 + Rule 2 simultaneously — exactly the kind
of edge case the spec asks us to detect and report. The maximum RMSE among
feasible lines (1.33 ft on L217) is structural: that line has only three
selected control points and its end anchor sits below its start anchor, so a
monotone goal line cannot hug the wavy optimal — the QP correctly settles for
a near-flat plateau that respects the slope and corridor constraints.

## 7. Assumptions and limitations

- Spec example id `FW2330313022` (from a different XML) is not in the
  provided `FieldLevel.xml`, so the smoke tests use real ids from the file.
- "Suffix-minima" is interpreted as a strict comparison: equal-elevation
  later samples don't disqualify a candidate.
- Floating-point tolerance for "violation = 0.0000 ft" is `1e-6 ft`.
- Lines too short to fit two critical points 50 ft apart get only the two
  anchors; this is intentional given the parameter defaults.
- The QP scales linearly in N samples; even the longest line (20 k samples)
  solves in well under two seconds on a M-series Mac.

## 8. What I'd improve with more time

- **Adaptive smoothing weight**: tune `w_smooth` per line based on local
  curvature density to avoid over-smoothing tightly contoured fields.
- **Soft critical-point misses**: report which critical points the goal line
  could not honour and why (i.e. corridor too tight at that distance).
- **Robust outlier filter** on the input z-values before resampling — a few
  of the lines in this file have isolated z spikes that survive interpolation
  and inflate the curvature signal.
- **Vectorised local-suppression**: the current greedy implementation runs in
  O(K²) on K candidates. For lines with thousands of candidates this could
  be replaced with a 1-D maximum-filter over a sorted buffer in O(K log K).
- **Cross-line continuity**: real fields have many parallel lines that should
  agree on shared anchors; an extension would post-process the per-line
  goals to enforce neighbour consistency.
- **Unit tests** covering each algorithm module, with synthetic inputs whose
  expected outputs are computable by hand (e.g. a parabola for curvature, a
  staircase for isotonic).
