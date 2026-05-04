from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .config import (
    SLOPE_TOLERANCE,
    W_CRITICAL,
    W_OPTIMAL,
    W_SMOOTH,
)

log = logging.getLogger(__name__)


_QP_RMSE_SANITY_FT = 25.0


@dataclass
class GoalLineResult:
    elevation_ft: np.ndarray
    feasible: bool
    solver_used: str
    notes: str = ""


def _strict_corridor_feasible(
    lower: np.ndarray, upper: np.ndarray
) -> Tuple[bool, str]:
    n = lower.size
    if n < 2:
        return True, ""
    lo_running = np.maximum.accumulate(lower)
    up_running = np.minimum.accumulate(upper[::-1])[::-1]
    if np.any(lo_running > up_running + 1e-9):
        return False, "Lower bound exceeds upper bound somewhere along the corridor."
    return True, ""


def _solve_qp(
    optimal: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    critical_mask: np.ndarray,
    *,
    slope_tolerance: float,
    w_optimal: float,
    w_critical: float,
    w_smooth: float,
) -> Tuple[Optional[np.ndarray], str]:
    try:
        import cvxpy as cp
    except ImportError:
        return None, "cvxpy unavailable"

    n = optimal.size
    g = cp.Variable(n)
    weight = np.full(n, float(w_optimal))
    weight[critical_mask] = float(w_optimal + w_critical)
    closeness = cp.sum(cp.multiply(weight, cp.square(g - optimal)))
    if w_smooth > 0 and n >= 3:
        smooth = w_smooth * cp.sum_squares(g[2:] - 2 * g[1:-1] + g[:-2])
        objective = cp.Minimize(closeness + smooth)
    else:
        objective = cp.Minimize(closeness)
    constraints = [
        g >= lower,
        g <= upper,
        g[1:] - g[:-1] >= slope_tolerance,
    ]
    problem = cp.Problem(objective, constraints)
    last_status = "no_solver_attempted"
    for solver_name, kwargs in (
        (cp.OSQP, dict(max_iter=40000, eps_abs=1e-7, eps_rel=1e-7, polish=True)),
        (cp.CLARABEL, {}),
    ):
        try:
            problem.solve(solver=solver_name, verbose=False, **kwargs)
        except Exception as exc:
            log.warning("Solver %s raised: %s", solver_name, exc)
            last_status = f"{solver_name}_exception"
            continue
        last_status = problem.status or "unknown"
        if last_status in ("optimal", "optimal_inaccurate") and g.value is not None:
            return np.asarray(g.value, dtype=np.float64), str(solver_name).lower()
    return None, last_status


def _bounded_isotonic(target: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    n = target.size
    if n == 0:
        return target.astype(np.float64)
    g = np.clip(target, lower, upper).astype(np.float64)
    if n < 2:
        return g

    stack_v: list[float] = []
    stack_w: list[float] = []
    stack_lo: list[float] = []
    stack_up: list[float] = []
    stack_count: list[int] = []

    def _push(v: float, w: float, lo: float, up: float, count: int) -> None:
        v = min(max(v, lo), up)
        stack_v.append(v); stack_w.append(w); stack_lo.append(lo)
        stack_up.append(up); stack_count.append(count)
        while len(stack_v) >= 2 and stack_v[-2] > stack_v[-1]:
            v2 = stack_v.pop(); w2 = stack_w.pop(); lo2 = stack_lo.pop(); up2 = stack_up.pop(); c2 = stack_count.pop()
            v1 = stack_v.pop(); w1 = stack_w.pop(); lo1 = stack_lo.pop(); up1 = stack_up.pop(); c1 = stack_count.pop()
            new_lo = max(lo1, lo2)
            new_up = min(up1, up2)
            new_w = w1 + w2
            new_v = (v1 * w1 + v2 * w2) / new_w
            new_v = min(max(new_v, new_lo), new_up)
            stack_v.append(new_v); stack_w.append(new_w); stack_lo.append(new_lo)
            stack_up.append(new_up); stack_count.append(c1 + c2)

    for i in range(n):
        _push(float(g[i]), 1.0, float(lower[i]), float(upper[i]), 1)

    out = np.empty(n, dtype=np.float64)
    cursor = 0
    for v, c in zip(stack_v, stack_count):
        out[cursor : cursor + c] = v
        cursor += c
    return out


def _build_critical_target(
    distance: np.ndarray,
    optimal: np.ndarray,
    critical_indices: np.ndarray,
) -> np.ndarray:
    if critical_indices.size == 0:
        return optimal.copy()
    return np.interp(distance, distance[critical_indices], optimal[critical_indices])


def _enforce_strict_slope(
    g: np.ndarray, lower: np.ndarray, upper: np.ndarray, slope_tolerance: float
) -> Tuple[np.ndarray, bool]:
    n = g.size
    out = g.astype(np.float64).copy()
    feasible = True
    for i in range(1, n):
        floor = out[i - 1] + slope_tolerance
        if floor > upper[i] + 1e-12:
            feasible = False
            out[i] = upper[i]
        else:
            out[i] = max(out[i], floor)
            if out[i] > upper[i]:
                out[i] = upper[i]
    for i in range(n - 2, -1, -1):
        ceil = out[i + 1] - slope_tolerance
        if ceil < lower[i] - 1e-12:
            feasible = False
            out[i] = lower[i]
        else:
            out[i] = min(out[i], ceil)
            if out[i] < lower[i]:
                out[i] = lower[i]
    return out, feasible


def generate_goal_line(
    distance: np.ndarray,
    optimal: np.ndarray,
    *,
    lower: np.ndarray,
    upper: np.ndarray,
    critical_indices: np.ndarray,
    slope_tolerance: float = SLOPE_TOLERANCE,
    w_optimal: float = W_OPTIMAL,
    w_critical: float = W_CRITICAL,
    w_smooth: float = W_SMOOTH,
    use_cvxpy: bool = True,
) -> GoalLineResult:
    distance = np.asarray(distance, dtype=np.float64)
    optimal = np.asarray(optimal, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    n = distance.size
    if not (optimal.size == lower.size == upper.size == n):
        raise ValueError("distance, optimal, lower, upper must share length")

    feas_ok, feas_note = _strict_corridor_feasible(lower, upper)
    critical_indices = (
        np.asarray(critical_indices, dtype=np.int64)
        if critical_indices is not None
        else np.array([], dtype=np.int64)
    )

    g: Optional[np.ndarray] = None
    solver_used = "isotonic_fallback"
    notes_parts: List[str] = []
    if feas_note:
        notes_parts.append(feas_note)

    if use_cvxpy and feas_ok:
        critical_mask = np.zeros(n, dtype=bool)
        if critical_indices.size:
            critical_mask[critical_indices] = True
        candidate, status = _solve_qp(
            optimal, lower, upper, critical_mask,
            slope_tolerance=slope_tolerance,
            w_optimal=w_optimal,
            w_critical=w_critical,
            w_smooth=w_smooth,
        )
        if candidate is not None and np.all(np.isfinite(candidate)):
            rmse = float(np.sqrt(np.mean((candidate - optimal) ** 2)))
            if rmse < _QP_RMSE_SANITY_FT:
                g = candidate
                solver_used = status

    if g is None:
        target = _build_critical_target(distance, optimal, critical_indices)
        g = _bounded_isotonic(target, lower, upper)

    g, slope_ok = _enforce_strict_slope(g, lower, upper, slope_tolerance)
    feasible = feas_ok and slope_ok
    if not slope_ok and feas_ok:
        notes_parts.append("Strict positive slope could not be sustained inside the corridor.")

    return GoalLineResult(
        elevation_ft=g,
        feasible=feasible,
        solver_used=solver_used,
        notes="; ".join(p for p in notes_parts if p),
    )
