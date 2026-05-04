from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .config import (
    CRITICAL_POINT_MIN_SPACING_FT,
    CURVATURE_FACTOR,
    SUPPRESSION_RADIUS_FT,
)


@dataclass
class CriticalPoints:
    indices: np.ndarray
    is_critical: np.ndarray
    is_anchor: np.ndarray

    @property
    def n_selected(self) -> int:
        return int(self.indices.size)


def _curvature(distance: np.ndarray, optimal: np.ndarray) -> np.ndarray:
    dx_l = distance[1:] - distance[:-1]
    slope = (optimal[1:] - optimal[:-1]) / dx_l
    span = distance[2:] - distance[:-2]
    return 2.0 * (slope[1:] - slope[:-1]) / span


def _local_extreme_suppression(
    candidate_idx: np.ndarray,
    distance: np.ndarray,
    optimal: np.ndarray,
    radius_ft: float,
    *,
    keep_max: bool,
) -> np.ndarray:
    if candidate_idx.size == 0:
        return candidate_idx
    elev = optimal[candidate_idx]
    order = np.argsort(-elev) if keep_max else np.argsort(elev)
    ordered = candidate_idx[order]
    accepted: List[int] = []
    accepted_dist: List[float] = []
    for idx in ordered:
        d = float(distance[idx])
        if all(abs(d - ad) > radius_ft for ad in accepted_dist):
            accepted.append(int(idx))
            accepted_dist.append(d)
    return np.array(sorted(accepted), dtype=np.int64)


def _suffix_min_filter(candidate_idx: np.ndarray, optimal: np.ndarray) -> np.ndarray:
    if candidate_idx.size == 0:
        return candidate_idx
    suffix_min = np.minimum.accumulate(optimal[::-1])[::-1]
    n = optimal.size
    keep = np.ones(candidate_idx.size, dtype=bool)
    for k, idx in enumerate(candidate_idx):
        if idx + 1 < n and suffix_min[idx + 1] < optimal[idx]:
            keep[k] = False
    return candidate_idx[keep]


def _distance_thinning(
    candidate_idx: np.ndarray, distance: np.ndarray, min_spacing_ft: float
) -> np.ndarray:
    if candidate_idx.size == 0:
        return candidate_idx
    kept: List[int] = [int(candidate_idx[0])]
    for idx in candidate_idx[1:]:
        if distance[idx] - distance[kept[-1]] >= min_spacing_ft:
            kept.append(int(idx))
    return np.asarray(kept, dtype=np.int64)


def select_critical_points(
    distance: np.ndarray,
    optimal: np.ndarray,
    *,
    curvature_factor: float = CURVATURE_FACTOR,
    suppression_radius_ft: float = SUPPRESSION_RADIUS_FT,
    min_spacing_ft: float = CRITICAL_POINT_MIN_SPACING_FT,
) -> CriticalPoints:
    distance = np.asarray(distance, dtype=np.float64)
    optimal = np.asarray(optimal, dtype=np.float64)
    n = distance.size
    if n != optimal.size:
        raise ValueError("distance and optimal must have the same length")

    is_critical = np.zeros(n, dtype=bool)
    is_anchor = np.zeros(n, dtype=bool)

    if n < 3:
        is_anchor[0] = True
        is_anchor[-1] = True
        return CriticalPoints(
            indices=np.array(sorted({0, n - 1}), dtype=np.int64),
            is_critical=is_critical,
            is_anchor=is_anchor,
        )

    curvature = _curvature(distance, optimal)
    abs_curv = np.abs(curvature)
    median_abs = float(np.median(abs_curv))

    if median_abs == 0.0:
        candidate_idx = np.array([], dtype=np.int64)
    else:
        threshold = curvature_factor * median_abs
        cand_local = np.flatnonzero(abs_curv > threshold)
        cand_global = cand_local + 1
        curv_sign = curvature[cand_local]

        cap_idx = cand_global[curv_sign < 0]
        cup_idx = cand_global[curv_sign > 0]

        cap_kept = _local_extreme_suppression(
            cap_idx, distance, optimal, suppression_radius_ft, keep_max=True
        )
        cup_kept = _local_extreme_suppression(
            cup_idx, distance, optimal, suppression_radius_ft, keep_max=False
        )
        merged = sorted(set(cap_kept.tolist()) | set(cup_kept.tolist()))
        candidate_idx = np.asarray(merged, dtype=np.int64)

    candidate_idx = _suffix_min_filter(candidate_idx, optimal)
    candidate_idx = _distance_thinning(candidate_idx, distance, min_spacing_ft)

    if candidate_idx.size:
        is_critical[candidate_idx] = True
    is_anchor[0] = True
    is_anchor[-1] = True

    final_set = sorted(set(candidate_idx.tolist()) | {0, n - 1})
    return CriticalPoints(
        indices=np.asarray(final_set, dtype=np.int64),
        is_critical=is_critical,
        is_anchor=is_anchor,
    )
