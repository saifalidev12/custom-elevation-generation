from __future__ import annotations

from dataclasses import dataclass


M_TO_FT: float = 3.28084

MIN_DEPTH_FT: float = 3.5
OPTIMAL_DEPTH_FT: float = 4.6
MAX_DEPTH_FT: float = 8.5

SAMPLE_SPACING_FT: float = 0.5

CURVATURE_FACTOR: float = 2.0
SUPPRESSION_RADIUS_FT: float = 10.0
CRITICAL_POINT_MIN_SPACING_FT: float = 50.0

SLOPE_TOLERANCE: float = 1e-6

W_OPTIMAL: float = 1.0
W_CRITICAL: float = 50.0
W_SMOOTH: float = 0.1

VIOLATION_TOLERANCE_FT: float = 1e-6


@dataclass(frozen=True)
class PipelineConfig:
    sample_spacing_ft: float = SAMPLE_SPACING_FT
    min_depth_ft: float = MIN_DEPTH_FT
    optimal_depth_ft: float = OPTIMAL_DEPTH_FT
    max_depth_ft: float = MAX_DEPTH_FT
    curvature_factor: float = CURVATURE_FACTOR
    suppression_radius_ft: float = SUPPRESSION_RADIUS_FT
    critical_point_min_spacing_ft: float = CRITICAL_POINT_MIN_SPACING_FT
    slope_tolerance: float = SLOPE_TOLERANCE
    w_optimal: float = W_OPTIMAL
    w_critical: float = W_CRITICAL
    w_smooth: float = W_SMOOTH
    use_cvxpy: bool = True
