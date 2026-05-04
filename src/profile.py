from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import (
    M_TO_FT,
    MAX_DEPTH_FT,
    MIN_DEPTH_FT,
    OPTIMAL_DEPTH_FT,
    SAMPLE_SPACING_FT,
)
from .parser import SectionLine


@dataclass
class Profile:
    section_id: str
    section_name: str
    distance_ft: np.ndarray
    surface_ft: np.ndarray
    min_depth_ft: np.ndarray
    optimal_ft: np.ndarray
    max_depth_ft: np.ndarray
    n_original_points: int

    @property
    def n_sampled_points(self) -> int:
        return int(self.distance_ft.shape[0])

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "distance_ft": self.distance_ft,
                "surface_elevation_ft": self.surface_ft,
                "minimum_depth_elevation_ft": self.min_depth_ft,
                "optimal_elevation_ft": self.optimal_ft,
                "maximum_depth_elevation_ft": self.max_depth_ft,
            }
        )


def _cumulative_distance_ft(xy_ft: np.ndarray) -> np.ndarray:
    diffs = np.diff(xy_ft, axis=0)
    seg = np.linalg.norm(diffs, axis=1)
    return np.concatenate(([0.0], np.cumsum(seg)))


def compute_profile(
    line: SectionLine,
    spacing_ft: float = SAMPLE_SPACING_FT,
    *,
    min_depth_ft: float = MIN_DEPTH_FT,
    optimal_depth_ft: float = OPTIMAL_DEPTH_FT,
    max_depth_ft: float = MAX_DEPTH_FT,
) -> Profile:
    if spacing_ft <= 0:
        raise ValueError("spacing_ft must be positive")

    pts_ft = line.points_m * M_TO_FT
    xy = pts_ft[:, :2]
    z = pts_ft[:, 2]

    cum = _cumulative_distance_ft(xy)
    keep = np.concatenate(([True], np.diff(cum) > 0))
    cum = cum[keep]
    z = z[keep]

    if cum.size < 2:
        raise ValueError(
            f"Section line {line.id} collapses to a single point after deduplication."
        )

    total_ft = float(cum[-1])
    grid = np.arange(0.0, total_ft, spacing_ft, dtype=np.float64)
    if grid.size == 0 or grid[-1] < total_ft - 1e-9:
        grid = np.concatenate((grid, [total_ft]))

    surface = np.interp(grid, cum, z)
    return Profile(
        section_id=line.id,
        section_name=line.name,
        distance_ft=grid,
        surface_ft=surface,
        min_depth_ft=surface - min_depth_ft,
        optimal_ft=surface - optimal_depth_ft,
        max_depth_ft=surface - max_depth_ft,
        n_original_points=line.num_points,
    )
