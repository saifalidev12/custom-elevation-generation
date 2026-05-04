from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, List

import numpy as np
import pandas as pd

from .config import VIOLATION_TOLERANCE_FT


_SUMMARY_COLUMNS = [
    "section_line_id",
    "section_line_name",
    "number_of_original_points",
    "number_of_sampled_points",
    "number_of_selected_critical_points",
    "maximum_upper_bound_violation_ft",
    "maximum_lower_bound_violation_ft",
    "minimum_slope",
    "rmse_to_optimal_curve_ft",
    "feasible",
    "notes",
]


@dataclass
class ValidationSummary:
    section_line_id: str
    section_line_name: str
    number_of_original_points: int
    number_of_sampled_points: int
    number_of_selected_critical_points: int
    maximum_upper_bound_violation_ft: float
    maximum_lower_bound_violation_ft: float
    minimum_slope: float
    rmse_to_optimal_curve_ft: float
    feasible: str
    notes: str

    def pretty_print(self) -> str:
        body = (
            "Validation Summary\n"
            "------------------\n"
            f"Section line: {self.section_line_id} / {self.section_line_name}\n"
            f"Original points: {self.number_of_original_points}\n"
            f"Sampled points: {self.number_of_sampled_points}\n"
            f"Selected critical points: {self.number_of_selected_critical_points}\n"
            f"Maximum upper-bound violation: {self.maximum_upper_bound_violation_ft:.4f} ft\n"
            f"Maximum lower-bound violation: {self.maximum_lower_bound_violation_ft:.4f} ft\n"
            f"Minimum slope: {self.minimum_slope:.6f} ft/ft\n"
            f"RMSE to optimal curve: {self.rmse_to_optimal_curve_ft:.4f} ft\n"
            f"Feasible: {self.feasible}\n"
        )
        if self.notes:
            body += f"Notes: {self.notes}\n"
        return body


def validate(
    *,
    section_line_id: str,
    section_line_name: str,
    number_of_original_points: int,
    distance: np.ndarray,
    optimal: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    goal: np.ndarray,
    number_of_selected_critical_points: int,
    extra_note: str = "",
) -> ValidationSummary:
    upper_violation = float(max(0.0, np.max(goal - upper)))
    lower_violation = float(max(0.0, np.max(lower - goal)))
    if distance.size >= 2:
        seg = np.diff(distance)
        slope = np.diff(goal) / seg
        min_slope = float(np.min(slope))
    else:
        min_slope = 0.0
    rmse = float(np.sqrt(np.mean((goal - optimal) ** 2)))
    feas_bool = (
        upper_violation <= VIOLATION_TOLERANCE_FT
        and lower_violation <= VIOLATION_TOLERANCE_FT
        and min_slope > 0.0
    )
    notes_parts: List[str] = []
    if extra_note:
        notes_parts.append(extra_note)
    if upper_violation > VIOLATION_TOLERANCE_FT:
        notes_parts.append("upper-bound violation exceeds tolerance")
    if lower_violation > VIOLATION_TOLERANCE_FT:
        notes_parts.append("lower-bound violation exceeds tolerance")
    if min_slope <= 0.0:
        notes_parts.append("non-positive slope detected")
    return ValidationSummary(
        section_line_id=section_line_id,
        section_line_name=section_line_name,
        number_of_original_points=number_of_original_points,
        number_of_sampled_points=int(distance.size),
        number_of_selected_critical_points=number_of_selected_critical_points,
        maximum_upper_bound_violation_ft=upper_violation,
        maximum_lower_bound_violation_ft=lower_violation,
        minimum_slope=min_slope,
        rmse_to_optimal_curve_ft=rmse,
        feasible="yes" if feas_bool else "no",
        notes="; ".join(notes_parts),
    )


def summary_to_dataframe(summaries: Iterable[ValidationSummary]) -> pd.DataFrame:
    rows = [asdict(s) for s in summaries]
    if not rows:
        return pd.DataFrame(columns=_SUMMARY_COLUMNS)
    return pd.DataFrame(rows)[_SUMMARY_COLUMNS]
