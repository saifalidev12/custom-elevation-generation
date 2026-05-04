from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List

from src.config import (
    CRITICAL_POINT_MIN_SPACING_FT,
    CURVATURE_FACTOR,
    SAMPLE_SPACING_FT,
    SUPPRESSION_RADIUS_FT,
    PipelineConfig,
)
from src.critical_points import select_critical_points
from src.goal_line import generate_goal_line
from src.parser import SectionLine, load_section_lines, resolve_section_ids
from src.plotting import plot_critical_points, plot_curves, plot_goal_line
from src.profile import compute_profile
from src.validation import (
    ValidationSummary,
    summary_to_dataframe,
    validate,
)


log = logging.getLogger("elevation")


def _parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Generate elevation profiles, critical points, and goal lines "
            "from agricultural field-design XML."
        ),
    )
    p.add_argument("--xml", required=True, help="Path to the FieldLevel XML file.")
    p.add_argument(
        "--output", default="outputs/", help="Directory for plots and CSVs."
    )
    sel = p.add_mutually_exclusive_group(required=True)
    sel.add_argument("--section-line-id", help="Single section_line id to process.")
    sel.add_argument(
        "--section-line-ids",
        help="Comma-separated list of section_line ids to process.",
    )
    sel.add_argument(
        "--section-line-name",
        help="Process the section_line with the given human-readable name (e.g. L7).",
    )
    sel.add_argument("--all", action="store_true", help="Process every section_line in the XML.")

    p.add_argument(
        "--spacing", type=float, default=SAMPLE_SPACING_FT,
        help=f"Resampling spacing in ft (default {SAMPLE_SPACING_FT}).",
    )
    p.add_argument(
        "--curvature-factor", type=float, default=CURVATURE_FACTOR,
        help=f"Threshold multiplier on median |curvature| (default {CURVATURE_FACTOR}).",
    )
    p.add_argument(
        "--suppression-radius", type=float, default=SUPPRESSION_RADIUS_FT,
        help=f"Local non-max suppression radius in ft (default {SUPPRESSION_RADIUS_FT}).",
    )
    p.add_argument(
        "--min-spacing", type=float, default=CRITICAL_POINT_MIN_SPACING_FT,
        help=(
            "Minimum spacing between selected critical points in ft "
            f"(default {CRITICAL_POINT_MIN_SPACING_FT})."
        ),
    )
    p.add_argument(
        "--no-cvxpy", action="store_true",
        help="Skip the cvxpy QP and use the bounded-isotonic fallback only.",
    )
    p.add_argument("-v", "--verbose", action="store_true", help="Verbose logging.")
    return p.parse_args(argv)


def _resolve_targets(args: argparse.Namespace, all_lines: dict) -> List[str]:
    ids: List[str] | None = None
    if args.section_line_ids:
        ids = [s.strip() for s in args.section_line_ids.split(",") if s.strip()]
    return resolve_section_ids(
        all_lines,
        section_line_id=args.section_line_id,
        section_line_ids=ids,
        section_line_name=args.section_line_name,
        process_all=args.all,
    )


def _process_line(
    section_id: str,
    line: SectionLine,
    cfg: PipelineConfig,
    output_dir: Path,
) -> ValidationSummary:
    profile = compute_profile(
        line,
        spacing_ft=cfg.sample_spacing_ft,
        min_depth_ft=cfg.min_depth_ft,
        optimal_depth_ft=cfg.optimal_depth_ft,
        max_depth_ft=cfg.max_depth_ft,
    )
    critical = select_critical_points(
        profile.distance_ft,
        profile.optimal_ft,
        curvature_factor=cfg.curvature_factor,
        suppression_radius_ft=cfg.suppression_radius_ft,
        min_spacing_ft=cfg.critical_point_min_spacing_ft,
    )
    # Corridor: max_depth_ft is the LOWEST allowed elevation (surface - 8.5)
    # and min_depth_ft is the HIGHEST allowed elevation (surface - 3.5).
    goal = generate_goal_line(
        profile.distance_ft,
        profile.optimal_ft,
        lower=profile.max_depth_ft,
        upper=profile.min_depth_ft,
        critical_indices=critical.indices,
        slope_tolerance=cfg.slope_tolerance,
        w_optimal=cfg.w_optimal,
        w_critical=cfg.w_critical,
        w_smooth=cfg.w_smooth,
        use_cvxpy=cfg.use_cvxpy,
    )

    plot_curves(profile, output_dir / f"{section_id}_curves.png")
    plot_critical_points(profile, critical, output_dir / f"{section_id}_critical_points.png")
    plot_goal_line(profile, critical, goal.elevation_ft, output_dir / f"{section_id}_goal_line.png")

    df = profile.to_dataframe()
    df["goal_line_elevation_ft"] = goal.elevation_ft
    df["is_critical_point"] = critical.is_critical
    df["is_anchor_point"] = critical.is_anchor
    df.to_csv(output_dir / f"{section_id}_profile.csv", index=False)

    summary = validate(
        section_line_id=profile.section_id,
        section_line_name=profile.section_name,
        number_of_original_points=profile.n_original_points,
        distance=profile.distance_ft,
        optimal=profile.optimal_ft,
        lower=profile.max_depth_ft,
        upper=profile.min_depth_ft,
        goal=goal.elevation_ft,
        number_of_selected_critical_points=critical.n_selected,
        extra_note=goal.notes,
    )
    print(summary.pretty_print())
    return summary


def main(argv: List[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = PipelineConfig(
        sample_spacing_ft=args.spacing,
        curvature_factor=args.curvature_factor,
        suppression_radius_ft=args.suppression_radius,
        critical_point_min_spacing_ft=args.min_spacing,
        use_cvxpy=not args.no_cvxpy,
    )

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_lines = load_section_lines(args.xml)
    targets = _resolve_targets(args, all_lines)
    log.info("Processing %d section line(s)", len(targets))

    summaries: List[ValidationSummary] = []
    failed = 0
    for i, sid in enumerate(targets, 1):
        line = all_lines[sid]
        log.info(
            "[%d/%d] %s (%s) - %d original points",
            i, len(targets), sid, line.name or "?", line.num_points,
        )
        try:
            summaries.append(_process_line(sid, line, cfg, output_dir))
        except Exception as exc:
            failed += 1
            log.exception("Failed to process %s: %s", sid, exc)
            summaries.append(
                ValidationSummary(
                    section_line_id=sid,
                    section_line_name=line.name,
                    number_of_original_points=line.num_points,
                    number_of_sampled_points=0,
                    number_of_selected_critical_points=0,
                    maximum_upper_bound_violation_ft=float("nan"),
                    maximum_lower_bound_violation_ft=float("nan"),
                    minimum_slope=float("nan"),
                    rmse_to_optimal_curve_ft=float("nan"),
                    feasible="no",
                    notes=f"pipeline error: {exc}",
                )
            )

    summary_df = summary_to_dataframe(summaries)
    summary_df.to_csv(output_dir / "summary.csv", index=False)
    log.info("Wrote %s", output_dir / "summary.csv")

    feasible_count = int((summary_df["feasible"] == "yes").sum()) if not summary_df.empty else 0
    log.info("Feasible: %d / %d, errors: %d", feasible_count, len(summaries), failed)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
