from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .critical_points import CriticalPoints
from .profile import Profile


_FIG_SIZE = (12.0, 6.0)
_DPI = 150


def _setup_axes(ax, profile: Profile) -> None:
    ax.set_xlabel("Distance (ft)")
    ax.set_ylabel("Elevation (ft)")
    ax.grid(True, linestyle=":", alpha=0.6)
    label = profile.section_id
    if profile.section_name:
        label = f"{profile.section_id} / {profile.section_name}"
    ax.set_title(f"Section line {label}")


def _plot_curves(ax, profile: Profile) -> None:
    ax.plot(profile.distance_ft, profile.surface_ft, label="Surface elevation",
            color="#5a4a36", linewidth=1.6)
    ax.plot(profile.distance_ft, profile.min_depth_ft, label="Min-depth elevation (-3.5 ft)",
            color="#1f77b4", linewidth=1.2, linestyle="--")
    ax.plot(profile.distance_ft, profile.optimal_ft, label="Optimal elevation (-4.6 ft)",
            color="#2ca02c", linewidth=1.4)
    ax.plot(profile.distance_ft, profile.max_depth_ft, label="Max-depth elevation (-8.5 ft)",
            color="#d62728", linewidth=1.2, linestyle="--")


def plot_curves(profile: Profile, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=_FIG_SIZE, dpi=_DPI)
    _plot_curves(ax, profile)
    _setup_axes(ax, profile)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _scatter_critical_points(ax, profile: Profile, critical: CriticalPoints) -> None:
    crit_only = np.flatnonzero(critical.is_critical & ~critical.is_anchor)
    anchor_only = np.flatnonzero(critical.is_anchor)
    if crit_only.size:
        ax.scatter(
            profile.distance_ft[crit_only],
            profile.optimal_ft[crit_only],
            s=60,
            color="#9467bd",
            edgecolor="black",
            linewidth=0.7,
            zorder=5,
            label="Selected critical points",
        )
    if anchor_only.size:
        ax.scatter(
            profile.distance_ft[anchor_only],
            profile.optimal_ft[anchor_only],
            s=120,
            marker="*",
            color="#e377c2",
            edgecolor="black",
            linewidth=0.7,
            zorder=6,
            label="Anchor points",
        )


def plot_critical_points(profile: Profile, critical: CriticalPoints, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=_FIG_SIZE, dpi=_DPI)
    _plot_curves(ax, profile)
    _scatter_critical_points(ax, profile, critical)
    _setup_axes(ax, profile)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_goal_line(
    profile: Profile,
    critical: CriticalPoints,
    goal_line_ft: np.ndarray,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=_FIG_SIZE, dpi=_DPI)
    _plot_curves(ax, profile)
    _scatter_critical_points(ax, profile, critical)
    ax.plot(
        profile.distance_ft,
        goal_line_ft,
        label="Final goal line",
        color="#ff7f0e",
        linewidth=2.2,
    )
    _setup_axes(ax, profile)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
