"""Scatter plots of feasible fronts, other candidates, and recommendations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .analysis import Analysis

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def plot_pareto(result: Analysis) -> Figure:
    """Build a two- or three-objective Matplotlib figure using raw objective units."""
    from matplotlib.figure import Figure

    count = len(result.objectives)
    if count not in (2, 3):
        raise ValueError("plot_pareto requires two or three objectives")
    figure = Figure(figsize=(6.7, 4.9 if count == 3 else 4.3), layout="constrained", facecolor="white")
    figure.get_layout_engine().set(w_pad=0.10, h_pad=0.10)
    if count == 3:
        axis = figure.add_subplot(projection="3d", computed_zorder=False)
        axis.view_init(elev=25, azim=38)
    else:
        axis = figure.add_subplot()

    values = result.objective_values
    feasible = np.asarray(result.feasible, dtype=bool)
    front = np.asarray(result.ranks, dtype=object) == 1
    recommended = np.zeros(len(values), dtype=bool)
    recommended[list(result.recommended_indices)] = True

    styles = (
        (~feasible, "Infeasible", "x", "#8C6670", 21, 0.54),
        (feasible & ~front, "Feasible, dominated", "o", "#788CA3", 18, 0.40),
        (front, "Pareto front", "D", "#00777A", 40, 0.92),
        (recommended, "Recommended", "*", "#B55706", 155, 1.0),
    )
    for order, (mask, label, marker, color, size, alpha) in enumerate(styles, start=2):
        if np.any(mask):
            extra = {"depthshade": False} if count == 3 else {}
            if marker == "*":
                extra["edgecolors"] = "white"
            axis.scatter(*values[mask].T, label=label, marker=marker, color=color,
                         s=size, alpha=alpha, linewidths=0.8, zorder=order, **extra)

    labels = [f"{objective.column} ({objective.direction})" for objective in result.objectives]
    axis.set_xlabel(labels[0], labelpad=8)
    axis.set_ylabel(labels[1], labelpad=8)
    if count == 3:
        axis.set_zlabel(labels[2], labelpad=8)
    else:
        axis.set_axisbelow(True)
        axis.grid(True, color="#E7EBEF", linewidth=0.65)
    axis.set_title("Pareto analysis", loc="left", fontsize=13, pad=11)
    if len(values):
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=2, frameon=False)
    return figure
