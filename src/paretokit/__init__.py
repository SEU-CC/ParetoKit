"""Lightweight multi-objective analysis."""

from .analysis import (
    Analysis,
    Constraint,
    Objective,
    analyze,
    dominates,
    non_dominated_sort,
    normalize_objectives,
    pareto_front,
)
from .io import read_candidates, write_candidates
from .plot import plot_pareto
from .search import random_search

__all__ = [
    "Analysis", "Constraint", "Objective", "analyze", "dominates",
    "non_dominated_sort", "normalize_objectives", "pareto_front", "plot_pareto",
    "random_search", "read_candidates", "write_candidates",
]
