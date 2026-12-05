"""Pareto ranks and reference-point preferences for a finite candidate table."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite
from types import MappingProxyType
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

_RESULT_FIELDS = (
    "paretokit_feasible", "paretokit_rank", "paretokit_distance", "paretokit_recommended",
)


def _number(value: object, label: str) -> float:
    if isinstance(value, (bool, np.bool_, complex, np.complexfloating, np.ndarray)):
        raise ValueError(f"{label} must be a finite real number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite real number") from exc
    if not isfinite(number):
        raise ValueError(f"{label} must be a finite real number")
    return number


def _numeric_array(values: ArrayLike, label: str) -> NDArray[np.float64]:
    try:
        original = np.asarray(values, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a rectangular array of finite real numbers") from exc
    return np.array([_number(value, label) for value in original.flat]).reshape(original.shape)


def _signs(directions: Sequence[str]) -> NDArray[np.float64]:
    if isinstance(directions, str):
        raise ValueError("pass one 'min' or 'max' direction per objective")
    directions = tuple(directions)
    if not directions or any(direction not in ("min", "max") for direction in directions):
        raise ValueError("pass one 'min' or 'max' direction per objective")
    return np.array([1.0 if direction == "max" else -1.0 for direction in directions])


def _oriented_matrix(values: ArrayLike, directions: Sequence[str]) -> NDArray[np.float64]:
    signs = _signs(directions)
    matrix = _numeric_array(values, "objective values")
    if matrix.shape == (0,):
        matrix = matrix.reshape(0, signs.size)
    if matrix.ndim != 2 or matrix.shape[1] != signs.size:
        raise ValueError("objective values must have one column per direction")
    return matrix * signs


@dataclass(frozen=True)
class Objective:
    """A candidate column to minimize (`min`) or maximize (`max`)."""

    column: str
    direction: Literal["min", "max"]

    def __post_init__(self) -> None:
        if not isinstance(self.column, str) or not self.column.strip():
            raise ValueError("objective column must be a nonempty string")
        if self.direction not in ("min", "max"):
            raise ValueError("objective direction must be 'min' or 'max'")


@dataclass(frozen=True)
class Constraint:
    """An inclusive candidate-column limit (`le` for ≤ or `ge` for ≥)."""

    column: str
    operator: Literal["le", "ge"]
    limit: float

    def __post_init__(self) -> None:
        if not isinstance(self.column, str) or not self.column.strip():
            raise ValueError("constraint column must be a nonempty string")
        if self.operator not in ("le", "ge"):
            raise ValueError("constraint operator must be 'le' or 'ge'")
        object.__setattr__(self, "limit", _number(self.limit, "constraint limit"))


@dataclass(frozen=True, eq=False)
class Analysis:
    """Analysis in input order with one-based ranks and zero-based row indices."""

    objectives: tuple[Objective, ...]
    records: tuple[Mapping[str, object], ...]
    objective_values: NDArray[np.float64] = field(repr=False)
    feasible: tuple[bool, ...]
    ranks: tuple[int | None, ...]
    distances: tuple[float | None, ...]
    pareto_indices: tuple[int, ...]
    recommended_indices: tuple[int, ...]

    def to_records(self) -> list[dict[str, object]]:
        """Return input records annotated with feasibility, rank and preference."""
        recommended = set(self.recommended_indices)
        output = []
        for index, row in enumerate(self.records):
            conflicts = sorted(row.keys() & set(_RESULT_FIELDS))
            if conflicts:
                raise ValueError(f"row {index + 1} uses reserved output fields: {', '.join(conflicts)}")
            output.append({
                **row,
                "paretokit_feasible": self.feasible[index],
                "paretokit_rank": self.ranks[index],
                "paretokit_distance": self.distances[index],
                "paretokit_recommended": index in recommended,
            })
        return output


def dominates(left: ArrayLike, right: ArrayLike, directions: Sequence[str]) -> bool:
    """Return True if left is at least as good everywhere and better somewhere."""
    signs = _signs(directions)
    left_values = _numeric_array(left, "left objectives")
    right_values = _numeric_array(right, "right objectives")
    if left_values.shape != signs.shape or right_values.shape != signs.shape:
        raise ValueError("each candidate must have one value per direction")
    left_values *= signs
    right_values *= signs
    return bool(np.all(left_values >= right_values) and np.any(left_values > right_values))


def _ranks(oriented: NDArray[np.float64]) -> NDArray[np.intp]:
    count = len(oriented)
    edges = np.empty((count, count), dtype=bool)
    for index, row in enumerate(oriented):
        edges[index] = np.all(row >= oriented, axis=1) & np.any(row > oriented, axis=1)
    incoming = np.count_nonzero(edges, axis=0)
    ranks = np.empty(count, dtype=np.intp)
    rank = 1
    front = np.flatnonzero(incoming == 0)
    while front.size:
        ranks[front] = rank
        incoming[front] = -1
        for index in front:
            incoming -= edges[index]
        front = np.flatnonzero(incoming == 0)
        rank += 1
    return ranks


def non_dominated_sort(values: ArrayLike, directions: Sequence[str]) -> NDArray[np.intp]:
    """Return one-based ranks in input order for an objective matrix."""
    return _ranks(_oriented_matrix(values, directions))


def pareto_front(values: ArrayLike, directions: Sequence[str]) -> NDArray[np.intp]:
    """Return zero-based indices for the first front, including duplicate rows."""
    return np.flatnonzero(non_dominated_sort(values, directions) == 1)


def _normalize(oriented: NDArray[np.float64]) -> NDArray[np.float64]:
    if not len(oriented):
        return oriented.copy()
    low = oriented.min(axis=0)
    high = oriented.max(axis=0)
    with np.errstate(over="ignore"):
        wide = ~np.isfinite(high - low)
    if np.any(wide):
        # Halving these columns keeps the finite endpoints' span representable.
        oriented = oriented.copy()
        oriented[:, wide] *= 0.5
        low[wide] *= 0.5
        high[wide] *= 0.5
    span = high - low
    return np.divide(oriented - low, span, out=np.ones_like(oriented), where=span > 0)


def normalize_objectives(values: ArrayLike, directions: Sequence[str]) -> NDArray[np.float64]:
    """Min-max scale each objective to [0, 1], with 1 best and constants set to 1."""
    return _normalize(_oriented_matrix(values, directions))


def _weight_fractions(weights: ArrayLike | None, count: int) -> NDArray[np.float64]:
    if weights is None:
        return np.full(count, 1 / count)
    values = _numeric_array(weights, "weights")
    if values.shape != (count,) or np.any(values < 0) or not np.any(values > 0):
        raise ValueError("weights need one nonnegative value per objective and at least one positive value")
    scaled = values / values.max()
    return scaled / scaled.sum()


def _column(records: Sequence[Mapping[str, object]], name: str) -> NDArray[np.float64]:
    return np.array([
        _number(row.get(name), f"row {index} column {name!r}")
        for index, row in enumerate(records, start=1)
    ])


def analyze(
    records: Iterable[Mapping[str, object]],
    objectives: Iterable[Objective],
    constraints: Iterable[Constraint] = (),
    *,
    weights: ArrayLike | None = None,
) -> Analysis:
    """Rank feasible rows and recommend the closest feasible front members to the ideal."""
    objectives = tuple(objectives)
    if not objectives or any(not isinstance(item, Objective) for item in objectives):
        raise ValueError("provide at least one Objective")
    if len({objective.column for objective in objectives}) != len(objectives):
        raise ValueError("objective columns must be distinct")
    fractions = _weight_fractions(weights, len(objectives))

    rows = []
    for index, row in enumerate(records, start=1):
        if not isinstance(row, Mapping) or any(not isinstance(key, str) for key in row):
            raise ValueError(f"row {index} must map string column names to values")
        rows.append(MappingProxyType(dict(row)))

    values = np.column_stack([_column(rows, objective.column) for objective in objectives])
    values.setflags(write=False)
    feasible = np.ones(len(rows), dtype=bool)
    for constraint in constraints:
        if not isinstance(constraint, Constraint):
            raise ValueError("constraints must be Constraint objects")
        measured = _column(rows, constraint.column)
        if constraint.operator == "le":
            feasible &= measured <= constraint.limit
        else:
            feasible &= measured >= constraint.limit

    signs = _signs([objective.direction for objective in objectives])
    oriented = values * signs
    ranks = np.zeros(len(rows), dtype=np.intp)
    ranks[feasible] = _ranks(oriented[feasible])
    front = np.flatnonzero(ranks == 1)
    distances = [None] * len(rows)
    recommended = ()
    if front.size:
        preference = np.sqrt(np.sum(fractions * (1 - _normalize(oriented[front])) ** 2, axis=1))
        for index, distance in zip(front, preference):
            distances[index] = float(distance)
        tied = np.isclose(preference, preference.min(), rtol=0, atol=1e-12)
        recommended = tuple(front[tied].tolist())

    return Analysis(
        objectives=objectives, records=tuple(rows), objective_values=values,
        feasible=tuple(feasible.tolist()), ranks=tuple(rank or None for rank in ranks.tolist()),
        distances=tuple(distances), pareto_indices=tuple(front.tolist()),
        recommended_indices=recommended,
    )
