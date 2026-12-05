"""A seeded uniform random-search baseline over continuous box bounds."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from math import isfinite
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike

from .analysis import Analysis, Constraint, Objective, _number, analyze


def random_search(
    evaluate: Callable[[dict[str, float]], Mapping[str, object]],
    bounds: Mapping[str, Sequence[float]],
    objectives: Iterable[Objective],
    *,
    n_trials: int,
    seed: int | None = None,
    constraints: Iterable[Constraint] = (),
    weights: ArrayLike | None = None,
) -> Analysis:
    """Sample, evaluate and analyze candidates. The evaluator returns result columns."""
    if isinstance(n_trials, bool) or not isinstance(n_trials, Integral) or n_trials <= 0:
        raise ValueError("n_trials must be a positive integer")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0):
        raise ValueError("seed must be a nonnegative integer or None")
    if not isinstance(bounds, Mapping) or not bounds:
        raise ValueError("provide bounds for at least one parameter")
    limits = []
    for name, interval in bounds.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("parameter names must be nonempty strings")
        try:
            lower, upper = interval
        except (TypeError, ValueError) as exc:
            raise ValueError(f"bounds for {name!r} must contain two numbers") from exc
        if isinstance(interval, str):
            raise ValueError(f"bounds for {name!r} must contain two numbers")
        lower = _number(lower, f"lower bound for {name!r}")
        upper = _number(upper, f"upper bound for {name!r}")
        if upper < lower or not isfinite(upper - lower):
            raise ValueError(f"bounds for {name!r} must be ordered with a finite span")
        limits.append((lower, upper))

    lower, upper = np.asarray(limits).T
    samples = np.random.default_rng(seed).uniform(lower, upper, size=(n_trials, len(bounds)))
    records = []
    for sample in samples.tolist():
        parameters = dict(zip(bounds, sample))
        measurements = evaluate(parameters.copy())
        if not isinstance(measurements, Mapping):
            raise ValueError("evaluate must return a mapping of result columns")
        if parameters.keys() & measurements.keys():
            raise ValueError("result columns cannot overwrite sampled parameters")
        records.append({**parameters, **measurements})
    return analyze(records, objectives, constraints, weights=weights)
