import pytest

import paretokit as pk


def test_random_search_is_seeded_and_evaluates_within_declared_bounds():
    def evaluate(point):
        assert -2 <= point["x"] <= 3
        assert point["fixed"] == 2
        return {"left": (point["x"] + 1) ** 2, "right": (point["x"] - 2) ** 2}

    bounds = {"x": (-2, 3), "fixed": (2, 2)}
    objectives = [pk.Objective("left", "min"), pk.Objective("right", "min")]
    first = pk.random_search(evaluate, bounds, objectives, n_trials=20, seed=42)
    second = pk.random_search(evaluate, bounds, objectives, n_trials=20, seed=42)
    other = pk.random_search(evaluate, bounds, objectives, n_trials=20, seed=43)
    assert len(first.records) == 20
    assert first.to_records() == second.to_records()
    assert first.records != other.records
    assert first.pareto_indices


@pytest.mark.parametrize("bounds, n_trials", [({}, 10), ({"x": (2, 1)}, 10),
                                             ({"x": (0, float("inf"))}, 10),
                                             ({"x": (0, 1)}, 0), ({"x": (0, 1)}, True)])
def test_search_rejects_invalid_bounds_and_trial_counts(bounds, n_trials):
    with pytest.raises(ValueError):
        pk.random_search(lambda point: {"y": 0}, bounds, [pk.Objective("y", "min")],
                         n_trials=n_trials, seed=0)


def test_evaluation_cannot_overwrite_sampled_parameters():
    with pytest.raises(ValueError, match="parameter"):
        pk.random_search(lambda point: {"x": 0}, {"x": (1, 2)},
                         [pk.Objective("x", "min")], n_trials=1, seed=0)
