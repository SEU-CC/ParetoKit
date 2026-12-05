import numpy as np
import pytest

import paretokit as pk


def test_dominance_uses_mixed_directions_and_requires_strict_improvement():
    directions = ("max", "min")
    assert pk.dominates([5, 2], [4, 2], directions)
    assert not pk.dominates([4, 2], [5, 2], directions)
    assert not pk.dominates([5, 2], [5, 2], directions)
    assert not pk.dominates([5, 3], [4, 2], directions)


def test_layers_keep_duplicates_and_original_row_order():
    values = [[3, 4], [6, 3], [5, 2], [6, 3], [4, 3], [5, 3]]
    assert pk.non_dominated_sort(values, ["max", "min"]).tolist() == [4, 1, 1, 1, 3, 2]
    assert pk.pareto_front(values, ["max", "min"]).tolist() == [1, 2, 3]


def test_equal_rows_remain_distinct_on_the_first_front():
    result = pk.analyze([{"x": 4}, {"x": 4}], [pk.Objective("x", "min")])
    assert result.ranks == (1, 1)
    assert result.pareto_indices == (0, 1)
    assert result.recommended_indices == (0, 1)
    assert result.distances == (0.0, 0.0)


def test_constraints_exclude_superior_infeasible_rows_and_include_boundaries():
    records = [
        {"performance": 10, "cost": 4, "margin": 9},
        {"performance": 6, "cost": 3, "margin": 3},
        {"performance": 4, "cost": 2, "margin": 5},
        {"performance": 30, "cost": 2, "margin": 2},
        {"performance": 3, "cost": 2, "margin": 4},
    ]
    result = pk.analyze(
        records, [pk.Objective("performance", "max")],
        [pk.Constraint("cost", "le", 3), pk.Constraint("margin", "ge", 3)],
    )
    assert result.feasible == (False, True, True, False, True)
    assert result.ranks == (None, 1, 2, None, 3)
    assert result.pareto_indices == (1,)
    assert result.recommended_indices == (1,)
    assert result.distances == (None, 0.0, None, None, None)
    assert result.to_records()[1] == {
        **records[1], "paretokit_feasible": True, "paretokit_rank": 1,
        "paretokit_distance": 0.0, "paretokit_recommended": True,
    }


def test_empty_feasible_set_preserves_rows_without_assigning_ranks():
    result = pk.analyze(
        [{"x": 4}], [pk.Objective("x", "min")], [pk.Constraint("x", "le", 3)],
    )
    assert result.feasible == (False,)
    assert result.ranks == (None,)
    assert result.distances == (None,)
    assert result.pareto_indices == result.recommended_indices == ()


def test_empty_table_has_no_front_or_recommendation():
    result = pk.analyze([], [pk.Objective("x", "min")])
    assert result.to_records() == []
    assert result.pareto_indices == result.recommended_indices == ()
    assert pk.pareto_front([], ["min"]).size == 0


def test_min_max_normalization_places_the_good_end_at_one_and_constants_at_one():
    values = [[30, 5, 4], [20, 5, 8], [10, 5, 12]]
    np.testing.assert_allclose(
        pk.normalize_objectives(values, ["min", "max", "max"]),
        [[0, 1, 0], [0.5, 1, 0.5], [1, 1, 1]],
    )


def test_normalization_handles_wide_finite_ranges():
    values = [[-1e308], [0.0], [1e308]]
    np.testing.assert_allclose(pk.normalize_objectives(values, ["max"]), [[0], [0.5], [1]])


def test_recommendation_depends_on_weights_without_changing_the_front():
    objectives = [pk.Objective("performance", "max"), pk.Objective("cost", "min")]
    records = [
        {"performance": 4, "cost": 2}, {"performance": 7, "cost": 5},
        {"performance": 10, "cost": 8}, {"performance": 1, "cost": 70},
    ]
    balanced = pk.analyze(records, objectives)
    cost_first = pk.analyze(records, objectives, weights=[1, 8])
    assert balanced.pareto_indices == cost_first.pareto_indices == (0, 1, 2)
    assert balanced.recommended_indices == (1,)
    assert cost_first.recommended_indices == (0,)
    assert balanced.distances[:3] == pytest.approx([2**-0.5, 0.5, 2**-0.5])
    assert balanced.distances[3] is None


def test_symmetric_endpoints_are_both_recommended_when_tied():
    result = pk.analyze(
        [{"x": 1, "y": 2}, {"x": 2, "y": 1}],
        [pk.Objective("x", "min"), pk.Objective("y", "min")],
    )
    assert result.recommended_indices == (0, 1)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, "invalid", None, True])
def test_invalid_objectives_are_rejected_even_for_infeasible_candidates(value):
    with pytest.raises(ValueError, match="row 1.*score"):
        pk.analyze(
            [{"score": value, "cost": 10}], [pk.Objective("score", "max")],
            [pk.Constraint("cost", "le", 5)],
        )


def test_invalid_constraint_value_is_rejected_even_if_another_constraint_fails():
    with pytest.raises(ValueError, match="row 1.*stress"):
        pk.analyze(
            [{"score": 1, "cost": 10, "stress": np.inf}], [pk.Objective("score", "max")],
            [pk.Constraint("cost", "le", 5), pk.Constraint("stress", "le", 1)],
        )


@pytest.mark.parametrize("weights", [[1], [0, 0], [1, -1], [1, np.nan], [1, np.inf]])
def test_invalid_weights_are_explicit_errors(weights):
    with pytest.raises(ValueError, match="weights"):
        pk.analyze(
            [{"x": 1, "y": 2}], [pk.Objective("x", "min"), pk.Objective("y", "max")],
            weights=weights,
        )


def test_zero_weight_ignores_one_objective_in_preference_but_not_dominance():
    result = pk.analyze(
        [{"x": 1, "y": 2}, {"x": 2, "y": 1}],
        [pk.Objective("x", "min"), pk.Objective("y", "min")], weights=[0, 1],
    )
    assert result.pareto_indices == (0, 1)
    assert result.recommended_indices == (1,)
    assert result.distances == (1.0, 0.0)


@pytest.mark.parametrize("values, directions", [
    ([[1, 2]], ["min"]), ([[1]], ["smallest"]), ([[np.inf]], ["min"]),
    ([[1], [1, 2]], ["min"]), ([[2 + 3j]], ["min"]),
])
def test_invalid_matrices_or_objective_directions_raise_value_error(values, directions):
    with pytest.raises(ValueError):
        pk.non_dominated_sort(values, directions)


def test_duplicate_objective_columns_raise_instead_of_double_counting():
    with pytest.raises(ValueError, match="distinct"):
        pk.analyze([{"x": 1}], [pk.Objective("x", "min"), pk.Objective("x", "max")])


def test_unknown_objective_column_reports_candidate_row():
    with pytest.raises(ValueError, match="row 2.*score"):
        pk.analyze([{"score": 1}, {"unrelated": 2}], [pk.Objective("score", "max")])


def test_reserved_export_columns_raise_instead_of_overwriting_metadata():
    result = pk.analyze([{"x": 1, "paretokit_rank": "label"}], [pk.Objective("x", "min")])
    with pytest.raises(ValueError, match="paretokit_rank"):
        result.to_records()
