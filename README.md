# ParetoKit

[![CI](https://github.com/SEU-CC/ParetoKit/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/SEU-CC/ParetoKit/actions/workflows/ci.yml)
[![MIT License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)

**Lightweight Multi-Objective Optimization and Pareto Analysis Toolkit**

ParetoKit ranks candidate tables with competing objectives. Use it to apply hard limits, extract the Pareto front, inspect all non-dominated layers, and compare trade-offs under explicit preferences. It also includes a seeded uniform random-search baseline for bounded continuous problems.

[简体中文](README_zh.md)

## Install

From the repository root, use Python 3.11 or later in a virtual environment.

```sh
python -m pip install .
```

NumPy handles numerical analysis and Matplotlib handles figures. CSV and JSON use the Python standard library. Development tests use `python -m pip install '.[test]'` followed by `python -m pytest -q`.

## Quick start

### Python

```python
from paretokit import Constraint, Objective, analyze, plot_pareto

rows = [
    {"name": "A", "throughput": 100, "power_w": 20, "temperature_c": 64},
    {"name": "B", "throughput": 130, "power_w": 26, "temperature_c": 71},
    {"name": "C", "throughput": 160, "power_w": 31, "temperature_c": 82},
    {"name": "D", "throughput": 105, "power_w": 29, "temperature_c": 73},
]
result = analyze(
    rows,
    [Objective("throughput", "max"), Objective("power_w", "min")],
    [Constraint("temperature_c", "le", 75)],
    weights=[2, 1],
)
print(result.ranks)  # (1, 1, None, 2)
print([rows[i]["name"] for i in result.recommended_indices])  # ['B']
plot_pareto(result).savefig("quick_start.png", dpi=180)
```

For raw objective arrays, `dominates`, `non_dominated_sort`, `pareto_front` and `normalize_objectives` accept directions in column order. For a box-bounded search, call `random_search(evaluate, bounds, objectives, n_trials=100, seed=42)`. The evaluator accepts a dictionary of sampled parameters and returns a dictionary of results. The same seed, bounds and key order reproduce the sample sequence under the same NumPy RNG, and a deterministic evaluator reproduces candidate results.

### Command line

Generate demo inputs, then analyze the synthetic engineering table. The command uses inclusive upper limits on temperature and mass.

```sh
python examples/generate_demo.py --output-dir demo_output
paretokit analyze demo_output/constrained_engineering.csv --objective throughput max --objective power_w min --constraint temperature_c le 53 --constraint mass_kg le 2.1 --weights 2 1 --output demo_output/analysis.json --plot demo_output/front.png
```

Use `paretokit analyze --help` for arguments. Candidate files accept UTF-8 CSV with a header or a JSON array of record objects. CSV cells are read as text and referenced columns are converted to finite real numbers during analysis. Results retain input order and metadata and add `paretokit_feasible`, `paretokit_rank`, `paretokit_distance` and `paretokit_recommended`. CSV exports use blank cells for missing results. JSON exports use `null`.

## Ranks and recommendations

- **Feasibility and ranks.** Every `le` (≤) and `ge` (≥) constraint must hold. A candidate dominates another if it is at least as good on every objective and strictly better on at least one. Rank 1 is the feasible Pareto front, and successive ranks peel off earlier layers. Duplicate objective rows keep their input positions. An empty feasible set yields no ranks, front, distances or recommendations.
- **Normalization.** Preference distances use min-max scaling fitted to the feasible first front. Each objective points toward 1 in its preferred direction and a constant objective maps to 1, so it adds zero distance. The standalone `normalize_objectives` function fits the rows it receives.
- **Preference weights.** Distance from the normalized ideal (all ones) is `sqrt(sum(w_j * (1 - u_j)^2))`, where `u_j` is normalized performance and the nonnegative `w_j` sum to one. Input weights are normalized in objective order, default to equal weights, and require at least one positive entry. Zero weight removes that objective from the preference score while retaining it for Pareto ranking. Every front member within `1e-12` of the minimum distance is returned in input order. The reference range and weights express the chosen preference, so changing the feasible front or the weights can change the recommendation.

## Reproducible demos

The demo generator writes three input tables alongside the figures using seeds 17, 29 and 41. Objective axes show the raw values and preferred directions.

**ZDT1.** A two-variable instance of the published benchmark compares an 800-sample random search with the analytical curve $f_2 = 1 - \sqrt{f_1}$. The sampled front is formed from the evaluated candidates. [Zitzler, Deb and Thiele, 2000](https://doi.org/10.1162/106365600568202)

![ZDT1 sampled front, analytical front and recommended candidate](assets/zdt1_front.png)

**Three objectives.** A synthetic spherical trade-off illustrates a sampled front on three unitless scores, each maximized.

![Three-dimensional synthetic Pareto front](assets/three_objective_front.png)

**Constrained engineering.** Synthetic throughput and power candidates are screened using temperature and mass limits and scored with a 2:1 preference for throughput over power.

![Synthetic engineering candidates by feasibility, Pareto rank and recommendation](assets/constrained_engineering.png)

## Limits and license

The exact rank calculation uses pairwise comparisons, with quadratic time in candidate count for a fixed objective count and quadratic storage for feasible candidates. The implementation suits small and medium tables. Figures support two or three objectives, while ranking supports any positive objective count. The random-search baseline samples continuous box bounds and returns the front observed within its evaluation budget.

ParetoKit is released under the [MIT License](LICENSE).
