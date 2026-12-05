"""Generate candidate tables and figures from a benchmark and two synthetic cases."""

import argparse
from math import cos, pi, sin, sqrt
from pathlib import Path

import numpy as np

from paretokit import Constraint, Objective, plot_pareto, random_search, write_candidates


def run_zdt1(directory):
    # Two-variable instance of the published ZDT1 definition. The analytical
    # front is attained when x2 = 0, so g = 1 and f2 = 1 - sqrt(f1).
    def evaluate(point):
        f1 = point["x1"]
        g = 1 + 9 * point["x2"]
        return {"f1": f1, "f2": g * (1 - sqrt(f1 / g)), "data_origin": "public benchmark ZDT1"}

    objectives = [Objective("f1", "min"), Objective("f2", "min")]
    result = random_search(evaluate, {"x1": (0, 1), "x2": (0, 1)}, objectives,
                           n_trials=800, seed=17)
    write_candidates(directory / "zdt1.csv", result.records)

    figure = plot_pareto(result)
    axis = figure.axes[0]
    axis.set_title("ZDT1 benchmark\nUniform random search · 800 samples · seed 17",
                   loc="left", fontsize=13, pad=12, linespacing=1.45)
    axis.set_xlabel(r"$f_1$ (min)")
    axis.set_ylabel(r"$f_2$ (min)")
    reference = np.linspace(0, 1, 300)
    axis.plot(reference, 1 - np.sqrt(reference), "--", color="#323E49", linewidth=1.15,
              label="Analytical front")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=2, frameon=False)
    figure.savefig(directory / "zdt1_front.png", dpi=180)
    return result


def run_three_objectives(directory):
    def evaluate(point):
        theta, phi, radius = point["theta"], point["phi"], point["radius"]
        return {"score_a": radius * cos(theta) * cos(phi),
                "score_b": radius * sin(theta) * cos(phi),
                "score_c": radius * sin(phi), "data_origin": "synthetic"}

    objectives = [Objective(name, "max") for name in ("score_a", "score_b", "score_c")]
    bounds = {"theta": (0, pi / 2), "phi": (0, pi / 2), "radius": (0.26, 1)}
    result = random_search(evaluate, bounds, objectives, n_trials=480, seed=29)
    write_candidates(directory / "three_objective.csv", result.records)

    figure = plot_pareto(result)
    axis = figure.axes[0]
    axis.set_title("Three-objective trade-off\nSynthetic example · 480 samples · seed 29",
                   loc="left", fontsize=13, pad=12, linespacing=1.45)
    axis.set_xlabel("Score A (max)")
    axis.set_ylabel("Score B (max)")
    axis.set_zlabel("Score C (max)")
    axis.set(xlim=(0, 1), ylim=(0, 1), zlim=(0, 1))
    axis.set_box_aspect((1, 1, 0.8))
    figure.savefig(directory / "three_objective_front.png", dpi=180)
    return result


def run_constrained_engineering(directory):
    def evaluate(point):
        drive, chassis, cooling = point["drive"], point["chassis"], point["cooling"]
        return {
            "throughput": 44 + 30 * drive + 14 * chassis - 13 * chassis**2 + 3 * cooling,
            "power_w": 8 + 22 * drive**2 + 5 * cooling + 7 * chassis,
            "temperature_c": 32 + 35 * drive + 16 * drive**2 - 21 * cooling - 18 * chassis,
            "mass_kg": 0.8 + 1.6 * chassis + 0.12 * cooling,
            "data_origin": "synthetic",
        }

    objectives = [Objective("throughput", "max"), Objective("power_w", "min")]
    constraints = [Constraint("temperature_c", "le", 53), Constraint("mass_kg", "le", 2.1)]
    bounds = {"drive": (0, 1), "chassis": (0, 1), "cooling": (0, 1)}
    result = random_search(evaluate, bounds, objectives, n_trials=200, seed=41,
                           constraints=constraints, weights=[2, 1])
    write_candidates(directory / "constrained_engineering.csv", result.records)

    figure = plot_pareto(result)
    axis = figure.axes[0]
    axis.set_title("Constrained engineering selection\nSynthetic example · 53 °C and 2.1 kg upper limits",
                   loc="left", fontsize=13, pad=12, linespacing=1.45)
    axis.set_xlabel("Throughput (units/s, max)")
    axis.set_ylabel("Power (W, min)")
    figure.savefig(directory / "constrained_engineering.png", dpi=180)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("demo_output"))
    directory = parser.parse_args().output_dir
    directory.mkdir(parents=True, exist_ok=True)
    cases = (("ZDT1", run_zdt1), ("three objectives", run_three_objectives),
             ("constrained engineering", run_constrained_engineering))
    for name, run in cases:
        result = run(directory)
        print(f"{name}: {len(result.records)} candidates, {sum(result.feasible)} feasible, "
              f"{len(result.pareto_indices)} Pareto, {len(result.recommended_indices)} recommended")


if __name__ == "__main__":
    main()
