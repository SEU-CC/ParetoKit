"""Command-line interface for ranking and plotting candidate files."""

import argparse
import csv
from pathlib import Path
from typing import Sequence

from .analysis import Constraint, Objective, analyze
from .io import read_candidates, write_candidates
from .plot import plot_pareto


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="paretokit", description="Analyze multi-objective candidate tables.")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("analyze", help="rank and export a CSV or JSON candidate table")
    command.add_argument("input", type=Path, help="candidate .csv or .json file")
    command.add_argument("--objective", action="append", required=True, nargs=2,
                         metavar=("COLUMN", "DIRECTION"), help="repeat for each objective (min or max)")
    command.add_argument("--constraint", action="append", default=[], nargs=3,
                         metavar=("COLUMN", "OP", "LIMIT"), help="repeat for inclusive le or ge limits")
    command.add_argument("--weights", nargs="+", type=float, metavar="W",
                         help="preference weights in objective order (default: equal)")
    command.add_argument("--output", type=Path, required=True, help="annotated .csv or .json file")
    command.add_argument("--plot", type=Path, help="optional 2D or 3D figure, for example front.png")
    args = parser.parse_args(argv)

    try:
        used_paths = [args.input.resolve(), args.output.resolve()]
        if args.plot is not None:
            used_paths.append(args.plot.resolve())
        if len(set(used_paths)) != len(used_paths):
            raise ValueError("use distinct paths for the input, output, and plot")
        objectives = [Objective(column, direction) for column, direction in args.objective]
        constraints = [Constraint(column, operator, limit) for column, operator, limit in args.constraint]
        result = analyze(read_candidates(args.input), objectives, constraints, weights=args.weights)
        rows = result.to_records()
        figure = plot_pareto(result) if args.plot is not None else None
        if figure is not None:
            figure.savefig(args.plot, dpi=180)
        write_candidates(args.output, rows)
    except (ValueError, TypeError, OSError, csv.Error) as exc:
        parser.error(str(exc))

    print(f"{len(rows)} candidates, {sum(result.feasible)} feasible, "
          f"{len(result.pareto_indices)} Pareto, {len(result.recommended_indices)} recommended")
    return 0
