import json
import subprocess
import sys

import pytest

import paretokit as pk


def test_csv_round_trip_keeps_metadata_literal(tmp_path):
    records = [{"name": "NA", "score": "2.5"}, {"name": "002", "score": "1"}]
    path = tmp_path / "candidates.csv"
    pk.write_candidates(path, records)
    assert pk.read_candidates(path) == records
    assert pk.analyze(pk.read_candidates(path), [pk.Objective("score", "min")]).ranks == (2, 1)


def test_json_round_trip_keeps_metadata_and_numeric_types(tmp_path):
    records = [{"name": "Größe", "score": 2.5, "details": {"ok": True}}, {"score": 1}]
    path = tmp_path / "candidates.json"
    pk.write_candidates(path, records)
    assert pk.read_candidates(path) == records


@pytest.mark.parametrize("suffix, content", [
    ("csv", "x,y\n1\n"), ("csv", "x,x\n1,2\n"),
    ("json", '{"x": 1}'), ("json", '[{"x": 1, "x": 2}]'),
    ("json", '[{"x": NaN}]'),
])
def test_input_rejects_ambiguous_or_invalid_data(tmp_path, suffix, content):
    path = tmp_path / f"bad.{suffix}"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        pk.read_candidates(path)


def test_cli_analyzes_csv_and_writes_json_and_png(tmp_path):
    source = tmp_path / "candidates.csv"
    source.write_text("id,performance,cost\nA,2,1\nB,3,2\nC,5,3\n", encoding="utf-8")
    output = tmp_path / "analysis.json"
    chart = tmp_path / "analysis.png"
    process = subprocess.run(
        [sys.executable, "-m", "paretokit", "analyze", str(source),
         "--objective", "performance", "max", "--objective", "cost", "min",
         "--constraint", "cost", "le", "2", "--weights", "4", "1",
         "--output", str(output), "--plot", str(chart)],
        capture_output=True, text=True, check=True,
    )
    rows = json.loads(output.read_text(encoding="utf-8"))
    assert [row["paretokit_rank"] for row in rows] == [1, 1, None]
    assert [row["id"] for row in rows if row["paretokit_recommended"]] == ["B"]
    assert chart.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert "2 feasible" in process.stdout


def test_cli_reports_empty_feasible_set_and_exports_infeasible_rows(tmp_path):
    source = tmp_path / "source.json"
    source.write_text('[{"cost": 2}]', encoding="utf-8")
    output = tmp_path / "analysis.csv"
    process = subprocess.run(
        [sys.executable, "-m", "paretokit", "analyze", str(source),
         "--objective", "cost", "min", "--constraint", "cost", "le", "1",
         "--output", str(output)], capture_output=True, text=True, check=True,
    )
    assert "0 feasible" in process.stdout
    assert pk.read_candidates(output)[0]["paretokit_rank"] == ""


def test_cli_rejects_invalid_numeric_data_before_creating_output(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("cost\nNaN\n", encoding="utf-8")
    output = tmp_path / "analysis.csv"
    process = subprocess.run(
        [sys.executable, "-m", "paretokit", "analyze", str(source),
         "--objective", "cost", "min", "--output", str(output)],
        capture_output=True, text=True,
    )
    assert process.returncode == 2
    assert "row 1" in process.stderr
    assert not output.exists()


def test_plot_creates_three_dimensional_axes_for_three_objectives():
    objectives = [pk.Objective(name, "max") for name in ("x", "y", "z")]
    result = pk.analyze([{"x": 1, "y": 4, "z": 5}], objectives)
    figure = pk.plot_pareto(result)
    assert figure.axes[0].name == "3d"
    assert figure.axes[0].get_zlabel() == "z (max)"
