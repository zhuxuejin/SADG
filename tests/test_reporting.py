import csv
import json

import pytest

from sadg.reporting import export_table, plot_csv


def test_synthetic_provenance_is_retained_in_every_export(tmp_path):
    rows = [{"method": "fixture", "budget": budget, "value": .5 + budget / 100,
             "synthetic": True} for budget in (1, 2, 3)]
    csv_path = export_table(rows, tmp_path / "values.csv")
    files = plot_csv(csv_path, tmp_path / "figure", x="budget")
    assert (tmp_path / "figure.pdf").stat().st_size > 0
    assert json.loads((tmp_path / "figure.provenance.json").read_text())["synthetic"] is True
    tex = export_table(rows, tmp_path / "table.tex", columns=["method", "value"])
    assert "SYNTHETIC SMOKE TEST" in (tmp_path / "table.tex").read_text()
    assert "synthetic" in (tmp_path / "table.tex").read_text()


def test_repeated_coordinates_require_explicit_aggregation(tmp_path):
    rows = [{"method": "fixture", "x": 1, "value": .5}, {"method": "fixture", "x": 1, "value": .6}]
    csv_path = export_table(rows, tmp_path / "values.csv")
    with pytest.raises(ValueError, match="aggregate"):
        plot_csv(csv_path, tmp_path / "figure")
