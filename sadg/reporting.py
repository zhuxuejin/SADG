"""Export measured result rows without substituting manuscript result numbers."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


_COLORS = ["#D62728", "#1764C0", "#2A8C35", "#A338B3", "#222222", "#D48C1C"]
_MARKERS = ["s", "^", "o", "x", "+", "D"]


def _is_synthetic(rows, explicit=False):
    return explicit or any(str(row.get("synthetic", "false")).lower() in ("true", "1", "yes") for row in rows)


def _number(value, field):
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Field {field!r} must contain numeric measurements, got {value!r}.") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"Field {field!r} contains a nonfinite measurement.")
    return parsed


def plot_csv(
    source: str | Path, output_prefix: str | Path, *, kind: str = "line", x: str = "x",
    y: str = "value", series: str | None = "method", facet: str | None = None,
    error: str | None = None, synthetic: bool = False, x_label: str | None = None,
    y_label: str | None = None, title: str | None = None,
) -> dict[str, str]:
    """Make line or grouped-bar PDF/PNG panels directly from a measured CSV.

    Required numeric columns are x/y for lines and y for bars. Bar x labels
    may be text. Series/facet names select grouping columns, not fit methods.
    An optional nonnegative error column is drawn exactly as supplied, with
    its statistical meaning left to the axis label/caption. Duplicate x values
    in the same series/facet are rejected; aggregate folds explicitly first.
    No smoothing, extrapolation, missing-point filling, or automatic percentage
    conversion occurs. A synthetic=true row or explicit synthetic=True places
    a conspicuous watermark on every output and records it in provenance JSON.
    """
    source = Path(source)
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        columns = set(reader.fieldnames or [])
    if not rows:
        raise ValueError("The input result CSV is empty.")
    required = {x, y} | {key for key in (series, facet, error) if key}
    if not required <= columns:
        raise ValueError(f"CSV missing required columns: {sorted(required - columns)}")
    if kind not in ("line", "bar"):
        raise ValueError("kind must be 'line' or 'bar'.")
    synthetic = _is_synthetic(rows, synthetic)
    facets = list(dict.fromkeys(row[facet] for row in rows)) if facet else [""]
    series_names = list(dict.fromkeys(row[series] for row in rows)) if series else [""]
    n_columns = min(3, len(facets))
    n_rows = math.ceil(len(facets) / n_columns)
    style = {"font.family": "DejaVu Serif", "font.size": 9, "axes.labelsize": 9,
             "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7,
             "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": .7,
             "savefig.dpi": 220}
    with plt.rc_context(style):
        figure, grid = plt.subplots(n_rows, n_columns, figsize=(3.3 * n_columns, 2.65 * n_rows),
                                    squeeze=False, layout="constrained")
        for panel, panel_name in enumerate(facets):
            axis = grid.flat[panel]
            panel_rows = [row for row in rows if not facet or row[facet] == panel_name]
            categories = list(dict.fromkeys(row[x] for row in panel_rows))
            for position, method in enumerate(series_names):
                selected = [row for row in panel_rows if not series or row[series] == method]
                if not selected:
                    continue
                coordinate = [_number(row[x], x) if kind == "line" else row[x] for row in selected]
                if len(set(coordinate)) != len(coordinate):
                    plt.close(figure)
                    raise ValueError(f"Repeated x values in facet={panel_name!r}, series={method!r}; aggregate runs first.")
                if kind == "line":
                    order = np.argsort(coordinate, kind="stable")
                    selected = [selected[i] for i in order]
                    coordinate = np.asarray(coordinate)[order]
                values = [_number(row[y], y) for row in selected]
                errors = [_number(row[error], error) for row in selected] if error else None
                if errors is not None and any(value < 0 for value in errors):
                    plt.close(figure)
                    raise ValueError("Error magnitudes must be nonnegative.")
                color = _COLORS[position % len(_COLORS)]
                if kind == "line":
                    axis.errorbar(coordinate, values, yerr=errors, color=color,
                                  marker=_MARKERS[position % len(_MARKERS)], markersize=3.5,
                                  linewidth=1.15, elinewidth=.7, capsize=2, label=method or None)
                else:
                    width = .8 / len(series_names)
                    loc = np.array([categories.index(value) for value in coordinate])
                    offset = (position - (len(series_names) - 1) / 2) * width
                    axis.bar(loc + offset, values, width, color=color, yerr=errors, capsize=2,
                             linewidth=.5, edgecolor="white", label=method or None)
            if kind == "bar":
                axis.set_xticks(range(len(categories)), categories,
                                rotation=25 if max(map(len, categories)) > 10 else 0,
                                ha="right" if max(map(len, categories)) > 10 else "center")
                # Start nonnegative bar charts at zero; truncating the baseline
                # exaggerates small changes in performance.
                if all(_number(row[y], y) >= 0 for row in panel_rows):
                    axis.set_ylim(bottom=0)
            axis.set_xlabel(x_label or x)
            axis.set_ylabel(y_label or y)
            axis.grid(True, axis="both" if kind == "line" else "y", color="#C8C8C8", linewidth=.55)
            axis.set_axisbelow(True)
            if series:
                axis.legend(loc="best", frameon=True, framealpha=.95, borderpad=.4)
            if facet:
                axis.text(.5, -.28, f"({chr(97 + panel)}) {panel_name}", ha="center", va="top",
                          transform=axis.transAxes)
        for panel in range(len(facets), n_rows * n_columns):
            grid.flat[panel].set_visible(False)
        if title:
            figure.suptitle(title, fontsize=10)
        if synthetic:
            figure.suptitle("SYNTHETIC SMOKE TEST — NOT EXPERIMENTAL EVIDENCE", fontsize=10, color="#A00000")
            figure.text(.5, .5, "SYNTHETIC", ha="center", va="center", fontsize=34,
                        color="#A00000", alpha=.16, rotation=22)
        prefix = Path(output_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        files = {extension: str(prefix.with_suffix("." + extension)) for extension in ("png", "pdf")}
        for extension, filename in files.items():
            figure.savefig(filename, bbox_inches="tight")
        plt.close(figure)
    metadata_path = prefix.with_suffix(".provenance.json")
    metadata = {"source_csv": str(source.resolve()), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "synthetic": synthetic, "rows": len(rows), "kind": kind,
                "fields": {"x": x, "y": y, "series": series, "facet": facet, "error": error},
                "processing": "Directly plotted supplied measurements; no interpolation or smoothing.",
                "outputs": files}
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return {**files, "provenance": str(metadata_path)}


def _tex_escape(value):
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
                    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(replacements.get(character, character) for character in str(value))


def export_table(rows, path: str | Path, columns: list[str] | None = None, decimal_places: int = 4) -> str:
    """Export result rows as CSV, JSON, or a LaTeX booktabs tabular fragment.

    Values retain their input scale. Synthetic rows remain labelled even if
    the caller selects only numeric columns; LaTeX adds a visible heading.
    This writes separate artifacts and never modifies the manuscript.
    """
    rows = list(rows)
    if not rows:
        raise ValueError("Cannot export an empty table.")
    if not isinstance(decimal_places, int) or decimal_places < 0:
        raise ValueError("decimal_places must be a nonnegative integer.")
    selected = list(columns) if columns is not None else list(dict.fromkeys(key for row in rows for key in row))
    synthetic = _is_synthetic(rows)
    if synthetic and "synthetic" not in selected:
        selected.append("synthetic")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prepared = [{key: (bool(_is_synthetic([row])) if key == "synthetic" else row.get(key)) for key in selected} for row in rows]
    if path.suffix.lower() == ".csv":
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=selected)
            writer.writeheader()
            writer.writerows(prepared)
    elif path.suffix.lower() == ".json":
        path.write_text(json.dumps({"synthetic": synthetic, "rows": prepared}, indent=2, ensure_ascii=False,
                                   allow_nan=False), encoding="utf-8")
    elif path.suffix.lower() == ".tex":
        def formatted(value):
            if value is None:
                return "--"
            if isinstance(value, (float, np.floating)):
                if not np.isfinite(value):
                    raise ValueError("Nonfinite table values must be replaced by explicit nulls and explained.")
                return f"{value:.{decimal_places}f}"
            return _tex_escape(value)
        lines = ["% Generated directly from supplied result rows. Requires \\usepackage{booktabs}."]
        if synthetic:
            lines.append(r"\textbf{SYNTHETIC SMOKE TEST: not experimental evidence.}\par")
        lines += [r"\begin{tabular}{" + "l" * len(selected) + "}", r"\toprule",
                  " & ".join(_tex_escape(key) for key in selected) + r" \\", r"\midrule"]
        lines += [" & ".join(formatted(row[key]) for key in selected) + r" \\" for row in prepared]
        lines += [r"\bottomrule", r"\end{tabular}"]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        raise ValueError("Table output extension must be .csv, .json, or .tex.")
    return str(path)
