from pathlib import Path

import pandas as pd

from mikfoil.case import Case
from mikfoil.data_management.surface_data import read_surface_data
from mikfoil.postprocessing.plotting import COLORS, plot_curves

LABELS = {
    "cp": "Pressure coefficient",
    "cf": "Skin friction coefficient",
    "yplus": "$y^+$",
    "LM_gamma": "Intermittency",
}


def create_surface_plots(case: Case) -> None:
    """Plots the SU2 results on both surfaces of the airfoil."""
    data = read_surface_data(case)
    data = data[data["source"] == "SU2"]
    upper = data[data["surface"] == "upper"]
    lower = data[data["surface"] == "lower"]

    for variable in LABELS:
        if variable not in data.columns:
            continue
        series = [
            {"x": upper["x"], "y": upper[variable], "label": "Upper surface"},
            {"x": lower["x"], "y": lower[variable], "label": "Lower surface", "linestyle": "--"},
        ]
        _plot_along_chord(series, variable, case.plots_dir / f"{variable.lower()}.png")


def create_comparison_plots(case: Case) -> None:
    """Plots SU2, XFOIL and the experiment together: pressure on both surfaces, friction only on the upper one."""
    data = read_surface_data(case)
    _plot_along_chord(_compare_sources(data, "cp"), "cp", case.validation_dir / "Cp_validation.png")
    upper = data[data["surface"] == "upper"]
    _plot_along_chord(_compare_sources(upper, "cf"), "cf", case.validation_dir / "Cf_validation.png")


def _compare_sources(data: pd.DataFrame, variable: str) -> list[dict]:
    styles = {
        "SU2": {"label": "SU2", "color": COLORS[0]},
        "xfoil": {"label": "XFOIL", "color": COLORS[1], "linestyle": "--"},
        "EXPERIMENT": {
            "label": "Experiment",
            "color": COLORS[2],
            "linestyle": "none",
            "marker": "o",
            "markerfacecolor": "none",
        },
    }
    series = []
    for source, style in styles.items():
        curve = data[data["source"] == source].dropna(subset=[variable])
        if curve.empty:
            continue
        # From the trailing edge over the upper surface and back below, so it is one line.
        upper = curve[curve["surface"] == "upper"][::-1]
        lower = curve[curve["surface"] == "lower"]
        loop = pd.concat([upper, lower])
        series.append({"x": loop["x"], "y": loop[variable], **style})
    return series


def _plot_along_chord(series: list[dict], variable: str, filepath: Path) -> None:
    if variable == "cf":
        # Below this line the flow goes backwards.
        series = [*series, {"x": [0.0, 1.0], "y": [0.0, 0.0], "color": COLORS[2], "linestyle": "--", "linewidth": 0.9}]
    panel = {"x_label": "x/c", "y_label": LABELS[variable], "series": series, "invert_y": variable == "cp"}
    plot_curves(panel, filepath=filepath)
