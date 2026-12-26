from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from mikfoil.case import Case
from mikfoil.data_management.surface_data import read_surface_data
from mikfoil.postprocessing.plotting import COLORS, style_axis


def create_surface_plots(case: Case) -> None:
    """Plots the SU2 results on both surfaces of the airfoil."""
    data = read_surface_data(case)
    data = data[data["source"] == "SU2"]
    _plot_surfaces(data, "cp", "Pressure coefficient", case.plots_dir / "cp.png")
    _plot_surfaces(data, "cf", "Skin friction coefficient", case.plots_dir / "cf.png")
    _plot_surfaces(data, "yplus", "y+", case.plots_dir / "yplus.png")
    if "LM_gamma" in data.columns:
        _plot_surfaces(data, "LM_gamma", "Intermittency", case.plots_dir / "lm_gamma.png")


def create_comparison_plots(case: Case) -> None:
    """Plots SU2, XFOIL and the experiment together: pressure on both surfaces, friction only on the upper one."""
    data = read_surface_data(case)
    _plot_sources(data, "cp", "Pressure coefficient", case.validation_dir / "Cp_validation.png")
    upper = data[data["surface"] == "upper"]
    _plot_sources(upper, "cf", "Skin friction coefficient", case.validation_dir / "Cf_validation.png")


def _plot_surfaces(data: pd.DataFrame, variable: str, label: str, filepath: Path) -> None:
    upper = data[data["surface"] == "upper"]
    lower = data[data["surface"] == "lower"]

    fig, ax = plt.subplots(figsize=(5.4, 3.6), layout="constrained")
    ax.plot(upper["x"], upper[variable], label="Upper surface", color=COLORS[0], linewidth=1.7)
    ax.plot(lower["x"], lower[variable], label="Lower surface", color=COLORS[1], linestyle="--", linewidth=1.7)
    if variable == "cf":
        ax.axhline(0.0, color=COLORS[2], linestyle="--", linewidth=0.9)
    _save(fig, ax, variable, label, filepath)


def _plot_sources(data: pd.DataFrame, variable: str, label: str, filepath: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 3.6), layout="constrained")
    for source, name, color, linestyle in (("SU2", "SU2", COLORS[0], "-"), ("xfoil", "XFOIL", COLORS[1], "--")):
        curve = data[data["source"] == source]
        if curve.empty:
            continue
        # From the trailing edge over the upper surface and back below, so it is one line.
        upper = curve[curve["surface"] == "upper"][::-1]
        lower = curve[curve["surface"] == "lower"]
        loop = pd.concat([upper, lower])
        ax.plot(loop["x"], loop[variable], label=name, color=color, linestyle=linestyle, linewidth=1.7)

    experiment = data[data["source"] == "EXPERIMENT"].dropna(subset=[variable])
    if not experiment.empty:
        ax.scatter(
            experiment["x"],
            experiment[variable],
            label="Experiment",
            edgecolors="black",
            facecolors="none",
            s=22,
            linewidths=1.1,
            zorder=3,
        )
    _save(fig, ax, variable, label, filepath)


def _save(fig: plt.Figure, ax: plt.Axes, variable: str, label: str, filepath: Path) -> None:
    if variable == "cp":
        ax.invert_yaxis()
    style_axis(ax, "x/c", label, legend=True)
    fig.savefig(filepath, dpi=300)
    plt.close(fig)
