import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mikfoil.case import Case
from mikfoil.data_management.surface_data import read_surface_data
from mikfoil.postprocessing.plotting import COLORS, style_axis


def _extract_curve(df: pd.DataFrame, source: str, variable: str, closed_loop: bool) -> tuple[np.ndarray, np.ndarray]:
    source_df = df[df["source"] == source]
    upper = source_df[source_df["surface"] == "upper"]
    if not closed_loop:
        return upper["x"].to_numpy(), upper[variable].to_numpy()

    lower = source_df[source_df["surface"] == "lower"]
    x_loop = np.concatenate([upper["x"].to_numpy()[::-1], lower["x"].to_numpy()])
    y_loop = np.concatenate([upper[variable].to_numpy()[::-1], lower[variable].to_numpy()])
    return x_loop, y_loop


def _plot_comparison(
    case: Case,
    variable: str,
    ylabel: str,
    filename: str,
    invert_y: bool = False,
    closed_loop: bool = False,
) -> None:
    df = read_surface_data(case)
    x_su2, y_su2 = _extract_curve(df, "SU2", variable, closed_loop)
    x_xfoil, y_xfoil = _extract_curve(df, "xfoil", variable, closed_loop)

    fig, ax = plt.subplots(figsize=(5.4, 3.6), layout="constrained")
    ax.plot(x_su2, y_su2, label="SU2", color=COLORS[0], linestyle="-", linewidth=1.7)

    if len(x_xfoil) > 0:
        ax.plot(x_xfoil, y_xfoil, label="XFOIL", color=COLORS[1], linestyle="--", linewidth=1.7)

    if variable in df.columns:
        exp_df = df[df["source"] == "EXPERIMENT"].dropna(subset=[variable])
        if not closed_loop:
            exp_df = exp_df[exp_df["surface"] == "upper"]
        if len(exp_df) > 0:
            ax.scatter(
                exp_df["x"].to_numpy(),
                exp_df[variable].to_numpy(),
                label="Experiment",
                color="black",
                marker="o",
                facecolors="none",
                s=22,
                linewidths=1.1,
                zorder=3,
            )

    if invert_y:
        ax.invert_yaxis()
    style_axis(ax, "x/c", ylabel, legend=True)

    fig.savefig(case.validation_dir / filename, dpi=300)
    plt.close(fig)


def plot_cp_comparison(case: Case) -> None:
    _plot_comparison(case, "cp", "Pressure coefficient", "Cp_validation.png", invert_y=True, closed_loop=True)


def plot_cf_comparison(case: Case) -> None:
    _plot_comparison(case, "cf", "Skin friction coefficient", "Cf_validation.png")
