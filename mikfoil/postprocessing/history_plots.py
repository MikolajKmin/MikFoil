from mikfoil.case import Case
from mikfoil.data_management.history_data import FLOW_RESIDUALS, read_history_data
from mikfoil.postprocessing.plotting import plot_curves


def plot_convergence(case: Case) -> None:
    """Plots lift, drag and the residuals of the flow equations over the iterations."""
    history = read_history_data(case)
    iteration = history["Inner_Iter"]
    # The first iterations change much more than the rest, so they don't set the axis limits.
    settled = history.iloc[len(history) // 5 :]

    panels = []
    for variable, label in (("CL", "Lift coefficient"), ("CD", "Drag coefficient")):
        low, high = settled[variable].min(), settled[variable].max()
        margin = 0.1 * (high - low) + 1e-6
        panels.append(
            {
                "x_label": "Iteration",
                "y_label": label,
                "ylim": (low - margin, high + margin),
                "series": [{"x": iteration, "y": history[variable]}],
            }
        )
    plot_curves(panels, cols=2, filepath=case.plots_dir / "convergence.png")

    # The first residual can be close to zero, because the start is uniform flow, so it is not drawn.
    history = history.iloc[1:]
    residuals = [name for name in FLOW_RESIDUALS if name in history.columns]
    plot_curves(
        {
            "x_label": "Iteration",
            "y_label": "Residual, log10",
            "series": [
                {"x": history["Inner_Iter"], "y": history[name], "label": name[4:-1], "linewidth": 1.2}
                for name in residuals
            ],
        },
        filepath=case.plots_dir / "residuals.png",
    )
