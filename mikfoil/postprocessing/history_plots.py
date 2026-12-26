import matplotlib.pyplot as plt

from mikfoil.case import Case
from mikfoil.data_management.history_data import read_history_data
from mikfoil.postprocessing.plotting import COLORS, style_axis


def plot_convergence(case: Case) -> None:
    """Plots lift and drag over the iterations."""
    history = read_history_data(case)
    # The first iterations change much more than the rest, so they don't set the axis limits.
    settled = history.iloc[len(history) // 5 :]

    fig, axes = plt.subplots(2, 1, figsize=(5.4, 4.8), sharex=True, layout="constrained")
    for ax, variable, label, color in zip(axes, ("CL", "CD"), ("Lift coefficient", "Drag coefficient"), COLORS):
        low, high = settled[variable].min(), settled[variable].max()
        margin = 0.1 * (high - low) + 1e-6
        ax.plot(history["Inner_Iter"], history[variable], color=color, linewidth=1.7)
        style_axis(ax, "", label, ylim=(low - margin, high + margin))
    axes[1].set_xlabel("Iteration", fontsize=10)

    fig.savefig(case.plots_dir / "convergence.png", dpi=300)
    plt.close(fig)
