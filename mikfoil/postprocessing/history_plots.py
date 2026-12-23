from matplotlib import pyplot as plt

from mikfoil.case import Case
from mikfoil.data_management.history_data import read_history_data
from mikfoil.postprocessing.plotting import COLORS, style_axis


def plot_convergence(case: Case) -> None:
    history_df = read_history_data(case)
    iterations = history_df["Inner_Iter"]
    # The start-up transient is orders of magnitude larger than what is left to converge.
    settled = history_df.iloc[len(history_df) // 5 :]

    fig, axes = plt.subplots(2, 1, figsize=(5.4, 4.8), sharex=True, layout="constrained")
    for ax, column, ylabel, color in zip(axes, ("CL", "CD"), ("Lift coefficient", "Drag coefficient"), COLORS):
        margin = 0.1 * (settled[column].max() - settled[column].min()) + 1e-6
        ax.plot(iterations, history_df[column], color=color, linewidth=1.7)
        style_axis(ax, "", ylabel, ylim=(settled[column].min() - margin, settled[column].max() + margin))
    axes[1].set_xlabel("Iteration", fontsize=10)

    fig.savefig(case.plots_dir / "convergence.png", dpi=300)
    plt.close(fig)
