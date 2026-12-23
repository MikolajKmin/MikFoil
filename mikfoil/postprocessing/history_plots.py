from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator

from mikfoil.case import Case
from mikfoil.data_management.history_data import read_history_data
from mikfoil.postprocessing.plotting import COLORS, style_axis


def plot_convergence(case: Case) -> None:
    history_df = read_history_data(case)
    iterations = history_df["Inner_Iter"]
    lift = history_df["CL"]
    drag = history_df["CD"]

    fig, lift_axis = plt.subplots(figsize=(5.4, 3.6), layout="constrained")
    lift_axis.plot(iterations, lift, color=COLORS[0], linestyle="-", linewidth=1.7)
    lift_axis.set_yscale("symlog", linthresh=0.1)
    lift_axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    style_axis(lift_axis, "Iteration [-]", "Lift Coefficient [-]")
    lift_axis.yaxis.label.set_color(COLORS[0])
    lift_axis.tick_params(axis="y", labelcolor=COLORS[0])

    drag_axis = lift_axis.twinx()
    drag_axis.plot(iterations, drag, color=COLORS[1], linestyle="--", linewidth=1.7)
    drag_axis.set_yscale("symlog", linthresh=0.001)
    drag_axis.set_ylabel("Drag Coefficient [-]", fontsize=10, color=COLORS[1])
    drag_axis.minorticks_on()
    drag_axis.tick_params(
        direction="in",
        which="major",
        right=True,
        labelsize=9.5,
        length=4.5,
        width=0.8,
        labelcolor=COLORS[1],
    )
    drag_axis.tick_params(
        direction="in",
        which="minor",
        right=True,
        length=2.5,
        width=0.6,
    )
    for spine in drag_axis.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("#1e293b")

    fig.savefig(case.plots_dir / "convergence.png", dpi=300)
    plt.close(fig)
