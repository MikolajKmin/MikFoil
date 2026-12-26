import matplotlib.pyplot as plt

COLORS = ["#08519c", "#cb181d", "#252525", "#006d2c", "#d95f02", "#54278f", "#008899", "#737373"]


def style_axis(
    ax: plt.Axes,
    xlabel: str,
    ylabel: str,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    legend: bool = False,
) -> None:
    """Gives every plot the same look: frame on all sides, ticks inside and a dotted grid."""
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.margins(x=0.02)
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)

    ax.minorticks_on()
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.tick_params(which="major", labelsize=9.5, length=4.5, width=0.8)
    ax.tick_params(which="minor", length=2.5, width=0.6)
    ax.spines[:].set(linewidth=0.8, color="#1e293b")
    ax.set_axisbelow(True)
    ax.grid(linestyle=":", linewidth=0.6, color="#94a3b8", alpha=0.65)
    if legend:
        ax.legend(facecolor="white", edgecolor="#cbd5e1", framealpha=0.92, fontsize=8.5)
