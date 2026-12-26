"""The look of every figure in MikFoil, and one function for all line plots."""

from pathlib import Path

import matplotlib.pyplot as plt

# The default font of matplotlib. It comes with it, so every computer draws the same.
plt.rcParams["font.family"] = "DejaVu Sans"

COLORS = ["#08519c", "#cb181d", "#252525", "#006d2c", "#d95f02", "#54278f", "#008899", "#737373"]
WIDTH = 6.1  # [in], 155 mm, the text width of an A4 page


def plot_curves(
    panels: dict | list[dict],
    rows: int = 1,
    cols: int = 1,
    figsize: tuple[float, float] | None = None,
    filepath: str | Path | None = None,
) -> plt.Figure:
    """
    Plots one or more panels of curves. A panel is a dictionary with x_label, y_label and series, and it can have xlim,
    ylim, log_x, log_y and invert_y. A series is a dictionary with x and y, and it can have a label and any option of
    the matplotlib function plot, such as marker or linestyle.

    A notebook shows the returned figure. In a script, give a filepath to save it.
    """
    panels = [panels] if isinstance(panels, dict) else panels
    if figsize is None:
        figsize = (WIDTH, 3.5 * rows) if cols == 1 else (WIDTH, 2.6 * rows)

    fig, axes = plt.subplots(rows, cols, figsize=figsize, layout="constrained", squeeze=False)
    for ax, panel in zip(axes.flat, panels, strict=True):
        for color, series in zip(COLORS, panel["series"]):
            options = {"color": color, "linewidth": 1.7, "markersize": 4.5, **series}
            ax.plot(options.pop("x"), options.pop("y"), **options)
        style_axis(
            ax,
            panel["x_label"],
            panel["y_label"],
            xlim=panel.get("xlim"),
            ylim=panel.get("ylim"),
            legend=any(series.get("label") for series in panel["series"]),
            log_x=panel.get("log_x", False),
            log_y=panel.get("log_y", False),
        )
        if panel.get("invert_y", False):
            ax.invert_yaxis()
    return finish_figure(fig, filepath)


def style_axis(
    ax: plt.Axes,
    x_label: str,
    y_label: str,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    legend: bool = False,
    log_x: bool = False,
    log_y: bool = False,
) -> None:
    """Gives every plot the same look: frame on all sides, ticks inside and a dotted grid."""
    for axis, is_log in (("x", log_x), ("y", log_y)):
        if is_log:
            ax.set(**{f"{axis}scale": "log"})
        else:
            ax.ticklabel_format(axis=axis, useOffset=False, style="plain")
    ax.set_xlabel(x_label, fontsize=10)
    ax.set_ylabel(y_label, fontsize=10)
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
        ax.legend(facecolor="white", edgecolor="#cbd5e1", framealpha=0.95, fontsize=8.5)


def finish_figure(fig: plt.Figure, filepath: str | Path | None) -> plt.Figure:
    """Saves the figure if a filepath is given, and closes it, so a notebook shows it only once."""
    if filepath is not None:
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(filepath, dpi=300)
    plt.close(fig)
    return fig
