from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt

from mikfoil.postprocessing.plotting import COLORS, style_axis

from .geometry_types import AirfoilGeometry


def plot_airfoil(
    geometry: AirfoilGeometry,
    show: Optional[bool] = None,
    filepath: Optional[str | Path] = None,
) -> None:
    """Plots the upper and lower 2D surfaces of the airfoil."""
    if show is None:
        show = filepath is None

    fig, ax = plt.subplots(figsize=(6.5, 2.6), layout="constrained")

    upper_x = geometry.upper_surface[:, 0]
    upper_y = geometry.upper_surface[:, 1]
    lower_x = geometry.lower_surface[:, 0]
    lower_y = geometry.lower_surface[:, 1]

    ax.plot(upper_x, upper_y, color=COLORS[0], linestyle="-", linewidth=1.7, label="Upper surface")
    ax.plot(lower_x, lower_y, color=COLORS[1], linestyle="-", linewidth=1.7, label="Lower surface")
    ax.set_aspect("equal", adjustable="datalim")
    style_axis(ax, "x [m]", "y [m]", legend=True)

    if filepath:
        out_file = Path(filepath)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_file, dpi=300)

    if show:
        plt.show()
    plt.close(fig)
