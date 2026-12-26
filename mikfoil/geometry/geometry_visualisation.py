from pathlib import Path

import matplotlib.pyplot as plt

from mikfoil.geometry.geometry_types import AirfoilGeometry
from mikfoil.postprocessing.plotting import COLORS, style_axis


def plot_airfoil(geometry: AirfoilGeometry, filepath: str | Path | None = None) -> None:
    """Shows the airfoil, or saves the picture if a filepath is given."""
    fig, ax = plt.subplots(figsize=(6.5, 2.6), layout="constrained")
    ax.plot(*geometry.upper_surface.T, color=COLORS[0], linewidth=1.7, label="Upper surface")
    ax.plot(*geometry.lower_surface.T, color=COLORS[1], linewidth=1.7, label="Lower surface")
    ax.set_aspect("equal", adjustable="datalim")
    style_axis(ax, "x [m]", "y [m]", legend=True)

    if filepath is None:
        plt.show()
    else:
        fig.savefig(filepath, dpi=300)
    plt.close(fig)
