from pathlib import Path

import matplotlib.pyplot as plt

from mikfoil.geometry.geometry_types import AirfoilGeometry
from mikfoil.postprocessing.plotting import COLORS, WIDTH, finish_figure, style_axis


def plot_airfoil(geometry: AirfoilGeometry, filepath: str | Path | None = None) -> plt.Figure:
    """Draws the airfoil. A notebook shows it, and it is saved if a filepath is given."""
    fig, ax = plt.subplots(figsize=(WIDTH, 2.4), layout="constrained")
    ax.plot(*geometry.upper_surface.T, linewidth=1.7, color=COLORS[0], label="Upper surface")
    ax.plot(*geometry.lower_surface.T, linewidth=1.7, color=COLORS[1], label="Lower surface")
    ax.set_aspect("equal", adjustable="datalim")
    style_axis(ax, "x [m]", "y [m]", legend=True)
    return finish_figure(fig, filepath)
