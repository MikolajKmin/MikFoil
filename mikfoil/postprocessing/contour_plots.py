from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.ticker import MaxNLocator

from mikfoil.case import Case
from mikfoil.postprocessing.plotting import COLORS, WIDTH, finish_figure

# Without units, because the compressible configs of MikFoil solve the equations in a dimensionless form.
LABELS = {
    "Mach": "Mach number",
    "Pressure_Coefficient": "Pressure coefficient",
    "Eddy_Viscosity": "Eddy viscosity",
    "Nu_Tilde": "Spalart-Allmaras variable",
    "LM_gamma": "Intermittency",
    "LM_gamma_eff": "Effective intermittency",
    "LM_gamma_sep": "Separation intermittency",
    "Turb_Kin_Energy": "Turbulent kinetic energy",
}


def create_contours(case: Case) -> None:
    """Saves a picture of the flow around the airfoil for every variable that the SU2 config calculated."""
    available = pv.read(case.su2_dir / "volume.vtu").array_names
    for variable in LABELS:
        if variable in available:
            plot_contour(case, variable, filepath=case.contours_dir / f"contour_{variable.lower()}.png")


def plot_contour(
    cases: Case | dict[str, Case],
    variable: str = "Mach",
    limits: tuple[float, float] | None = None,
    xlim: tuple[float, float] = (-0.5, 1.5),
    ylim: tuple[float, float] = (-0.5, 0.5),
    cols: int = 1,
    filepath: str | Path | None = None,
) -> plt.Figure:
    """
    Draws the flow of one case, or of several with a name under each. All of them share one colour scale, so the same
    colour is the same value. xlim and ylim are in chords. Without limits the scale covers everything in the picture.
    """
    names = list(cases) if isinstance(cases, dict) else [""]
    cases = list(cases.values()) if isinstance(cases, dict) else [cases]
    flows = [_read_near_field(case, variable, xlim, ylim) for case in cases]
    extend = "both"  # colours the values outside the limits
    if limits is None:
        extend = "neither"
        limits = (min(flow[2].min() for flow in flows), max(flow[2].max() for flow in flows))

    rows = -(-len(cases) // cols)  # rounded up
    panel_height = 0.85 * WIDTH / cols * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
    name_height = 0.25 if any(names) else 0.0  # [in]
    figsize = (WIDTH, rows * (panel_height + name_height))
    fig, axes = plt.subplots(rows, cols, figsize=figsize, layout="constrained", squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, name, (points, triangles, values, airfoil) in zip(axes.flat, names, flows):
        contour = ax.tricontourf(
            *points.T, triangles, values, levels=np.linspace(*limits, 65), cmap="turbo", extend=extend
        )
        ax.plot(*airfoil.T, color=COLORS[2], linewidth=1.0)
        ax.set(xlim=xlim, ylim=ylim, aspect="equal")
        ax.text(0.5, -0.02, name, transform=ax.transAxes, ha="center", va="top", fontsize=9.5)

    color_bar = fig.colorbar(contour, ax=axes, shrink=0.9, pad=0.02, aspect=20, ticks=MaxNLocator(6))
    color_bar.set_label(LABELS.get(variable, variable), fontsize=10)
    color_bar.ax.tick_params(labelsize=9)
    return finish_figure(fig, filepath)


def _read_near_field(
    case: Case, variable: str, xlim: tuple[float, float], ylim: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns the points, triangles and values of the cells inside the picture, and the outline of the airfoil."""
    chord = case.mesh_config.chord
    volume = pv.read(case.su2_dir / "volume.vtu")
    points = volume.points[:, :2] / chord
    quads = volume.cells.reshape(-1, 5)[:, 1:]  # each row starts with the number of corners

    # Cells with at least one corner inside the picture, with a margin so the edges are filled.
    margin = 0.2
    inside = (np.abs(points[:, 0] - np.mean(xlim)) < 0.5 * np.ptp(xlim) + margin) & (
        np.abs(points[:, 1] - np.mean(ylim)) < 0.5 * np.ptp(ylim) + margin
    )
    quads = quads[inside[quads].any(axis=1)]
    used, quads = np.unique(quads, return_inverse=True)
    quads = quads.reshape(-1, 4)
    triangles = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])

    airfoil = pv.read(case.su2_dir / "surface.vtu").points[:, :2] / chord
    airfoil = np.vstack([airfoil, airfoil[:1]])
    return points[used], triangles, volume[variable][used], airfoil
