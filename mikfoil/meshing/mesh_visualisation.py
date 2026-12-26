from pathlib import Path

import matplotlib.pyplot as plt
import pyvista as pv
from matplotlib.collections import LineCollection

from mikfoil.meshing.mesh_types import Mesh
from mikfoil.postprocessing.plotting import COLORS, WIDTH, finish_figure


def plot_mesh(
    meshes: Mesh | dict[str, Mesh],
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    cols: int = 1,
    filepath: str | Path | None = None,
) -> plt.Figure:
    """Draws one mesh, or several with a name under each, to compare them. Without limits the whole mesh is shown."""
    names = list(meshes) if isinstance(meshes, dict) else [""]
    meshes = list(meshes.values()) if isinstance(meshes, dict) else [meshes]
    points = meshes[0].points
    xlim = xlim or (points[:, :, 0].min(), points[:, :, 0].max())
    ylim = ylim or (points[:, :, 1].min(), points[:, :, 1].max())

    rows = -(-len(meshes) // cols)  # rounded up
    panel_height = WIDTH / cols * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
    name_height = 0.25 if any(names) else 0.0  # [in]
    figsize = (WIDTH, rows * (panel_height + name_height))
    fig, axes = plt.subplots(rows, cols, figsize=figsize, layout="constrained", squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, name, mesh in zip(axes.flat, names, meshes):
        draw_mesh(ax, mesh)
        ax.set(xlim=xlim, ylim=ylim, aspect="equal")
        ax.text(0.5, -0.02, name, transform=ax.transAxes, ha="center", va="top", fontsize=9.5)
    return finish_figure(fig, filepath)


def draw_mesh(ax: plt.Axes, mesh: Mesh) -> None:
    """Draws the lines of the mesh and the airfoil on existing axes."""
    lines = [*mesh.points, *mesh.points.transpose(1, 0, 2)]
    ax.add_collection(LineCollection(lines, colors="#334155", linewidths=0.3))
    first = mesh.num_wake_pts - 1
    airfoil = mesh.points[first : first + mesh.num_airfoil_pts, 0]
    ax.plot(*airfoil.T, color=COLORS[2], linewidth=1.2)


def visualize_mesh_interactive(mesh: Mesh) -> None:
    """Opens a window, or a widget in a notebook, where the mesh can be moved and zoomed."""
    plotter = pv.Plotter()
    plotter.add_mesh(
        mesh.to_pyvista(), show_edges=True, color="white", edge_color="black", line_width=0.5, lighting=False
    )
    plotter.view_xy()
    plotter.enable_2d_style()
    plotter.enable_parallel_projection()
    plotter.camera.focal_point = (0.5, 0.0, 0.0)
    plotter.camera.position = (0.5, 0.0, 1.0)
    plotter.camera.parallel_scale = 0.6
    plotter.show()
