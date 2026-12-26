from pathlib import Path

import pyvista as pv

from mikfoil.meshing.mesh_types import Mesh


def visualize_mesh_interactive(mesh: Mesh) -> None:
    """Opens a window, or a widget in a notebook, where the mesh can be moved and zoomed."""
    plotter = _plot_mesh(mesh)
    plotter.enable_2d_style()
    plotter.enable_parallel_projection()
    plotter.camera.focal_point = (0.5, 0.0, 0.0)
    plotter.camera.position = (0.5, 0.0, 1.0)
    plotter.camera.parallel_scale = 0.6
    plotter.show()


def export_mesh_plot_near(mesh: Mesh, filepath: str | Path) -> None:
    """Saves a picture of the mesh around the airfoil."""
    plotter = _plot_mesh(mesh, off_screen=True)
    plotter.camera.position = (0.5, 0.0, 3.5)
    plotter.camera.focal_point = (0.5, 0.0, 0.0)
    plotter.screenshot(filepath)
    plotter.close()


def export_mesh_plot_far(mesh: Mesh, filepath: str | Path) -> None:
    """Saves a picture of the whole mesh."""
    plotter = _plot_mesh(mesh, off_screen=True)
    plotter.screenshot(filepath)
    plotter.close()


def _plot_mesh(mesh: Mesh, off_screen: bool = False) -> pv.Plotter:
    plotter = pv.Plotter(off_screen=off_screen or None)
    plotter.add_mesh(
        mesh.to_pyvista(), show_edges=True, color="white", edge_color="black", line_width=0.5, lighting=False
    )
    plotter.view_xy()
    return plotter
