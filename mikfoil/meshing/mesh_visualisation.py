from pathlib import Path

import pyvista as pv

from mikfoil.meshing.mesh_types import Mesh


def visualize_mesh_interactive(grid: Mesh) -> None:
    """Opens an interactive mesh GUI."""
    structured = grid.to_pyvista()

    plotter = pv.Plotter()
    plotter.enable_2d_style()
    plotter.enable_parallel_projection()
    plotter.add_mesh(structured, show_edges=True, color="white", edge_color="black", line_width=0.5, lighting=False)
    plotter.view_xy()
    plotter.camera.focal_point = (0.5, 0.0, 0.0)
    plotter.camera.position = (0.5, 0.0, 1.0)
    plotter.camera.parallel_scale = 0.6
    plotter.show()


def _export_mesh_plot(grid: Mesh, out_path: str | Path, camera_z: float | None = None) -> None:
    structured = grid.to_pyvista()
    mesh_viewer = pv.Plotter(off_screen=True)
    mesh_viewer.add_mesh(structured, show_edges=True, color="white", edge_color="black", line_width=0.5)
    mesh_viewer.view_xy()
    if camera_z is None:
        mesh_viewer.reset_camera()
    else:
        mesh_viewer.camera.position = (0.5, 0.0, camera_z)
        mesh_viewer.camera.focal_point = (0.5, 0.0, 0.0)
    mesh_viewer.screenshot(str(out_path))
    mesh_viewer.close()


def export_mesh_plot_near(grid: Mesh, out_path: str | Path) -> None:
    """Exports a PNG of the near-field mesh."""
    _export_mesh_plot(grid, out_path, camera_z=3.5)


def export_mesh_plot_far(grid: Mesh, out_path: str | Path) -> None:
    """Exports a PNG of the far-field mesh."""
    _export_mesh_plot(grid, out_path)
