from pathlib import Path

from mikfoil.meshing.mesh_types import Mesh


def export_vtk_mesh(grid: Mesh, filepath: str | Path) -> None:
    grid.to_pyvista().save(str(filepath))
