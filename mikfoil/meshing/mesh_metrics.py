from mikfoil.meshing.mesh_types import Mesh


def compute_mesh_metrics(mesh: Mesh) -> dict:
    """Returns the number of cells, the smallest cell angle in degrees and the highest skewness."""
    grid = mesh.to_pyvista()
    return {
        "total_cells": int(grid.n_cells),
        "min_angle": float(grid.cell_quality(quality_measure="min_angle")["min_angle"].min()),
        "max_skewness": float(grid.cell_quality(quality_measure="skew")["skew"].max()),
    }
