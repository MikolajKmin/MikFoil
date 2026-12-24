from mikfoil.meshing.mesh_types import Mesh


def compute_mesh_metrics(grid: Mesh) -> dict:
    """Computes cell count, minimum angle, and maximum skewness of the mesh."""
    pv_grid = grid.to_pyvista()
    min_angle = pv_grid.cell_quality(quality_measure="min_angle")["min_angle"].min()
    max_skew = pv_grid.cell_quality(quality_measure="skew")["skew"].max()

    return {
        "total_cells": int(pv_grid.n_cells),
        "min_angle": float(min_angle),
        "max_skewness": float(max_skew),
    }
